import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import {
  concat,
  matmul,
  mean,
  mul,
  sqrt,
  square,
  sub,
  tensor,
  toArray,
  toFlat,
  treeFlatten,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { TransformerBlock, TransformerLM } from '../blocks/transformer.ts'
import { linear } from '../functional/linear.ts'
import { GroupedQueryAttention } from './attention.ts'
import type { Params } from './module.ts'
import { qkNormalise, qkNormParams } from './qk-norm.ts'

const maxAbs = (a: readonly number[], b: readonly number[]): number =>
  Math.max(...a.map((v, i) => Math.abs(v - (b[i] ?? 0))))
const x = normal(key(1), [1, 3, 8])

describe('qkNormalise', () => {
  const heads = normal(key(2), [2, 2, 3, 4])

  it('gives every head vector a root mean square of 1 with the rms form and a unit gain', () => {
    const out = qkNormalise(heads, qkNormParams('rms', 4), 'rms')
    const rms = toFlat(sqrt(mean(square(out), -1)))
    expect(rms).toHaveLength(12)
    for (const r of rms) expect(r).toBeCloseTo(1, 5)
  })

  it('gives every head vector mean 0 and variance 1 with the layer form, and adds the shift', () => {
    const out = qkNormalise(heads, qkNormParams('layer', 4), 'layer')
    for (const m of toFlat(mean(out, -1))) expect(Math.abs(m)).toBeLessThan(1e-12)
    // The variance is divided by itself plus eps = 1e-6, so it is 1 to a few parts in 10^5.
    for (const v of toFlat(mean(square(out), -1))) expect(v).toBeCloseTo(1, 3)
    const shifted = qkNormalise(
      heads,
      { weight: qkNormParams('layer', 4)['weight'] as Value, bias: tensor([1, 2, 3, 4]) },
      'layer',
    )
    const added = toFlat(mean(sub(shifted, out), [0, 1, 2]))
    const shift = [1, 2, 3, 4]
    for (const [i, a] of added.entries()) expect(a).toBeCloseTo(shift[i] as number, 12)
  })

  it('scales the output by the gain, per coordinate', () => {
    const unit = qkNormalise(heads, qkNormParams('rms', 4), 'rms')
    const gained = qkNormalise(heads, { weight: tensor([1, 2, 0, -1]) }, 'rms')
    const ratio = toFlat(mean(sub(gained, mul(unit, tensor([1, 2, 0, -1]))), [0, 1, 2]))
    for (const r of ratio) expect(Math.abs(r)).toBeLessThan(1e-12)
  })

  it('has parameters of the head width: a gain for rms, a gain and a shift for layer', () => {
    expect(Object.keys(qkNormParams('rms', 4))).toEqual(['weight'])
    expect(Object.keys(qkNormParams('layer', 4))).toEqual(['weight', 'bias'])
    expect(() => qkNormalise(heads, qkNormParams('rms', 3), 'rms')).toThrow(/normalisedShape|does not end|shape/i)
  })
})

describe('GroupedQueryAttention with qkNorm', () => {
  const build = (qkNorm?: 'rms' | 'layer', rope: number | false = 10000): GroupedQueryAttention =>
    new GroupedQueryAttention(8, 2, { key: key(0), rope, ...(qkNorm === undefined ? {} : { qkNorm }) })

  it('adds q_norm and k_norm of the head width, and nothing without the option', () => {
    const plain = build()
    expect(Object.keys(plain.params).sort()).toEqual(['k_proj', 'o_proj', 'q_proj', 'v_proj'])
    const norm = build('layer')
    expect(Object.keys(norm.params).sort()).toEqual(['k_norm', 'k_proj', 'o_proj', 'q_norm', 'q_proj', 'v_proj'])
    expect(((norm.params['q_norm'] as Params)['weight'] as { shape: number[] }).shape).toEqual([4])
    expect(norm.qkNorm).toBe('layer')
  })

  it('with a zero key gain every score is 0, so attention is uniform: each output is the mean of the earlier values', () => {
    const m = build('rms')
    const params = { ...m.params, k_norm: { weight: zeros([4]) } }
    const out = m.apply(params, { x }).output
    const v = linear(x, (m.params['v_proj'] as Params)['weight'] as Value)
    const mixing = tensor([
      [1, 0, 0],
      [0.5, 0.5, 0],
      [1 / 3, 1 / 3, 1 / 3],
    ])
    // The same causal mean over positions applies to every head, so it applies to all eight coordinates at once.
    const expected = linear(matmul(mixing, v), (m.params['o_proj'] as Params)['weight'] as Value)
    expect(maxAbs(toFlat(out), toFlat(expected))).toBeLessThan(1e-12)
  })

  it('does not depend on the scale of the input except through the values: 100 x gives 100 times the output', () => {
    const m = build('rms')
    const small = toFlat(m.forward({ x }).output)
    const big = toFlat(m.forward({ x: mul(x, 100) }).output)
    expect(
      maxAbs(
        big,
        small.map((v) => v * 100),
      ),
    ).toBeLessThan(1e-3)
    // Without the normalisation the scores grow 10^4 times and attention saturates: the output is no longer a multiple.
    const plain = build()
    const plainSmall = toFlat(plain.forward({ x }).output)
    const plainBig = toFlat(plain.forward({ x: mul(x, 100) }).output)
    expect(
      maxAbs(
        plainBig,
        plainSmall.map((v) => v * 100),
      ),
    ).toBeGreaterThan(1)
  })

  it('decodes with a cache as it computes in one pass: keys are normalised before they are cached', () => {
    for (const kind of ['rms', 'layer'] as const) {
      const m = build(kind)
      const whole = toFlat(m.forward({ x }).output)
      const first = m.forward({ x: tensor((toArray(x) as number[][][]).map((rows) => rows.slice(0, 2))) })
      const last = m.forward({
        x: tensor((toArray(x) as number[][][]).map((rows) => rows.slice(2))),
        cache: first.cache,
      })
      const split = [...toFlat(first.output), ...toFlat(last.output)]
      expect(maxAbs(whole, split)).toBeLessThan(1e-12)
      expect(last.cache.keys.shape).toEqual([1, 2, 3, 4])
    }
  })

  it('is learned: the gradient of the output reaches both gains', async () => {
    const { grad } = await import('../../autodiff/index.ts')
    const m = build('rms')
    const g = grad((p: Params) => mean(square(m.apply(p, { x }).output)))(m.params) as {
      q_norm: { weight: never }
      k_norm: { weight: never }
    }
    for (const part of [g.q_norm, g.k_norm]) expect(toFlat(part.weight).some((v) => Math.abs(v) > 1e-9)).toBe(true)
  })
})

describe('qkNorm in blocks and language models', () => {
  const leaves = (m: { params: Params }): number => treeFlatten(m.params).leaves.length

  it('is passed to the attention of a TransformerBlock, and cross-attention too', () => {
    const plain = new TransformerBlock(8, 2, { key: key(0) })
    const norm = new TransformerBlock(8, 2, { key: key(0), qkNorm: 'rms' })
    expect(leaves(norm) - leaves(plain)).toBe(2)
    const cross = new TransformerBlock(8, 2, { key: key(0), qkNorm: 'layer', crossAttention: true })
    const crossPlain = new TransformerBlock(8, 2, { key: key(0), crossAttention: true })
    expect(leaves(cross) - leaves(crossPlain)).toBe(8)
    expect(norm.forward({ x }).output.shape).toEqual([1, 3, 8])
  })

  it('reaches every layer of a TransformerLM', () => {
    const plain = new TransformerLM(20, 8, 2, 2, { key: key(0) })
    const norm = new TransformerLM(20, 8, 2, 2, { key: key(0), qkNorm: 'rms' })
    expect(leaves(norm) - leaves(plain)).toBe(4)
    const tokens = [[1, 2, 3, 4]]
    expect(norm.forward(tokens).output.shape).toEqual([1, 4, 20])
    // The same model decodes token by token to the same logits.
    const whole = toFlat(norm.forward(tokens).output)
    const a = norm.forward({ tokens: [[1, 2]] })
    const b = norm.forward({ tokens: [[3, 4]], caches: a.caches })
    expect(maxAbs(whole, [...toFlat(a.output), ...toFlat(b.output)])).toBeLessThan(1e-10)
    expect(concat([a.output, b.output], 1).shape).toEqual([1, 4, 20])
  })
})
