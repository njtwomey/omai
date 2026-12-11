import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { concat, sliceAxis, sum, toFlat, type Value, zeros } from '../../tensor/index.ts'
import { attention, splitHeads } from '../functional/attention.ts'
import { linear } from '../functional/linear.ts'
import {
  alibiSlopes,
  applyRotary,
  type RopeScaling,
  rotaryAngles,
  yarnAttentionScale,
} from '../functional/positional.ts'
import { GroupedQueryAttention } from '../module/attention.ts'
import type { Params } from '../module/module.ts'
import { type PositionScheme, TransformerBlock, TransformerLM } from './transformer.ts'

const maxDiff = (a: Value, b: Value): number => {
  const p = toFlat(a)
  const q = toFlat(b)
  expect(p.length).toBe(q.length)
  return p.reduce((m, v, i) => Math.max(m, Math.abs(v - (q[i] as number))), 0)
}

const weightOf = (params: Params, name: string): Value => (params[name] as Params)['weight'] as Value

describe('rotary scaling and ALiBi in grouped-query attention', () => {
  const x = normal(key(1), [2, 6, 16])
  const make = (options: Record<string, unknown> = {}): GroupedQueryAttention =>
    new GroupedQueryAttention(16, 4, { numKvHeads: 2, key: key(0), ...options })
  const kinds: RopeScaling[] = [
    { kind: 'linear', factor: 2 },
    { kind: 'ntk', factor: 4 },
    { kind: 'yarn', factor: 4, originalLength: 32 },
    { kind: 'llama3', factor: 4, originalLength: 32 },
  ]

  it('is the plain layer for a scaling with factor 1, and a different layer for factor 4', () => {
    const plain = make().forward({ x }).output
    for (const kind of ['linear', 'ntk'] as const)
      expect(maxDiff(make({ ropeScaling: { kind, factor: 1 } }).forward({ x }).output, plain)).toBeLessThan(1e-13)
    expect(
      maxDiff(make({ ropeScaling: { kind: 'yarn', factor: 1, originalLength: 32 } }).forward({ x }).output, plain),
    ).toBeLessThan(1e-13)
    for (const scaling of kinds)
      expect(maxDiff(make({ ropeScaling: scaling }).forward({ x }).output, plain)).toBeGreaterThan(1e-4)
    expect(() => make({ rope: false, ropeScaling: kinds[0] })).toThrow(/needs rotary positions/)
  })

  it('decodes with a cache to the output of one pass under every scaling', () => {
    for (const scaling of kinds) {
      const m = make({ ropeScaling: scaling })
      const whole = m.forward({ x }).output
      const first = m.forward({ x: sliceAxis(x, 1, 0, 4) })
      const rest = m.forward({ x: sliceAxis(x, 1, 4, 6), cache: first.cache })
      expect(maxDiff(concat([first.output, rest.output], 1), whole)).toBeLessThan(1e-12)
    }
  })

  it('multiplies the logits by the YaRN scale: the heads equal attention on the rotated projections with that scale', () => {
    const scaling: RopeScaling = { kind: 'yarn', factor: 4, originalLength: 32 }
    const m = make({ ropeScaling: scaling })
    const got = m.attend(m.params, { x }).heads
    const angles = rotaryAngles(6, 4, { scaling })
    const q = applyRotary(splitHeads(linear(x, weightOf(m.params, 'q_proj')), 4), angles)
    const k = applyRotary(splitHeads(linear(x, weightOf(m.params, 'k_proj')), 2), angles)
    const v = splitHeads(linear(x, weightOf(m.params, 'v_proj')), 2)
    const want = attention(q, k, v, {
      causal: true,
      enableGqa: true,
      scale: yarnAttentionScale(4) / Math.sqrt(4),
    }).output
    expect(maxDiff(got, want)).toBeLessThan(1e-13)
    // Without the scale the heads differ.
    const unscaled = attention(q, k, v, { causal: true, enableGqa: true }).output
    expect(maxDiff(got, unscaled)).toBeGreaterThan(1e-4)
  })

  it('gives each head the ALiBi softmax over -slope (i - j) when the scores are otherwise equal', () => {
    // With a zero query projection every score is 0, so the weights are the softmax of the bias alone.
    const m = make({ alibi: true, rope: false })
    const params: Params = { ...m.params, q_proj: { weight: zeros([16, 16]) } }
    const weights = toFlat(m.attend(params, { x }).weights)
    const slopes = alibiSlopes(4)
    const [heads, length] = [4, 6]
    for (let h = 0; h < heads; h++) {
      for (let i = 0; i < length; i++) {
        let normaliser = 0
        for (let j = 0; j <= i; j++) normaliser += Math.exp(-(slopes[h] as number) * (i - j))
        for (let j = 0; j < length; j++) {
          const want = j <= i ? Math.exp(-(slopes[h] as number) * (i - j)) / normaliser : 0
          // Batch 0, head h, query i, key j.
          const got = weights[((0 * heads + h) * length + i) * length + j] as number
          expect(Math.abs(got - want)).toBeLessThan(1e-14)
        }
      }
    }
  })

  it('keeps ALiBi through a cache, and leaves cross-attention alone', () => {
    const m = make({ alibi: true, rope: false })
    const whole = m.forward({ x }).output
    const first = m.forward({ x: sliceAxis(x, 1, 0, 3) })
    const rest = m.forward({ x: sliceAxis(x, 1, 3, 6), cache: first.cache })
    expect(maxDiff(concat([first.output, rest.output], 1), whole)).toBeLessThan(1e-12)
    expect(maxDiff(whole, make({ rope: false }).forward({ x }).output)).toBeGreaterThan(1e-4)
    const context = normal(key(3), [2, 5, 16])
    const withBias = m.forward({ x, context }).output
    const without = make({ rope: false }).forward({ x, context }).output
    expect(maxDiff(withBias, without)).toBe(0)
  })

  it('is an option of the block', () => {
    const block = new TransformerBlock(16, 4, { alibi: true, rope: false, key: key(0) })
    expect(block.part<GroupedQueryAttention>('attn').alibi).toBe(true)
    const scaled = new TransformerBlock(16, 4, { ropeScaling: kinds[2] as RopeScaling, key: key(0) })
    expect(scaled.part<GroupedQueryAttention>('attn').ropeScaling).toEqual(kinds[2])
  })
})

describe('the position scheme of TransformerLM', () => {
  const schemes: PositionScheme[] = ['rope', 'learned', 'sinusoidal', 'alibi', 'none']
  const lm = (positions?: PositionScheme, extra: Record<string, unknown> = {}): TransformerLM =>
    new TransformerLM(11, 8, 2, 2, {
      key: key(0),
      maxLength: 16,
      ...(positions === undefined ? {} : { positions }),
      ...extra,
    })
  const tokens = [[1, 4, 2, 7, 3]]

  it('uses rotary positions by default, and has a table params.pos.weight only for learned positions', () => {
    expect(maxDiff(lm().forward(tokens).output, lm('rope').forward(tokens).output)).toBe(0)
    expect(lm().positions).toBe('rope')
    for (const scheme of schemes) {
      const model = lm(scheme)
      expect(model.positions).toBe(scheme)
      if (scheme === 'learned') expect(weightOf(model.params, 'pos').shape).toEqual([16, 8])
      else expect(model.params['pos']).toBeUndefined()
    }
    expect(weightOf(new TransformerLM(11, 8, 1, 2, { positions: 'learned', key: key(0) }).params, 'pos').shape).toEqual(
      [512, 8],
    )
  })

  it('gives a different model for each scheme on the same weights', () => {
    const outputs = schemes.map((s) => lm(s).forward(tokens).output)
    for (let i = 0; i < schemes.length; i++)
      for (let j = i + 1; j < schemes.length; j++)
        expect(
          maxDiff(outputs[i] as Value, outputs[j] as Value),
          `${schemes[i]} against ${schemes[j]}`,
        ).toBeGreaterThan(1e-5)
  })

  it('decodes step by step, with caches, to the logits of one pass, in every scheme', () => {
    for (const scheme of schemes) {
      const model = lm(scheme)
      const whole = model.forward(tokens).output
      const first = model.forward([[1, 4, 2]])
      const rest = model.forward({ tokens: [[7, 3]], caches: first.caches })
      expect(maxDiff(concat([first.output, rest.output], 1), whole), scheme).toBeLessThan(1e-10)
    }
  })

  it('shows what each scheme knows about order: without positions, the last logits ignore the order of earlier tokens', () => {
    const swapped = [[4, 1, 2, 7, 3]]
    // One layer: each position then attends over the embeddings, whose set does not depend on the order. (From the second
    // layer on, a causal model's states at the earlier positions do depend on it.)
    const last = (scheme: PositionScheme, t: number[][]): Value => {
      const one = new TransformerLM(11, 8, 1, 2, { key: key(0), maxLength: 16, positions: scheme })
      return sliceAxis(one.forward(t).output, 1, 4, 5)
    }
    expect(maxDiff(last('none', tokens), last('none', swapped))).toBeLessThan(1e-12)
    for (const scheme of ['rope', 'learned', 'sinusoidal', 'alibi'] as const)
      expect(maxDiff(last(scheme, tokens), last(scheme, swapped)), scheme).toBeGreaterThan(1e-7)
  })

  it('trains the rows of the learned table that it used, and only those', () => {
    const model = lm('learned')
    const g = grad((p: Params) => sum(model.apply(p, tokens).output))(model.params)
    const rows = toFlat(weightOf(g as Params, 'pos'))
    const used = rows.slice(0, 5 * 8)
    const unused = rows.slice(5 * 8)
    expect(used.every(Number.isFinite)).toBe(true)
    expect(used.some((v) => Math.abs(v) > 1e-6)).toBe(true)
    expect(unused.every((v) => v === 0)).toBe(true)
    expect(() => lm('learned', { maxLength: 4 }).forward(tokens)).toThrow(/exceed the table/)
  })

  it('takes the rotary options through the blocks, and refuses what does not fit', () => {
    const scaled = lm('rope', { ropeScaling: { kind: 'yarn', factor: 4, originalLength: 32 } })
    expect(maxDiff(scaled.forward(tokens).output, lm('rope').forward(tokens).output)).toBeGreaterThan(1e-6)
    expect(() => lm('learned', { ropeScaling: { kind: 'linear', factor: 2 } })).toThrow(/needs rotary positions/)
    expect(() => lm('alibi', { attention: 'mla', latent: 4, ropeWidth: 2 })).toThrow(
      /does not apply to attention 'mla'/,
    )
  })
})
