import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  arange,
  cast,
  concat,
  expandDims,
  eye,
  isValue,
  less,
  mod,
  mul,
  sliceAxis,
  sum,
  toFlat,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { TransformerLM } from '../blocks/transformer.ts'
import { attention, mergeHeads, splitHeads } from '../functional/attention.ts'
import { linear } from '../functional/linear.ts'
import { kvCacheBytes } from '../kv-cache.ts'
import { MultiHeadLatentAttention } from './latent-attention.ts'
import type { Params } from './module.ts'

const dim = 16
const heads = 4
const latent = 6
const ropeWidth = 4
const x = normal(key(1), [2, 5, dim])

const make = (options: Partial<ConstructorParameters<typeof MultiHeadLatentAttention>[2]> = {}) =>
  new MultiHeadLatentAttention(dim, heads, { latent, ropeWidth, key: key(0), ...options })

const maxDiff = (a: Value, b: Value): number => {
  const p = toFlat(a)
  const q = toFlat(b)
  expect(p.length).toBe(q.length)
  return p.reduce((m, v, i) => Math.max(m, Math.abs(v - (q[i] as number))), 0)
}

/** The weight matrix of a named linear map in a parameter tree. */
const weightOf = (params: Params, name: string): Value => (params[name] as Params)['weight'] as Value

/** The subtree at a path of names. */
const at = (tree: unknown, ...path: string[]): unknown =>
  path.reduce<unknown>((node, name) => (node as Record<string, unknown>)[name], tree)

/** The leaves of a parameter tree. */
const leaves = (tree: unknown): Value[] =>
  isValue(tree) ? [tree] : typeof tree === 'object' && tree !== null ? Object.values(tree).flatMap(leaves) : []

describe('MultiHeadLatentAttention', () => {
  it('caches the latent and one rotary key per token: d_c + d_R numbers', () => {
    const { cache, output } = make().forward({ x })
    expect(output.shape).toEqual([2, 5, dim])
    expect(cache.keys.shape).toEqual([2, 1, 5, latent])
    expect(cache.values.shape).toEqual([2, 1, 5, ropeWidth])
    const shape = { width: dim, layers: 1, heads }
    expect(toFlat(cache.keys).length + toFlat(cache.values).length).toBe(
      kvCacheBytes(shape, { tokens: 5, batch: 2, bytesPerValue: 1, attention: { kind: 'mla', latent, ropeWidth } }),
    )
    expect(make().emptyCache(3).keys.shape).toEqual([3, 1, 0, latent])
  })

  it('reduces to ordinary attention when the up-projections are the identity and the rotary part is zero', () => {
    const dh = dim / heads
    const m = make({ latent: dim })
    const p = m.params
    const rows = heads * (dh + ropeWidth)
    // Keep the content rows of the query projection (the first d_h of each head's d_h + d_R) and zero the rotary rows.
    const contentRows = expandDims(cast(less(mod(arange(rows), dh + ropeWidth), dh), 'float64'), 1)
    const queryWeight = mul(weightOf(p, 'q_proj'), contentRows)
    const downWeight = weightOf(p, 'kv_down')
    const kvDown = concat([sliceAxis(downWeight, 0, 0, dim), zeros([ropeWidth, dim])], 0)
    const params: Params = {
      q_proj: { weight: queryWeight },
      kv_down: { weight: kvDown },
      k_up: { weight: eye(dim) },
      v_up: { weight: eye(dim) },
      o_proj: p['o_proj'] as Params,
    }
    const got = m.apply(params, { x }).output
    // The reference: heads of x W_q (content part) and of c = x W_kv (the keys and the values), the library's attention.
    const q = linear(x, queryWeight)
    const qHeads = splitHeads(q, heads)
    const content = sliceAxis(qHeads, -1, 0, dh)
    const c = splitHeads(linear(x, sliceAxis(downWeight, 0, 0, dim)), heads)
    const r = attention(content, c, c, { causal: true, scale: 1 / Math.sqrt(dh + ropeWidth) })
    const want = linear(mergeHeads(r.output), weightOf(p, 'o_proj'))
    expect(maxDiff(got, want)).toBeLessThan(1e-12)
  })

  it('computes the same function with the up-projections absorbed', () => {
    for (const extra of [{}, { queryLatent: 5 }, { window: 2 }, { softCap: 2 }, { headDim: 3, valueDim: 5 }]) {
      const explicit = make(extra)
      const absorbed = make({ ...extra, absorb: true })
      expect(maxDiff(weightOf(explicit.params, 'k_up'), weightOf(absorbed.params, 'k_up'))).toBe(0)
      const a = explicit.forward({ x })
      const b = absorbed.forward({ x })
      expect(maxDiff(a.output, b.output)).toBeLessThan(1e-12)
      expect(maxDiff(a.cache.keys, b.cache.keys)).toBe(0)
    }
  })

  it('decodes token by token to the same output as one pass over the sequence, in both routes', () => {
    for (const absorb of [false, true]) {
      const m = make({ absorb, queryLatent: 5 })
      const whole = m.forward({ x }).output
      const first = m.forward({ x: sliceAxis(x, 1, 0, 3) })
      const step3 = m.forward({ x: sliceAxis(x, 1, 3, 4), cache: first.cache })
      const step4 = m.forward({ x: sliceAxis(x, 1, 4, 5), cache: step3.cache })
      const pieces = concat([first.output, step3.output, step4.output], 1)
      expect(maxDiff(pieces, whole)).toBeLessThan(1e-12)
      expect(step4.cache.keys.shape).toEqual([2, 1, 5, latent])
    }
  })

  it('does not let a position see later ones', () => {
    const m = make({ absorb: true })
    const changed = concat([sliceAxis(x, 1, 0, 4), mul(sliceAxis(x, 1, 4, 5), 7)], 1)
    const a = m.forward({ x }).output
    const b = m.forward({ x: changed }).output
    expect(maxDiff(sliceAxis(a, 1, 0, 4), sliceAxis(b, 1, 0, 4))).toBe(0)
    expect(maxDiff(sliceAxis(a, 1, 4, 5), sliceAxis(b, 1, 4, 5))).toBeGreaterThan(1e-3)
  })

  it('refuses sizes that make no layer', () => {
    expect(() => make({ ropeWidth: 3 })).toThrow(/ropeWidth/)
    expect(() => make({ latent: 0 })).toThrow(/latent/)
    expect(() => make({ queryLatent: 0 })).toThrow(/queryLatent/)
    expect(() => new MultiHeadLatentAttention(10, 4, { latent, ropeWidth })).toThrow(/does not divide|do not divide/)
  })
})

describe('attention: mla in a TransformerLM', () => {
  const vocab = 11
  const tokens = [
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
  ]
  const lm = (options: Record<string, unknown> = {}) =>
    new TransformerLM(vocab, dim, 2, heads, { attention: 'mla', latent, ropeWidth, key: key(3), ...options })

  it('holds d_c + d_R numbers per token and layer, as kvCacheBytes says, far fewer than grouped-query attention', () => {
    const out = lm().forward(tokens)
    const held = out.caches.reduce((n, c) => n + toFlat(c.keys).length + toFlat(c.values).length, 0)
    const shape = { width: dim, layers: 2, heads }
    expect(held).toBe(
      kvCacheBytes(shape, { tokens: 5, batch: 2, bytesPerValue: 1, attention: { kind: 'mla', latent, ropeWidth } }),
    )
    expect(held).toBe(2 * 5 * 2 * (latent + ropeWidth))
    expect(held).toBeLessThan(kvCacheBytes(shape, { tokens: 5, batch: 2, bytesPerValue: 1 }))
    expect(
      lm()
        .emptyCaches(3)
        .map((c) => c.keys.shape),
    ).toEqual([
      [3, 1, 0, latent],
      [3, 1, 0, latent],
    ])
  })

  it('decodes incrementally to the logits of one pass, absorbed or not, and the two routes agree', () => {
    const plain = lm()
    const folded = lm({ absorb: true })
    const whole = plain.forward(tokens).output
    expect(maxDiff(folded.forward(tokens).output, whole)).toBeLessThan(1e-10)
    for (const model of [plain, folded]) {
      let caches = model.emptyCaches(2)
      const steps: Value[] = []
      for (let t = 0; t < 5; t++) {
        const r = model.forward({ tokens: tokens.map((row) => [row[t] as number]), caches })
        steps.push(r.output)
        caches = [...r.caches]
      }
      expect(maxDiff(concat(steps, 1), whole)).toBeLessThan(1e-10)
    }
  })

  it('has finite, nonzero gradients in every projection', () => {
    const model = lm({ queryLatent: 5 })
    const g = grad((p: Params) => sum(model.apply(p, tokens).output))(model.params)
    const all = leaves(g)
    expect(all.length).toBeGreaterThan(10)
    for (const leaf of all) expect(toFlat(leaf).every(Number.isFinite)).toBe(true)
    for (const name of ['kv_down', 'k_up', 'v_up', 'o_proj', 'q_down', 'q_up'])
      expect(toFlat(at(g, 'stack', 'blocks', '0', 'attn', name, 'weight') as Value).some((v) => v !== 0)).toBe(true)
  })

  it('needs the latent and the rotary width', () => {
    expect(() => new TransformerLM(vocab, dim, 1, heads, { attention: 'mla' })).toThrow(/needs latent and ropeWidth/)
    expect(() => new TransformerLM(vocab, dim, 1, heads, { attention: 'mla', latent })).toThrow(
      /needs latent and ropeWidth/,
    )
  })
})
