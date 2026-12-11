import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { concat, mul, sliceAxis, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { TransformerLM } from '../blocks/transformer.ts'
import { GroupedQueryAttention } from '../module/attention.ts'
import type { Params } from '../module/module.ts'
import { attention } from './attention.ts'

const maxDiff = (a: Value, b: Value): number => {
  const p = toFlat(a)
  const q = toFlat(b)
  expect(p.length).toBe(q.length)
  return p.reduce((m, v, i) => Math.max(m, Math.abs(v - (q[i] as number))), 0)
}

describe('attention with a sink', () => {
  // One query of width 1 against three keys: with scale 1 the scores are the keys, 0, 1 and 2.
  const q = tensor([[1]])
  const k = tensor([[0], [1], [2]])
  const v = tensor([[10], [20], [30]])

  it('is softmax-one for a sink logit of 0: exp(s) / (1 + sum exp(s)), the rest of the weight going to the sink', () => {
    const r = attention(q, k, v, { scale: 1, sink: 0 })
    const denominator = 1 + Math.exp(0) + Math.exp(1) + Math.exp(2)
    const weights = [0, 1, 2].map((s) => Math.exp(s) / denominator)
    const got = toFlat(r.weights)
    weights.forEach((w, i) => {
      expect(Math.abs(w - (got[i] as number))).toBeLessThan(1e-14)
    })
    expect(Math.abs((toFlat(r.sink as Value)[0] as number) - 1 / denominator)).toBeLessThan(1e-14)
    expect(Math.abs(got.reduce((a, b) => a + b, 0) + 1 / denominator - 1)).toBeLessThan(1e-14)
    const expected = 10 * (weights[0] as number) + 20 * (weights[1] as number) + 30 * (weights[2] as number)
    expect(Math.abs((toFlat(r.output)[0] as number) - expected)).toBeLessThan(1e-12)
  })

  it('is plain attention for a very negative sink and gives no output for a very large one', () => {
    const plain = attention(q, k, v, { scale: 1 })
    expect(plain.sink).toBeUndefined()
    const off = attention(q, k, v, { scale: 1, sink: -1e30 })
    expect(maxDiff(off.output, plain.output)).toBeLessThan(1e-12)
    expect(maxDiff(off.weights, plain.weights)).toBeLessThan(1e-12)
    expect(toFlat(off.sink as Value)[0]).toBeLessThan(1e-12)
    const on = attention(q, k, v, { scale: 1, sink: 60 })
    expect(Math.abs(toFlat(on.output)[0] as number)).toBeLessThan(1e-20)
    expect(toFlat(on.sink as Value)[0]).toBeGreaterThan(1 - 1e-12)
  })

  it('takes one logit per head from a tensor [H], as separate calls with each head would', () => {
    const queries = normal(key(1), [2, 3, 4, 5])
    const keys = normal(key(2), [2, 3, 4, 5])
    const values = normal(key(3), [2, 3, 4, 5])
    const logits = tensor([0.5, -1, 2])
    const together = attention(queries, keys, values, { causal: true, sink: logits })
    for (let h = 0; h < 3; h++) {
      const head = (x: Value): Value => sliceAxis(x, 1, h, h + 1)
      const alone = attention(head(queries), head(keys), head(values), {
        causal: true,
        sink: toFlat(logits)[h] as number,
      })
      expect(maxDiff(head(together.output), alone.output)).toBeLessThan(1e-14)
      expect(maxDiff(head(together.sink as Value), alone.sink as Value)).toBeLessThan(1e-14)
    }
    expect(() => attention(queries, keys, values, { sink: tensor([0, 1]) })).toThrow(/2 sink logits need 2 heads/)
  })

  it('applies the closed form row by row under a causal mask', () => {
    const queries = normal(key(5), [5, 3])
    const keys = normal(key(6), [5, 3])
    const values = normal(key(7), [5, 3])
    const sinkLogit = 0.7
    const r = attention(queries, keys, values, { causal: true, sink: sinkLogit })
    const [qf, kf, vf] = [toFlat(queries), toFlat(keys), toFlat(values)]
    const w = toFlat(r.weights)
    const share = toFlat(r.sink as Value)
    const out = toFlat(r.output)
    for (let i = 0; i < 5; i++) {
      // Row i sees keys 0..i; its softmax is over those scores and the sink logit.
      const scores: number[] = []
      for (let j = 0; j <= i; j++) {
        let dot = 0
        for (let c = 0; c < 3; c++) dot += (qf[i * 3 + c] as number) * (kf[j * 3 + c] as number)
        scores.push(dot / Math.sqrt(3))
      }
      const denominator = Math.exp(sinkLogit) + scores.reduce((a, s) => a + Math.exp(s), 0)
      for (let j = 0; j < 5; j++) {
        const want = j <= i ? Math.exp(scores[j] as number) / denominator : 0
        expect(Math.abs((w[i * 5 + j] as number) - want)).toBeLessThan(1e-14)
      }
      expect(Math.abs((share[i] as number) - Math.exp(sinkLogit) / denominator)).toBeLessThan(1e-14)
      for (let c = 0; c < 3; c++) {
        let want = 0
        for (let j = 0; j <= i; j++) want += (Math.exp(scores[j] as number) / denominator) * (vf[j * 3 + c] as number)
        expect(Math.abs((out[i * 3 + c] as number) - want)).toBeLessThan(1e-14)
      }
    }
  })

  it('gives a query with no allowed key zero output and the whole weight on the sink', () => {
    const mask = tensor([[true, true, true]], { dtype: 'bool' })
    const none = tensor([[false, false, false]], { dtype: 'bool' })
    const open = attention(q, k, v, { scale: 1, sink: 0, mask })
    const closed = attention(q, k, v, { scale: 1, sink: 0, mask: none })
    expect(toFlat(open.sink as Value)[0]).toBeLessThan(0.1)
    expect(toFlat(closed.output)).toEqual([0])
    expect(toFlat(closed.weights)).toEqual([0, 0, 0])
    expect(toFlat(closed.sink as Value)).toEqual([1])
  })

  it('has the gradient with respect to the sink logits that a finite difference gives', () => {
    const queries = normal(key(8), [1, 2, 3, 4])
    const keys = normal(key(9), [1, 2, 3, 4])
    const values = normal(key(10), [1, 2, 3, 4])
    const weight = normal(key(11), [1, 2, 3, 4])
    const loss = (s: Value): Value => sum(mul(attention(queries, keys, values, { sink: s }).output, weight))
    const at = tensor([0.3, -0.4])
    const g = toFlat(grad(loss)(at))
    const h = 1e-6
    for (let i = 0; i < 2; i++) {
      const up = toFlat(at).map((x, j) => (j === i ? x + h : x))
      const down = toFlat(at).map((x, j) => (j === i ? x - h : x))
      const numeric = ((toFlat(loss(tensor(up)))[0] as number) - (toFlat(loss(tensor(down)))[0] as number)) / (2 * h)
      expect(Math.abs((g[i] as number) - numeric)).toBeLessThan(1e-7)
    }
    expect(g.some((x) => Math.abs(x) > 1e-4)).toBe(true)
  })
})

describe('attention sinks in GroupedQueryAttention and TransformerLM', () => {
  const x = normal(key(12), [2, 5, 16])
  const make = (options: Record<string, unknown> = {}) =>
    new GroupedQueryAttention(16, 4, { numKvHeads: 2, key: key(0), ...options })

  it('has a learned logit per query head starting at zero, which turns it into softmax-one', () => {
    const plain = make()
    const learned = make({ sink: 'learned' })
    const sink = learned.params['sink'] as Value
    expect(sink.shape).toEqual([4])
    expect(toFlat(sink)).toEqual([0, 0, 0, 0])
    const fixed = make({ sink: 0 })
    expect(fixed.params['sink']).toBeUndefined()
    const a = learned.forward({ x }).output
    expect(maxDiff(a, fixed.forward({ x }).output)).toBe(0)
    expect(maxDiff(a, plain.forward({ x }).output)).toBeGreaterThan(1e-3)
    // A very negative learned logit gives back the plain layer.
    const off: Params = { ...learned.params, sink: tensor([-1e30, -1e30, -1e30, -1e30]) }
    expect(maxDiff(learned.apply(off, { x }).output, plain.forward({ x }).output)).toBeLessThan(1e-12)
  })

  it('decodes with a cache to the output of one pass, and trains its logits', () => {
    const m = make({ sink: 'learned' })
    const whole = m.forward({ x }).output
    const first = m.forward({ x: sliceAxis(x, 1, 0, 3) })
    const rest = m.forward({ x: sliceAxis(x, 1, 3, 5), cache: first.cache })
    expect(maxDiff(concat([first.output, rest.output], 1), whole)).toBeLessThan(1e-12)
    const g = grad((p: Params) => sum(m.apply(p, { x }).output))(m.params)
    const logits = toFlat(g['sink'] as Value)
    expect(logits.every(Number.isFinite)).toBe(true)
    expect(logits.some((v) => Math.abs(v) > 1e-6)).toBe(true)
  })

  it('is an option of TransformerLM, one logit vector per block', () => {
    const lm = new TransformerLM(11, 16, 2, 4, { sink: 'learned', key: key(2) })
    for (const i of ['0', '1']) {
      const blocks = (lm.params['stack'] as Params)['blocks'] as Params
      const attn = (blocks[i] as Params)['attn'] as Params
      expect((attn['sink'] as Value).shape).toEqual([4])
    }
    expect(lm.forward([[1, 2, 3]]).output.shape).toEqual([1, 3, 11])
  })
})
