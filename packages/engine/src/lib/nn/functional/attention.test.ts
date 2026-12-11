import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad } from '../../autodiff/index.ts'
import { key, normal, uniform } from '../../random/index.ts'
import {
  cast,
  eye,
  greater,
  less,
  logicalOr,
  matmul,
  mul,
  softmax,
  sum,
  swapaxes,
  tanh,
  tensor,
  toArray,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import {
  attention,
  attentionReach,
  causalMask,
  linearAttention,
  localMask,
  maskDensity,
  maskedSoftmax,
  mergeHeads,
  multiHeadAttention,
  scaledDotProductAttention,
  sparseAttentionMask,
  splitHeads,
} from './attention.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const close = (a: Value, b: Value, digits = 12): void => {
  const x = toFlat(a)
  const y = toFlat(b)
  expect(x.length).toBe(y.length)
  for (const [i, v] of x.entries()) expect(v).toBeCloseTo(y[i] ?? Number.NaN, digits)
}
const ok = (f: (...xs: Value[]) => Value, xs: Value[]): void => {
  expect(checkPrimitive(f, xs, { rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
}

describe('maskedSoftmax gradients', () => {
  it('stay finite when a masked score is far above the allowed ones (exp would overflow)', () => {
    // The masked entry 5000 exceeds the largest allowed score by far more than 709, where exp overflows to infinity.
    const mask = tensor([[true, true, false]], { dtype: 'bool' })
    const c = tensor([[1, 2, 3]])
    const f = (z: Value): Value => sum(mul(maskedSoftmax(z, mask), c))
    const z = tensor([[0, 1, 5000]])
    const w = toFlat(maskedSoftmax(z, mask))
    expect(w[0]).toBeCloseTo(1 / (1 + Math.E), 14)
    expect(w[1]).toBeCloseTo(Math.E / (1 + Math.E), 14)
    expect(w[2]).toBe(0)
    const g = toFlat(grad(f)(z))
    expect(g.every(Number.isFinite)).toBe(true)
    // The masked score has no influence; the two allowed ones have the softmax Jacobian applied to (1, 2).
    expect(g[2]).toBe(0)
    const p = Math.E / (1 + Math.E)
    expect(g[0]).toBeCloseTo(-(1 - p) * p * (2 - 1), 12)
    expect(g[1]).toBeCloseTo((1 - p) * p * (2 - 1), 12)
  })
})

describe('attention', () => {
  it('soft-capping is cap tanh(scores / cap) before the softmax', () => {
    const q = n(0, [3, 4])
    const k = n(1, [5, 4])
    const v = n(2, [5, 2])
    const scores = toFlat(matmul(q, swapaxes(k, 0, 1))).map((s) => 2 * Math.tanh(s / 2 / 2))
    const w = softmax(tensor(Array.from({ length: 3 }, (_, i) => scores.slice(i * 5, i * 5 + 5))), -1)
    close(scaledDotProductAttention(q, k, v, { softCap: 2 }), matmul(w, v))
    expect(toFlat(tanh(0)).length).toBe(1)
  })

  it('a sliding window attends to the most recent positions only', () => {
    const q = n(3, [6, 4])
    const r = attention(q, q, q, { window: 2 })
    const w = toArray(r.weights) as number[][]
    for (const [i, row] of w.entries()) {
      for (const [j, x] of row.entries()) if (j > i || i - j >= 2) expect(x).toBe(0)
    }
    expect(toArray(localMask(4, 4, 1))).toEqual([
      [1, 1, 0, 0],
      [1, 1, 1, 0],
      [0, 1, 1, 1],
      [0, 0, 1, 1],
    ])
    expect(toArray(causalMask(2, 3))).toEqual([
      [1, 0, 0],
      [1, 1, 0],
    ])
  })

  it('a fully masked row gives zeros, not NaN', () => {
    const y = maskedSoftmax([[1, 2]], tensor([[false, false]], { dtype: 'bool' }))
    expect(toArray(y)).toEqual([[0, 0]])
  })

  it('an additive bias shifts the scores', () => {
    const q = n(4, [2, 3])
    const bias = n(5, [2, 2])
    const plain = attention(q, q, q, { mask: bias }).output
    close(attention(q, q, q, { bias }).output, plain)
  })

  it('linear attention matches its quadratic form', () => {
    const q = n(6, [4, 3])
    const k = n(7, [4, 3])
    const v = n(8, [4, 2])
    const phi = (x: number): number => (x > 0 ? x + 1 : Math.exp(x))
    const fq = (toArray(q) as number[][]).map((r) => r.map(phi))
    const fk = (toArray(k) as number[][]).map((r) => r.map(phi))
    const vv = toArray(v) as number[][]
    for (const causal of [false, true]) {
      const want = fq.map((qi, i) => {
        const ws = fk.map((kj, j) => (causal && j > i ? 0 : qi.reduce((s, x, d) => s + x * (kj[d] ?? 0), 0)))
        const z = ws.reduce((a, b) => a + b, 0) + 1e-6
        return [0, 1].map((c) => ws.reduce((s, w, j) => s + w * (vv[j]?.[c] ?? 0), 0) / z)
      })
      close(linearAttention(q, k, v, { causal }), tensor(want), 10)
    }
  })

  it('linear attention returns the states S_i = sum_(j <= i) phi(k_j) v_j^T it reads its output from', () => {
    const q = n(6, [4, 3])
    const k = n(7, [4, 3])
    const v = n(8, [4, 2])
    const phi = (x: number): number => (x > 0 ? x + 1 : Math.exp(x))
    const fk = (toArray(k) as number[][]).map((r) => r.map(phi))
    const vv = toArray(v) as number[][]
    const causal = linearAttention(q, k, v, { causal: true, returnStates: true })
    close(causal.output, linearAttention(q, k, v, { causal: true }))
    expect(causal.states.shape).toEqual([4, 3, 2])
    expect(causal.normalisers.shape).toEqual([4, 3])
    const states = Array.from({ length: 4 }, (_, i) =>
      [0, 1, 2].map((d) =>
        [0, 1].map((c) => fk.slice(0, i + 1).reduce((s, kj, j) => s + (kj[d] ?? 0) * (vv[j]?.[c] ?? 0), 0)),
      ),
    )
    close(causal.states, tensor(states))
    close(
      causal.normalisers,
      tensor(fk.map((_, i) => [0, 1, 2].map((d) => fk.slice(0, i + 1).reduce((s, kj) => s + (kj[d] ?? 0), 0)))),
    )
    const full = linearAttention(q, k, v, { returnStates: true })
    expect(full.states.shape).toEqual([3, 2])
    close(full.states, tensor(states[3] as number[][]))
    close(full.output, linearAttention(q, k, v))
  })

  it('sparse attention masks follow their patterns, with the diagonal set', () => {
    // Sliding: Longformer's local window, the same as localMask; causal, the same as causalMask with w + 1 positions.
    expect(toArray(sparseAttentionMask(6, 'sliding', { window: 2 }))).toEqual(toArray(localMask(6, 6, 2)))
    expect(toArray(sparseAttentionMask(6, 'sliding', { window: 2, causal: true }))).toEqual(
      toArray(causalMask(6, 6, 3)),
    )
    const row = (m: Value, i: number): number[] =>
      ((toArray(m) as number[][])[i] ?? []).flatMap((x, j) => (x === 1 ? [j] : []))
    expect(row(sparseAttentionMask(9, 'dilated', { window: 2, dilation: 2 }), 4)).toEqual([0, 2, 4, 6, 8])
    expect(row(sparseAttentionMask(9, 'strided', { stride: 3, causal: true }), 8)).toEqual([2, 5, 6, 7, 8])
    expect(row(sparseAttentionMask(5, 'global', { globals: [0, 3] }), 1)).toEqual([0, 1, 3])
    expect(row(sparseAttentionMask(5, 'global', { globals: [0, 3] }), 3)).toEqual([0, 1, 2, 3, 4])
    expect(maskDensity(sparseAttentionMask(5, 'full')).pairs).toBe(25)
  })

  it('BigBird adds random keys from its key: r per query beside the window and the global tokens', () => {
    const plain = sparseAttentionMask(16, 'bigbird', { window: 0, globals: 0, random: 3, key: key(20) })
    const counts = toFlat(sum(plain, 1))
    for (const c of counts) expect([3, 4]).toContain(c)
    expect(toArray(sparseAttentionMask(16, 'bigbird', { window: 0, globals: 0, random: 3, key: key(20) }))).toEqual(
      toArray(plain),
    )
    expect(toArray(sparseAttentionMask(16, 'bigbird', { window: 0, globals: 0, random: 3, key: key(21) }))).not.toEqual(
      toArray(plain),
    )
    const causal = toArray(sparseAttentionMask(16, 'bigbird', { random: 3, causal: true, key: key(22) })) as number[][]
    for (const [i, r] of causal.entries()) for (const [j, x] of r.entries()) if (j > i) expect(x).toBe(0)
    expect(() => sparseAttentionMask(8, 'bigbird')).toThrow(/key/)
  })

  it('the reach of a mask grows with depth: strided attention reaches every earlier position in two layers', () => {
    const sliding = sparseAttentionMask(6, 'sliding', { window: 1, causal: true })
    expect((toArray(attentionReach(sliding, 2)) as number[][])[5]).toEqual([0, 0, 0, 1, 1, 1])
    expect(toArray(attentionReach(sliding, 5))).toEqual(toArray(causalMask(6)))
    expect(toArray(attentionReach(sliding, 0))).toEqual(toArray(sparseAttentionMask(6, 'sliding', { window: 0 })))
    // Child et al. (2019): with stride l = sqrt(n), every position reaches every earlier one in two steps.
    const strided = sparseAttentionMask(16, 'strided', { stride: 4, causal: true })
    expect(toArray(attentionReach(strided, 1))).not.toEqual(toArray(causalMask(16)))
    expect(toArray(attentionReach(strided, 2))).toEqual(toArray(causalMask(16)))
  })

  it('the reach by repeated squaring is the product of the layers one by one', () => {
    // The definition: reach_l = reach_{l-1} (mask OR I) in boolean arithmetic, from reach_0 = I.
    const layerByLayer = (mask: Value, layers: number): number[][] => {
      const size = mask.shape[0] ?? 0
      const step = cast(logicalOr(cast(mask, 'bool'), cast(eye(size), 'bool')), 'float64')
      let reach = eye(size) as Value
      for (let l = 0; l < layers; l++) reach = cast(greater(matmul(reach, step), 0), 'float64')
      return toArray(cast(reach, 'bool')) as number[][]
    }
    const masks = [
      sparseAttentionMask(24, 'sliding', { window: 1, causal: true }),
      sparseAttentionMask(24, 'dilated', { window: 2, dilation: 3 }),
      sparseAttentionMask(24, 'bigbird', { window: 0, globals: 0, random: 1, key: key(4) }),
      less(uniform(key(5), [24, 24]), 0.06),
    ]
    for (const mask of masks)
      for (const layers of [0, 1, 2, 3, 5, 6, 7, 8, 13, 30])
        expect(toArray(attentionReach(mask, layers))).toEqual(layerByLayer(mask, layers))
  })

  it('mask density counts the allowed pairs', () => {
    expect(maskDensity(causalMask(8))).toEqual({ pairs: 36, keysPerQuery: 4.5, density: 36 / 64 })
    // A window of w on each side over n positions: n (2 w + 1) - w (w + 1) pairs.
    expect(maskDensity(sparseAttentionMask(10, 'sliding', { window: 2 })).pairs).toBe(10 * 5 - 2 * 3)
  })

  it('heads split and merge back', () => {
    const x = n(9, [2, 3, 6])
    close(mergeHeads(splitHeads(x, 3)), x)
    expect(() => splitHeads(x, 4)).toThrow()
  })

  it('attention and multi-head attention pass the gradient conformance check', () => {
    ok(
      (q, k, v) => scaledDotProductAttention(q, k, v, { causal: true, softCap: 3 }),
      [n(10, [1, 3, 2]), n(11, [1, 3, 2]), n(12, [1, 3, 2])],
    )
    ok((q, k, v) => linearAttention(q, k, v, { causal: true }), [n(13, [3, 2]), n(14, [3, 2]), n(15, [3, 2])])
    const e = 4
    ok(
      (x, w, b, o) =>
        multiHeadAttention(x, x, x, { inProjWeight: w, inProjBias: b, outProjWeight: o }, { numHeads: 2, causal: true })
          .output,
      [n(16, [1, 3, e]), n(17, [3 * e, e]), n(18, [3 * e]), n(19, [e, e])],
    )
  })

  it('needs a key for dropout in training', () => {
    const q = n(20, [2, 2])
    expect(() => attention(q, q, q, { dropout: 0.5 })).toThrow()
    expect(sum(attention(q, q, q, { dropout: 0.5, training: false }).weights).shape).toEqual([])
  })
})
