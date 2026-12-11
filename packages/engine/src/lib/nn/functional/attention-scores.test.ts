import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { eye, item, mul, reshape, sliceAxis, sum, tensor, toFlat, type Value, zeros } from '../../tensor/index.ts'
import { attentionScore, attentionWeights } from './attention-scores.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const near = (a: ArrayLike<number>, b: ArrayLike<number>, tol: number): void => {
  expect(a.length).toBe(b.length)
  for (let i = 0; i < a.length; i++) expect(Math.abs((a[i] as number) - (b[i] as number))).toBeLessThan(tol)
}

describe('attentionScore', () => {
  const [T, S, dq, dk, hidden] = [3, 4, 3, 2, 5]
  const q = n(1, [T, dq])
  const k = n(2, [S, dk])
  const qf = toFlat(q)
  const kf = toFlat(k)
  const W = n(3, [dq, dk])
  const Wq = n(4, [hidden, dq])
  const Wk = n(5, [hidden, dk])
  const v = n(6, [hidden])

  /** The definition of each score, written out for one query row and one key row. */
  const brute = (score: (qi: number[], kj: number[]) => number): number[] => {
    const out: number[] = []
    for (let t = 0; t < T; t++)
      for (let s = 0; s < S; s++) out.push(score(qf.slice(t * dq, (t + 1) * dq), kf.slice(s * dk, (s + 1) * dk)))
    return out
  }

  it('is q . k, that over the root of the width, q^T W k and v^T tanh(Wq q + Wk k), as written out', () => {
    const same = n(7, [S, dq])
    const sf = toFlat(same)
    const dots: number[] = []
    for (let t = 0; t < T; t++)
      for (let s = 0; s < S; s++) {
        let d = 0
        for (let c = 0; c < dq; c++) d += (qf[t * dq + c] as number) * (sf[s * dq + c] as number)
        dots.push(d)
      }
    near(toFlat(attentionScore('dot', q, same)), dots, 1e-13)
    near(
      toFlat(attentionScore('scaled-dot', q, same)),
      dots.map((d) => d / Math.sqrt(dq)),
      1e-13,
    )
    const wf = toFlat(W)
    near(
      toFlat(attentionScore('general', q, k, { W })),
      brute((qi, kj) =>
        qi.reduce((acc, qv, i) => acc + kj.reduce((a, kv, j) => a + qv * (wf[i * dk + j] as number) * kv, 0), 0),
      ),
      1e-13,
    )
    const [wqf, wkf, vf] = [toFlat(Wq), toFlat(Wk), toFlat(v)]
    near(
      toFlat(attentionScore('additive', q, k, { Wq, Wk, v })),
      brute((qi, kj) => {
        let total = 0
        for (let h = 0; h < hidden; h++) {
          let pre = 0
          for (let i = 0; i < dq; i++) pre += (wqf[h * dq + i] as number) * (qi[i] as number)
          for (let j = 0; j < dk; j++) pre += (wkf[h * dk + j] as number) * (kj[j] as number)
          total += (vf[h] as number) * Math.tanh(pre)
        }
        return total
      }),
      1e-13,
    )
  })

  it('has the limits it should: an identity W is the dot product, a zero v the zero score', () => {
    const same = n(8, [S, dq])
    near(toFlat(attentionScore('general', q, same, { W: eye(3) })), toFlat(attentionScore('dot', q, same)), 1e-14)
    const zero = attentionScore('additive', q, k, { Wq, Wk, v: zeros([hidden]) })
    expect(toFlat(zero).every((x) => x === 0)).toBe(true)
  })

  it('keeps leading axes: a batch scores as its rows do', () => {
    const qb = n(9, [2, T, dq])
    const kb = n(10, [2, S, dk])
    for (const [kind, params] of [
      ['general', { W }],
      ['additive', { Wq, Wk, v }],
    ] as const) {
      const together = attentionScore(kind, qb, kb, params)
      expect(together.shape).toEqual([2, T, S])
      for (let b = 0; b < 2; b++) {
        const row = (x: Value, rows: number, width: number): Value => reshape(sliceAxis(x, 0, b, b + 1), [rows, width])
        const alone = attentionScore(kind, row(qb, T, dq), row(kb, S, dk), params)
        near(toFlat(row(together, T, S)), toFlat(alone), 1e-13)
      }
    }
  })

  it('trains its parameters: the gradient of a loss matches central differences', () => {
    const weight = n(11, [T, S])
    type P = { W: Value; Wq: Value; Wk: Value; v: Value }
    const loss = (p: P): Value => {
      const g = attentionScore('general', q, k, { W: p.W })
      const a = attentionScore('additive', q, k, { Wq: p.Wq, Wk: p.Wk, v: p.v })
      return sum(mul(weight, mul(g, a)))
    }
    const at: P = { W, Wq, Wk, v }
    const g = grad(loss)(at)
    const h = 1e-6
    for (const name of ['W', 'Wq', 'Wk', 'v'] as const) {
      const base = toFlat(at[name])
      const analytic = toFlat(g[name])
      for (const i of [0, 3, base.length - 1]) {
        const bump = (delta: number): number => {
          const moved = reshape(tensor(base.map((x, j) => (j === i ? x + delta : x))), at[name].shape)
          return item(loss({ ...at, [name]: moved }))
        }
        expect(Math.abs((analytic[i] as number) - (bump(h) - bump(-h)) / (2 * h))).toBeLessThan(1e-6)
      }
    }
  })

  it('refuses widths and missing parameters it cannot use', () => {
    expect(() => attentionScore('dot', q, k)).toThrow(/needs equal widths/)
    expect(() => attentionScore('general', q, k)).toThrow(/needs params.W/)
    expect(() => attentionScore('general', q, k, { W: n(1, [2, 3]) })).toThrow(/W must be \[3, 2\]/)
    expect(() => attentionScore('additive', q, k, { Wq, Wk })).toThrow(/needs params.v/)
    expect(() => attentionScore('additive', q, k, { Wq: Wk, Wk, v })).toThrow(/additive needs Wq/)
    expect(() => attentionScore('dot', [1, 2], [1, 2])).toThrow(/position and a feature axis/)
  })
})

describe('attentionWeights', () => {
  const scores = n(20, [3, 7])

  it('is the softmax over the positions, over the allowed ones with a mask, zero for a row with none', () => {
    const rows = toFlat(scores)
    const plain = toFlat(attentionWeights(scores))
    for (let t = 0; t < 3; t++) {
      const row = rows.slice(t * 7, t * 7 + 7)
      const z = row.reduce((a, x) => a + Math.exp(x), 0)
      near(
        plain.slice(t * 7, t * 7 + 7),
        row.map((x) => Math.exp(x) / z),
        1e-14,
      )
    }
    const mask = tensor(
      [
        [true, true, true, true, false, false, false],
        [true, false, true, false, true, false, true],
        [false, false, false, false, false, false, false],
      ],
      { dtype: 'bool' },
    )
    const masked = toFlat(attentionWeights(scores, { mask }))
    const first = rows.slice(0, 4)
    const z = first.reduce((a, x) => a + Math.exp(x), 0)
    near(masked.slice(0, 7), [...first.map((x) => Math.exp(x) / z), 0, 0, 0], 1e-14)
    expect(masked.slice(14).every((x) => x === 0)).toBe(true)
  })

  it('is the softmax over the window times the Gaussian, zero outside, as Luong writes it', () => {
    const [centre, D] = [[2.4, 0, 5.5], 2]
    const rows = toFlat(scores)
    const got = toFlat(attentionWeights(scores, { local: { centres: tensor(centre), halfWidth: D } }))
    const sigma = D / 2
    for (let t = 0; t < 3; t++) {
      const p = centre[t] as number
      const inside: number[] = []
      for (let s = 0; s < 7; s++) if (Math.abs(s - p) <= D) inside.push(s)
      const z = inside.reduce((a, s) => a + Math.exp(rows[t * 7 + s] as number), 0)
      let total = 0
      for (let s = 0; s < 7; s++) {
        const want = inside.includes(s)
          ? (Math.exp(rows[t * 7 + s] as number) / z) * Math.exp(-((s - p) ** 2) / (2 * sigma * sigma))
          : 0
        expect(Math.abs((got[t * 7 + s] as number) - want)).toBeLessThan(1e-14)
        total += got[t * 7 + s] as number
      }
      expect(total).toBeLessThan(1)
    }
    // A window with no source position in it gives a row of zeros.
    const none = toFlat(attentionWeights(scores, { local: { centres: tensor([-9, 0, 0]), halfWidth: 1 } }))
    expect(none.slice(0, 7).every((x) => x === 0)).toBe(true)
  })

  it('combines a mask with the window, and trains the centres through the Gaussian', () => {
    const mask = tensor([[true, true, true, false, true, true, true]], { dtype: 'bool' })
    const row = sliceAxis(scores, 0, 0, 1)
    const w = toFlat(attentionWeights(row, { mask, local: { centres: [3], halfWidth: 3 } }))
    expect(w[3]).toBe(0)
    expect(w.filter((x) => x > 0).length).toBe(6)
    const values = n(21, [7])
    const loss = (c: Value): Value => sum(mul(attentionWeights(row, { local: { centres: c, halfWidth: 3 } }), values))
    const at = tensor([2.7])
    const g = toFlat(grad(loss)(at))[0] as number
    const h = 1e-6
    const numeric = (item(loss(tensor([2.7 + h]))) - item(loss(tensor([2.7 - h])))) / (2 * h)
    expect(Math.abs(g - numeric)).toBeLessThan(1e-7)
    expect(Math.abs(g)).toBeGreaterThan(1e-4)
    expect(() => attentionWeights(row, { local: { centres: [1], halfWidth: 0 } })).toThrow(
      /half width must be positive/,
    )
  })
})
