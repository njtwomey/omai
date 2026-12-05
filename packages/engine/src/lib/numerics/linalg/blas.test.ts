import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../base/index.ts'
import { dgemm, weightedGram } from './blas.ts'

// A deterministic matrix and weights without a random generator in the way: smooth, irrational-ish entries.
const sizes: readonly (readonly [number, number])[] = [
  [0, 3],
  [1, 4],
  [3, 3],
  [4, 5],
  [7, 6],
  [13, 9],
  [64, 1],
]
const matrix = (n: number, p: number): Float64Array =>
  Float64Array.from({ length: n * p }, (_, k) => Math.sin(1.7 * k + 0.3) * (1 + (k % 5)) + 0.01 * k)
const weights = (n: number): Float64Array =>
  Float64Array.from({ length: n }, (_, i) => 0.25 + Math.abs(Math.cos(0.9 * i)))

/** The loop written out by hand: entry (r, c) is the sum over the rows, in order, of (w_i x_ir) x_ic. */
function byHand(x: ArrayLike<number>, n: number, p: number, w: ArrayLike<number> | undefined): Float64Array {
  const g = new Float64Array(p * p)
  for (let i = 0; i < n; i++)
    for (let r = 0; r < p; r++)
      for (let c = 0; c < p; c++)
        g[r * p + c] = (g[r * p + c] ?? 0) + (w?.[i] ?? 1) * (x[i * p + r] ?? 0) * (x[i * p + c] ?? 0)
  return g
}

const same = (a: ArrayLike<number>, b: ArrayLike<number>): boolean =>
  a.length === b.length && Array.from(a).every((v, i) => Object.is(v, b[i]))

describe('weightedGram', () => {
  it('is the hand-written sum bit for bit: the lower, upper and both layouts, with and without weights', () => {
    for (const [n, p] of sizes) {
      const x = matrix(n, p)
      for (const w of [undefined, weights(n)]) {
        const ref = byHand(x, n, p, w)
        const both = weightedGram(x, n, p, w, { triangle: 'both' })
        expect(same(both, ref), `both ${n}x${p}`).toBe(true)
        const lower = weightedGram(x, n, p, w)
        const upper = weightedGram(x, n, p, w, { triangle: 'upper' })
        for (let r = 0; r < p; r++)
          for (let c = 0; c < p; c++) {
            // The summed triangle holds the hand-written entries, the other one is its copy.
            expect(Object.is(lower[r * p + c], c <= r ? ref[r * p + c] : ref[c * p + r]), `lower ${r},${c}`).toBe(true)
            expect(Object.is(upper[r * p + c], c >= r ? ref[r * p + c] : ref[c * p + r]), `upper ${r},${c}`).toBe(true)
            expect(lower[r * p + c]).toBe(lower[c * p + r])
            expect(upper[r * p + c]).toBe(upper[c * p + r])
          }
      }
    }
  })

  it('has equal bits in every layout without weights, and agrees with X^T W X by dgemm to rounding with them', () => {
    const [n, p] = [13, 9] as const
    const x = matrix(n, p)
    const lower = weightedGram(x, n, p)
    expect(same(lower, weightedGram(x, n, p, undefined, { triangle: 'upper' }))).toBe(true)
    expect(same(lower, weightedGram(x, n, p, undefined, { triangle: 'both' }))).toBe(true)
    expect(same(lower, weightedGram(x, n, p, new Float64Array(n).fill(1)))).toBe(true)
    const w = weights(n)
    const scaled = Float64Array.from(x, (v, k) => v * (w[Math.floor(k / p)] ?? 0))
    const reference = dgemm(scaled, x, p, n, p, { transposeA: true })
    const g = weightedGram(x, n, p, w)
    for (let k = 0; k < p * p; k++) expect(g[k]).toBeCloseTo(reference[k] ?? Number.NaN, 12)
  })

  it('skips the rows of weight zero on request: a non-finite entry in such a row is not carried', () => {
    const n = 9
    const p = 3
    const x = matrix(n, p)
    const w = weights(n)
    w[2] = 0
    w[6] = 0
    x[2 * p + 1] = Number.POSITIVE_INFINITY
    x[6 * p] = Number.NaN
    expect(weightedGram(x, n, p, w).some((v) => Number.isNaN(v))).toBe(true)
    const kept = [0, 1, 3, 4, 5, 7, 8]
    const sub = Float64Array.from(kept.flatMap((i) => Array.from(x.subarray(i * p, (i + 1) * p))))
    const subW = Float64Array.from(kept, (i) => w[i] ?? 0)
    expect(same(weightedGram(x, n, p, w, { skipZero: true }), weightedGram(sub, kept.length, p, subW))).toBe(true)
  })

  it('writes into the array it is given and ignores what it held', () => {
    const x = matrix(5, 3)
    const out = new Float64Array(9).fill(7)
    expect(weightedGram(x, 5, 3, undefined, { out })).toBe(out)
    expect(same(out, weightedGram(x, 5, 3))).toBe(true)
  })

  it('takes plain arrays too, and refuses arrays that are too short', () => {
    expect(Array.from(weightedGram([1, 2, 3, 4], 2, 2))).toEqual([10, 14, 14, 20])
    expect(() => weightedGram([1, 2, 3], 2, 2)).toThrow(OmaiError)
    expect(() => weightedGram([1, 2, 3, 4], 2, 2, [1])).toThrow(/weights/)
    expect(() => weightedGram([1, 2, 3, 4], 2, 2, undefined, { out: new Float64Array(3) })).toThrow(/out/)
  })
})
