// Box means by a running sum: the drift stays within its bound on every kind of line, a window of zeros is exactly zero, and the means of
// the other axes are those of each line on its own.
import { describe, expect, it } from 'vitest'
import { DRIFT_BOUND, runningMeans } from './_running.ts'

/** The sum of `k` values from `from`, in double-double arithmetic: correct to the last bit of the double nearest the exact sum. */
function exactSum(xs: ArrayLike<number>, from: number, k: number): number {
  let hi = 0
  let lo = 0
  for (let j = 0; j < k; j++) {
    const x = xs[from + j] ?? 0
    const s = hi + x
    const b = s - hi
    lo += hi - (s - b) + (x - b)
    hi = s
  }
  return hi + lo
}

/** Pseudo-random numbers in [0, 1) with a full mantissa, from a seed (a 64-bit mix, so the same on every run). */
function generator(seed: number): () => number {
  let a = seed >>> 0 || 1
  return () => {
    a = Math.imul(a ^ (a >>> 15), 0x2c1b3c6d) >>> 0
    a = Math.imul(a ^ (a >>> 12), 0x297a2d39) >>> 0
    const hi = (a ^ (a >>> 15)) >>> 0
    a = Math.imul(a ^ (a >>> 15), 0x2c1b3c6d) >>> 0
    const lo = (a ^ (a >>> 15)) >>> 0
    return (hi * 2 ** 21 + (lo >>> 11)) / 2 ** 53
  }
}

const N = 20000

describe('box means by a running sum', () => {
  const lines: [string, (i: number, u: () => number) => number][] = [
    ['random in [0, 1]', (_i, u) => u()],
    ['random of both signs', (_i, u) => u() - 0.5],
    ['a ramp', (i) => i * 1e-3],
    ['isolated fractions among zeros', (_i, u) => (u() < 0.02 ? u() : 0)],
    ['spikes of 1e9 among values of 1', (_i, u) => (u() < 0.001 ? 1e9 * u() : u())],
    ['tiny values and huge ones in turn', (i, u) => (i % 2 === 1 ? 1e8 : 1e-8 * u())],
    ['large values that cancel', (i, u) => (i % 2 === 1 ? 1 : -1) * (1 + 1e-9 * u())],
  ]

  it('stay within the drift bound of the exact means, or within the error of adding the windows up', () => {
    for (const [name, f] of lines)
      for (const k of [9, 15, 31]) {
        const u = generator(k)
        const ext = Float64Array.from({ length: N + k - 1 }, (_, i) => f(i, u))
        const means = runningMeans(ext, 1, N, 1, k) as Float64Array
        // The sum of the absolute values of each window, and the largest of them in its block of 512 windows and the one before.
        const mass = Float64Array.from({ length: N }, (_, i) => {
          let s = 0
          for (let j = 0; j < k; j++) s += Math.abs(ext[i + j] ?? 0)
          return s
        })
        const blocks = Math.ceil(N / 512)
        const blockMass = Float64Array.from({ length: blocks }, (_, b) =>
          mass.subarray(b * 512, (b + 1) * 512).reduce((m, v) => Math.max(m, v), 0),
        )
        for (let i = 0; i < N; i++) {
          const exact = exactSum(ext, i, k) / k
          const b = Math.floor(i / 512)
          const local = Math.max(blockMass[b] ?? 0, blockMass[b - 1] ?? 0)
          // A sum is added up again when its bound passes the share of it, so it is within that share of the window's values added up in
          // order (a refresh), which is within k units in the last place of the sum of their absolute values of the exact sum; the
          // division by k adds half a unit in the last place.
          const allowed = 1.1e-13 * Math.abs(exact) + 2 ** -52 * Math.abs(exact) + (8 * k * 2 ** -53 * local) / k
          expect(Math.abs((means[i] ?? 0) - exact), `${name}, window ${k}, at ${i}`).toBeLessThanOrEqual(allowed)
        }
      }
  })

  it('refresh a sum when its error bound passes 1e-13 of it', () => {
    expect(DRIFT_BOUND).toBeLessThanOrEqual(1e-13)
  })

  it('give exactly zero for a window of zeros whatever passed through the sum before', () => {
    const k = 15
    const u = generator(7)
    const ext = Float64Array.from({ length: N + k - 1 }, () => (u() < 0.02 ? u() : 0))
    const means = runningMeans(ext, 1, N, 1, k) as Float64Array
    let zeros = 0
    for (let i = 0; i < N; i++) {
      if (exactSum(ext, i, k) !== 0) continue
      zeros++
      expect(means[i], `at ${i}`).toBe(0)
    }
    expect(zeros).toBeGreaterThan(N / 2)
  })

  it('are the means to the bit when the values and the window are exact in binary', () => {
    const k = 16
    const u = generator(3)
    // Multiples of 1/16 below 4: every sum is exact, and so is the division by 16.
    const ext = Float64Array.from({ length: 5000 + k - 1 }, () => Math.floor(u() * 64) / 16)
    const means = runningMeans(ext, 1, 5000, 1, k) as Float64Array
    for (let i = 0; i < 5000; i++) {
      let s = 0
      for (let j = 0; j < k; j++) s += ext[i + j] ?? 0
      expect(means[i]).toBe(s / k)
    }
  })

  it('take a line of any axis as it takes the line on its own', () => {
    const k = 11
    const outer = 3
    const inner = 4
    const n = 200
    const m = n + k - 1
    const u = generator(5)
    const ext = Float64Array.from({ length: outer * m * inner }, () => u() * 10 - 3)
    const all = runningMeans(ext, outer, n, inner, k) as Float64Array
    for (let o = 0; o < outer; o++)
      for (let c = 0; c < inner; c++) {
        const line = Float64Array.from({ length: m }, (_, j) => ext[(o * m + j) * inner + c] ?? 0)
        const alone = runningMeans(line, 1, n, 1, k) as Float64Array
        for (let i = 0; i < n; i++) expect(Object.is(all[(o * n + i) * inner + c], alone[i])).toBe(true)
      }
  })

  it('return a single mean for a line of one window, and nothing for values that are not finite or are huge', () => {
    const one = runningMeans(Float64Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]), 1, 1, 1, 9) as Float64Array
    expect(Array.from(one)).toEqual([5])
    const base = Float64Array.from({ length: 40 }, (_, i) => i / 7)
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 1e150, -1e200]) {
      const ext = base.slice()
      ext[17] = bad
      expect(runningMeans(ext, 1, 32, 1, 9)).toBeUndefined()
    }
  })
})
