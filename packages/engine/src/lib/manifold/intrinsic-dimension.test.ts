import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { severedSphere, swissRoll, torus } from '../datasets/index.ts'
import { haarOrthogonal } from '../numerics/linalg/index.ts'
import { key, uniform } from '../random/index.ts'
import { eye, matmul, mul, toArray } from '../tensor/index.ts'
import { intrinsicDimension } from './intrinsic-dimension.ts'

/** n points uniform in a d-cube, laid in a higher ambient space by a fixed rotation. */
const cube = (seed: number, n: number, d: number, ambient = d): number[][] => {
  const u = uniform(key(seed), [n, d])
  const padded = ambient === d ? u : matmul(u, matmul(eye(d, ambient), haarOrthogonal(key(seed + 99), ambient)))
  return toArray(padded) as number[][]
}

describe('intrinsicDimension', () => {
  it('TwoNN on a handful of points equals the slope through the origin worked out by hand', () => {
    const x = [[0], [1], [3], [7], [15]]
    // Ratios r2 / r1 of each point: 3, 2, 1.5, 1.5, 1.5; the largest of five is left out at discard 0.2.
    const logRatio = [1.5, 1.5, 1.5, 2].map((r) => Math.log(r))
    const logSurvival = [1, 2, 3, 4].map((i) => -Math.log(1 - i / 5))
    const slope =
      logRatio.reduce((s, v, i) => s + v * (logSurvival[i] as number), 0) / logRatio.reduce((s, v) => s + v * v, 0)
    const fit = intrinsicDimension(x, { method: 'twoNn', discard: 0.2 })
    expect(fit.dimension).toBeCloseTo(slope, 12)
    expect(fit.fit?.logRatio).toHaveLength(4)
    for (const [i, v] of (fit.fit?.logRatio ?? []).entries()) expect(v).toBeCloseTo(logRatio[i] as number, 12)
  })

  it('the maximum likelihood estimate on the same points is the mean of log(T2 / T1) inverted point by point', () => {
    const x = [[0], [1], [3], [7], [15]]
    const mean = [Math.log(3), Math.log(2), Math.log(1.5), Math.log(1.5), Math.log(1.5)].map((v) => 1 / v)
    const fit = intrinsicDimension(x, { method: 'mle', k: 2 })
    expect(fit.dimension).toBeCloseTo(mean.reduce((a, b) => a + b, 0) / 5, 12)
    expect(fit.curve).toEqual({ k: [2], dimension: [fit.dimension] })
    for (const [i, v] of mean.entries()) expect(fit.local?.[i]).toBeCloseTo(v, 12)
    // MacKay and Ghahramani average the inverse estimates, each with its k - 1 = 2 terms: 2 log T3 - log T1 - log T2 over 2.
    const corrected = intrinsicDimension([[0], [1], [3], [7], [15]], { method: 'mleCorrected', k: 3 })
    const inverse = [
      // sorted distances of each point: T3 and the log sums of T1, T2
      [1, 3, 7],
      [1, 2, 6],
      [2, 3, 4],
      [4, 6, 7],
      [8, 12, 14],
    ].map(([a, b, c]) => (2 * Math.log(c as number) - Math.log(a as number) - Math.log(b as number)) / 2)
    expect(corrected.dimension).toBeCloseTo(1 / (inverse.reduce((s, v) => s + v, 0) / 5), 12)
  })

  it('recovers the dimension of a uniform cube from the ambient space it is rotated into', () => {
    for (const d of [1, 2, 3]) {
      const x = cube(10 + d, 1500, d, 6)
      expect(Math.abs(intrinsicDimension(x).dimension - d)).toBeLessThan(0.3)
      expect(Math.abs(intrinsicDimension(x, { method: 'mle' }).dimension - d)).toBeLessThan(0.4)
      expect(Math.abs(intrinsicDimension(x, { method: 'mleCorrected' }).dimension - d)).toBeLessThan(0.4)
      expect(Math.abs(intrinsicDimension(x, { method: 'correlation' }).dimension - d)).toBeLessThan(0.4)
    }
  })

  it('mleCorrected is unbiased for 1 / d at small k: a planted plane and the Swiss roll read 2 at k = 3 and k = 5', () => {
    // A uniform square laid in six dimensions, and a noiseless Swiss roll. With k - 2 in the denominator (the other
    // paper's correction) the same data read (k - 2) / (k - 1) of the dimension: 1.0 at k = 3 and 1.5 at k = 5.
    const plane = cube(31, 2000, 2, 6)
    const roll = toArray(generate(swissRoll, { key: key(3), knobs: { n: 1000, noise: 0 } }).data.x) as number[][]
    for (const x of [plane, roll])
      for (const k of [3, 5]) {
        const corrected = intrinsicDimension(x, { method: 'mleCorrected', k })
        expect(Math.abs(corrected.dimension - 2)).toBeLessThan(0.25)
        expect(corrected.curve).toEqual({ k: [k], dimension: [corrected.dimension] })
        // The direct estimate averages 1 / m, which reads high at small k (by (k - 1) / (k - 2) in expectation).
        expect(intrinsicDimension(x, { method: 'mle', k }).dimension).toBeGreaterThan(corrected.dimension + 0.2)
      }
  })

  it('finds the dimension the datasets record for their manifolds', () => {
    for (const manifold of [swissRoll, severedSphere, torus]) {
      const { data, truth } = generate(manifold, { key: key(3), knobs: { n: 1500, noise: 0 } })
      const known = truth.extra?.['intrinsicDimension'] as number
      expect(known).toBe(2)
      expect(Math.abs(intrinsicDimension(data.x).dimension - known)).toBeLessThan(0.4)
      expect(Math.abs(intrinsicDimension(data.x, { method: 'mle' }).dimension - known)).toBeLessThan(0.4)
    }
  })

  it('is unchanged by a rotation, a shift and a scaling of the points, whichever the method', () => {
    const x = cube(5, 300, 3)
    const r = haarOrthogonal(key(6), 3)
    const moved = toArray(mul(matmul(x, r), 7.5)) as number[][]
    for (const method of ['twoNn', 'mle', 'mleCorrected', 'correlation'] as const) {
      const a = intrinsicDimension(x, { method }).dimension
      const b = intrinsicDimension(
        moved.map((row) => row.map((v) => v + 3)),
        { method },
      ).dimension
      expect(b).toBeCloseTo(a, 8)
    }
  })

  it('gives a curve over the listed k and leaves duplicated points without a local estimate', () => {
    const x = cube(8, 200, 2)
    const fit = intrinsicDimension(x, { method: 'mle', k: [5, 10, 20] })
    expect(fit.curve?.k).toEqual([5, 10, 20])
    expect(fit.dimension).toBeCloseTo((fit.curve?.dimension ?? []).reduce((a, b) => a + b, 0) / 3, 12)
    const doubled = [...x, x[0] as number[]]
    const again = intrinsicDimension(doubled, { method: 'mle', k: 10 })
    expect(Number.isNaN(again.local?.[0])).toBe(true)
    expect(Number.isFinite(again.dimension)).toBe(true)
    expect(Number.isFinite(intrinsicDimension(doubled).dimension)).toBe(true)
  })

  it('refuses bad options and too few points', () => {
    const x = cube(9, 50, 2)
    expect(() => intrinsicDimension(x, { discard: 1 })).toThrow(/discard/)
    expect(() => intrinsicDimension(x, { method: 'correlation', k: [5] })).toThrow(/two/)
    expect(() => intrinsicDimension(x, { method: 'mle', k: 1 })).toThrow(/at least 2/)
    expect(() => intrinsicDimension(x, { method: 'mleCorrected', k: 1 })).toThrow(/at least 2/)
    expect(() => intrinsicDimension([[0], [1]])).toThrow()
  })

  it('stays positive and finite on random clouds (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 500 }), fc.integer({ min: 1, max: 4 }), (seed, d) => {
        const x = cube(seed, 120, d)
        for (const method of ['twoNn', 'mle', 'mleCorrected', 'correlation'] as const) {
          const dim = intrinsicDimension(x, { method, k: method === 'correlation' ? [5, 10] : 6 }).dimension
          expect(dim).toBeGreaterThan(0)
          expect(Number.isFinite(dim)).toBe(true)
        }
      }),
    )
  })
})
