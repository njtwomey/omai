import { describe, expect, it } from 'vitest'
import { linspace, toFlat } from '../tensor/index.ts'
import * as S from './index.ts'

const line = [0, 0.3, 1, 1.2, 2.5, 4]
const plane = [
  [0, 0],
  [1, 0.5],
  [2, 2],
  [0.5, 1.5],
  [3, 1],
  [1.5, 0.2],
]

/** The integral of a one-dimensional density over a grid, by the trapezoid rule. */
function integrate(f: (x: number[]) => number[], lo: number, hi: number, n: number): number {
  const grid = Array.from(toFlat(linspace(lo, hi, n)))
  const y = f(grid)
  let s = 0
  for (let i = 1; i < n; i++) s += 0.5 * ((y[i] ?? 0) + (y[i - 1] ?? 0)) * ((grid[i] ?? 0) - (grid[i - 1] ?? 0))
  return s
}

describe('kde', () => {
  it('has the Epanechnikov and top-hat kernels of one dimension, by the formulas written out', () => {
    const h = 1.5
    const at = [-1, 0.2, 1.1, 3, 7]
    const epa = toFlat(S.kde(line, { bandwidth: h, kernel: 'epanechnikov' }).evaluate(at))
    const hat = toFlat(S.kde(line, { bandwidth: h, kernel: 'tophat' }).evaluate(at))
    for (const [j, z] of at.entries()) {
      let e = 0
      let t = 0
      for (const xi of line) {
        const u = (z - xi) / h
        if (Math.abs(u) < 1) {
          e += 0.75 * (1 - u * u)
          t += 0.5
        }
      }
      expect(epa[j]).toBeCloseTo(e / (line.length * h), 12)
      expect(hat[j]).toBeCloseTo(t / (line.length * h), 12)
    }
  })

  it('has the Gaussian kernel of gaussianKde with the same covariance', () => {
    const a = toFlat(
      S.kde(plane, { bandwidth: 0.8 }).evaluate([
        [1, 1],
        [2, 0],
      ]),
    )
    const b = toFlat(
      S.gaussianKde(plane, {
        bandwidthMatrix: [
          [0.64, 0],
          [0, 0.64],
        ],
      }).evaluate([
        [1, 1],
        [2, 0],
      ]),
    )
    expect(Array.from(a)).toEqual(Array.from(b))
  })

  it('integrates to one in one dimension for each kernel', () => {
    for (const kernel of ['gaussian', 'epanechnikov', 'tophat'] as const) {
      const f = S.kde(line, { bandwidth: 0.9, kernel })
      expect(integrate((g) => Array.from(toFlat(f.evaluate(g))), -4, 8, 4001)).toBeCloseTo(1, 2)
    }
  })

  it('has a compact kernel in a plane that integrates to one over the ellipse of a full bandwidth matrix', () => {
    const H = [
      [1, 0.6],
      [0.6, 0.8],
    ]
    const f = S.kde(plane, { bandwidth: H, kernel: 'epanechnikov' })
    const step = 0.1
    const xs = Array.from(toFlat(linspace(-3, 6, 91)))
    const ys = Array.from(toFlat(linspace(-3, 5, 81)))
    const grid = xs.flatMap((x) => ys.map((y) => [x, y]))
    const total = toFlat(f.evaluate(grid)).reduce((a, b) => a + b, 0) * step * step
    expect(total).toBeCloseTo(1, 2)
  })

  it('is the whitened estimate over det L when the data is the whitened data mapped by L and H = L L^T', () => {
    // L = [[1.2, 0], [0.5, 0.7]], so H = [[1.44, 0.6], [0.6, 0.74]] and det L = 0.84.
    const H = [
      [1.44, 0.6],
      [0.6, 0.74],
    ]
    const map = ([a = 0, b = 0]: number[]): number[] => [1.2 * a, 0.5 * a + 0.7 * b]
    const unmap = ([a = 0, b = 0]: number[]): number[] => [a / 1.2, (b - 0.5 * (a / 1.2)) / 0.7]
    const query = [
      [1.1, 0.4],
      [0.3, 0.2],
      [2.4, 1.3],
    ]
    for (const kernel of ['epanechnikov', 'tophat'] as const) {
      const big = toFlat(S.kde(plane.map(map), { bandwidth: H, kernel }).evaluate(query))
      const unit = toFlat(S.kde(plane, { bandwidth: 1, kernel }).evaluate(query.map(unmap)))
      for (let j = 0; j < query.length; j++) expect(big[j]).toBeCloseTo((unit[j] ?? 0) / 0.84, 12)
    }
  })

  it('validates its inputs', () => {
    expect(() => S.kde([1], { bandwidth: 1 })).toThrow(/two observations/)
    expect(() => S.kde(line, { bandwidth: 0 })).toThrow(/positive/)
    expect(() => S.kde(plane, { bandwidth: [[1, 0]] })).toThrow(/2 by 2/)
    expect(() =>
      S.kde(plane, {
        bandwidth: [
          [1, 2],
          [2, 1],
        ],
        kernel: 'tophat',
      }),
    ).toThrow(/positive definite/)
    expect(() => S.kde(line, { bandwidth: 1, kernel: 'tophat' }).evaluate([[1, 2]])).toThrow(/dimension/)
  })
})

describe('gaussianKde with a bandwidth matrix', () => {
  it('equals the default estimate when the matrix is the Scott covariance, and reports the equivalent factor', () => {
    const base = S.gaussianKde(plane)
    const same = S.gaussianKde(plane, { bandwidthMatrix: base.covariance })
    expect(same.factor).toBeCloseTo(base.factor, 12)
    const at = [
      [1, 1],
      [0, 2],
    ]
    for (const [j, v] of toFlat(base.evaluate(at)).entries()) expect(toFlat(same.evaluate(at))[j]).toBeCloseTo(v, 14)
  })

  it('refuses a matrix with a bandwidth, of the wrong size or not positive definite', () => {
    expect(() =>
      S.gaussianKde(plane, {
        bandwidth: 'scott',
        bandwidthMatrix: [
          [1, 0],
          [0, 1],
        ],
      }),
    ).toThrow(/not both/)
    expect(() => S.gaussianKde(plane, { bandwidthMatrix: [[1]] })).toThrow(/2 by 2/)
    expect(() =>
      S.gaussianKde(plane, {
        bandwidthMatrix: [
          [1, 2],
          [2, 1],
        ],
      }),
    ).toThrow(/positive definite/)
  })
})

describe('knnDensity', () => {
  it('has the value worked by hand: radius to the k-th neighbour and the ball volume', () => {
    // Points 0, 1, 3, 6; the query 2 has neighbours 1 and 3 at distance 1 and then 0 at 2: k = 2 gives r = 1.
    const r = S.knnDensity([0, 1, 3, 6], [2], { k: 2 })
    expect(Array.from(toFlat(r.radius))).toEqual([1])
    expect(toFlat(r.density)[0]).toBeCloseTo(2 / (4 * 2 * 1), 14)
    expect(r.neighbours[0]?.slice().sort()).toEqual([1, 2])
    expect(toFlat(S.knnDensity([0, 1, 3, 6], [2], { k: 2, unbiased: true }).density)[0]).toBeCloseTo(1 / 8, 14)
  })

  it('uses the area of the disc in the plane and the other metrics volumes', () => {
    const data = [
      [0, 0],
      [1, 0],
      [0, 2],
      [3, 3],
    ]
    const r = S.knnDensity(data, [[0, 0.5]], { k: 2 })
    // Distances from (0, 0.5): 0.5, sqrt(1.25), 1.5, ...: the second nearest is at sqrt(1.25).
    expect(toFlat(r.radius)[0]).toBeCloseTo(Math.sqrt(1.25), 12)
    expect(toFlat(r.density)[0]).toBeCloseTo(2 / (4 * Math.PI * 1.25), 12)
    const box = S.knnDensity(data, [[0, 0.5]], { k: 2, metric: 'chebyshev' })
    expect(toFlat(box.radius)[0]).toBeCloseTo(1, 12)
    expect(toFlat(box.density)[0]).toBeCloseTo(2 / (4 * 4 * 1), 12)
    const diamond = S.knnDensity(data, [[0, 0.5]], { k: 2, metric: 'manhattan' })
    expect(toFlat(diamond.density)[0]).toBeCloseTo(2 / (4 * 2 * (toFlat(diamond.radius)[0] ?? 0) ** 2), 12)
  })

  it('leaves each observation out when there are no queries', () => {
    const r = S.knnDensity([0, 1, 3, 6], undefined, { k: 1 })
    // Nearest others: 1, 0, 1, 3 -> radii 1, 1, 2, 3 and densities 1 / (3 * 2 * r).
    expect(Array.from(toFlat(r.radius))).toEqual([1, 1, 2, 3])
    expect(toFlat(r.density)[0]).toBeCloseTo(1 / 6, 14)
    expect(() => S.knnDensity([0, 1, 3, 6], undefined, { k: 4 })).toThrow(/from 1 to 3/)
  })

  it('refuses a k that is not an integer in range', () => {
    expect(() => S.knnDensity([0, 1], [0.5], { k: 0 })).toThrow(/k = 0/)
    expect(() => S.knnDensity([0, 1], [0.5], { k: 3 })).toThrow(/k = 3/)
    expect(() => S.knnDensity([0, 1], [[0.5, 1]], { k: 1 })).toThrow(/dimension/)
  })
})

describe('variableKde', () => {
  const sample = [0, 0.1, 0.15, 0.3, 0.35, 0.4, 0.5, 2.5, 6]

  it('is the fixed-bandwidth estimate with alpha 0', () => {
    const v = S.variableKde(sample, { alpha: 0 })
    const g = S.gaussianKde(sample)
    const at = [0.2, 1, 4]
    for (const [j, d] of toFlat(g.evaluate(at)).entries()) expect(toFlat(v.evaluate(at))[j]).toBeCloseTo(d, 12)
  })

  it('has local factors with geometric mean one, smaller where the pilot is higher', () => {
    const v = S.variableKde(sample, { pilot: 'kde' })
    const factors = toFlat(v.factors)
    const pilot = toFlat(v.pilot)
    expect(factors.reduce((s, f) => s + Math.log(f), 0)).toBeCloseTo(0, 12)
    const dense = pilot.indexOf(Math.max(...pilot))
    const sparse = pilot.indexOf(Math.min(...pilot))
    expect(factors[dense]).toBeLessThan(1)
    expect(factors[sparse]).toBeGreaterThan(1)
    for (let i = 0; i < pilot.length; i++)
      expect(factors[i]).toBeCloseTo(
        ((pilot[i] ?? 1) / Math.exp(pilot.reduce((s, p) => s + Math.log(p), 0) / pilot.length)) ** -0.5,
        12,
      )
  })

  it('integrates to one, with the knn pilot and with the kernel pilot', () => {
    for (const pilot of ['knn', 'kde'] as const) {
      const v = S.variableKde(sample, { pilot })
      expect(integrate((g) => Array.from(toFlat(v.evaluate(g))), -8, 16, 4001)).toBeCloseTo(1, 2)
    }
  })

  it('smooths the isolated points more than the fixed estimate does and the dense cluster less', () => {
    const fixed = S.gaussianKde(sample)
    const v = S.variableKde(sample, { pilot: 'kde' })
    // At the isolated point 6 the variable estimate has wider kernels, so a lower peak; in the cluster a higher one.
    expect(toFlat(v.evaluate([6]))[0]).toBeLessThan(toFlat(fixed.evaluate([6]))[0] ?? 0)
    expect(toFlat(v.evaluate([0.3]))[0]).toBeGreaterThan(toFlat(fixed.evaluate([0.3]))[0] ?? 0)
  })

  it('works in a plane and validates its inputs', () => {
    const v = S.variableKde(plane, { pilot: 'kde' })
    expect(v.evaluate([[1, 1]]).shape).toEqual([1])
    expect(() => S.variableKde([1, 2]), 'too few').toThrow(/three/)
    expect(() => S.variableKde(sample, { alpha: -1 })).toThrow(/alpha/)
  })
})
