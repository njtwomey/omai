import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { arange, concat, div, matmul, mean, sub, take, tensor, toArray, toFlat, transpose } from '../tensor/index.ts'
import {
  huberWeight,
  mEstimatorScatter,
  mEstimatorScatterEstimator,
  studentTWeight,
  tylerScatter,
  tylerScatterEstimator,
} from './scatter.ts'

// 400 draws of N(0, A A^T) with A = [[2, 0], [1.2, 1]]: covariance [[4, 2.4], [2.4, 2.44]].
const A = [
  [2, 0],
  [1.2, 1],
]
const truth = [4, 2.4, 2.4, 2.44]
const clean = matmul(normal(key(5), [400, 2]), transpose(tensor(A)))
// 360 of them and 40 far points on a line: a tenth of the sample is contamination.
const far = tensor(Array.from({ length: 40 }, (_, i) => [50 + i, -50 - i]))
const dirty = concat([take(clean, arange(360), 0), far], 0)

const secondMoment = (rows: unknown): number[] => {
  const c = sub(rows as never, mean(rows as never, 0, true))
  return toFlat(div(matmul(transpose(c), c), (rows as { shape: number[] }).shape[0] ?? 1))
}
const distance = (a: ArrayLike<number>, b: ArrayLike<number>): number =>
  Math.sqrt(Array.from(a).reduce((s, v, i) => s + (v - (b[i] ?? 0)) ** 2, 0))

describe('tylerScatter', () => {
  it('has its fixed point: one more iteration of the map returns the shape', () => {
    const fit = tylerScatter(clean, { location: [0, 0], normalise: 'trace' })
    expect(fit.converged).toBe(true)
    const v = toArray(fit.scatter) as number[][]
    const rows = toArray(clean) as number[][]
    // V' = (p / n) sum z z^T / (z^T V^-1 z), rescaled to trace p.
    const det = (v[0]?.[0] ?? 0) * (v[1]?.[1] ?? 0) - (v[0]?.[1] ?? 0) ** 2
    const inverse = [
      [(v[1]?.[1] ?? 0) / det, -(v[0]?.[1] ?? 0) / det],
      [-(v[1]?.[0] ?? 0) / det, (v[0]?.[0] ?? 0) / det],
    ]
    const next = [0, 0, 0, 0]
    for (const [a = 0, b = 0] of rows) {
      const d2 = a * a * (inverse[0]?.[0] ?? 0) + 2 * a * b * (inverse[0]?.[1] ?? 0) + b * b * (inverse[1]?.[1] ?? 0)
      next[0] = (next[0] ?? 0) + (a * a) / d2
      next[1] = (next[1] ?? 0) + (a * b) / d2
      next[3] = (next[3] ?? 0) + (b * b) / d2
    }
    next[2] = next[1] ?? 0
    const scale = 2 / ((next[0] ?? 0) + (next[3] ?? 0))
    expect(
      distance(
        next.map((u) => u * scale),
        toFlat(fit.scatter),
      ),
    ).toBeLessThan(1e-7)
    expect((v[0]?.[0] ?? 0) + (v[1]?.[1] ?? 0)).toBeCloseTo(2, 10)
  })

  it('is affine equivariant: the determinant-normalised shape of A x is A V A^T normalised', () => {
    const rows = take(clean, arange(120), 0)
    const B = [
      [1.5, 0.4],
      [-0.3, 0.8],
    ]
    const mapped = matmul(rows, transpose(tensor(B)))
    const base = toArray(tylerScatter(rows, { location: [0, 0], normalise: 'determinant' }).scatter) as number[][]
    const moved = toFlat(tylerScatter(mapped, { location: [0, 0], normalise: 'determinant' }).scatter)
    const bv = matmul(tensor(B), matmul(tensor(base), transpose(tensor(B))))
    const [b0 = 0, b1 = 0, , b3 = 0] = toFlat(bv)
    const scale = Math.sqrt(Math.abs(b0 * b3 - b1 * b1))
    expect(distance(toFlat(div(bv, scale)), moved)).toBeLessThan(1e-6)
  })

  it('resists a tenth of far outliers where the sample covariance is destroyed, and is near the truth on clean data', () => {
    const robust = toFlat(tylerScatter(dirty).scatter)
    expect(distance(robust, truth)).toBeLessThan(0.8)
    expect(distance(secondMoment(dirty), truth)).toBeGreaterThan(400)
    expect(distance(toFlat(tylerScatter(clean, { location: 'median' }).scatter), truth)).toBeLessThan(0.5)
  })

  it('scales by the chi-squared median, the trace or the determinant', () => {
    const trace = toArray(tylerScatter(clean, { location: [0, 0], normalise: 'trace' }).scatter) as number[][]
    expect((trace[0]?.[0] ?? 0) + (trace[1]?.[1] ?? 0)).toBeCloseTo(2, 10)
    const det = toArray(tylerScatter(clean, { location: [0, 0], normalise: 'determinant' }).scatter) as number[][]
    expect((det[0]?.[0] ?? 0) * (det[1]?.[1] ?? 0) - (det[0]?.[1] ?? 0) ** 2).toBeCloseTo(1, 10)
    const fit = tylerScatter(clean, { location: [0, 0] })
    const sorted = toFlat(fit.distances).sort((a, b) => a - b)
    expect(((sorted[199] ?? 0) + (sorted[200] ?? 0)) / 2).toBeCloseTo(2 * Math.log(2), 8)
  })

  it('finds the spatial median and the coordinate median as locations', () => {
    const square = [
      [0, 0],
      [2, 0],
      [0, 2],
      [2, 2],
      [1.0, 1.5],
      [1.0, 0.5],
    ]
    expect(toFlat(tylerScatter(square, { location: 'spatial-median', tol: 1e-6 }).location)[0]).toBeCloseTo(1, 6)
    const coordinate = tylerScatter(
      [
        [1, 10],
        [2, 20],
        [3, 30],
        [100, 40],
        [4, 25],
        [2.5, 5],
      ],
      { location: 'median' },
    )
    expect(Array.from(toFlat(coordinate.location))).toEqual([2.75, 22.5])
  })

  it('needs more than p observations away from the location', () => {
    expect(() =>
      tylerScatter(
        [
          [1, 0],
          [0, 1],
        ],
        { location: [0, 0] },
      ),
    ).toThrow(/more than 2/)
    expect(() => tylerScatter([1, 2, 3])).toThrow(/matrix/)
    expect(() =>
      tylerScatter(
        [
          [1, 0],
          [0, 1],
          [2, 2],
        ],
        { location: [0, 0, 0] },
      ),
    ).toThrow(/2 entries/)
  })
})

describe('mEstimatorScatter', () => {
  it('is the second-moment matrix about a fixed location with unit weights, by the sums written out', () => {
    const rows = [
      [1, 0],
      [-1, 0],
      [0, 2],
      [0, -2],
      [1, 1],
      [-1, -1],
    ]
    const fit = mEstimatorScatter(rows, { weight: () => 1, location: [0, 0] })
    expect(distance(toFlat(fit.scatter), [4 / 6, 2 / 6, 2 / 6, 10 / 6])).toBeLessThan(1e-12)
    expect(fit.iterations).toBeLessThan(5)
  })

  it('approaches the sample covariance with Student t weights of many degrees of freedom', () => {
    const fit = mEstimatorScatter(clean, { weight: studentTWeight(1e7, 2) })
    expect(distance(toFlat(fit.scatter), secondMoment(clean))).toBeLessThan(1e-4)
    expect(distance(toFlat(fit.location), toFlat(mean(clean, 0)))).toBeLessThan(1e-5)
  })

  it('has a Student t fit that moves little under contamination, in scatter and location', () => {
    const fit = mEstimatorScatter(dirty, { weight: studentTWeight(3, 2) })
    expect(distance(toFlat(fit.scatter), truth)).toBeLessThan(3)
    expect(distance(toFlat(fit.location), [0, 0])).toBeLessThan(0.5)
    expect(fit.converged).toBe(true)
  })

  it('has weight functions with the values written out, and refuses bad constants', () => {
    expect(studentTWeight(3, 2)(7)).toBe(0.5)
    expect(huberWeight(2)(1)).toBe(1)
    expect(huberWeight(2)(16)).toBe(0.25)
    expect(() => studentTWeight(0, 2)).toThrow(/nu/)
    expect(() => huberWeight(-1)).toThrow(/positive/)
  })
})

describe('the scatter estimators', () => {
  it('fit the scatter of the plain functions, and again when revived from their parameters', () => {
    const tyler = tylerScatterEstimator({ normalise: 'trace' })
    const plain = tylerScatter(clean, { normalise: 'trace' })
    const fitted = tyler.fit({ x: clean })
    expect(fitted.params.covariance.flat()).toEqual(toFlat(plain.scatter))
    expect(fitted.params.iterations).toBe(plain.iterations)
    const again = tyler.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(again.mahalanobis(clean))).toEqual(toFlat(fitted.mahalanobis(clean)))
    const weight = studentTWeight(3, 2)
    const m = mEstimatorScatterEstimator({ weight }).fit({ x: dirty })
    expect(m.params.covariance.flat()).toEqual(toFlat(mEstimatorScatter(dirty, { weight }).scatter))
  })

  it('record the change and the scatter at every iteration, and what each feature adds to a distance', () => {
    const on = mEstimatorScatterEstimator({ weight: huberWeight(2) }).withObservables({ fit: 'all', predict: 'all' })
    const fitted = on.fit({ x: clean })
    const change = fitted.observed['solver/change']
    expect(toFlat(change.values)).toHaveLength(fitted.params.iterations)
    expect(toFlat(change.values).at(-1)).toBeLessThan(1e-9)
    expect(fitted.observed['solver/scatter'].values).toHaveLength(fitted.params.iterations)
    const q = fitted.query([[1, 1]])
    const parts = toFlat(q.observed['query/contributions'])
    expect((parts[0] ?? 0) + (parts[1] ?? 0)).toBeCloseTo(toFlat(q.mahalanobis)[0] ?? 0, 10)
  })
})
