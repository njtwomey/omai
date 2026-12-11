import { describe, expect, it } from 'vitest'
import { inv } from '../numerics/linalg/index.ts'
import { key } from '../random/index.ts'
import { add, diagonal, eye, matmul, mul, toFlat } from '../tensor/index.ts'
import { type Kernel, rbfKernel, recursiveRidgeLeverageScores, ridgeLeverageScores } from './index.ts'

// Inputs that crowd into one region: most points on [-5, -1], the rest spread over [-1, 5].
const n = 400
const points = Array.from({ length: n }, (_, i) =>
  i < 320 ? [-5 + 4 * ((i * 0.618034) % 1)] : [-1 + 6 * (((i - 320) * 0.618034) % 1)],
)
const kernel = rbfKernel({ lengthScale: 1 })

const sum = (a: readonly number[]): number => a.reduce((s, v) => s + v, 0)

describe('ridgeLeverageScores', () => {
  it('is 1 / (1 + lambda) for points that share nothing', () => {
    const far = rbfKernel({ lengthScale: 0.1 })
    for (const v of toFlat(ridgeLeverageScores(far, [[0], [10]], 3))) expect(v).toBeCloseTo(0.25, 14)
    for (const v of toFlat(ridgeLeverageScores(far, [[0], [10], [20]]))) expect(v).toBeCloseTo(0.5, 14)
  })

  it('is the diagonal of the smoother matrix K (K + lambda I)^-1, summing to its trace', () => {
    const rows = points.slice(0, 60)
    const lambda = 0.5
    const scores = toFlat(ridgeLeverageScores(kernel, rows, lambda))
    const k = kernel.k(rows)
    // The other route: form the smoother and read its diagonal.
    const smoother = matmul(k, inv(add(k, mul(eye(60), lambda))))
    const reference = toFlat(diagonal(smoother))
    scores.forEach((v, i) => {
      expect(v).toBeCloseTo(reference[i] ?? Number.NaN, 12)
      expect(v).toBeGreaterThan(0)
      expect(v).toBeLessThan(1)
    })
    expect(sum(scores)).toBeCloseTo(sum(reference), 10)
  })

  it('is larger for a point nobody resembles, and falls as the penalty grows', () => {
    const rows = [...points.slice(0, 30), [40]]
    const small = toFlat(ridgeLeverageScores(kernel, rows, 0.1))
    const large = toFlat(ridgeLeverageScores(kernel, rows, 5))
    // The outlier is its own region: 1 / (1 + lambda). The crowded points share their score.
    expect(small[30]).toBeCloseTo(1 / 1.1, 12)
    expect(Math.max(...small.slice(0, 30))).toBeLessThan(0.6)
    large.forEach((v, i) => {
      expect(v).toBeLessThan(small[i] ?? 0)
    })
  })

  it('refuses a penalty that is not positive', () => {
    expect(() => ridgeLeverageScores(kernel, points, 0)).toThrow(/lambda/)
    expect(() => ridgeLeverageScores(kernel, points, Number.NaN)).toThrow(/lambda/)
  })
})

describe('recursiveRidgeLeverageScores', () => {
  const lambda = 20
  const exact = toFlat(ridgeLeverageScores(kernel, points, lambda))

  it('is exact for a set no larger than the leaf, and the same under the same key', () => {
    const rows = points.slice(0, 80)
    const direct = toFlat(ridgeLeverageScores(kernel, rows, lambda))
    expect(toFlat(recursiveRidgeLeverageScores(kernel, rows, { lambda, key: key(0) }))).toEqual(direct)
    const a = toFlat(recursiveRidgeLeverageScores(kernel, points, { lambda, key: key(3), leafSize: 40 }))
    const b = toFlat(recursiveRidgeLeverageScores(kernel, points, { lambda, key: key(3), leafSize: 40 }))
    const c = toFlat(recursiveRidgeLeverageScores(kernel, points, { lambda, key: key(4), leafSize: 40 }))
    expect(a).toEqual(b)
    expect(a).not.toEqual(c)
  })

  it('estimates the exact scores to a constant factor from a sketch that never forms the Gram matrix', () => {
    let entries = 0
    const counting: Kernel = {
      ...kernel,
      k: (a, b) => {
        const m = kernel.k(a, b)
        entries += m.shape.reduce((p, q) => p * q, 1)
        return m
      },
    }
    const estimate = toFlat(
      recursiveRidgeLeverageScores(counting, points, { lambda, key: key(1), leafSize: 40, oversample: 1 }),
    )
    // A quarter of the n^2 entries of the Gram matrix, in this run 34 000 of 160 000.
    expect(entries).toBeLessThan((n * n) / 3)
    estimate.forEach((v, i) => {
      const ratio = v / (exact[i] ?? 1)
      expect(ratio).toBeGreaterThan(0.5)
      expect(ratio).toBeLessThan(2.5)
    })
    expect(sum(estimate) / sum(exact)).toBeGreaterThan(0.85)
    expect(sum(estimate) / sum(exact)).toBeLessThan(1.3)
  })

  it('tightens as more points are kept', () => {
    const error = (oversample: number): number => {
      const estimate = toFlat(
        recursiveRidgeLeverageScores(kernel, points, { lambda, key: key(2), leafSize: 40, oversample }),
      )
      return Math.max(...estimate.map((v, i) => Math.abs(v / (exact[i] ?? 1) - 1)))
    }
    expect(error(4)).toBeLessThan(0.2)
    expect(error(4)).toBeLessThan(error(1))
  })

  it('refuses a penalty, oversampling factor or leaf size that is not positive', () => {
    expect(() => recursiveRidgeLeverageScores(kernel, points, { lambda: -1, key: key(0) })).toThrow(/lambda/)
    expect(() => recursiveRidgeLeverageScores(kernel, points, { oversample: 0, key: key(0) })).toThrow(/oversample/)
    expect(() => recursiveRidgeLeverageScores(kernel, points, { leafSize: 2.5, key: key(0) })).toThrow(/leafSize/)
  })
})
