import { describe, expect, it } from 'vitest'
import { adaptiveLasso, adaptiveLassoPath, adaptiveWeights, larsPath, linearModel, relaxedLasso } from './index.ts'

// Orthogonal centred columns with (1 / n) x_j' x_j = 1 (columns of an 8 by 8 Hadamard matrix), so that every lasso has a
// closed form: the soft-thresholded least-squares coefficient.
const had = [
  [1, 1, 1, 1, 1, 1, 1, 1],
  [1, -1, 1, -1, 1, -1, 1, -1],
  [1, 1, -1, -1, 1, 1, -1, -1],
  [1, -1, -1, 1, 1, -1, -1, 1],
  [1, 1, 1, 1, -1, -1, -1, -1],
]
const xo = Array.from({ length: 8 }, (_, i) => [had[1]?.[i] ?? 0, had[2]?.[i] ?? 0, had[3]?.[i] ?? 0, had[4]?.[i] ?? 0])
const beta = [3, 1, 0.4, 0]
const yo = xo.map((r, i) => 2 + r.reduce((a, v, j) => a + v * (beta[j] ?? 0), 0) + (i === 0 ? 0 : 0))
const soft = (b: number, t: number): number => Math.sign(b) * Math.max(Math.abs(b) - t, 0)

describe('adaptiveWeights', () => {
  it('are the reciprocals of the first estimate to the power nu, infinite at an exact zero', () => {
    const w = adaptiveWeights({ x: xo, y: yo }, { nu: 2 })
    expect(w.weights[0]).toBeCloseTo(1 / 9, 10)
    expect(w.weights[1]).toBeCloseTo(1, 10)
    expect(w.weights[2]).toBeCloseTo(1 / 0.16, 8)
    expect(w.initial[0]).toBeCloseTo(3, 10)
    const given = adaptiveWeights({ x: xo, y: yo }, { initial: [2, 0, 4, 1] })
    expect(Array.from(given.weights)).toEqual([0.5, Number.POSITIVE_INFINITY, 0.25, 1])
    expect(() => adaptiveWeights({ x: xo, y: yo }, { initial: [1] })).toThrow(/initial coefficients/)
    expect(() => adaptiveWeights({ x: xo, y: yo }, { nu: -1 })).toThrow(/nu/)
  })
  it('uses a ridge first estimate when asked, shrunk toward 0 relative to least squares', () => {
    const ridge = adaptiveWeights({ x: xo, y: yo }, { initial: 'ridge', ridgeAlpha: 8 })
    expect(ridge.initial[0]).toBeCloseTo(3 / 2, 10)
  })
})

describe('adaptiveLasso', () => {
  it('on orthogonal columns is the soft threshold of the least-squares coefficient at alpha / |b|^nu', () => {
    for (const nu of [1, 2]) {
      const alpha = 0.3
      const f = adaptiveLasso({ alpha, nu, initial: beta.map((b) => b) }).fit({ x: xo, y: yo })
      // The initial coefficients are the truth here, which are also least squares up to the (exact) zero fit.
      f.params.coef.forEach((b, j) => {
        const bj = beta[j] ?? 0
        const expected = bj === 0 ? 0 : soft(bj, alpha / Math.abs(bj) ** nu)
        expect(b).toBeCloseTo(expected, 7)
      })
    }
  })
  it('shrinks the large coefficient less than the lasso does and drops the exact zero', () => {
    const alpha = 0.5
    const adaptive = adaptiveLasso({ alpha }).fit({ x: xo, y: yo })
    const lasso = linearModel({ alpha, l1Ratio: 1 }).fit({ x: xo, y: yo })
    expect(adaptive.params.coef[0]).toBeGreaterThan(lasso.params.coef[0] ?? 0)
    expect(adaptive.params.coef[3]).toBe(0)
    expect(adaptive.params.excluded).toEqual([3])
    expect(adaptive.predict(xo).shape).toEqual([8])
  })
})

describe('adaptiveLassoPath', () => {
  it('has one row per feature, starts at all zeros and equals the estimator at each penalty', () => {
    const p = adaptiveLassoPath({ x: xo, y: yo }, { nAlphas: 7 })
    expect(p.coefs).toHaveLength(4)
    expect(p.coefs[0]).toHaveLength(7)
    expect(p.coefs.every((row) => row[0] === 0)).toBe(true)
    expect(p.order[0]).toBe(0)
    p.alphas.forEach((alpha, i) => {
      if (i === 0) return
      const f = adaptiveLasso({ alpha }).fit({ x: xo, y: yo })
      f.params.coef.forEach((b, j) => {
        expect(b).toBeCloseTo(p.coefs[j]?.[i] ?? Number.NaN, 5)
      })
      expect(f.params.intercept).toBeCloseTo(p.intercepts[i] ?? Number.NaN, 5)
    })
    expect(p.alphas.every((a, i) => i === 0 || a < (p.alphas[i - 1] ?? 0))).toBe(true)
  })
})

describe('relaxedLasso', () => {
  it('refits the lasso support with phi times the penalty: least squares at 0, the soft threshold at phi', () => {
    const alpha = 0.6
    const lasso = relaxedLasso({ alpha, phi: 1 }).fit({ x: xo, y: yo })
    const ols = relaxedLasso({ alpha, phi: 0 }).fit({ x: xo, y: yo })
    const half = relaxedLasso({ alpha, phi: 0.5 }).fit({ x: xo, y: yo })
    expect(lasso.params.support).toEqual([0, 1])
    expect(ols.params.coef[0]).toBeCloseTo(3, 9)
    expect(ols.params.coef[1]).toBeCloseTo(1, 9)
    expect(ols.params.coef[2]).toBe(0)
    expect(half.params.coef[0]).toBeCloseTo(soft(3, 0.3), 7)
    expect(lasso.params.coef[0]).toBeCloseTo(soft(3, 0.6), 7)
    expect(ols.params.intercept).toBeCloseTo(2, 9)
    expect(() => relaxedLasso({ phi: 2 }).fit({ x: xo, y: yo })).toThrow(/phi/)
  })
})

describe('adaptiveLassoPath at the knots', () => {
  it('is the weighted LARS path itself', () => {
    const data = { x: xo, y: yo }
    const p = adaptiveLassoPath(data, { grid: 'knots' })
    const lars = larsPath(data, { method: 'lasso', penaltyFactor: Array.from(adaptiveWeights(data).weights) })
    expect(p.alphas).toEqual(lars.alphas)
    expect(p.alphas.length).toBeGreaterThan(1)
    p.coefs.forEach((byAlpha, j) => {
      expect(byAlpha).toEqual(lars.coefs.map((coef) => coef[j]))
    })
    lars.intercepts.forEach((b, i) => {
      expect(p.intercepts[i]).toBeCloseTo(b, 10)
    })
  })
})
