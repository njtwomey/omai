import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { siegelslopes, theilslopes } from './slopes.ts'

// Reference values from scipy.stats.theilslopes and siegelslopes (scipy 1.18).
const theilCases = [
  {
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
    y: [2.1, 3.9, 6.2, 7.8, 10.5, 11.7, 14.4, 16.1, 18.3, 25, 24],
    method: 'separate',
    alpha: 0.95,
    expected: [2.03333333333, -0.5, 1.95, 2.2],
  },
  {
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
    y: [2.1, 3.9, 6.2, 7.8, 10.5, 11.7, 14.4, 16.1, 18.3, 25, 24],
    method: 'separate',
    alpha: 0.8,
    expected: [2.03333333333, -0.5, 1.975, 2.1],
  },
  {
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
    y: [2.1, 3.9, 6.2, 7.8, 10.5, 11.7, 14.4, 16.1, 18.3, 25, 24],
    method: 'joint',
    alpha: 0.95,
    expected: [2.03333333333, -3.5527136788e-15, 1.95, 2.2],
  },
  {
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
    y: [2.1, 3.9, 6.2, 7.8, 10.5, 11.7, 14.4, 16.1, 18.3, 25, 24],
    method: 'joint',
    alpha: 0.8,
    expected: [2.03333333333, -3.5527136788e-15, 1.975, 2.1],
  },
  { x: [1, 1, 2, 3, 3, 4, 5], y: [1, 2, 2, 4, 3, 6, 5], method: 'separate', alpha: 0.95, expected: [1, 0, 0.5, 2] },
  {
    x: [1, 1, 2, 3, 3, 4, 5],
    y: [1, 2, 2, 4, 3, 6, 5],
    method: 'separate',
    alpha: 0.8,
    expected: [1, 0, 0.75, 1.66666666667],
  },
  { x: [1, 1, 2, 3, 3, 4, 5], y: [1, 2, 2, 4, 3, 6, 5], method: 'joint', alpha: 0.95, expected: [1, 0, 0.5, 2] },
  {
    x: [1, 1, 2, 3, 3, 4, 5],
    y: [1, 2, 2, 4, 3, 6, 5],
    method: 'joint',
    alpha: 0.8,
    expected: [1, 0, 0.75, 1.66666666667],
  },
] as const

const siegelCases = [
  {
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
    y: [2.1, 3.9, 6.2, 7.8, 10.5, 11.7, 14.4, 16.1, 18.3, 25, 24],
    method: 'hierarchical',
    expected: [2.03333333333, 3.5527136788e-15],
  },
  {
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
    y: [2.1, 3.9, 6.2, 7.8, 10.5, 11.7, 14.4, 16.1, 18.3, 25, 24],
    method: 'separate',
    expected: [2.03333333333, -0.0333333333333],
  },
  { x: [1, 1, 2, 3, 3, 4, 5], y: [1, 2, 2, 4, 3, 6, 5], method: 'hierarchical', expected: [1, 0] },
  { x: [1, 1, 2, 3, 3, 4, 5], y: [1, 2, 2, 4, 3, 6, 5], method: 'separate', expected: [1, 0] },
] as const

describe('theilslopes', () => {
  it.each(theilCases)('matches scipy for $method intercept at alpha $alpha', ({ x, y, method, alpha, expected }) => {
    const fit = theilslopes(x, y, { method, alpha })
    expect(fit.slope).toBeCloseTo(expected[0], 9)
    expect(fit.intercept).toBeCloseTo(expected[1], 9)
    expect(fit.lowSlope).toBeCloseTo(expected[2], 9)
    expect(fit.highSlope).toBeCloseTo(expected[3], 9)
  })

  it('returns the sorted slopes of the pairs with different x, and a slope inside its own interval', () => {
    const fit = theilslopes([1, 1, 2, 3], [1, 2, 4, 5])
    const slopes = Array.from(toFlat(fit.slopes))
    expect(slopes.length).toBe(5)
    expect(slopes).toEqual([...slopes].sort((a, b) => a - b))
    expect(fit.lowSlope).toBeLessThanOrEqual(fit.slope)
    expect(fit.highSlope).toBeGreaterThanOrEqual(fit.slope)
  })

  it('recovers an exact line and resists a gross outlier', () => {
    const fit = theilslopes([0, 1, 2, 3, 4, 5], [1, 3, 5, 7, 9, 500])
    expect(fit.slope).toBe(2)
    expect(fit.intercept).toBe(1)
  })

  it('refuses mismatched lengths, a single point, equal x and a bad level', () => {
    expect(() => theilslopes([1, 2], [1])).toThrow(/same length/)
    expect(() => theilslopes([1], [1])).toThrow(/at least 2/)
    expect(() => theilslopes([2, 2, 2], [1, 2, 3])).toThrow(/all x are equal/)
    expect(() => theilslopes([1, 2, 3], [1, 2, 3], { alpha: 1 })).toThrow(/alpha/)
  })
})

describe('siegelslopes', () => {
  it.each(siegelCases)('matches scipy for the $method intercept', ({ x, y, method, expected }) => {
    const fit = siegelslopes(x, y, { method })
    expect(fit.slope).toBeCloseTo(expected[0], 9)
    expect(fit.intercept).toBeCloseTo(expected[1], 9)
  })

  it('survives nearly half of the points being outliers, where least squares does not', () => {
    const x = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    const y = [1, 3, 5, 7, 9, 11, 40, -30, 90]
    const fit = siegelslopes(x, y)
    expect(fit.slope).toBeCloseTo(2, 12)
    expect(fit.intercept).toBeCloseTo(1, 12)
  })

  it('refuses all x equal', () => {
    expect(() => siegelslopes([1, 1, 1], [1, 2, 3])).toThrow(/all x are equal/)
  })
})
