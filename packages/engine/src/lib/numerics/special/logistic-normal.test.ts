import { describe, expect, it } from 'vitest'
import { toFlat } from '../../tensor/index.ts'
import { expit, logisticNormalMean } from './index.ts'

// The integral written out: a midpoint rule on the standard normal over [-10, 10].
function integral(mean: number, variance: number): number {
  const sd = Math.sqrt(variance)
  const steps = 4000
  let total = 0
  for (let i = 0; i < steps; i++) {
    const z = -10 + (20 * (i + 0.5)) / steps
    total += ((Math.exp((-z * z) / 2) / Math.sqrt(2 * Math.PI)) * (20 / steps)) / (1 + Math.exp(-(mean + sd * z)))
  }
  return total
}

describe('logisticNormalMean', () => {
  const cases: [number, number][] = [
    [0, 0.5],
    [1, 1],
    [2, 4],
    [-3, 9],
    [0.5, 2],
  ]

  it('quadrature equals the integral to 1e-5 up to a variance of 9', () => {
    for (const [m, v] of cases) {
      expect(toFlat(logisticNormalMean(m, v, 'quadrature'))[0]).toBeCloseTo(integral(m, v), 5)
    }
  })

  it('probit is within 0.02 of the integral and equals the logistic function at zero variance', () => {
    for (const [m, v] of cases) {
      expect(Math.abs((toFlat(logisticNormalMean(m, v, 'probit'))[0] as number) - integral(m, v))).toBeLessThan(0.02)
    }
    expect(toFlat(logisticNormalMean(1.5, 0, 'probit'))[0]).toBeCloseTo(toFlat(expit(1.5))[0] as number, 14)
    expect(toFlat(logisticNormalMean(1.5, 0, 'quadrature'))[0]).toBeCloseTo(toFlat(expit(1.5))[0] as number, 12)
  })

  it('is odd about one half in the mean, in both methods', () => {
    for (const method of ['probit', 'quadrature'] as const) {
      const up = toFlat(logisticNormalMean([0.7, 2.2], [1, 3], method))
      const down = toFlat(logisticNormalMean([-0.7, -2.2], [1, 3], method))
      for (let i = 0; i < 2; i++) expect((up[i] as number) + (down[i] as number)).toBeCloseTo(1, 12)
    }
  })

  it('broadcasts the mean and the variance, and keeps the shape', () => {
    expect(
      logisticNormalMean(
        [
          [0, 1],
          [2, 3],
        ],
        1,
        'quadrature',
      ).shape,
    ).toEqual([2, 2])
    expect(logisticNormalMean(1, [1, 2, 3], 'quadrature').shape).toEqual([3])
    expect(logisticNormalMean(1, 2).shape).toEqual([])
  })

  it('refuses a negative variance', () => {
    expect(() => logisticNormalMean(0, -1)).toThrow(/variance/)
  })
})
