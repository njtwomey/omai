import { describe, expect, it } from 'vitest'
import { aftData, aftProblem } from './aft.ts'
import { type AftError, aftLocationDerivatives } from './aft-loss.ts'

// Ten subjects with censoring; the locations are a straight line in a covariate so that aftProblem is the oracle.
const time = [0.8, 1.4, 2.2, 3.1, 0.5, 4.7, 2.9, 1.1, 6.3, 3.8]
const event = [1, 0, 1, 1, 1, 0, 1, 1, 0, 1]
const x = [0.1, -0.4, 0.9, 1.3, -1.1, 0.6, 0.0, -0.7, 1.8, 0.3]
const distributions: [AftError, 'lognormal' | 'loglogistic' | 'weibull'][] = [
  ['normal', 'lognormal'],
  ['logistic', 'loglogistic'],
  ['extreme', 'weibull'],
]

describe('aftLocationDerivatives', () => {
  for (const [error, distribution] of distributions) {
    it(`has the log-likelihood of aftProblem at a linear location (${error})`, () => {
      const intercept = 0.4
      const slope = 0.3
      const scale = 0.8
      const problem = aftProblem(
        aftData(
          time,
          event,
          x.map((v) => [v]),
        ),
        { distribution },
      )
      const direct = problem.logLikelihood([intercept, slope, Math.log(scale)])
      const d = aftLocationDerivatives(
        x.map((v) => intercept + slope * v),
        time,
        event,
        { error, scale },
      )
      expect(d.logLikelihood).toBeCloseTo(direct, 10)
    })

    it(`has a gradient and a curvature that central differences confirm (${error})`, () => {
      const f = x.map((v) => 0.2 + 0.5 * v)
      const options = { error, scale: 0.7 }
      const d = aftLocationDerivatives(f, time, event, options)
      for (const i of [0, 1, 5, 8]) {
        const at = (delta: number) =>
          aftLocationDerivatives(
            f.map((v, j) => (j === i ? v + delta : v)),
            time,
            event,
            options,
          )
        const h = 1e-5
        expect(d.gradient[i]).toBeCloseTo((at(h).logLikelihood - at(-h).logLikelihood) / (2 * h), 7)
        expect(d.weight[i]).toBeCloseTo(-((at(h).gradient[i] ?? 0) - (at(-h).gradient[i] ?? 0)) / (2 * h), 6)
        expect(d.weight[i]).toBeGreaterThan(0)
      }
    })
  }

  it('is the squared error of the log times for the normal error without censoring', () => {
    const f = [0.1, 0.5, 0.9]
    const t = [1.2, 2.0, 3.5]
    const d = aftLocationDerivatives(f, t, undefined, { error: 'normal' })
    for (const [i, v] of f.entries()) {
      expect(d.gradient[i]).toBeCloseTo(Math.log(t[i] ?? 1) - v, 12)
      expect(d.weight[i]).toBeCloseTo(1, 12)
    }
  })

  it('stays finite for a censoring far in the tail and refuses a bad scale, time and length', () => {
    const d = aftLocationDerivatives([-40], [1], [0], { error: 'normal' })
    expect(Number.isFinite(d.logLikelihood) && Number.isFinite(d.gradient[0] ?? Number.NaN)).toBe(true)
    expect(() => aftLocationDerivatives([0], [1], [1], { scale: 0 })).toThrow(/scale/)
    expect(() => aftLocationDerivatives([0], [0], [1])).toThrow(/positive/)
    expect(() => aftLocationDerivatives([0, 1], [1], [1])).toThrow(/2 locations/)
  })
})
