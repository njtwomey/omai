import { describe, expect, it } from 'vitest'
import { fitLinear, type LinearModelHyper } from './model.ts'

const data = { x: [[-2], [-1], [0], [1], [2]], y: [0, 0, 0, 1, 1] }
const hyper = {
  family: 'binomial',
  solver: 'irls',
  maxIterations: 12,
  tol: 1e-10,
  alpha: 0,
  l1Ratio: 0,
  fitIntercept: true,
}

describe('an unpenalised binomial fit on separable classes', () => {
  it.each([
    ['cloglog', { coef: [0], intercept: 0 }],
    ['logit', { coef: [-3], intercept: 3 }],
  ] as const)('returns without a Wald table and not converged (%s)', (link, start) => {
    const fit = fitLinear(data, { ...hyper, link } as LinearModelHyper, { start }, 'test')
    expect(fit.params.converged).toBe(false)
    expect(fit.params.coef[0]).toBeGreaterThan(5)
    expect(fit.table.estimates).toHaveLength(2)
    expect(fit.table.standardErrors).toBeUndefined()
  })
})
