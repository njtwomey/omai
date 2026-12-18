import { expect } from 'vitest'
import { learnGolden, num, str } from '../../testing/learn.ts'
import { gaussian, poisson } from '../dists/families/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { backfittingAlgorithm } from './backfitting.ts'
import { GAM_DEFAULTS, gamProblem } from './pirls.ts'
import { s } from './terms.ts'

// Backfitting at fixed smoothing parameters against the joint penalised solution written out in numpy: an intercept and
// one natural cubic spline per covariate (eight knots at quantiles, scipy's basis), each constrained to sum to zero.
learnGolden('backfitting against the joint penalised solution', 'gam/backfitting', {
  backfit: ([x, y], p) => {
    const rows = x as Tensor
    const hyper = {
      ...GAM_DEFAULTS,
      family: str(p, 'family') === 'poisson' ? poisson() : gaussian(),
      terms: [s(0, { k: 8 }), s(1, { k: 8 }), s(2, { k: 8 })],
      method: 'fixed' as const,
      sp: [num(p, 'lam0'), num(p, 'lam1'), num(p, 'lam2')],
      tol: 1e-13,
    }
    const problem = gamProblem(rows, y as Tensor, hyper)
    const run = runAlgorithm(backfittingAlgorithm(problem, hyper), { maxSteps: 20000 })
    expect(run.state.converged).toBe(true)
    return { eta: run.state.eta, penalisedDeviance: [run.state.penalisedDeviance] }
  },
})
