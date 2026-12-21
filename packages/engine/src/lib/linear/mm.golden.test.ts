import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { mmEstimator, sEstimator } from './mm.ts'

// The engine searches from random elemental fits (fast S) and refines the best to convergence; the reference is the
// minimum of statsmodels' M-scale found from statsmodels' deterministic starts, so the two meet at the S estimate. The
// M-step takes statsmodels' biweight constant for 95% efficiency.
learnGolden("the S and MM estimators against the minimum of statsmodels' M-scale and its RLM", 'linear/s_mm', {
  s: ([x, y]) => {
    const f = sEstimator({ tol: 1e-12 }).fit({ x: x as Tensor, y: y as Tensor }, { key: key(0) })
    return { coef: f.params.coef, intercept: f.params.intercept, scale: f.params.scale }
  },
  mm: ([x, y], p) => {
    const f = mmEstimator({ tol: 1e-12, mTol: 1e-12, c: num(p, 'c') }).fit(
      { x: x as Tensor, y: y as Tensor },
      { key: key(0) },
    )
    return { coef: f.params.coef, intercept: f.params.intercept, scale: f.params.scale }
  },
})
