import { learnGolden, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { type RobustLinearNorm, robustLinearModel } from './robust-m.ts'

learnGolden("the robust linear model against statsmodels' RLM", 'linear/robust_m', {
  rlm: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const f = robustLinearModel({ norm: str(p, 'norm') as RobustLinearNorm, tol: 1e-12, maxIterations: 1000 }).fit({
      x,
      y,
    })
    return { coef: f.params.coef, intercept: f.params.intercept, scale: f.params.scale, weights: f.params.weights }
  },
})
