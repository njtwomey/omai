import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { adaptiveLasso, relaxedLasso } from './adaptive-lasso.ts'

learnGolden("the adaptive and relaxed lasso against scikit-learn's Lasso", 'linear/adaptive_lasso', {
  adaptive: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const f = adaptiveLasso({ alpha: num(p, 'alpha'), nu: num(p, 'nu') }).fit({ x, y })
    return { coef: f.params.coef, intercept: f.params.intercept, weights: f.params.weights }
  },
  relaxed: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const f = relaxedLasso({ alpha: num(p, 'alpha'), phi: num(p, 'phi') }).fit({ x, y })
    return { coef: f.params.coef, intercept: f.params.intercept, support: f.params.support }
  },
})
