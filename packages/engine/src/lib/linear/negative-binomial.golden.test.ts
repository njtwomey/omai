import { learnGolden } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { negativeBinomialRegression } from './negative-binomial.ts'

learnGolden('negative binomial regression against statsmodels', 'linear/negative_binomial', {
  nb: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const alpha = p['alpha'] === 'mle' ? 'mle' : (p['alpha'] as number)
    const f = negativeBinomialRegression({ alpha, tol: 1e-12, maxIterations: 200 }).fit({ x, y })
    return { coef: f.params.coef, intercept: f.params.intercept, alpha: f.params.alpha, logLik: f.params.logLik }
  },
})
