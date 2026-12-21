import { learnGolden, num } from '../../testing/learn.ts'
import { inv } from '../numerics/linalg/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { bayesianOnlineLinear } from './bayesian-online.ts'

// The estimator conditions on one row per step; after the last its posterior is the batch posterior of numpy's closed form.
learnGolden(
  'online Bayesian linear regression against the batch closed form',
  'linear/bayesian',
  {
    posterior: (inputs, p) => {
      const [phi, y, test] = inputs as [Tensor, Tensor, Tensor]
      const f = bayesianOnlineLinear({ alpha: num(p, 'alpha'), beta: num(p, 'beta'), intercept: false }).fit({
        x: phi,
        y,
      })
      const at = f.predictive(test)
      return {
        mean: f.params.mean,
        covariance: f.params.covariance,
        precision: inv(f.params.covariance),
        logEvidence: f.params.logEvidence,
        predictiveMean: at.mean,
        predictiveVariance: at.variance,
      }
    },
  },
  ['posterior'],
)
