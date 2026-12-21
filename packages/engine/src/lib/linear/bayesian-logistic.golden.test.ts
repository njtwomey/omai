import { learnGolden, num } from '../../testing/learn.ts'
import { reshape, sliceAxis, type Tensor } from '../tensor/index.ts'
import { bayesianLogistic } from './bayesian-logistic.ts'

learnGolden('Bayesian logistic regression by Laplace against scikit-learn and numpy', 'linear/bayesian_logistic', {
  laplace: (inputs, p) => {
    const [x, y, q] = inputs as [Tensor, Tensor, Tensor]
    const f = bayesianLogistic({
      priorVariance: num(p, 'priorVariance'),
      interceptPriorVariance: num(p, 'interceptPriorVariance'),
      fitIntercept: p['fitIntercept'] === true,
    }).fit({ x, y })
    return {
      mean: f.params.mean,
      covariance: f.params.covariance,
      logLikelihood: f.params.logLikelihood,
      logEvidence: f.params.logEvidence,
      latentVariance: f.latentMoments(q).variance,
      proba: reshape(sliceAxis(f.predictProba(q), 1, 1, 2), [-1]),
    }
  },
})
