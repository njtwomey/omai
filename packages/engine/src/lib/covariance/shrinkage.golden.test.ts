import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  type CovarianceHyper,
  type CovarianceMethod,
  covarianceEstimator,
  covarianceVerbs,
  shrinkageAlgorithm,
} from './shrinkage.ts'

const hyperOf = (p: Readonly<Record<string, unknown>>): CovarianceHyper => ({
  method: str(p, 'method') as CovarianceMethod,
  shrinkage: num(p, 'fixedShrinkage'),
  assumeCentered: p['assumeCentered'] === true,
})

learnGolden('the covariance estimator against scikit-learn', 'covariance/shrinkage', {
  estimator: (inputs, p) => {
    const [x, held] = inputs as [Tensor, Tensor]
    const f = covarianceEstimator(hyperOf(p)).fit({ x: x })
    return {
      location: f.params.location,
      covariance: f.params.covariance,
      precision: f.params.precision,
      shrinkage: f.params.shrinkage,
      mahalanobis: f.mahalanobis(held),
      score: f.score({ x: held }),
    }
  },
})

learnGolden('the shrinkage algorithm against scikit-learn', 'covariance/shrinkage', {
  estimator: (inputs, p) => {
    const [x, held] = inputs as [Tensor, Tensor]
    const s = runAlgorithm(shrinkageAlgorithm(x, hyperOf(p)), { maxSteps: 2 }).state
    const verbs = covarianceVerbs({ ...s })
    return {
      location: s.location,
      covariance: s.covariance,
      precision: s.precision,
      shrinkage: s.shrinkage,
      mahalanobis: verbs.mahalanobis(held),
      score: verbs.score({ x: held }),
    }
  },
})
