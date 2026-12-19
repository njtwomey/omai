import { learnGolden, num, str } from '../../testing/learn.ts'
import { type Tensor, zeros } from '../tensor/index.ts'
import {
  huberWeight,
  mEstimatorScatterEstimator,
  type ScatterLocation,
  studentTWeight,
  type TylerNormalisation,
  tylerScatterEstimator,
} from './scatter.ts'

// 'zero' is a point in the oracle; the others are the library's own rules.
const locationOf = (rule: string, p: number): ScatterLocation | 'joint' =>
  rule === 'zero' ? zeros([p]) : (rule as ScatterLocation | 'joint')

const normaliseOf = (name: string): TylerNormalisation => name as TylerNormalisation

learnGolden('the robust scatter estimators against statsmodels', 'covariance/scatter', {
  tyler: (inputs, p) => {
    const [x, held] = inputs as [Tensor, Tensor]
    const f = tylerScatterEstimator({
      location: locationOf(str(p, 'location'), x.shape[1] ?? 0) as ScatterLocation,
      normalise: normaliseOf(str(p, 'normalise')),
      tol: 1e-13,
      maxIterations: 5000,
    }).fit({ x })
    return {
      location: f.params.location,
      covariance: f.params.covariance,
      precision: f.params.precision,
      mahalanobis: f.mahalanobis(held),
    }
  },
  mEstimator: (inputs, p) => {
    const [x, held] = inputs as [Tensor, Tensor]
    const dims = x.shape[1] ?? 0
    const weight = str(p, 'weight') === 't' ? studentTWeight(num(p, 'nu'), dims) : huberWeight(num(p, 'c'))
    const f = mEstimatorScatterEstimator({
      weight,
      location: locationOf(str(p, 'location'), dims),
      tol: 1e-13,
      maxIterations: 20000,
    }).fit({ x })
    return {
      location: f.params.location,
      covariance: f.params.covariance,
      precision: f.params.precision,
      mahalanobis: f.mahalanobis(held),
    }
  },
})
