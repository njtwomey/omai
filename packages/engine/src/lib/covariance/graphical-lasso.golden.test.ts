import { goldenSuite } from '../../testing/suite.ts'
import { tensor } from '../tensor/index.ts'
import { graphicalLasso, graphicalLassoEstimator } from './graphical-lasso.ts'

const fit = (s: Parameters<typeof graphicalLasso>[0], alpha: unknown) =>
  graphicalLasso(s, alpha as number, { tol: 1e-10, enetTol: 1e-12, maxIterations: 500 })

const estimate = (x: Parameters<typeof graphicalLasso>[0], alpha: unknown) =>
  graphicalLassoEstimator({ alpha: alpha as number, tol: 1e-10, enetTol: 1e-12, maxIterations: 500 }).fit({ x })

goldenSuite('the graphical lasso against scikit-learn', 'covariance/graphical_lasso', {
  precision: ([s], o) => tensor(fit(s, o['alpha']).precision),
  covariance: ([s], o) => tensor(fit(s, o['alpha']).covariance),
  estimatorLocation: ([x], o) => tensor(estimate(x, o['alpha']).params.location),
  estimatorCovariance: ([x], o) => tensor(estimate(x, o['alpha']).params.covariance),
  estimatorPrecision: ([x], o) => tensor(estimate(x, o['alpha']).params.precision),
  estimatorMahalanobis: ([x, held], o) => estimate(x, o['alpha']).mahalanobis(held),
  estimatorScore: ([x, held], o) => estimate(x, o['alpha']).score({ x: held }),
})
