import { learnGolden } from '../../testing/learn.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { clusterThenLabel, clusterThenLabelClassifier } from './cluster-then-label.ts'

learnGolden('cluster-then-label against scikit-learn responsibilities and numpy naming', 'mixture/cluster_then_label', {
  naming: ([resp, y, held]) => {
    const named = clusterThenLabel(resp as Tensor, y as Tensor)
    return {
      clusterClass: named.clusterClass,
      mass: named.mass,
      purity: named.purity,
      proba: named.proba(held as Tensor),
    }
  },
  estimator: ([x, y, held, weights, means, covs]) => {
    const f = clusterThenLabelClassifier
      .with({
        nComponents: (means as Tensor).shape[0] ?? 0,
        tol: 1e-10,
        maxIter: 500,
        init: {
          weights: Array.from(toFlat(weights as Tensor)),
          means: toArray(means as Tensor) as number[][],
          covariances: toArray(covs as Tensor) as number[][][],
        },
      })
      .fit({ x: x as Tensor, y: y as Tensor })
    return {
      weights: f.params.weights,
      means: f.params.means,
      clusterClass: f.params.clusterClass,
      mass: f.params.mass,
      predictProba: f.predictProba?.(held as Tensor),
      labels: f.predict(held as Tensor),
      transduction: f.params.transduction,
      labelledAccuracy: f.params.labelledAccuracy,
    }
  },
})
