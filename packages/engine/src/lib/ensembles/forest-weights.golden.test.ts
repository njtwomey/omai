import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { quantileForest } from './forest-weights.ts'

// Nothing is drawn (no bootstrap, every feature at every split), so every tree is scikit-learn's tree and a quantile is
// numpy's inverted-CDF quantile of the responses in the query's leaf.
learnGolden(
  "the quantile forest without randomness against scikit-learn's tree and numpy",
  'ensembles/quantile_forest',
  {
    quantileForest: ([x, t, q], p) => {
      const f = quantileForest({
        nEstimators: num(p, 'nEstimators'),
        maxDepth: num(p, 'maxDepth'),
        minSamplesLeaf: num(p, 'minSamplesLeaf'),
        bootstrap: false,
        maxFeatures: 'all',
        weights: 'leaf',
      }).fit({ x: x as Tensor, y: t as Tensor })
      return { predict: f.predict(q as Tensor), quantiles: f.predictQuantiles(q as Tensor, p['levels'] as number[]) }
    },
  },
)
