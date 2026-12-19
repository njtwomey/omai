import { learnGolden, num, str } from '../../testing/learn.ts'
import type { DistanceName } from '../distances/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { connectivityOutlierFactor, type KnnAggregation, knnDetector } from './neighbours.ts'

// No installed library has these two (pyod is not): the neighbour search is scikit-learn's and the scores are written
// out from the definitions in the oracle case.
learnGolden('the connectivity-based outlier factor and the neighbour-distance detector', 'anomaly/neighbours', {
  cof: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const f = connectivityOutlierFactor({
      nNeighbors: num(p, 'k'),
      metric: str(p, 'metric') as DistanceName,
      algorithm: 'brute',
    }).fit({ x })
    return { scores: f.params.scores, novel: Array.from(toFlat(f.anomalyScores(q))) }
  },
  knn: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const f = knnDetector({
      nNeighbors: num(p, 'k'),
      aggregation: str(p, 'aggregation') as KnnAggregation,
      contamination: num(p, 'contamination'),
      algorithm: 'brute',
    }).fit({ x })
    return {
      scores: f.params.scores,
      novel: Array.from(toFlat(f.anomalyScores(q))),
      decision: Array.from(toFlat(f.decisionFunction(q))),
      predict: Array.from(toFlat(f.predict(q))),
      threshold: f.params.threshold,
    }
  },
})
