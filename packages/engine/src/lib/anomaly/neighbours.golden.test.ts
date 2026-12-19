import { expectMatches } from '../../testing/golden.ts'
import { learnGolden, num, str } from '../../testing/learn.ts'
import type { DistanceName } from '../distances/index.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { localOutlierFactor, lofAlgorithm } from './neighbours.ts'

const metric = (p: Readonly<Record<string, unknown>>): DistanceName => str(p, 'metric', 'euclidean') as DistanceName

learnGolden('the local outlier factor against scikit-learn', 'anomaly/lof', {
  train: (inputs, p, c) => {
    const [x] = inputs as [Tensor]
    // The stepped algorithm gives the same factors as the estimator that wraps it.
    const options = { nNeighbors: num(p, 'k'), metric: metric(p), algorithm: 'brute' } as const
    const stepped = runAlgorithm(lofAlgorithm(x, options), { maxSteps: 3 }).state.lof
    expectMatches(tensor(stepped), (c.output as { scores: unknown }).scores, c.rtol, c.atol, `${c.name} (algorithm)`)
    return { scores: localOutlierFactor(options).fit({ x }).params.scores }
  },
  novel: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const f = localOutlierFactor({ nNeighbors: num(p, 'k'), metric: metric(p) }).fit({ x })
    return { scores: Array.from(toFlat(f.anomalyScores(q))) }
  },
  contamination: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const f = localOutlierFactor({ nNeighbors: 10, contamination: num(p, 'contamination') }).fit({ x })
    return {
      decision: Array.from(toFlat(f.decisionFunction(q))),
      predict: Array.from(toFlat(f.predict(q))),
      threshold: f.params.threshold,
    }
  },
  auto: (inputs) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const f = localOutlierFactor({ nNeighbors: 10 }).fit({ x })
    return { decision: Array.from(toFlat(f.decisionFunction(q))), predict: Array.from(toFlat(f.predict(q))) }
  },
})
