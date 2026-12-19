import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { gradientBoostingRegressor } from './gradient-boosting.ts'
import { histGradientBoostingClassifier, histGradientBoostingRegressor } from './histogram-boosting.ts'

type In = readonly [Tensor, Tensor, Tensor]

/** The constraints a case names. */
const constraints = (p: Readonly<Record<string, unknown>>) => ({
  ...(p['monotonic'] === undefined ? {} : { monotonic: p['monotonic'] as number[] }),
  ...(p['interactions'] === undefined ? {} : { interactions: p['interactions'] as number[][] }),
  ...(p['categorical'] === undefined ? {} : { categorical: p['categorical'] as number[] }),
})

const histogramShared = (p: Readonly<Record<string, unknown>>) => ({
  ...constraints(p),
  l2: num(p, 'l2'),
  nEstimators: 10,
  learningRate: 0.2,
  maxLeafNodes: 8,
  minSamplesLeaf: 5,
})
// The loss and its alpha are the regressor's options.
const histogram = (p: Readonly<Record<string, unknown>>) => ({
  ...histogramShared(p),
  ...(p['loss'] === undefined ? {} : { loss: p['loss'] as 'absolute_error' | 'quantile' }),
  ...(p['alpha'] === undefined ? {} : { alpha: num(p, 'alpha') }),
})

learnGolden('boosting under constraints against scikit-learn', 'ensembles/boosting_constraints', {
  hist_regressor: (inputs, p) => {
    const [x, y, queries] = inputs as In
    const f = histGradientBoostingRegressor(histogram(p)).fit({ x, y })
    return { staged: f.stagedDecisionFunction(queries).map((d) => Array.from(d)) }
  },
  hist_classifier: (inputs, p) => {
    const [x, y, queries] = inputs as In
    const f = histGradientBoostingClassifier(histogramShared(p)).fit({ x, y })
    return { proba: f.predictProba?.(queries) as Tensor, decision: toFlat(f.decisionFunction(queries)) }
  },
  exact_regressor: (inputs, p) => {
    const [x, y, queries] = inputs as In
    const f = gradientBoostingRegressor({
      ...constraints(p),
      nEstimators: 8,
      maxDepth: 3,
      minSamplesLeaf: 8,
      learningRate: 0.3,
    }).fit({ x, y })
    return { staged: f.stagedDecisionFunction(queries).map((d) => Array.from(d)) }
  },
})
