import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { decisionTreeClassifier, extraTreeRegressor } from '../trees/decision-tree.ts'
import { balancedRandomForestClassifier } from './balanced.ts'
import { bart } from './bart.ts'
import { extraTreesClassifier, randomForestClassifier } from './forest.ts'
import { quantileForest } from './forest-weights.ts'
import { gradientBoostingClassifier, gradientBoostingRegressor, gradientBoostingSurvival } from './gradient-boosting.ts'
import { histGradientBoostingClassifier, histGradientBoostingRegressor } from './histogram-boosting.ts'
import { stackingRegressor, votingClassifier } from './stacking.ts'

// The options are checked loosely typed here: what a caller without types (or a search) could pass.
type Loose = Record<string, unknown>
const given = (o: Loose): never => o as never

describe('each estimator takes its own options, through one normaliser', () => {
  it('histogram boosting refuses the exact grower knobs, from the factory and from with', () => {
    for (const option of ['subsample', 'maxFeatures', 'minImpurityDecrease', 'minSamplesSplit', 'leaves', 'sigma']) {
      expect(() => histGradientBoostingRegressor(given({ [option]: 1 }))).toThrow(/unknown option/)
      expect(() => histGradientBoostingRegressor().with(given({ [option]: 1 }))).toThrow(/unknown option/)
    }
    expect(() => histGradientBoostingClassifier(given({ alpha: 0.5 }))).toThrow(/unknown option/)
    expect(() => histGradientBoostingClassifier(given({ loss: 'cox' }))).toThrow(/option 'loss' takes/)
    // The factory and with give the same hyperparameters for the same values.
    expect(histGradientBoostingRegressor({ l2: 1, loss: 'quantile', maxBins: 32 }).hyper).toEqual(
      histGradientBoostingRegressor().with({ l2: 1, loss: 'quantile', maxBins: 32 }).hyper,
    )
    expect('subsample' in histGradientBoostingRegressor().hyper).toBe(false)
  })

  it("exact boosting refuses the histogram's bins and the other task's options", () => {
    expect(() => gradientBoostingRegressor(given({ maxBins: 2 }))).toThrow(/unknown option/)
    expect(() => gradientBoostingRegressor().with(given({ minHessian: 100 }))).toThrow(/unknown option/)
    expect(() => gradientBoostingRegressor(given({ sigma: 2 }))).toThrow(/unknown option/)
    expect(() => gradientBoostingClassifier(given({ sigma: 9 }))).toThrow(/unknown option/)
    expect(() => gradientBoostingClassifier(given({ alpha: 0.1 }))).toThrow(/unknown option/)
    expect(() => gradientBoostingClassifier().with(given({ alpha: 0.1 }))).toThrow(/unknown option/)
    expect(() => gradientBoostingSurvival(given({ alpha: 0.5 }))).toThrow(/unknown option/)
    expect(gradientBoostingSurvival({ sigma: 2 }).hyper.sigma).toBe(2)
    expect(gradientBoostingRegressor({ loss: 'huber', subsample: 0.5 }).hyper).toEqual(
      gradientBoostingRegressor().with({ loss: 'huber', subsample: 0.5 }).hyper,
    )
  })

  it('trees and forests take the criteria of their task', () => {
    expect(() => randomForestClassifier(given({ criterion: 'squared_error' }))).toThrow(/option 'criterion' takes/)
    expect(() => randomForestClassifier().with(given({ criterion: 'poisson' }))).toThrow(/option 'criterion' takes/)
    expect(() => extraTreesClassifier(given({ criterion: 'friedman_mse' }))).toThrow(/option 'criterion' takes/)
    expect(() => balancedRandomForestClassifier(given({ criterion: 'absolute_error' }))).toThrow(/criterion/)
    expect(() => decisionTreeClassifier(given({ criterion: 'squared_error' }))).toThrow(/criterion/)
    expect(() => extraTreeRegressor(given({ criterion: 'gini' }))).toThrow(/criterion/)
    expect(randomForestClassifier({ criterion: 'entropy' }).hyper.criterion).toBe('entropy')
  })

  it("a vote takes no stacking options and a stack no vote; BART's seed is gone", () => {
    const bases = [['tree', decisionTreeClassifier({ maxDepth: 1 })]] as const
    for (const option of ['mode', 'cv', 'final', 'passthrough', 'blend'])
      expect(() => votingClassifier(given({ estimators: bases, [option]: 1 }))).toThrow(/unknown option/)
    expect(() => votingClassifier({ estimators: bases }).with(given({ mode: 'stacking' }))).toThrow(/unknown option/)
    expect(() => stackingRegressor(given({ estimators: bases, voting: 'soft' }))).toThrow(/unknown option/)
    expect(() => stackingRegressor(given({ estimators: bases, weights: [1] }))).toThrow(/unknown option/)
    expect(() => bart(given({ seed: 3 }))).toThrow(/unknown option/)
  })

  it('the quantile forest shows its defaults and places missing values as the forest does', () => {
    const forest = quantileForest({ nEstimators: 3 })
    expect(forest.hyper).toMatchObject({ nEstimators: 3, minSamplesLeaf: 5, bootstrap: true, weights: 'bootstrap' })
    const x = Array.from({ length: 30 }, (_, i) => [i === 2 ? Number.NaN : i / 30, (i % 7) / 7])
    const y = x.map((_, i) => i / 30)
    const fitted = quantileForest({ nEstimators: 3, missing: 'surrogate' }).fit({ x, y }, { key: key(0) })
    expect(fitted.predictQuantiles([[0.5, 0.2]], [0.5]).shape).toEqual([1, 1])
  })
})
