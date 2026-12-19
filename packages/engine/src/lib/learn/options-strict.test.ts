// Strict hyperparameters at the edge (code review P2-D1: P2-05, P2-06, P2-08, P2-18): an unknown option, or a value of
// the wrong kind, throws with a message that names the option, both from the factory and from `with`.
import { describe, expect, it } from 'vitest'
import { stackingRegressor, votingClassifier } from '../ensembles/stacking.ts'
import { mlpClassifier } from '../networks/mlp.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { classicTreeClassifier } from '../trees/classic.ts'
import { columnTransformer, featureUnion, pipeline } from './compose.ts'
import { dummyClassifier } from './dummy.ts'
import { selectByPValue } from './feature-selection.ts'
import { fixedThresholdClassifier, tunedThresholdClassifierCV } from './model-selection/threshold.ts'
import { oneVsRest } from './multiclass.ts'
import { naiveBayes } from './naive-bayes.ts'
import { kNeighboursClassifier } from './neighbours.ts'
import { standardScaler } from './preprocessing/scalers.ts'

const loose = (f: (o: object) => unknown, o: object): unknown => f(o)

describe('strict options', () => {
  it('rejects a misspelt option and suggests the right one', () => {
    expect(() => loose(kNeighboursClassifier as (o: object) => unknown, { nNeighbours: 1 })).toThrow(
      /k-neighbours-classifier: unknown option 'nNeighbours' \(did you mean 'nNeighbors'\?\)/,
    )
    expect(() => loose(standardScaler as (o: object) => unknown, { withMeen: false })).toThrow(
      /did you mean 'withMean'/,
    )
    expect(() => loose(mlpClassifier as (o: object) => unknown, { epoch: 3 })).toThrow(/did you mean 'epochs'/)
    expect(() => loose(naiveBayes as (o: object) => unknown, { likelihod: 'bernoulli' })).toThrow(
      /unknown option 'likelihod'; its options are family/,
    )
    expect(() => loose(oneVsRest as (o: object) => unknown, { estimator: dummyClassifier(), extra: 1 })).toThrow(
      /unknown option 'extra'/,
    )
  })

  it('rejects the same through with, and keeps the options with leaves alone', () => {
    const knn = kNeighboursClassifier()
    expect(() => knn.with({ nNeighbours: 1 } as never)).toThrow(/did you mean 'nNeighbors'/)
    expect(knn.with({ nNeighbors: 1 }).hyper.nNeighbors).toBe(1)
  })

  it('rejects a value of the wrong kind, naming the option', () => {
    expect(() => standardScaler({ withMean: 'no' as never })).toThrow(/option 'withMean' takes true or false, got "no"/)
    expect(() => dummyClassifier({ strategy: 'nope' as never })).toThrow(/option 'strategy' takes one of/)
    expect(() => kNeighboursClassifier({ nNeighbors: '3' as never })).toThrow(/option 'nNeighbors' takes a number/)
  })

  it('names the option and its range when a value is outside the space', () => {
    expect(() => kNeighboursClassifier({ nNeighbors: 0 }).fit({ x: [[0], [1]], y: [0, 1] })).toThrow(
      /nNeighbors = 0 is outside the method's space \(an integer in/,
    )
  })

  it('dummyClassifier gives distributions and the prior class', () => {
    const f = dummyClassifier().fit({ x: [[0], [0], [0], [0], [0]], y: [0, 0, 1, 1, 1] })
    expect(toArray(f.predictProba([[0], [0]]))).toEqual([
      [0.4, 0.6],
      [0.4, 0.6],
    ])
    expect(toFlat(f.predict([[0]]))).toEqual([1])
    const c = dummyClassifier({ strategy: 'constant', constant: 0 }).fit({ x: [[0], [0]], y: [0, 1] })
    expect(toArray(c.predictProba([[0]]))).toEqual([[1, 0]])
    const m = dummyClassifier({ strategy: 'most_frequent' }).fit({ x: [[0], [0], [0]], y: [2, 5, 5] })
    expect(toFlat(m.predict([[0], [0]]))).toEqual([5, 5])
  })

  // Fix 2 of the December 2026 review: the composites made from arguments declare their options too, and the three
  // factories that took a positional argument take it as an option.
  it('rejects an unknown option of the composites and of the former positional factories', () => {
    const z = standardScaler()
    expect(() => loose(featureUnion as (o: object) => unknown, { transformers: [['z', z]], weight: {} })).toThrow(
      /feature-union options: unknown option 'weight' \(did you mean 'weights'\?\)/,
    )
    expect(() => pipeline([['z', z]], { explainRow: 3 } as never)).toThrow(
      /pipeline options: unknown option 'explainRow'/,
    )
    expect(() => columnTransformer([['z', z, [0]]], { remainders: 'drop' } as never)).toThrow(
      /column-transformer options: unknown option 'remainders'/,
    )
    const bases = [['d', dummyClassifier()]] as const
    expect(() => votingClassifier({ estimators: bases, votes: 'soft' } as never)).toThrow(
      /voting-classifier: unknown option 'votes'/,
    )
    expect(() => votingClassifier({ estimators: bases, voting: 'loud' as never })).toThrow(
      /option 'voting' takes one of/,
    )
    expect(() => stackingRegressor({ estimators: [], folds: 3 } as never)).toThrow(
      /stacking-regressor: unknown option 'folds'/,
    )
    expect(() => fixedThresholdClassifier({ estimator: dummyClassifier(), treshold: 0.3 } as never)).toThrow(
      /did you mean 'threshold'/,
    )
    expect(() => tunedThresholdClassifierCV({ estimator: dummyClassifier(), scorer: 'f1' } as never)).toThrow(
      /tuned-threshold-classifier-cv: unknown option 'scorer'/,
    )
    expect(() => selectByPValue({ control: 'fpr', alfa: 0.1 } as never)).toThrow(/did you mean 'alpha'/)
    expect(() => selectByPValue({ control: 'fdx' as never })).toThrow(/option 'control' takes one of/)
    expect(() => classicTreeClassifier({ mode: 'c45', prunes: true } as never)).toThrow(/did you mean 'prune'/)
    expect(() => classicTreeClassifier({ mode: 'cart' as never })).toThrow(/option 'mode' takes one of/)
  })

  it('takes the former positional arguments as options', () => {
    expect(featureUnion({ transformers: [['z', standardScaler()]], weights: { z: 2 } }).hyper.weights).toEqual({ z: 2 })
    expect(classicTreeClassifier({ mode: 'chaid' }).hyper.mode).toBe('chaid')
    // The step names of a composite stay what its `with` routes.
    const u = featureUnion({ transformers: [['z', standardScaler()]] }).with({ z: { withMean: false } })
    expect(u.hyper.transformers[0]?.[1]).toMatchObject({ hyper: { withMean: false } })
    const c = columnTransformer([['z', standardScaler(), [0]]]).with({ 'z.withMean': false })
    expect(c.hyper.transformers[0]?.[1]).toMatchObject({ hyper: { withMean: false } })
    expect(selectByPValue({ control: 'fwe', alpha: 0.1 }).hyper.alpha).toBe(0.1)
  })
})
