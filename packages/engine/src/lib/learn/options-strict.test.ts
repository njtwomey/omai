// Strict hyperparameters at the edge (code review P2-D1: P2-05, P2-06, P2-08, P2-18): an unknown option, or a value of
// the wrong kind, throws with a message that names the option, both from the factory and from `with`.
import { describe, expect, it } from 'vitest'
import { mlpClassifier } from '../networks/mlp.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { dummyClassifier } from './dummy.ts'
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
})
