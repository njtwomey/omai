import { describe, expect, it } from 'vitest'
import { bayesByBackpropClassifier } from '../networks/bayes-by-backprop.ts'
import { mlpClassifier, mlpRegressor } from '../networks/mlp.ts'
import { neuralOdeClassifier } from '../networks/neural-ode.ts'
import { key } from '../random/index.ts'
import { kanClassifier, kanRegressor } from './kan.ts'

// The trainer base checks its inputs as the classical models do (review P2-01, P2-02): a NaN or infinite target is not
// a class, NaN in the features is refused, and one class is not a two-column classifier.
const x = [
  [0, 1],
  [1, 0],
  [5, 6],
  [6, 5],
  [0.5, 0.2],
  [5.5, 5.1],
]
const classifiers = {
  mlp: () => mlpClassifier({ hidden: [3], epochs: 2 }),
  kan: () => kanClassifier({ epochs: 2 }),
  bbb: () => bayesByBackpropClassifier({ epochs: 2 }),
  node: () => neuralOdeClassifier({ epochs: 2 }),
}

describe('the trainer base validates what it is fitted to', () => {
  for (const [name, make] of Object.entries(classifiers)) {
    it(`${name}: a NaN or infinite target throws`, () => {
      expect(() => make().fit({ x, y: [0, Number.NaN, 1, 1, 0, 1] }, { key: key(0) })).toThrow(/finite/)
      expect(() => make().fit({ x, y: [0, Number.POSITIVE_INFINITY, 1, 1, 0, 1] }, { key: key(0) })).toThrow(/finite/)
    })
    it(`${name}: one class throws`, () => {
      expect(() => make().fit({ x, y: [1, 1, 1, 1, 1, 1] }, { key: key(0) })).toThrow(/two classes/)
    })
    it(`${name}: NaN in the features throws, naming the row and column`, () => {
      const bad = x.map((r, i) => (i === 2 ? [r[0] ?? 0, Number.NaN] : r))
      expect(() => make().fit({ x: bad, y: [0, 0, 1, 1, 0, 1] }, { key: key(0) })).toThrow(/NaN at row 2, column 1/)
    })
  }
  it('the regressors refuse NaN in x and non-finite targets', () => {
    const bad = x.map((r, i) => (i === 0 ? [Number.NaN, r[1] ?? 0] : r))
    expect(() => mlpRegressor({ hidden: [3], epochs: 2 }).fit({ x: bad, y: [0, 0, 1, 1, 0, 1] })).toThrow(/NaN/)
    expect(() => kanRegressor({ epochs: 2 }).fit({ x, y: [0, Number.NaN, 1, 1, 0, 1] })).toThrow(/finite/)
  })
  it('two classes still give one probability column per class', () => {
    const fitted = mlpClassifier({ hidden: [3], epochs: 2 }).fit({ x, y: [3, 3, 7, 7, 3, 7] }, { key: key(0) })
    expect(fitted.classes).toEqual([3, 7])
    expect(fitted.predictProba?.([[0, 1]]).shape).toEqual([1, 2])
  })
})
