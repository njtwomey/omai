import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { decisionTreeClassifier } from '../trees/decision-tree.ts'
import { adaBoostClassifier, adaBoostRegressor } from './adaboost.ts'
import { baggingClassifier } from './bagging.ts'
import { explainableBoostingClassifier } from './cyclic.ts'
import { randomForestClassifier, randomForestRegressor } from './forest.ts'
import { gradientBoostingRegressor } from './gradient-boosting.ts'

const grid = Array.from({ length: 12 }, (_, i) => [i, (i * 7) % 5])

describe('impurity importances of the ensembles', () => {
  it('leave out the trees that are a single leaf and sum to one (scikit-learn)', () => {
    // One positive row in twelve: many bootstrap samples miss it and grow a single leaf.
    const y = grid.map((_, i) => (i === 3 ? 1 : 0))
    const f = randomForestClassifier({ nEstimators: 20 }).fit({ x: grid, y }, { key: key(0) })
    const leaves = f.params.trees.filter((t) => t.left[0] === -1).length
    expect(leaves).toBeGreaterThan(0)
    expect(f.featureImportances.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
  })

  it('are all zero for a forest of single leaves', () => {
    const f = randomForestRegressor({ nEstimators: 3 }).fit({ x: grid, y: grid.map(() => 4) }, { key: key(0) })
    expect(f.featureImportances).toEqual([0, 0])
  })

  it('of AdaBoost are the members weighted by their weights, when the members have them', () => {
    const y = grid.map(([a, b]) => ((a ?? 0) + 2 * (b ?? 0) > 9 ? 1 : 0))
    const f = adaBoostClassifier({
      estimator: decisionTreeClassifier({ maxDepth: 1, record: 0 }),
      nEstimators: 4,
      learningRate: 0.5,
    }).fit({ x: grid, y })
    const imp = f.featureImportances ?? []
    expect(imp).toHaveLength(2)
    expect(imp.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    const r = adaBoostRegressor({ nEstimators: 3 }).fit(
      { x: grid, y: grid.map(([a]) => (a ?? 0) ** 2) },
      { key: key(1) },
    )
    expect(r.featureImportances).toHaveLength(2)
  })
})

describe('averaging ensembles on one row', () => {
  it('fit as a single tree does, without a stages record', () => {
    for (const est of [randomForestClassifier({ nEstimators: 3 }), baggingClassifier({ nEstimators: 3 })]) {
      const f = est.fit({ x: [[1, 2]], y: [1] }, { key: key(0) })
      expect(toFlat(f.predict([[1, 2]]))).toEqual([1])
    }
  })
})

describe('the explainable boosting classifier', () => {
  it('refuses more than two classes and a single class', () => {
    expect(() => explainableBoostingClassifier().fit({ x: grid, y: grid.map((_, i) => i % 3) })).toThrow(
      /needs exactly two classes, got 3/,
    )
    expect(() => explainableBoostingClassifier().fit({ x: grid, y: grid.map(() => 1) })).toThrow(
      /needs exactly two classes, got 1/,
    )
  })
})

describe('early stopping in gradient boosting', () => {
  it('computes the initial prediction from the rows not held out', () => {
    const x = Array.from({ length: 40 }, (_, i) => [i / 40, ((i * 7) % 11) / 11])
    const y = x.map(([a], i) => 10 * (a ?? 0) + (i % 3))
    const est = gradientBoostingRegressor({ nEstimators: 4, nIterNoChange: 3, validationFraction: 0.5 })
    const s = est.session({ x, y }, { key: key(2) })
    const kept = y.filter((_, i) => s.state.held[i] !== 1)
    expect(kept.length).toBe(20)
    const mean = kept.reduce((a, b) => a + b, 0) / kept.length
    const all = y.reduce((a, b) => a + b, 0) / y.length
    expect(Math.abs(mean - all)).toBeGreaterThan(1e-6)
    s.advance({ steps: 4 })
    expect(s.fittedAt(s.t).params.init[0]).toBeCloseTo(mean, 12)
  })
})

describe('messages at the edges of the ensembles (P3-16)', () => {
  it('refuses infinite features under the ensemble name, not under its first member', () => {
    const x = [[1], [Number.POSITIVE_INFINITY], [2], [3]]
    expect(() => adaBoostClassifier().fit({ x, y: [0, 1, 0, 1] })).toThrow(
      'ada-boost-classifier: infinite value at row 1, column 0',
    )
  })
})
