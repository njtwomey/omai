/**
 * The account a tree, forest or boosted ensemble gives of a query: hand-worked values, the parts against what each model
 * predicts, and the values against the Shapley values of the game played out coalition by coalition.
 */

import { describe, expect, it } from 'vitest'
import {
  extraTreesClassifier,
  extraTreesRegressor,
  gradientBoostingClassifier,
  gradientBoostingRegressor,
  histGradientBoostingClassifier,
  histGradientBoostingRegressor,
  randomForestClassifier,
  randomForestRegressor,
} from '../ensembles/index.ts'
import type { LearnData } from '../estimator/index.ts'
import { ensembleTreeShap, shapleyValues } from '../explain/shapley.ts'
import { key, normal, uniform } from '../random/index.ts'
import { add, arange, greater, mod, mul, sum, toArray, toFlat, where } from '../tensor/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor, extraTreeClassifier, hoeffdingTreeClassifier } from './index.ts'
import { treeContributions } from './shap.ts'
import { type FittedTree, leafOutputs, routesLeft, stumpTree, treeModel } from './tree.ts'

const x = toArray(normal(key(1), [60, 3])) as number[][]
const queries = toArray(normal(key(2), [7, 3])) as number[][]
const score = x.map(([a = 0, b = 0, c = 0]) => a + b * c)
const two: LearnData = { x, y: score.map((v) => (v > 0 ? 1 : 0)) }
const three: LearnData = { x, y: score.map((v) => (v > 0.7 ? 2 : v > -0.3 ? 1 : 0)) }
const one: LearnData = { x, y: score }
const on = { predict: { 'query/contributions': true, 'query/baseline': true } } as const

/** The contributions of each query summed over the features, on the baseline: `[queries]` or `[queries, outputs]`. */
function reached(observed: { readonly 'query/contributions': unknown; readonly 'query/baseline': unknown }): number[] {
  const contributions = observed['query/contributions'] as Parameters<typeof sum>[0]
  return toFlat(add(sum(contributions, 1), observed['query/baseline'] as Parameters<typeof sum>[0]))
}

const close = (actual: readonly number[], expected: readonly number[], digits = 9): void => {
  expect(actual.length).toBe(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] as number, digits)
}

describe('the account of a tree', () => {
  it('splits an AND of two features evenly between them', () => {
    const data = {
      x: [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
      ],
      y: [0, 0, 0, 1],
    }
    const fitted = decisionTreeRegressor().withObservables(on).fit(data)
    const { observed } = fitted.query([
      [1, 1],
      [0, 0],
    ])
    // Knowing one feature of (1, 1) lifts 1/4 to 1/2, knowing both gives 1; of (0, 0), either gives 0.
    close(toFlat(observed['query/contributions']), [0.375, 0.375, -0.125, -0.125], 12)
    close(toFlat(observed['query/baseline']), [0.25], 12)
  })

  it('gives a tree without a split nothing but its baseline', () => {
    const fitted = decisionTreeRegressor()
      .withObservables(on)
      .fit({ x: [[0], [1]], y: [3, 3] })
    const { observed } = fitted.query([[5]])
    expect(toArray(observed['query/contributions'])).toEqual([[0]])
    expect(toFlat(observed['query/baseline'])).toEqual([3])
  })

  it('sums to the prediction of a regressor and to the probabilities of a classifier', () => {
    const regressor = decisionTreeRegressor({ maxDepth: 4 }).withObservables(on).fit(one)
    close(reached(regressor.query(queries).observed), toFlat(regressor.predict(queries)))
    const classifiers = [
      decisionTreeClassifier().withObservables(on),
      extraTreeClassifier().withObservables(on),
      hoeffdingTreeClassifier({ gracePeriod: 5, delta: 0.3, passes: 5 }).withObservables(on),
    ]
    for (const data of [two, three])
      for (const model of classifiers) {
        const fitted = model.fit(data)
        const q = fitted.query(queries)
        close(reached(q.observed), toFlat(fitted.predictProba?.(queries) as Parameters<typeof toFlat>[0]))
      }
  })

  it('is the Shapley value of following the tree on the known features, with categories and missing values', () => {
    // A category-coded column, and values missing from the other two at random.
    const codes = toFlat(mod(arange(60), 4))
    const gaps = toArray(where(greater(uniform(key(3), [60, 3]), 0.85), Number.NaN, mul(x, 1))) as number[][]
    const rows = gaps.map(([, b = 0, c = 0], i) => [codes[i] as number, b, c])
    const target = rows.map(([a = 0, b = 0, c = 0]) => (a === 2 ? 2 : 0) + (Number.isNaN(b) ? 1 : b) + (c > 0 ? 1 : 0))
    for (const missing of ['direction', 'surrogate'] as const) {
      const fitted = decisionTreeRegressor({ maxDepth: 4, categorical: [0], missing })
        .withObservables(on)
        .fit({ x: rows, y: target })
      const tree = fitted.params as FittedTree
      expect(tree.categories.some((c) => c.length > 0)).toBe(true)
      expect(tree.surrogates?.some((s) => s.length > 0) ?? false).toBe(missing === 'surrogate')
      const asked = [rows[0], rows[1], [2, Number.NaN, 0.4], [1, 0.2, Number.NaN]] as number[][]
      const { observed } = fitted.query(asked)
      const values = toFlat(leafOutputs(tree, [...tree.left.keys()]))
      const expected = asked.flatMap((row) =>
        shapleyValues((known) => {
          const go = (node: number): number => {
            const l = tree.left[node] as number
            const r = tree.right[node] as number
            if (l < 0) return values[node] as number
            if (known[tree.feature[node] as number]) return go(routesLeft(tree, node, row, 0) ? l : r)
            const [wl = 0, wr = 0] = [tree.weightedNSamples[l], tree.weightedNSamples[r]]
            return (wl * go(l) + wr * go(r)) / (wl + wr)
          }
          return go(0)
        }, 3),
      )
      close(toFlat(observed['query/contributions']), expected)
      close(reached(observed), toFlat(fitted.predict(asked)))
    }
  })

  it('shares evenly between two children that no row reached', () => {
    const empty = { ...stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }), weightedNSamples: [0, 0, 0] }
    const account = treeContributions([empty], [[1]])
    expect(toArray(account.contributions)).toEqual([[0.5]])
    expect(toFlat(account.baseline)).toEqual([0.5])
  })
})

describe('the account of an ensemble of trees', () => {
  const few = { nEstimators: 5 }

  it('averages the accounts of a forest, which sum to what it predicts', () => {
    for (const make of [randomForestRegressor, extraTreesRegressor]) {
      const fitted = make(few).withObservables(on).fit(one)
      const { observed } = fitted.query(queries)
      close(reached(observed), toFlat(fitted.predict(queries)))
      const trees = (fitted.params as { readonly trees: readonly FittedTree[] }).trees
      const shap = ensembleTreeShap(
        trees.map((t) => treeModel(t)),
        queries,
      )
      close(toFlat(observed['query/contributions']), shap.values.flat())
      close(toFlat(observed['query/baseline']), [shap.baseValue])
    }
    for (const data of [two, three])
      for (const make of [randomForestClassifier, extraTreesClassifier]) {
        const fitted = make(few).withObservables(on).fit(data)
        const q = fitted.query(queries)
        close(reached(q.observed), toFlat(fitted.predictProba?.(queries) as Parameters<typeof toFlat>[0]))
      }
  })

  it('sums the stages of boosting onto its initial constant, giving the raw prediction', () => {
    const cases = [
      [gradientBoostingRegressor, one],
      [gradientBoostingClassifier, two],
      [gradientBoostingClassifier, three],
      [histGradientBoostingRegressor, one],
      [histGradientBoostingClassifier, two],
      [histGradientBoostingClassifier, three],
    ] as const
    for (const [make, data] of cases) {
      const fitted = make(few)
        .withObservables({ predict: { ...on.predict, 'query/score': true } })
        .fit(data)
      const { observed } = fitted.query(queries)
      close(reached(observed), toFlat(observed['query/score']))
    }
  })
})
