/**
 * P3-D4: the tree each step of an ensemble adds is on the tape when asked for (`ensemble/tree`, `boost/trees`), and
 * the quantile forest is a session over its forest.
 */

import { describe, expect, it } from 'vitest'
import type { LearnData } from '../estimator/index.ts'
import { kNeighboursRegressor } from '../learn/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { decisionTreeRegressor, fittedTreeRecord } from '../trees/index.ts'
import { baggingRegressor } from './bagging.ts'
import { randomForestClassifier } from './forest.ts'
import { quantileForest } from './forest-weights.ts'
import { gradientBoostingClassifier } from './gradient-boosting.ts'
import { histGradientBoostingRegressor } from './histogram-boosting.ts'

const x = toArray(normal(key(1), [40, 3])) as number[][]
const labels = x.map((r) => ((r[0] as number) > 0.5 ? 2 : (r[1] as number) > 0 ? 1 : 0))
const three: LearnData = { x, y: labels }
const one: LearnData = { x, y: x.map((r) => 2 * (r[0] as number) - (r[1] as number)) }

describe('the tree each step adds', () => {
  it('is the forest member of that step, and only when asked for', () => {
    const forest = randomForestClassifier({ nEstimators: 4, maxDepth: 3 })
    expect(forest.fit(three, { key: key(0) }).observed).toEqual({})
    const watched = forest.withObservables({ fit: { 'ensemble/tree': true } }).fit(three, { key: key(0) })
    const trees = watched.observed['ensemble/tree'].values
    expect(trees).toHaveLength(4)
    const last = watched.params.trees.at(-1)
    expect(last && trees.at(-1)).toEqual(
      last && fittedTreeRecord(last, { criterion: 'gini', features: ['x0', 'x1', 'x2'], classes: ['0', '1', '2'] }),
    )
  })

  it('is on the tape of bagging when the members are trees, and absent otherwise', () => {
    const asked = { fit: { 'ensemble/tree': true } } as const
    const trees = baggingRegressor({ estimator: decisionTreeRegressor({ maxDepth: 2 }), nEstimators: 3 })
      .withObservables(asked)
      .fit(one, { key: key(1) })
    expect(trees.observed['ensemble/tree'].values).toHaveLength(3)
    expect(trees.observed['ensemble/tree'].values[0]?.criterion).toBe('squared_error')
    const neighbours = baggingRegressor({ estimator: kNeighboursRegressor({ nNeighbors: 3 }), nEstimators: 3 })
      .withObservables(asked)
      .fit(one, { key: key(1) })
    expect(neighbours.observed['ensemble/tree']?.values ?? []).toHaveLength(0)
  })

  it('is one tree per class at each stage of a multiclass booster', () => {
    const watched = gradientBoostingClassifier({ nEstimators: 3, maxDepth: 2 })
      .withObservables({ fit: { 'boost/trees': true } })
      .fit(three, { key: key(2) })
    const stages = watched.observed['boost/trees'].values
    expect(stages.map((s) => s.length)).toEqual([3, 3, 3])
    expect(stages[0]?.[0]?.nodes[0]?.parent).toBeNull()
  })

  it('is on the tape of histogram boosting', () => {
    const watched = histGradientBoostingRegressor({ nEstimators: 2 })
      .withObservables({ fit: { 'boost/trees': true } })
      .fit(one, { key: key(3) })
    expect(watched.observed['boost/trees'].values.map((s) => s.length)).toEqual([1, 1])
  })
})

describe('quantileForest', () => {
  it('grows its forest one tree a step, and reads quantiles from the trees so far', () => {
    const estimator = quantileForest({ nEstimators: 5, minSamplesLeaf: 3 })
    const session = estimator.session(one, { key: key(4) })
    session.advance({ steps: 2 })
    expect(session.fittedAt(2).params.forest.trees).toHaveLength(2)
    const last = session.advance()
    expect(last.status).toBe('completed')
    const fitted = estimator.fit(one, { key: key(4) })
    const q = toFlat(session.fittedAt(5).predictQuantiles([[0, 0, 0]], [0.1, 0.9]))
    expect(q).toEqual(toFlat(fitted.predictQuantiles([[0, 0, 0]], [0.1, 0.9])))
    expect(q[0]).toBeLessThan(q[1] ?? 0)
  })
})
