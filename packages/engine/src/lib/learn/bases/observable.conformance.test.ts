/**
 * The estimators of learn with typed observables, held to the channels they list (`testing/channels.ts`): one row per
 * model. A converted estimator with no row here fails the last test. The trees and the folders of learn have
 * conformance tests of their own.
 */

import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../../testing/channels.ts'
import { leastSquares } from '../../../testing/learn.ts'
import { untyped } from '../../../testing/untyped-estimators.ts'
import { key, normal } from '../../random/index.ts'
import { type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { recorder, type Stepped } from '../../trace/index.ts'
import { decisionTreeClassifier } from '../../trees/index.ts'
import * as learn from '../index.ts'

const x = toArray(normal(key(1), [30, 2])) as number[][]
const queries = toArray(normal(key(2), [5, 2])) as number[][]
const classes: learn.LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0.5 ? 2 : a > 0 ? 1 : 0)) }
const values: learn.LearnData = { x, y: x.map(([a = 0, b = 0]) => a - 2 * b) }

/** Three features, for the wrappers that drop one or more. */
const wide = toArray(normal(key(3), [40, 3])) as number[][]
const wideQueries = toArray(normal(key(4), [5, 3])) as number[][]
const wideClasses: learn.LearnData = { x: wide, y: wide.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0)) }
const wideValues: learn.LearnData = { x: wide, y: wide.map(([a = 0, b = 0]) => 1 + 2 * a - b) }
const tree = decisionTreeClassifier({ maxDepth: 3 })

const row = (name: string, make: () => unknown, data: learn.LearnData, rest: Partial<ChannelRow> = {}): ChannelRow => ({
  name,
  make,
  data,
  queries,
  ...rest,
})

const ROWS: readonly ChannelRow[] = [
  row('kNeighboursClassifier', () => learn.kNeighboursClassifier({ nNeighbors: 3 }), classes),
  row('kNeighboursRegressor', () => learn.kNeighboursRegressor({ nNeighbors: 3 }), values),
  row('radiusNeighboursClassifier', () => learn.radiusNeighboursClassifier({ radius: 3 }), classes),
  row('radiusNeighboursRegressor', () => learn.radiusNeighboursRegressor({ radius: 3 }), values),
  row('rfe', () => learn.rfe({ estimator: tree, nFeaturesToSelect: 2 }), wideClasses, { queries: wideQueries }),
  row('rfecv', () => learn.rfecv({ estimator: leastSquares(), cv: 3 }), wideValues, { queries: wideQueries }),
  // A selector's query only keeps columns, so it has an answer and no channel behind it.
  row(
    'sequentialFeatureSelector',
    () => learn.sequentialFeatureSelector({ estimator: leastSquares(), cv: 3 }),
    wideValues,
    { queries: wideQueries, answers: {} },
  ),
]

describeChannels(ROWS)

it('has a row for every indexed estimator that has observables', () => {
  const index = JSON.parse(readFileSync(new URL('../../../../index/index.json', import.meta.url), 'utf8')) as {
    readonly entries: readonly { readonly kind: string; readonly name: string; readonly folder: string }[]
  }
  // The estimators of the root of learn and of its bases that are off the ratchet.
  const converted = index.entries
    .filter((e) => e.kind === 'estimator' && e.folder === 'learn' && !untyped.includes(`learn/${e.name}`))
    .map((e) => e.name)
  expect(converted.sort()).toEqual(ROWS.map((r) => r.name).sort())
})

describe('the feature selection wrappers', () => {
  it('ask the final model about the columns it was fitted on', () => {
    const fitted = learn
      .rfe({ estimator: tree, nFeaturesToSelect: 2 })
      .withObservables({ fit: 'all', predict: 'all' })
      .fit(wideClasses)
    const q = fitted.query(wideQueries)
    const columns = fitted.params.estimatorSupport as boolean[]
    const selected = q.observed['query/selected'] as { readonly values: Tensor }
    expect(toArray(selected.values)).toEqual(wideQueries.map((r) => r.filter((_, j) => columns[j])))
    const dropped = fitted.observed['rfe/dropped'] as Stepped<Tensor>
    expect(toFlat(dropped.values).reduce((a, b) => a + b, 0)).toBe(1)
  })

  it('report the score of each step of a sequential search, as a tracer is told', () => {
    const model = learn.sequentialFeatureSelector({ estimator: leastSquares(), nFeaturesToSelect: 2, cv: 3 })
    const fitted = model.withObservables({ fit: 'all' }).fit(wideValues)
    const tracer = recorder()
    model.fit(wideValues, { tracer })
    // The folds' own runs are traced too, each under its run.
    const traced = tracer.events.flatMap((e) =>
      e.type === 'metric' && e.name === 'score' && !e.runId.includes('/') ? [e.value] : [],
    )
    expect(toFlat((fitted.observed['score'] as Stepped<Tensor>).values)).toEqual(traced)
    expect(fitted.query(wideQueries).transformed.shape).toEqual([5, 2])
  })
})
