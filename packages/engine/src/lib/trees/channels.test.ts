/**
 * Every tree estimator, held to the channels it lists (`testing/channels.ts`): one row per model, and what each family's
 * query channels must say about its answers.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import type { LearnData } from '../estimator/index.ts'
import { key, normal } from '../random/index.ts'
import { arange, greater, mod, mul, reshape, stack, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as trees from './index.ts'

const x = toArray(normal(key(1), [30, 3])) as number[][]
const queries = toArray(normal(key(2), [5, 3])) as number[][]
const labels = x.map((r) => ((r[0] as number) + (r[1] as number) > 0 ? 1 : 0))
const two: LearnData = { x, y: labels }
const one: LearnData = { x, y: x.map((r) => 2 * (r[0] as number) - (r[1] as number)) }
// Two category-coded columns, for the multiway growers: class 1 is category 2 of the first.
const codes = stack([mod(arange(30), 3), mod(mul(arange(30), 7), 4)], 1)
const categories: LearnData = { x: toArray(codes) as number[][], y: toFlat(greater(mod(arange(30), 3), 1)) }
const categoryQueries = toArray(mod(reshape(arange(10), [5, 2]), 3)) as number[][]

const row = (name: string, make: () => unknown, data: LearnData, more: Partial<ChannelRow> = {}): ChannelRow => ({
  name,
  make,
  data,
  queries,
  ...more,
})

// The contributions add up to the answer from a baseline that is a channel, not a fitted parameter: `shap.test.ts`.
const leaf = { same: { apply: 'query/leaf' }, sums: [] }
const soft = { same: { gates: 'query/gates', reach: 'query/reach' } }

const ROWS: readonly ChannelRow[] = [
  row('classicTreeClassifier', () => trees.classicTreeClassifier({ mode: 'c45' }), two, leaf),
  row('classicTreeClassifier', () => trees.classicTreeClassifier({ mode: 'chaid', categorical: [0, 1] }), categories, {
    ...leaf,
    queries: categoryQueries,
  }),
  row('decisionTreeClassifier', () => trees.decisionTreeClassifier({ maxDepth: 3 }), two, leaf),
  row('decisionTreeRegressor', () => trees.decisionTreeRegressor({ maxDepth: 3 }), one, leaf),
  row(
    'decisionTreeClassifier',
    () => trees.decisionTreeClassifier({ maxDepth: 3, monotonic: [1, 1, 0], interactions: [[0, 1]] }),
    two,
    leaf,
  ),
  row('extraTreeClassifier', () => trees.extraTreeClassifier({ maxDepth: 3 }), two, leaf),
  row('extraTreeRegressor', () => trees.extraTreeRegressor({ maxDepth: 3 }), one, leaf),
  row(
    'hoeffdingTreeClassifier',
    () => trees.hoeffdingTreeClassifier({ gracePeriod: 5, delta: 0.3, passes: 5 }),
    two,
    leaf,
  ),
  row('obliqueTreeClassifier', () => trees.obliqueTreeClassifier(), two, leaf),
  row('obliqueTreeRegressor', () => trees.obliqueTreeRegressor(), one, leaf),
  row('softTreeClassifier', () => trees.softTreeClassifier({ maxIterations: 5 }), two, soft),
  row('softTreeRegressor', () => trees.softTreeRegressor({ maxIterations: 5 }), one, soft),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = trees as unknown as Readonly<Record<string, unknown>>
  // `treeSampler` is an algorithm that no estimator wraps.
  const estimators = indexedMethods('trees').filter(
    (name) => made[name] !== undefined && !name.endsWith('Algorithm') && name !== 'treeSampler',
  )
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what lies behind a leaf', () => {
  it('gives the groups CHAID formed, as offsets into their codes', () => {
    const fitted = trees
      .classicTreeClassifier({ mode: 'chaid', categorical: [0, 1] })
      .withObservables({ fit: { 'tree/merge': true } })
      .fit(categories)
    const [first] = fitted.observed['tree/merge'].values
    expect([first?.offsets, first?.categories].map((t) => toFlat(t as Tensor))).toEqual([
      [0, 2, 3],
      [0, 1, 2],
    ])
  })

  it('walks a hyperplane to the side its margin says', () => {
    const fitted = trees.obliqueTreeClassifier().withObservables({ predict: 'all' }).fit(two)
    const path = fitted.query(queries).observed['query/path']
    expect(toFlat(path.goesLeft)).toEqual(toFlat(path.margin).map((m) => Number(m <= 0)))
    expect(toFlat(path.offsets).at(-1)).toBe(toFlat(path.node).length)
  })

  it('reaches every leaf of a soft tree with probabilities that sum to one', () => {
    const fitted = trees.softTreeClassifier({ maxIterations: 5 }).withObservables({ predict: 'all' }).fit(two)
    const reach = toArray(fitted.query(queries).observed['query/reach']) as number[][]
    for (const r of reach) expect(r.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 12)
    // A temperature given to a query reaches its gates.
    const sharp = fitted.query(queries, 1e-9).observed['query/gates']
    for (const v of toFlat(sharp)) expect(Math.min(v, 1 - v)).toBeLessThan(1e-6)
  })
})
