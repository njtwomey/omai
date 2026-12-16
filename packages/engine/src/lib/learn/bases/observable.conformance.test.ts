/**
 * The estimators of learn and trees with typed observables, held to the channels they list (`testing/channels.ts`): one
 * row per model. A converted estimator with no row here fails the last test.
 */

import { expect, it } from 'vitest'
import { describeChannels } from '../../../testing/channels.ts'
import { indexedMethods } from '../../../testing/observables.ts'
import { key, normal } from '../../random/index.ts'
import { toArray } from '../../tensor/index.ts'
import * as trees from '../../trees/index.ts'
import * as learn from '../index.ts'

const x = toArray(normal(key(1), [30, 2])) as number[][]
const queries = toArray(normal(key(2), [5, 2])) as number[][]
const classes: learn.LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0.5 ? 2 : a > 0 ? 1 : 0)) }
const values: learn.LearnData = { x, y: x.map(([a = 0, b = 0]) => a - 2 * b) }

const ROWS = (
  [
    ['kNeighboursClassifier', () => learn.kNeighboursClassifier({ nNeighbors: 3 }), classes],
    ['kNeighboursRegressor', () => learn.kNeighboursRegressor({ nNeighbors: 3 }), values],
    ['radiusNeighboursClassifier', () => learn.radiusNeighboursClassifier({ radius: 3 }), classes],
    ['radiusNeighboursRegressor', () => learn.radiusNeighboursRegressor({ radius: 3 }), values],
    ['decisionTreeClassifier', () => trees.decisionTreeClassifier({ maxDepth: 3 }), classes],
    ['decisionTreeRegressor', () => trees.decisionTreeRegressor({ maxDepth: 3 }), values],
    ['extraTreeClassifier', () => trees.extraTreeClassifier({ maxDepth: 3 }), classes],
    ['extraTreeRegressor', () => trees.extraTreeRegressor({ maxDepth: 3 }), values],
  ] as const
).map(([name, make, data]) => ({ name, make, data, queries }))

describeChannels(ROWS)

it('has a row for every indexed estimator that has observables', () => {
  const converted = [
    [learn, indexedMethods('learn')],
    [trees, indexedMethods('trees')],
  ].flatMap(([exports, names]) =>
    (names as readonly string[]).filter((name) => {
      const factory = (exports as Readonly<Record<string, unknown>>)[name]
      if (typeof factory !== 'function') return false
      try {
        const made = (factory as () => unknown)()
        return typeof made === 'object' && made !== null && 'withObservables' in made
      } catch {
        // A factory that needs arguments: none of those has observables yet.
        return false
      }
    }),
  )
  expect(converted.sort()).toEqual(ROWS.map((row) => row.name).sort())
})
