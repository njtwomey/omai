/** The random survival forest, held to the channels it lists (`testing/channels.ts`). */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as survival from './index.ts'

const x = toArray(normal(key(1), [30, 2])) as number[][]
const data = { x, time: x.map(([a], i) => Math.exp(-(a as number)) + i / 100), event: x.map((_, i) => (i % 4 ? 1 : 0)) }
const queries = toArray(normal(key(2), [5, 2])) as number[][]

const ROWS: readonly ChannelRow[] = [
  {
    name: 'randomSurvivalForest',
    make: () => survival.randomSurvivalForest({ trees: 4 }),
    data,
    queries,
    answers: { mortality: 'mortality', survival: 'survival', cumulativeHazard: 'cumulativeHazard' },
  },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = survival as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('survival').filter((name) => ROWS.some((r) => r.name === name))
  expect(ROWS.map((r) => r.name)).toEqual(estimators)
  expect(estimators.every((name) => made[name] !== undefined)).toBe(true)
})

describe('what the forest records', () => {
  const fitted = survival
    .randomSurvivalForest({ trees: 4 })
    .withObservables({ fit: 'all', predict: 'all' })
    .fit(data, { key: key(3) })

  it('is one value per tree while growing', () => {
    expect(toFlat(fitted.observed['forest/trees'].values as unknown as Tensor)).toEqual([1, 2, 3, 4])
    const leaves = fitted.trees.map((t) => t.feature.filter((f) => f < 0).length)
    expect(toFlat(fitted.observed['forest/leaves'].values as unknown as Tensor)).toEqual(leaves)
  })

  it('is what each tree says of a query, whose mean is the forest’s mortality', () => {
    const q = fitted.query(queries)
    const members = toArray(q.observed['query/members'] as Tensor) as number[][]
    const mean = members.map((m) => m.reduce((a, v) => a + v, 0) / m.length)
    for (const [i, v] of toFlat(q.mortality).entries()) expect(mean[i]).toBeCloseTo(v, 10)
  })

  it('comes back the same from its parameters', () => {
    const revived = survival.randomSurvivalForest().revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.mortality(queries))).toEqual(toFlat(fitted.mortality(queries)))
  })
})
