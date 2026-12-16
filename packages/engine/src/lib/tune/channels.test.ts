/** Every search estimator, held to the channels it lists (`testing/channels.ts`): one row per search. */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/index.ts'
import * as tune from './index.ts'

const x = toArray(normal(key(1), [40, 2])) as number[][]
const queries = toArray(normal(key(2), [5, 2])) as number[][]
const y = x.map(([a, b]) => Math.sin(a as number) + 0.5 * (b as number))
const labels = x.map(([a, b]) => ((a as number) + (b as number) > 0 ? 1 : 0))
const depths = { maxDepth: [1, 2, 3] }

const ROWS: readonly ChannelRow[] = [
  {
    name: 'gridSearchCv',
    make: () => tune.gridSearchCv(decisionTreeClassifier(), depths, { cv: 3 }),
    data: { x, y: labels },
    queries,
  },
  {
    name: 'halvingGridSearchCv',
    make: () => tune.halvingGridSearchCv(decisionTreeClassifier(), depths, { cv: 2, minResources: 10 }),
    data: { x, y: labels },
    queries,
  },
  {
    name: 'halvingRandomSearchCv',
    make: () => tune.halvingRandomSearchCv(decisionTreeRegressor(), depths, { cv: 2, minResources: 10 }),
    data: { x, y },
    queries,
  },
  {
    name: 'randomizedSearchCv',
    make: () => tune.randomizedSearchCv(decisionTreeRegressor(), depths, { cv: 2, nIter: 4 }),
    data: { x, y },
    queries,
  },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = tune as unknown as Readonly<Record<string, unknown>>
  const searches = indexedMethods('tune').filter((name) => name.endsWith('SearchCv') && made[name] !== undefined)
  expect(ROWS.map((r) => r.name)).toEqual(searches)
})

describe('what a search records', () => {
  const data = { x, y: labels }

  it('is a step for each candidate, with the scores of its cvResults', () => {
    const search = tune.halvingGridSearchCv(decisionTreeClassifier(), depths, { cv: 2, minResources: 10 })
    const fitted = search.withObservables({ fit: 'all', predict: 'all' }).fit(data, { key: key(3) })
    const { cvResults, bestIndex, nResources } = fitted
    const score = fitted.observed['search/score']
    expect(toFlat(score.values as unknown as Tensor)).toEqual([...cvResults.meanTestScore])
    expect(toFlat(fitted.observed['search/std'].values as unknown as Tensor)).toEqual([...cvResults.stdTestScore])
    expect(toFlat(fitted.observed['search/resource'].values as unknown as Tensor)).toEqual([
      ...(cvResults.nResources ?? []),
    ])
    expect(nResources?.length).toBeGreaterThan(1)
    expect(fitted.query(queries).observed['query/candidate']).toBe(bestIndex)
  })

  it('leaves the answers off a search that does not refit', () => {
    const search = tune.gridSearchCv(decisionTreeClassifier(), depths, { cv: 2, refit: false })
    const fitted = search.withObservables({ predict: 'all' }).fit(data, { key: key(3) })
    const q = fitted.query(queries)
    expect(Object.keys(q).sort()).toEqual(['observed', 'run'])
    expect(q.observed['query/candidate']).toBe(fitted.bestIndex)
  })
})
