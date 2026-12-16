/** The changepoint detector and the filters, held to the channels they list (`testing/channels.ts`). */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { filtering } from '../dynamics/index.ts'
import { key } from '../random/index.ts'
import { completeOption } from '../space/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import * as timeseries from './index.ts'

const series = [0, 0.1, -0.1, 0, 0.1, 5, 5.2, 4.9, 5.1, 5]
const walk = filtering.simulateStateSpace(filtering.stateSpaceModels.make({ kind: 'random-walk' }), 8, key(1))
const observations = timeseries.stateSpaceData(walk.observations)
const unscented = completeOption(filtering.nonlinearFilters, { kind: 'unscented' })

const ROWS: readonly ChannelRow[] = [
  {
    name: 'bocpdDetector',
    make: () => timeseries.bocpdDetector,
    data: timeseries.changepointData(series),
    queries: [],
  },
  {
    name: 'nonlinearFilter',
    make: () => timeseries.nonlinearFilter.with({ filter: unscented }),
    data: observations,
    queries: [],
  },
  {
    name: 'particleFilter',
    make: () => timeseries.particleFilter.with({ particles: 20 }),
    data: observations,
    queries: [],
  },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = timeseries as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('timeseries').filter((name) => ROWS.some((r) => r.name === name))
  expect(ROWS.map((r) => r.name)).toEqual(estimators)
  expect(estimators.every((name) => made[name] !== undefined)).toBe(true)
})

describe('what the filters record', () => {
  it('is the moments of each observation, which are those of the parameters', () => {
    const fitted = timeseries.nonlinearFilter.withObservables({ fit: 'all' }).fit(observations, { key: key(3) })
    const means = fitted.observed['filter/mean'].values.flatMap((m) => toFlat(m))
    expect(means).toEqual(fitted.params.means.flat())
    expect(fitted.observed['filter/predicted-mean'].values).toHaveLength(8)
  })

  it('is the particle cloud of each observation, with its ancestry', () => {
    const fitted = timeseries.particleFilter
      .with({ particles: 20 })
      .withObservables({ fit: { 'pf/ess': true, 'pf/particles': true, 'pf/ancestors': true } })
      .fit(observations, { key: key(3) })
    expect(toFlat(fitted.observed['pf/ess'].values as unknown as Tensor)).toEqual([...fitted.params.ess])
    expect(fitted.observed['pf/particles'].values[0]?.shape).toEqual([20, 1])
    expect(fitted.observed['pf/ancestors'].values[0]?.dtype).toBe('int32')
  })
})
