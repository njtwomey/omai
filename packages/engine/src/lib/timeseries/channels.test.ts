/** The changepoint detector and the filters, held to the channels they list (`testing/channels.ts`). */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { filtering } from '../dynamics/index.ts'
import { key } from '../random/index.ts'
import { completeOption } from '../space/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { type Contract, contractSchema, type TraceEvent, validateAgainstSchema } from '../trace/index.ts'
import * as timeseries from './index.ts'

const series = [0, 0.1, -0.1, 0, 0.1, 5, 5.2, 4.9, 5.1, 5]
const shapes = [
  [0, 3, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 2, 2, 2, 2, 2],
  [0, 0, 0, 0, 3, 0, 0, 0],
  [0, 0, 0, 0, 0, 2, 2, 2],
]
const walk = filtering.simulateStateSpace(filtering.stateSpaceModels.make({ kind: 'random-walk' }), 8, key(1))
const observations = timeseries.stateSpaceData(walk.observations)
const unscented = completeOption(filtering.nonlinearFilters, { kind: 'unscented' })

const ROWS: readonly ChannelRow[] = [
  {
    name: 'arimaForecaster',
    make: () => timeseries.arimaForecaster({ order: [1, 0, 0] }),
    data: { x: series },
    queries: [],
  },
  {
    name: 'autoArimaForecaster',
    make: () => timeseries.autoArimaForecaster({ maxP: 1, maxQ: 1 }),
    data: { x: series },
    queries: [],
  },
  {
    name: 'autoEtsForecaster',
    make: () => timeseries.autoEtsForecaster(),
    data: { x: series },
    queries: [],
  },
  {
    name: 'bocpdDetector',
    make: () => timeseries.bocpdDetector,
    data: timeseries.changepointData(series),
    queries: [],
  },
  {
    name: 'crostonForecaster',
    make: () => timeseries.crostonForecaster(),
    data: { x: series.map((v, i) => (i % 3 === 0 ? Math.abs(v) : 0)) },
    queries: [],
  },
  {
    name: 'decomposableForecaster',
    make: () => timeseries.decomposableForecaster({ changepoints: 3 }),
    data: { x: series },
    queries: [],
  },
  {
    name: 'dtwKMeans',
    make: () => timeseries.dtwKMeans({ nClusters: 2 }),
    data: { x: shapes },
    queries: shapes.slice(0, 2),
  },
  {
    name: 'dtwNeighboursClassifier',
    make: () => timeseries.dtwNeighboursClassifier(),
    data: { x: shapes, y: [0, 1, 0, 1] },
    queries: shapes.slice(0, 2),
  },
  {
    name: 'etsForecaster',
    make: () => timeseries.etsForecaster(),
    data: { x: series },
    queries: [],
  },
  {
    name: 'lagForecaster',
    make: () => timeseries.lagForecaster({ lags: [1, 2] }),
    data: { x: series },
    queries: [],
  },
  {
    name: 'markovSwitchingForecaster',
    make: () => timeseries.markovSwitchingForecaster({ order: 1 }),
    data: { x: series },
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
  {
    name: 'rocket',
    make: () => timeseries.rocket({ nKernels: 5 }),
    data: { x: shapes },
    queries: shapes.slice(0, 2),
  },
  {
    name: 'seasonalNaive',
    make: () => timeseries.seasonalNaive({ period: 2 }),
    data: { x: series },
    queries: [],
  },
  {
    name: 'structuralForecaster',
    make: () => timeseries.structuralForecaster(),
    data: { x: series },
    queries: [],
  },
  {
    name: 'thetaForecaster',
    make: () => timeseries.thetaForecaster(),
    data: { x: series },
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

/** The paths a contract declares that a tape of it does not hold, leaving out the channels of one configuration. */
function unwritten(session: {
  readonly contract: unknown
  run(): { readonly events: readonly TraceEvent[] }
}): string[] {
  const contract = session.contract as Readonly<Record<string, { readonly declared?: { readonly when?: string } }>>
  const schema = contractSchema(session.contract as Contract<unknown>)
  const { events } = session.run()
  const written = new Set(
    events.map((e) => (e.type === 'metric' || e.type === 'tensor' ? e.name : e.type === 'message' ? e.kind : '')),
  )
  const declared = [schema.metrics, schema.tensors, schema.messages].flatMap((part) => Object.keys(part))
  return [
    ...declared.filter((path) => !written.has(path) && contract[path]?.declared?.when === undefined),
    ...validateAgainstSchema(events, schema).filter((problem) => !problem.startsWith('undeclared ')),
  ]
}

describe('what the filters record', () => {
  const options = { key: key(3), logs: 'all' as const }
  const filters = ['extended', 'unscented', 'ensemble'].map((kind) =>
    timeseries.nonlinearFilter.with({ filter: completeOption(filtering.nonlinearFilters, { kind }) }),
  )
  const clouds = ['bootstrap', 'auxiliary'].map((kind) =>
    timeseries.particleFilter.with({
      particles: 20,
      proposal: completeOption(filtering.particleProposals, { kind }),
    }),
  )

  it('is written under every path it declares, when all are logged', () => {
    for (const estimator of [...filters, ...clouds]) {
      const session = estimator.session(observations, options)
      session.advance()
      expect(unwritten(session as never)).toEqual([])
    }
  })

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
