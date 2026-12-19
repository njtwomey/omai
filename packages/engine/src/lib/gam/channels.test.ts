/** Every additive model, held to the channels it lists (`testing/channels.ts`): one row per model. */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as additive from './index.ts'

const x = toArray(normal(key(1), [30, 2])) as number[][]
const queries = toArray(normal(key(2), [5, 2])) as number[][]
const y = x.map(([a, b]) => Math.sin(a as number) + 0.5 * (b as number))
const labels = x.map(([a, b]) => ((a as number) + (b as number) > 0 ? 1 : 0))
const terms = [additive.s(0, { k: 5 }), additive.s(1, { k: 5 })]

/** The intercept of a penalised model is its first coefficient. */
const fromIntercept: readonly Sum[] = [
  {
    contributions: 'query/contributions',
    score: 'query/score',
    intercept: (p) => (p['coef'] as readonly number[])[0] as number,
  },
]

const small = { epochs: 3, interiorKnots: 3, validationFraction: 0.2 }

/** What a training of a network records with nothing switched on: the losses, and the metric of its kind. */
const curves = ['train/loss', 'eval/loss']

const ROWS: readonly ChannelRow[] = [
  {
    name: 'additiveClassifier',
    make: () => additive.additiveClassifier(small),
    data: { x, y: labels },
    queries,
    sums: [],
    defaults: [...curves, 'eval/accuracy'],
  },
  {
    name: 'additiveDistribution',
    make: () => additive.additiveDistribution(small),
    data: { x, y },
    queries,
    sums: [],
    defaults: curves,
  },
  {
    name: 'additiveRegressor',
    make: () => additive.additiveRegressor(small),
    data: { x, y },
    queries,
    sums: [],
    defaults: [...curves, 'eval/rmse'],
  },
  {
    name: 'expectileGam',
    make: () => additive.expectileGam({ terms, tau: 0.8 }),
    data: { x, y },
    queries,
    sums: [],
  },
  {
    name: 'gam',
    make: () => additive.gam({ terms }),
    data: { x, y },
    queries,
    same: { linearPredictor: 'query/score', predictTerms: 'query/contributions', standardErrors: 'query/std' },
    sums: fromIntercept,
  },
  {
    name: 'gamClassifier',
    make: () => additive.gamClassifier({ terms }),
    data: { x, y: labels },
    queries,
    same: { decisionFunction: 'query/score' },
    sums: fromIntercept,
  },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = additive as unknown as Readonly<Record<string, unknown>>
  // `posteriorSampler` is an algorithm over a fitted gam's posterior, not an estimator.
  const estimators = indexedMethods('gam').filter(
    (name) => made[name] !== undefined && !name.endsWith('Algorithm') && name !== 'posteriorSampler',
  )
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what a training of an additive network records', () => {
  const data = { x, y }
  const model = additive.additiveRegressor({ ...small, epochs: 4, batchSize: 8 })

  const metricsOn = (run: { readonly events: readonly { readonly type: string }[] }): string[] => [
    ...new Set(run.events.flatMap((e) => (e.type === 'metric' ? [(e as { readonly name?: string }).name ?? ''] : []))),
  ]
  const curvesIn = (fitted: { readonly exposition: readonly { readonly kind: string }[] }): unknown =>
    fitted.exposition.find((r) => r.kind === 'curves')

  it('is its training curves with nothing switched on, and nothing is observed', () => {
    const off = model.fit(data, { key: key(3) })
    expect(off.observed).toEqual({})
    expect(metricsOn(off.run)).toEqual(['train/loss', 'eval/loss', 'eval/rmse'])
    expect(curvesIn(off)).toBeDefined()
    expect(off.exposition.map((r) => r.kind)).toEqual(['dependence', 'curves'])
    // `explain: false` asks for no records, and records nothing.
    const bare = model.fit(data, { key: key(3), explain: false })
    expect([metricsOn(bare.run), bare.exposition]).toEqual([[], []])
  })

  it('adds what is switched on to the curves, which stay as they were', () => {
    const off = model.fit(data, { key: key(3) })
    const on = model.withObservables({ fit: { 'train/gradNorm': true } }).fit(data, { key: key(3) })
    expect(metricsOn(on.run)).toEqual(['train/loss', 'train/gradNorm', 'eval/loss', 'eval/rmse'])
    expect(curvesIn(on)).toEqual(curvesIn(off))
    expect(Object.keys(on.observed)).toEqual(['train/gradNorm'])
    expect(toFlat(on.query(queries).predicted)).toEqual(toFlat(off.query(queries).predicted))
    const bare = model.withObservables({ fit: { 'train/gradNorm': true } }).fit(data, { key: key(3), explain: false })
    expect(metricsOn(bare.run)).toEqual(['train/gradNorm'])
  })

  it('declares a validation path without validation rows only when it is switched on', () => {
    const plain = additive.additiveRegressor({ ...small, validationFraction: 0 })
    const declared = (fitted: ReturnType<typeof plain.fit>): string[] => {
      const head = fitted.run.events.find((e) => e.type === 'run') as { channels?: { metrics?: object } } | undefined
      return Object.keys(head?.channels?.metrics ?? {}).filter((k) => k.startsWith('eval/'))
    }
    const on = plain.withObservables({ fit: { 'train/loss': true } }).fit(data, { key: key(3) })
    expect(declared(on)).toEqual([])
    const asked = plain.withObservables({ fit: { 'eval/loss': true } }).fit(data, { key: key(3) })
    expect(declared(asked as unknown as ReturnType<typeof plain.fit>)).toEqual(['eval/loss'])
    expect(toFlat(asked.observed['eval/loss'].values)).toEqual([])
  })

  it('answers with the terms and the parameters the verbs give', () => {
    const fitted = additive
      .additiveDistribution(small)
      .withObservables({ predict: 'all' })
      .fit(data, { key: key(3) })
    const q = fitted.query(queries)
    expect(toFlat(q.observed['query/contributions'] as Tensor)).toEqual(toFlat(fitted.predictTerms(queries)))
    expect(toFlat(q.observed['query/score'] as Tensor)).toEqual(toFlat(fitted.linearPredictor(queries)))
    const verbs = fitted as unknown as { predictParameters(x: number[][]): Tensor }
    const parameters = verbs.predictParameters(queries)
    expect(toFlat(q.observed['query/parameters'] as Tensor)).toEqual(toFlat(parameters))
  })
})
