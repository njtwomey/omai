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

const ROWS: readonly ChannelRow[] = [
  {
    name: 'additiveClassifier',
    make: () => additive.additiveClassifier.with(small),
    data: { x, y: labels },
    queries,
    sums: [],
  },
  {
    name: 'additiveDistribution',
    make: () => additive.additiveDistribution.with(small),
    data: { x, y },
    queries,
    sums: [],
  },
  { name: 'additiveRegressor', make: () => additive.additiveRegressor.with(small), data: { x, y }, queries, sums: [] },
  {
    name: 'gam',
    make: () => additive.gam.with({ terms }),
    data: { x, y },
    queries,
    same: { linearPredictor: 'query/score', predictTerms: 'query/contributions', standardErrors: 'query/std' },
    sums: fromIntercept,
  },
  {
    name: 'gamClassifier',
    make: () => additive.gamClassifier.with({ terms }),
    data: { x, y: labels },
    queries,
    same: { decisionFunction: 'query/score' },
    sums: fromIntercept,
  },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = additive as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('gam').filter(
    (name) => typeof (made[name] as { readonly fit?: unknown } | undefined)?.fit === 'function',
  )
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what a training of an additive network records', () => {
  const data = { x, y }
  const model = additive.additiveRegressor.with({ ...small, epochs: 4, batchSize: 8 })

  it('is nothing unless switched on, so the training curves come with the channels', () => {
    const off = model.fit(data, { key: key(3) })
    expect(off.observed).toEqual({})
    expect(off.exposition.map((r) => r.kind)).not.toContain('curves')
    const on = model
      .withObservables({ fit: { 'train/loss': true, 'eval/loss': true, 'eval/rmse': true } })
      .fit(data, { key: key(3) })
    expect(on.exposition.map((r) => r.kind)).toContain('curves')
    expect(on.observed['train/loss'].steps.shape).toEqual(on.observed['eval/loss'].steps.shape)
    expect(toFlat(on.query(queries).predicted)).toEqual(toFlat(off.query(queries).predicted))
  })

  it('declares a validation path without validation rows only when it is switched on', () => {
    const plain = additive.additiveRegressor.with({ ...small, validationFraction: 0 })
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
    const fitted = additive.additiveDistribution
      .with(small)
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
