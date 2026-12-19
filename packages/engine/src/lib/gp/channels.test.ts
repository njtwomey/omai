/** Every Gaussian-process model, held to the channels it lists (`testing/channels.ts`): one row per model. */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as gp from './index.ts'

const x = toArray(normal(key(1), [20, 2])) as number[][]
const queries = toArray(normal(key(2), [5, 2])) as number[][]
const y = x.map(([a, b]) => Math.sin(a as number) + 0.5 * (b as number))
const labels = x.map(([a, b]) => ((a as number) + (b as number) > 0 ? 1 : 0))

const fromMean: readonly Sum[] = [
  { contributions: 'query/contributions', score: 'predicted', intercept: (p) => p['yMean'] as number },
]
const fromIntercept: readonly Sum[] = [
  { contributions: 'query/contributions', score: 'predicted', intercept: (p) => p['intercept'] as number },
]

const ROWS: readonly ChannelRow[] = [
  {
    name: 'gpClassifier',
    make: () => gp.gpClassifier({ maxIterations: 4 }),
    data: { x, y: labels },
    queries,
    same: { decisionFunction: 'query/score' },
  },
  {
    name: 'gpRegression',
    make: () => gp.gpRegression({ alpha: 1e-2, maxIterations: 4 }),
    data: { x, y },
    queries,
    sums: fromMean,
  },
  { name: 'heteroscedasticGp', make: () => gp.heteroscedasticGp({ maxIterations: 4 }), data: { x, y }, queries },
  {
    name: 'multiFidelityGp',
    make: () => gp.multiFidelityGp({ low: { x, y }, restarts: 0, maxIterations: 4 }),
    data: { x, y },
    queries,
  },
  {
    name: 'relevanceVectorMachine',
    make: () => gp.relevanceVectorMachine(),
    data: { x, y },
    queries,
    sums: fromIntercept,
  },
  { name: 'sparseGp', make: () => gp.sparseGp({ inducing: 4, maxIterations: 4 }), data: { x, y }, queries },
  { name: 'svgp', make: () => gp.svgp({ inducing: 4, maxIterations: 6, batch: 0 }), data: { x, y }, queries },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = gp as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('gp').filter((name) => made[name] !== undefined && !name.endsWith('Algorithm'))
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what lies behind a Gaussian-process prediction', () => {
  it('has the spread that predictWithStd gives', () => {
    const data = { x, y }
    const fits = [
      gp.gpRegression({ alpha: 1e-2, maxIterations: 4 }).withObservables({ predict: 'all' }).fit(data),
      gp.sparseGp({ inducing: 4, maxIterations: 4 }).withObservables({ predict: 'all' }).fit(data),
      gp.relevanceVectorMachine().withObservables({ predict: 'all' }).fit(data),
    ]
    for (const fitted of fits) {
      const q = fitted.query(queries)
      const { mean, std } = fitted.predictWithStd(queries)
      expect(toFlat(q.predicted)).toEqual(toFlat(mean))
      expect(toFlat(q.observed['query/std'] as Tensor)).toEqual(toFlat(std))
    }
  })

  it('has the latent function of the variational model', () => {
    const fitted = gp
      .svgp({ inducing: 4, maxIterations: 6, batch: 0 })
      .withObservables({ predict: 'all' })
      .fit({ x, y })
    const q = fitted.query(queries)
    const latent = fitted.latent(queries)
    expect(toFlat(q.observed['query/score'] as Tensor)).toEqual(toFlat(latent.mean))
    expect(toFlat(q.observed['query/variance'] as Tensor)).toEqual(toFlat(latent.variance))
  })

  it('records a fit only when the channels are on, under the names it always had', () => {
    const model = gp.gpRegression({ alpha: 1e-2, maxIterations: 4 })
    const on = model.withObservables({ fit: { 'gp/logMarginalLikelihood': true, 'gp/hyper': true } }).fit({ x, y })
    const lml = on.observed['gp/logMarginalLikelihood']
    expect(toFlat(lml.values).at(-1)).toBeCloseTo(on.logMarginalLikelihood, 12)
    expect(on.observed['gp/hyper'].steps.shape).toEqual(lml.steps.shape)
    expect(model.fit({ x, y }).run.events.map((e) => e.type)).toEqual(['run', 'end'])
  })
})

describe('which quantity each spread is', () => {
  // Far from every training row the kernel says nothing: what is left of a spread is the prior and the noise.
  const far = [[1e3, 1e3]]
  const spread = (value: unknown): number => toFlat(value as Tensor)[0] as number

  it('is of the latent function for Gaussian-process regression: the noise is not in it', () => {
    const fitted = gp
      .gpRegression({ alpha: 0.5, optimise: false })
      .withObservables({ predict: { 'query/std': true } })
      .fit({ x, y })
    // The default kernel has unit variance, so this is 1: with the noise of 0.5 it would be sqrt(1.5).
    expect(spread(fitted.query(far).observed['query/std'])).toBeCloseTo(1, 12)
  })

  it('is of a new observation for the relevance vector machine: the noise is in it', () => {
    const fitted = gp
      .relevanceVectorMachine()
      .withObservables({ predict: { 'query/std': true } })
      .fit({ x, y })
    expect(spread(fitted.query(far).observed['query/std'])).toBeGreaterThanOrEqual(1 / Math.sqrt(fitted.params.noise))
  })
})
