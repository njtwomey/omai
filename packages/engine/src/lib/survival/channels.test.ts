/** Cox regression and the random survival forest, held to the channels they list (`testing/channels.ts`). */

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
    name: 'coxRegression',
    make: () => survival.coxRegression(),
    data,
    queries,
    answers: { predicted: 'predict', hazardRatio: 'hazardRatio' },
  },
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

/** The tensor of each step of a channel, as nested arrays. */
const stepsOf = (values: unknown): unknown[] => (values as Tensor[]).map((v) => toArray(v))

describe('what Cox regression records', () => {
  const late = { ...data, entry: data.time.map((t, i) => (i % 3 === 0 ? t / 2 : 0)) }
  const fitted = survival.coxRegression().withObservables({ fit: 'all' }).fit(late)

  it('is one value per solver step, ending at the numbers of the one-call fit', () => {
    const fit = survival.coxPh(survival.coxData(late.time, late.event, late.x, { entry: late.entry }))
    const coefficients = stepsOf(fitted.observed['solver/coefficients'].values) as number[][]
    expect(coefficients.length).toBeGreaterThan(2)
    for (const [j, v] of fit.beta.entries()) expect(coefficients.at(-1)?.[j]).toBeCloseTo(v, 8)
    const baseline = stepsOf(fitted.observed['solver/baseline'].values) as number[][]
    expect(baseline.at(-1)).toEqual([...(fit.baseline[0]?.cumulativeHazard ?? [])])
    const likelihood = toFlat(fitted.observed['solver/logLikelihood'].values as unknown as Tensor)
    expect(likelihood.at(-1)).toBeCloseTo(fit.logLikelihood, 10)
    const residuals = stepsOf(fitted.observed['solver/martingale'].values) as number[][]
    expect(residuals.at(-1)?.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 8)
  })

  it('has the score equal to the sum of the failures’ covariates less their risk-set means', () => {
    const means = stepsOf(fitted.observed['solver/riskMeans'].values) as number[][][]
    const score = stepsOf(fitted.observed['solver/score'].values) as number[][]
    // No tied times in these data, so Efron's risk sets are the plain ones.
    const events = late.time.map((t, i) => [t, i] as const).filter(([, i]) => late.event[i] === 1)
    events.sort(([a], [b]) => a - b)
    for (const step of [0, means.length - 1])
      for (const j of [0, 1]) {
        const total = events.reduce(
          (sum, [, i], g) => sum + (x[i]?.[j] as number) - (means[step]?.[g]?.[j] as number),
          0,
        )
        expect(score[step]?.[j]).toBeCloseTo(total, 8)
      }
  })

  it('steps in a session and comes back the same from its parameters', () => {
    const session = survival.coxRegression().session(late)
    session.advance({ steps: 1 })
    expect(session.t).toBe(1)
    expect(session.fittedAt(session.t).params.converged).toBe(false)
    const whole = survival.coxRegression().fit(late)
    const revived = survival.coxRegression().revive(JSON.parse(JSON.stringify(whole.params)))
    expect(toArray(revived.survival(queries, [0.5, 1]))).toEqual(toArray(whole.survival(queries, [0.5, 1])))
    expect(whole.score(late as never)).toBeCloseTo(whole.params.concordance, 12)
  })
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
