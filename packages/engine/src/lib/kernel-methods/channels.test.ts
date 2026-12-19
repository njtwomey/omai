/**
 * Every kernel estimator, held to the channels it lists (`testing/channels.ts`): one row per model, with the sums that
 * what the kept rows (or features) add must satisfy.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import type { LearnData } from '../estimator/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray } from '../tensor/index.ts'
import * as kernel from './index.ts'

const x = toArray(normal(key(1), [20, 3])) as number[][]
const queries = toArray(normal(key(2), [5, 3])) as number[][]
const one: LearnData = { x, y: x.map(([a = 0, b = 0]) => 2 * a - b) }
const outputs: LearnData = { x, y: x.map(([a = 0, b = 0, c = 0]) => [2 * a - b, c + a]) }
const two: LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0)) }
const three: LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0.5 ? 2 : a > 0 ? 1 : 0)) }

/** What the rows kept add, with the model's intercept (none, a number or one per output), is the score. */
const support = (of: 'intercept' | 'yMean' | 'none' = 'intercept'): readonly Sum[] => [
  {
    contributions: 'query/support',
    score: 'query/score',
    intercept: (params) => (of === 'none' ? 0 : ((params[of] as number | number[] | undefined) ?? 0)),
  },
]

const row = (name: string, make: () => unknown, data: LearnData, more: Partial<ChannelRow> = {}): ChannelRow => ({
  name,
  make,
  data,
  queries,
  sums: support(),
  ...more,
})

const decision = { same: { decisionFunction: 'query/score' } }

const ROWS: readonly ChannelRow[] = [
  row('approximateKernelRidge', () => kernel.approximateKernelRidge({ nComponents: 6, fitIntercept: true }), outputs, {
    sums: [
      {
        contributions: 'query/contributions',
        score: 'query/score',
        intercept: (params) => params['intercept'] as number[],
      },
    ],
  }),
  row('importVectorMachine', () => kernel.importVectorMachine({ gamma: 0.5, nImport: 3 }), two, decision),
  row('kernelExpectileRegression', () => kernel.kernelExpectileRegression({ tau: 0.8 }), one),
  row('kernelLogisticRegression', () => kernel.kernelLogisticRegression({ gamma: 0.5 }), two, decision),
  row('kernelPassiveAggressive', () => kernel.kernelPassiveAggressive(), two, decision),
  row('kernelPerceptron', () => kernel.kernelPerceptron(), two, decision),
  row('kernelPlsRegression', () => kernel.kernelPlsRegression(), outputs, { sums: support('yMean') }),
  row('kernelRidge', () => kernel.kernelRidge(), outputs, { sums: support('none') }),
  row('kernelRidgeClassifier', () => kernel.kernelRidgeClassifier({ gamma: 0.3 }), three, decision),
  row('klms', () => kernel.klms(), one),
  row('krls', () => kernel.krls(), one),
  row('lssvm', () => kernel.lssvm({ gamma: 0.5 }), two, decision),
  row('norma', () => kernel.norma(), one),
  row('qklms', () => kernel.qklms(), one),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = kernel as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('kernel-methods').filter(
    (name) => made[name] !== undefined && !name.endsWith('Algorithm'),
  )
  expect(ROWS.map((r) => r.name).sort()).toEqual(estimators)
})

describe('what lies behind a kernel model’s answer', () => {
  it('has no row to show before an online model has seen one', () => {
    const live = kernel.klms().withObservables({ predict: 'all' }).session(one)
    const q = live.fittedAt(0).query(queries)
    expect(q.observed['query/kernel'].shape).toEqual([5, 0])
    expect(toArray(q.observed['query/score'])).toEqual([0, 0, 0, 0, 0])
  })

  it('shows the dictionary growing under a live session with the channels on', () => {
    const live = kernel
      .krls()
      .withObservables({ fit: { 'solver/dictionarySize': true } })
      .session(one)
    live.advance({ steps: 3 })
    expect(
      live
        .run()
        .events.filter((e) => e.type === 'metric')
        .map((e) => e.name),
    ).toEqual(Array.from({ length: 4 }, () => 'solver/dictionarySize'))
  })
})
