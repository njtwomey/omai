/**
 * Every linear estimator, held to the channels it lists (`testing/channels.ts`): one row per model, with the verbs that a
 * predict channel answers and the sums its contributions must satisfy.
 */

import { expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import type { LearnData } from '../estimator/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray } from '../tensor/index.ts'
import * as linear from './index.ts'

const x = toArray(normal(key(1), [40, 3])) as number[][]
const noise = toArray(normal(key(4), [40])) as number[]
const queries = toArray(normal(key(2), [5, 3])) as number[][]
const [a, b, c] = [0, 1, 2].map((j) => x.map((row) => row[j] as number)) as [number[], number[], number[]]
const y = x.map((_, i) => 1 + 2 * (a[i] as number) - (b[i] as number) + 0.3 * (noise[i] as number))
const values: LearnData = { x, y }
const binary: LearnData = { x, y: y.map((v) => (v > 1 ? 1 : 0)) }
const three: LearnData = { x, y: y.map((v) => (v > 2 ? 2 : v > 0 ? 1 : 0)) }
const counts: LearnData = {
  x,
  y: a.map((v, i) => (i % 3 === 0 ? 0 : Math.max(0, Math.round(2 + v + (noise[i] as number))))),
}
const censored: LearnData = { x, y: y.map((v) => Math.max(v, 0)) }
const two: LearnData = { x, y: y.map((v, i) => [v, (c[i] as number) + 0.2 * (noise[i] as number)]) }
const tasks = { x, y, task: x.map((_, i) => i % 3) } as LearnData
const grouped: LearnData = {
  x: x.map((row, i) => [i % 5, ...row]),
  y: y.map((v, i) => v + ((i % 5) - 2) * 0.5),
}
const groupedQueries = queries.map((row, i) => [i % 6, ...row])

/** The contributions of a zero-inflated or hurdle model add up in both parts. */
const COUNT_SUMS: readonly Sum[] = [
  { contributions: 'query/contributions', score: 'query/score', intercept: (p) => p['intercept'] as number },
  {
    contributions: 'query/zero-contributions',
    score: 'query/zero-score',
    intercept: (p) => p['zeroIntercept'] as number,
  },
]

const COUNTS = { predictInflation: 'query/inflation', predictCount: 'query/count', predictZero: 'query/zero' }

const row = (name: string, make: () => unknown, data: LearnData, more: Partial<ChannelRow> = {}): ChannelRow => ({
  name,
  make,
  data,
  queries,
  ...more,
})

const decision = { same: { decisionFunction: 'query/score' } }

const ROWS: readonly ChannelRow[] = [
  row('adaptiveLasso', () => linear.adaptiveLasso({ alpha: 0.05 }), values),
  row('ardRegression', () => linear.ardRegression(), values, { same: { predictStd: 'query/std' } }),
  row('bayesianLogistic', () => linear.bayesianLogistic(), binary, decision),
  row('bayesianOnlineLinear', () => linear.bayesianOnlineLinear(), values, {
    sums: [
      {
        contributions: 'query/contributions',
        score: 'query/score',
        intercept: (p) => (p['mean'] as number[])[0] as number,
      },
    ],
  }),
  row('deming', () => linear.deming(), { x: a.map((v) => [v]), y }, { queries: queries.map((q) => [q[0] as number]) }),
  row('expectileRegressor', () => linear.expectileRegressor({ tau: 0.8 }), values),
  row('gls', () => linear.gls({ sigma: linear.ar1Covariance(40, 0.5) }), values),
  row('glsar', () => linear.glsar({ order: 1, maxIterations: 4 }), values),
  row('groupLasso', () => linear.groupLasso({ groups: [0, 0, 1], alpha: 0.05 }), values),
  row('heteroscedasticRegressor', () => linear.heteroscedasticRegressor(), values),
  row('huber', () => linear.huber(), values),
  row('hurdle', () => linear.hurdle({ inflation: 'all' }), counts, { same: COUNTS, sums: COUNT_SUMS }),
  row('kernelPerceptron', () => linear.kernelPerceptron({ maxEpochs: 3 }), binary, {
    ...decision,
    sums: [{ contributions: 'query/support', score: 'query/score', intercept: (p) => p['intercept'] as number }],
  }),
  row('lars', () => linear.lars(), values),
  row('forwardStagewise', () => linear.forwardStagewise({ epsilon: 0.2 }), values),
  row('lassoLarsIC', () => linear.lassoLarsIC(), values),
  row('leastMedianOfSquares', () => linear.leastMedianOfSquares({ starts: 20 }), values),
  row('leastTrimmedSquares', () => linear.leastTrimmedSquares({ starts: 10 }), values),
  row('linearModel', () => linear.linearModel({ family: 'binomial', alpha: 0.01 }), binary, decision),
  row('mixedModel', () => linear.mixedModel(), grouped, {
    queries: groupedQueries,
    same: { predictFixed: 'query/fixed' },
    sums: [{ contributions: 'query/contributions', score: 'query/fixed', intercept: (p) => p['intercept'] as number }],
  }),
  row('mmEstimator', () => linear.mmEstimator({ starts: 10 }), values),
  row('multiTaskLasso', () => linear.multiTaskLasso({ alpha: 0.05 }), two, {
    sums: [
      { contributions: 'query/contributions', score: 'query/score', intercept: (p) => p['intercept'] as number[] },
    ],
  }),
  row('multiTaskRidge', () => linear.multiTaskRidge(), tasks, {
    sums: [
      { contributions: 'query/contributions', score: 'query/score', intercept: (p) => p['sharedIntercept'] as number },
    ],
  }),
  row('multinomial', () => linear.multinomial({ alpha: 0.1 }), three, {
    ...decision,
    sums: [
      { contributions: 'query/contributions', score: 'query/score', intercept: (p) => p['intercept'] as number[] },
    ],
  }),
  row('negativeBinomialRegression', () => linear.negativeBinomialRegression(), counts),
  row('ordinal', () => linear.ordinal({ alpha: 0.1 }), three, decision),
  row('passiveAggressive', () => linear.passiveAggressive(), binary, decision),
  row('passiveAggressiveRegressor', () => linear.passiveAggressiveRegressor(), values),
  row('perceptron', () => linear.perceptron({ variant: 'averaged' }), binary, decision),
  row('quantileRegressor', () => linear.quantileRegressor(), values),
  row('ransacRegressor', () => linear.ransacRegressor({ maxTrials: 20 }), values),
  row('relaxedLasso', () => linear.relaxedLasso({ alpha: 0.05 }), values),
  row('robustLinearModel', () => linear.robustLinearModel(), values),
  row('sEstimator', () => linear.sEstimator({ starts: 10 }), values),
  row('sgdRegressor', () => linear.sgdRegressor({ epochs: 5 }), values),
  row('subsetRegression', () => linear.subsetRegression(), values),
  row('sur', () => linear.sur({ equations: [[0, 1], [2]] }), two, {
    sums: [
      { contributions: 'query/contributions', score: 'query/score', intercept: (p) => p['intercept'] as number[] },
    ],
  }),
  row('theilSen', () => linear.theilSen(), values),
  row('tobit', () => linear.tobit({ lower: 0 }), censored, { same: { predictCensored: 'query/censored' } }),
  row('totalLeastSquares', () => linear.totalLeastSquares(), values),
  row('zeroInflated', () => linear.zeroInflated(), counts, { same: COUNTS, sums: COUNT_SUMS }),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  // `LinearModel` is the class form of `linearModel`, which wraps it and has no surface of its own.
  const estimators = indexedMethods('linear').filter((name) => {
    const made = (linear as unknown as Readonly<Record<string, unknown>>)[name]
    return name !== 'LinearModel' && made !== undefined && !name.endsWith('Algorithm')
  })
  expect(ROWS.map((r) => r.name).sort()).toEqual(estimators)
})
