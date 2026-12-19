/**
 * Every ensemble, held to the channels it lists (`testing/channels.ts`): one row per model, and what the members'
 * answers must say about the ensemble's.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import type { LearnData } from '../estimator/index.ts'
import { kNeighboursClassifier, kNeighboursRegressor } from '../learn/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/index.ts'
import * as ensembles from './index.ts'

const x = toArray(normal(key(1), [30, 3])) as number[][]
const queries = toArray(normal(key(2), [5, 3])) as number[][]
const labels = x.map((r) => ((r[0] as number) + (r[1] as number) > 0 ? 1 : 0))
const two: LearnData = { x, y: labels }
const one: LearnData = { x, y: x.map((r) => 2 * (r[0] as number) - (r[1] as number)) }
// Times to an event and whether it was seen, for the survival loss.
const lifetimes: LearnData = { x, y: x.map((r, i) => [Math.exp(0.3 * (r[0] as number)) + (i % 5) / 10, i % 4 ? 1 : 0]) }
const domains = { ...two, domain: labels.map((_, i) => Number(i % 3 === 0)) }
// The third column as category codes.
const code = (rows: number[][]): number[][] => rows.map((r, i) => [r[0] as number, r[1] as number, i % 4])
const coded: LearnData = { x: code(x), y: one.y as number[] }
const codedQueries = code(queries)

const row = (name: string, make: () => unknown, data: LearnData, more: Partial<ChannelRow> = {}): ChannelRow => ({
  name,
  make,
  data,
  queries,
  ...more,
})

const classifiers = [
  ['stump', decisionTreeClassifier({ maxDepth: 1 })],
  ['neighbours', kNeighboursClassifier({ nNeighbors: 3 })],
] as const
const regressors = [
  ['stump', decisionTreeRegressor({ maxDepth: 1 })],
  ['neighbours', kNeighboursRegressor({ nNeighbors: 3 })],
] as const

const few = { nEstimators: 4 }
// The contributions of trees add up from a baseline that is a channel, not a fitted parameter: `trees/shap.test.ts`.
const leaves = { same: { apply: 'query/leaves' }, sums: [] }
const boosted = { same: { decisionFunction: 'query/score' }, sums: [] }
// The terms of a glass box add up to its score from the model's intercept.
const terms: readonly Sum[] = [
  {
    contributions: 'query/contributions',
    score: 'query/score',
    intercept: (p) => (p['model'] as { readonly intercept: number }).intercept,
  },
]

const ROWS: readonly ChannelRow[] = [
  row('adaBoostClassifier', () => ensembles.adaBoostClassifier(few), two),
  row('adaBoostRegressor', () => ensembles.adaBoostRegressor(few), one),
  row('baggingClassifier', () => ensembles.baggingClassifier(few), two),
  row('baggingRegressor', () => ensembles.baggingRegressor(few), one),
  row('bart', () => ensembles.bart.with({ trees: 4, burn: 2, draws: 4 }), one),
  row('balancedBaggingClassifier', () => ensembles.balancedBaggingClassifier(few), two),
  row('balancedRandomForestClassifier', () => ensembles.balancedRandomForestClassifier(few), two, leaves),
  row('easyEnsembleClassifier', () => ensembles.easyEnsembleClassifier({ nEstimators: 2 }), two),
  row('explainableBoostingClassifier', () => ensembles.explainableBoostingClassifier({ rounds: 4 }), two, {
    sums: terms,
  }),
  row('explainableBoostingRegressor', () => ensembles.explainableBoostingRegressor({ rounds: 4 }), one, {
    sums: terms,
    same: { contributions: 'query/contributions' },
  }),
  row('extraTreesClassifier', () => ensembles.extraTreesClassifier(few), two, leaves),
  row('extraTreesRegressor', () => ensembles.extraTreesRegressor(few), one, leaves),
  row('gradientBoostingClassifier', () => ensembles.gradientBoostingClassifier(few), two, boosted),
  row('gradientBoostingRegressor', () => ensembles.gradientBoostingRegressor(few), one, boosted),
  row('gradientBoostingSurvival', () => ensembles.gradientBoostingSurvival(few), lifetimes, boosted),
  row(
    'gradientBoostingRegressor',
    () => ensembles.gradientBoostingRegressor({ ...few, monotonic: [1, -1, 0], categorical: [2] }),
    coded,
    { ...boosted, queries: codedQueries },
  ),
  row('histGradientBoostingClassifier', () => ensembles.histGradientBoostingClassifier(few), two, { sums: [] }),
  row('histGradientBoostingRegressor', () => ensembles.histGradientBoostingRegressor(few), one, { sums: [] }),
  row(
    'histGradientBoostingRegressor',
    () => ensembles.histGradientBoostingRegressor({ ...few, monotonic: [1, -1, 0], categorical: [2] }),
    coded,
    { sums: [], queries: codedQueries },
  ),
  row('ngboost', () => ensembles.ngboost(few), one, { same: { parameters: 'query/parameters' } }),
  row('quantileForest', () => ensembles.quantileForest(few), one, { same: { predictWeights: 'query/weights' } }),
  row('randomForestClassifier', () => ensembles.randomForestClassifier(few), two, leaves),
  row('randomForestRegressor', () => ensembles.randomForestRegressor(few), one, leaves),
  row('randomTreesEmbedding', () => ensembles.randomTreesEmbedding({ nEstimators: 3, maxDepth: 2 }), { x }),
  row('rusBoostClassifier', () => ensembles.rusBoostClassifier(few), two),
  row('stackingClassifier', () => ensembles.stackingClassifier({ estimators: classifiers, cv: 3 }), two),
  row('stackingRegressor', () => ensembles.stackingRegressor({ estimators: regressors, cv: 3 }), one),
  row('trAdaBoostClassifier', () => ensembles.trAdaBoostClassifier({ rounds: 4 }), domains),
  row('votingClassifier', () => ensembles.votingClassifier({ estimators: classifiers, voting: 'soft' }), two),
  row('votingRegressor', () => ensembles.votingRegressor({ estimators: regressors }), one),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = ensembles as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('ensembles').filter(
    (name) => made[name] !== undefined && !name.endsWith('Algorithm'),
  )
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what lies behind an ensemble’s answer', () => {
  it('has members whose mean is the probability of bagging', () => {
    const fitted = ensembles
      .baggingClassifier(few)
      .withObservables({ predict: 'all' })
      .fit(two, { key: key(0) })
    const q = fitted.query(queries)
    const members = toArray(q.observed['query/members']) as number[][][]
    const mean = members.map((row) => [0, 1].map((c) => row.reduce((s, m) => s + (m[c] as number), 0) / row.length))
    expect(toFlat(q.proba)).toEqual(mean.flat().map((v) => expect.closeTo(v, 12)))
  })

  it('has a last stage that is the score of boosting', () => {
    const fitted = ensembles.gradientBoostingRegressor(few).withObservables({ predict: 'all' }).fit(one)
    const q = fitted.query(queries)
    const stages = toArray(q.observed['query/stages']) as number[][][]
    expect(stages.map((s) => s.at(-1))).toEqual(toArray(q.observed['query/score']))
  })

  it('records the reason AdaBoost stopped early', () => {
    const separable: LearnData = { x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }
    const fitted = ensembles
      .adaBoostClassifier(few)
      .withObservables({ fit: { 'boost/stopped': true } })
      .fit(separable)
    expect(fitted.observed['boost/stopped'].values).toEqual([{ round: 1, reason: 'a perfect member', error: 0 }])
  })

  it('gives the stage records of a fit with nothing switched on, and of a live tape with the channels on', () => {
    const est = ensembles.randomForestClassifier(few)
    const fitted = est.fit(two, { key: key(1) })
    const stages = fitted.exposition.filter((r) => r.kind === 'ensembleStages')
    expect(fitted.run.events.map((e) => e.type)).toEqual(['run', 'end'])
    expect(stages).toHaveLength(1)
    const live = est.withObservables({ fit: 'all' }).session(two, { key: key(1) })
    live.advance({ steps: 4 })
    expect(live.project('ensemble/stages')).toEqual(stages[0])
  })
})
