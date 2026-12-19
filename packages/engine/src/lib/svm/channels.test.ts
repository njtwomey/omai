/**
 * Every support vector machine, held to the channels it lists (`testing/channels.ts`): one row per model, with the sums
 * that what the support vectors (or features) add must satisfy.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import type { LearnData } from '../estimator/index.ts'
import { bagData } from '../learn/index.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import type { Stepped } from '../trace/index.ts'
import * as svm from './index.ts'

const x = toArray(normal(key(1), [20, 3])) as number[][]
const queries = toArray(normal(key(2), [5, 3])) as number[][]
const one: LearnData = { x, y: x.map(([a = 0, b = 0]) => 2 * a - b) }
const two: LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0)) }
const three: LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0.5 ? 2 : a > 0 ? 1 : 0)) }

type Intercept = (params: Readonly<Record<string, unknown>>) => number | number[]

/** What the parts add up to with the model's intercept is the score. */
const sum = (contributions: string, intercept: Intercept): readonly Sum[] => [
  { contributions, score: 'query/score', intercept },
]

/** The intercept of each pair of classes. */
const pairs: Intercept = (p) => (p['pairs'] as readonly { readonly intercept: number }[]).map((q) => q.intercept)
const own: Intercept = (p) => p['intercept'] as number | number[]

const row = (name: string, make: () => unknown, data: LearnData, more: Partial<ChannelRow>): ChannelRow => ({
  name,
  make,
  data,
  queries,
  ...more,
})

const decision = { same: { decisionFunction: 'query/score' } }
const support = { sums: sum('query/support', pairs) }

// Four bags of five rows, with the share of class 1 in each.
const bagged = bagData(
  x,
  x.map((_, i) => i % 4),
  {
    proportions: [
      [0.8, 0.2],
      [0.6, 0.4],
      [0.4, 0.6],
      [0.2, 0.8],
    ],
  },
)

const ROWS: readonly ChannelRow[] = [
  row('invCal', () => svm.invCal(), bagged, { ...decision, sums: sum('query/support', own) }),
  row('linearSvc', () => svm.linearSvc(), two, { ...decision, sums: sum('query/contributions', own) }),
  row('linearSvc', () => svm.linearSvc(), three, { ...decision, sums: sum('query/contributions', own) }),
  row('linearSvr', () => svm.linearSvr(), one, { sums: sum('query/contributions', own) }),
  row('nuSvc', () => svm.nuSvc(), two, { ...decision, ...support }),
  row('nuSvr', () => svm.nuSvr(), one, { sums: sum('query/support', own) }),
  row(
    'oneClassSvm',
    () => svm.oneClassSvm(),
    { x },
    {
      ...decision,
      sums: sum('query/support', (p) => -(p['rho'] as number)),
    },
  ),
  row('svc', () => svm.svc({ probability: true, folds: 3 }), two, { ...decision, ...support }),
  row('svc', () => svm.svc(), three, support),
  row('svdd', () => svm.svdd({ C: 0.2, gamma: 1 }), { x }, { ...decision, sums: [] }),
  row('svr', () => svm.svr(), one, { sums: sum('query/support', own) }),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = svm as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('svm').filter((name) => made[name] !== undefined && !name.endsWith('Algorithm'))
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what lies behind a support vector machine’s answer', () => {
  it('has the score of the data description from what the support vectors add and the query’s own kernel', () => {
    const fitted = svm.svdd({ C: 0.2, gamma: 1 }).withObservables({ predict: 'all' }).fit({ x })
    const q = fitted.query(queries)
    const self = toFlat(q.observed['query/self'] as Tensor)
    const parts = toArray(q.observed['query/support']) as number[][]
    const score = parts.map((r, i) => 2 * r.reduce((s, v) => s + v, 0) - (self[i] as number) - fitted.params.rho)
    expect(toFlat(q.observed['query/score'])).toEqual(score.map((v) => expect.closeTo(v, 12)))
  })

  it('reports the pairs’ probabilities only when they were fitted', () => {
    const without = svm.svc().withObservables({ predict: 'all' }).fit(three)
    expect(without.query(queries).observed['query/pairwise']).toBeNull()
    const fitted = svm.svc({ probability: true, folds: 3 }).withObservables({ predict: 'all' }).fit(two)
    const q = fitted.query(queries)
    // The pair's probability is the column of its positive class.
    const positive = fitted.params.pairs[0]?.positive as number
    const column = toFlat(q.proba as Tensor).filter((_, i) => i % 2 === positive)
    expect(toFlat(q.observed['query/pairwise'] as Tensor)).toEqual(column)
  })

  it('records the working pair of each step', () => {
    const fitted = svm
      .svc()
      .withObservables({ fit: { 'solver/pair': true } })
      .fit(three)
    const found = fitted.observed['solver/pair'].values
    expect(found.length).toBeGreaterThan(0)
    expect(Object.keys(found[0] ?? {}).sort()).toEqual(['i', 'j', 'negative', 'positive'])
  })
})

describe('the bias of the solver', () => {
  const lastRho = (observed: unknown): number =>
    (toFlat((observed as Stepped<Tensor>).values as unknown as Tensor) as number[]).at(-1) as number

  it('ends at the intercept the fit holds', () => {
    const on = { fit: { 'solver/rho': true } } as const
    const classes = svm.svc().withObservables(on).fit(two)
    expect(lastRho(classes.observed['solver/rho'])).toBe(-(classes.params.pairs[0]?.intercept ?? Number.NaN))
    const several = svm.svc().withObservables(on).fit(three)
    expect(lastRho(several.observed['solver/rho'])).toBe(-(several.params.pairs.at(-1)?.intercept ?? Number.NaN))
    const regression = svm.svr().withObservables(on).fit(one)
    expect(lastRho(regression.observed['solver/rho'])).toBe(-regression.params.intercept)
    const novelty = svm.oneClassSvm().withObservables(on).fit(one)
    expect(lastRho(novelty.observed['solver/rho'])).toBe(novelty.params.rho)
  })
})
