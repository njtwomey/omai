/**
 * Every rule learner, held to the channels it lists (`testing/channels.ts`): one row per model.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as rules from './index.ts'

const x = toArray(normal(key(1), [30, 3])) as number[][]
const y = x.map((r) => ((r[0] ?? 0) + (r[1] ?? 0) > 0 ? 1 : 0))
const queries = toArray(normal(key(2), [5, 3])) as number[][]

const row = (name: string, make: () => unknown): ChannelRow => ({ name, make, data: { x, y }, queries })

const ROWS: readonly ChannelRow[] = [
  row('bayesianRuleListClassifier', () => rules.bayesianRuleListClassifier({ steps: 40 })),
  row('cn2Classifier', () => rules.cn2Classifier({ alpha: 1 })),
  row('corelsClassifier', () => rules.corelsClassifier({ maxNodes: 200 })),
  row('decisionTableClassifier', () => rules.decisionTableClassifier()),
  row('oneRClassifier', () => rules.oneRClassifier({ minBucket: 3 })),
  row('prismClassifier', () => rules.prismClassifier()),
  row('ripperClassifier', () => rules.ripperClassifier()),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = rules as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('rules').filter((name) => made[name] !== undefined && !name.endsWith('Algorithm'))
  expect(ROWS.map((r) => r.name).sort()).toEqual(estimators)
})

describe('what decides a row', () => {
  it('is the first rule of a list that fires, and its class counts', () => {
    const fitted = rules.cn2Classifier({ alpha: 1 }).withObservables({ predict: 'all' }).fit({ x, y })
    const q = fitted.query(queries)
    const matches = toArray(q.observed['query/matches'] as Tensor<'bool'>) as boolean[][]
    const deciding = toFlat(q.observed['query/rule'] as Tensor<'int32'>)
    expect(deciding).toEqual(matches.map((r) => r.findIndex(Boolean)))
    expect(deciding).toEqual([...fitted.apply(queries)])
    const counts = toArray(q.observed['query/counts'] as Tensor) as number[][]
    const expected = deciding.map((r) => (r < 0 ? fitted.model.defaultCounts : fitted.model.rules[r]?.counts))
    expect(counts).toEqual(expected)
  })

  it('has the rules found on the tape, each with the rows in play after its literals', () => {
    const fitted = rules
      .cn2Classifier({ alpha: 1 })
      .withObservables({ fit: { 'rule/literal': true } })
      .fit({ x, y })
    const found = fitted.observed['rule/literal']
    expect(found.values.length).toBeGreaterThan(0)
    for (const [i, rule] of found.values.entries())
      expect(toFlat(rule.trail).length).toBe(fitted.model.rules[i]?.literals.length ?? toFlat(rule.trail).length)
    expect(found.values[0]?.literals).toContain('x')
  })
})
