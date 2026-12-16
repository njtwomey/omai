/**
 * The two conditional random fields, held to the channels they list. Their inputs are sequences and graphs, not tensors,
 * so the rows of `testing/channels.ts` do not fit them: the same rules are checked here by hand.
 */

import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import { type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { crf, crfData } from './crf-estimator.ts'
import { graphCrfData, graphCrfEstimator } from './graph-crf-estimator.ts'
import { treeCrf, treeInput } from './graph-structures.ts'

const X = [
  [['w=a'], ['w=b'], ['w=a']],
  [['w=b'], ['w=a']],
  [['w=a'], ['w=a'], ['w=b']],
]
const y = [
  ['D', 'N', 'D'],
  ['N', 'D'],
  ['D', 'D', 'N'],
]
const queries = [[['w=b'], ['w=a']], [], [['w=a']]]

const sum = (values: readonly number[]): number => values.reduce((a, v) => a + v, 0)

describe('the channels of crf', () => {
  const plain = crf({ c2: 0.1 }).fit(crfData(X, y), { key: key(1) })

  it('records nothing unless switched on', () => {
    // The tape of a fit holds its start and its end, and nothing the solver computed.
    expect(plain.run.events.map((e) => e.type)).toEqual(['run', 'end'])
    expect(plain.observed).toEqual({})
    const q = plain.query(queries)
    expect(q.observed).toEqual({})
    expect(q.run.events).toEqual([])
  })

  it('has on the tape of the fit what is switched on, typed', () => {
    const fitted = crf({ c2: 0.1 })
      .withObservables({ fit: 'all' })
      .fit(crfData(X, y), { key: key(1) })
    expect(fitted.params).toEqual(plain.params)
    const objective = toFlat(fitted.observed['solver/objective'].values)
    expect(objective.at(-1)).toBe(fitted.params.objective)
    expect(toFlat(fitted.observed['solver/nonzeros'].values).at(-1)).toBe(fitted.params.nonzeros)
    expect(fitted.observed['solver/weights'].values.length).toBeGreaterThan(0)
  })

  it('answers a query as the verbs do, with what lies behind the labelling', () => {
    const fitted = plain.withObservables({ predict: 'all' })
    const q = fitted.query(queries)
    expect(q.predicted).toEqual(plain.predict(queries))
    expect(q.marginals).toEqual(plain.predictMarginals(queries))
    expect(toFlat(q.observed['query/offsets'])).toEqual([0, 2, 2, 3])
    const marginals = toArray(q.observed['query/marginals'] as Tensor) as number[][]
    for (const row of marginals) expect(sum(row)).toBeCloseTo(1, 12)
    expect(toArray(q.observed['query/stateScores'] as Tensor)).toHaveLength(3)
    const path = toFlat(q.observed['query/pathScore'])
    const logZ = toFlat(q.observed['query/logPartition'])
    for (const [i, x] of queries.entries()) {
      if (x.length === 0) continue
      expect((path[i] ?? 0) - (logZ[i] ?? 0)).toBeCloseTo(plain.logLikelihood(x, q.predicted[i] ?? []), 12)
    }
  })

  it('keeps its choices through `with`, `revive` and a session', () => {
    const chosen = crf({ c2: 0.1 }).withObservables({ predict: { 'query/offsets': true } })
    const revived = chosen.with({ c2: 1 }).revive(plain.params)
    expect(Object.keys(revived.query(queries).observed)).toEqual(['query/offsets'])
    const session = chosen.session(crfData(X, y), { key: key(1), mode: 'eager' })
    expect(Object.keys(session.fittedAt(2).query(queries).observed)).toEqual(['query/offsets'])
  })

  it('times a fit and a query with the clock it is given', () => {
    let now = 0
    const clock = () => ++now
    const fitted = crf({ c2: 0.1 })
      .withObservables({ fit: { timing: { clock } }, predict: { timing: { clock } } })
      .fit(crfData(X, y), { key: key(1) })
    expect(fitted.params).toEqual(plain.params)
    expect(fitted.observed.timing.values.length).toBeGreaterThan(0)
    expect(fitted.query(queries).observed.timing.values.length).toBeGreaterThan(0)
  })

  it('refuses a channel it does not have', () => {
    expect(() => crf().withObservables({ predict: { 'query/nothing': true } as never })).toThrow(/no channel/)
  })
})

describe('the channels of graphCrfEstimator', () => {
  const tree = (a: number, b: number) => treeInput([{ f: a }, { f: b }], { parents: [-1, 0] })
  const graphs = [tree(1, 0), tree(1, 1), tree(0, 0), tree(0, 1)]
  const labels = [
    ['a', 'b'],
    ['a', 'a'],
    ['b', 'b'],
    ['b', 'a'],
  ]
  const estimator = graphCrfEstimator({ structure: treeCrf, c2: 0.1 })
  const plain = estimator.fit(graphCrfData(graphs, labels), { key: key(1) })
  const asked = [tree(1, 0), treeInput([], { parents: [] }), tree(0, 1)]

  it('records nothing unless switched on', () => {
    expect(plain.observed).toEqual({})
    const q = plain.query(asked)
    expect(q.observed).toEqual({})
    expect(q.run.events).toEqual([])
  })

  it('answers a query as the verbs do, with the marginals and the partition function', () => {
    const fitted = estimator.withObservables({ predict: 'all' }).fit(graphCrfData(graphs, labels), { key: key(1) })
    expect(fitted.params).toEqual(plain.params)
    const q = fitted.query(asked)
    expect(q.predicted).toEqual(plain.predict(asked))
    expect(q.marginals).toEqual(plain.predictMarginals(asked))
    expect(toFlat(q.observed['query/offsets'])).toEqual([0, 2, 2, 4])
    for (const row of toArray(q.observed['query/marginals'] as Tensor) as number[][])
      expect(sum(row)).toBeCloseTo(1, 12)
    expect(toFlat(q.observed['query/exact'])).toEqual([1, 1, 1])
    expect(toFlat(q.observed['query/logPartition'])[1]).toBe(0)
    expect(plain.withObservables({ predict: 'all' }).query(asked).observed).toEqual(q.observed)
  })
})
