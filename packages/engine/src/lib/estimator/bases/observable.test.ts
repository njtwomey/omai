import { describe, expect, it } from 'vitest'
import { asTensor, mul, type Tensor, type TensorLike, toArray } from '../../tensor/index.ts'
import { onceChannel, type Stepped, stepChannel, valueTypes } from '../../trace/index.ts'
import { observable } from './observable.ts'

interface FitValues {
  'solver/rows': Stepped<Tensor<'int32'>>
}
interface PredictValues {
  'query/doubled': Tensor<'float64'>
}

let doublings = 0

/** A model that doubles its input, one row of the training data per step. */
const doubler = observable<
  Record<never, never>,
  number,
  { readonly n: number },
  { readonly predict: (x: TensorLike) => Tensor<'float64'>; readonly nFeaturesIn: number },
  never,
  { readonly predicted: Tensor<'float64'> },
  FitValues,
  PredictValues
>({
  name: 'doubler',
  kind: 'regressor',
  defaults: {},
  channels: {
    // The solver's own channel: the declaration adds its type.
    fit: { 'solver/rows': stepChannel('rows seen', valueTypes.integer()) },
    predict: { 'query/doubled': onceChannel('twice the input', valueTypes.float64(['queries'])) },
  },
  algorithm: () => ({
    name: 'count',
    config: {},
    init: () => 0,
    step: (s) => s + 1,
    done: (s) => (s >= 3 ? 'converged' : undefined),
    schema: { metrics: { rows: { description: 'rows' } }, tensors: {}, messages: {}, episodes: false, frames: false },
    observe: (s) => ({ metrics: { rows: s } }),
  }),
  params: (n) => ({ n }),
  chain: () => (x, step) => {
    const doubled = step('doubled', () => {
      doublings += 1
      return mul(asTensor(x), 2) as Tensor<'float64'>
    })
    return { answers: { predicted: doubled }, channels: { 'query/doubled': doubled } }
  },
  verbs: (_p, _h, chain) => ({ predict: (x) => chain(x).answers.predicted(), nFeaturesIn: 1 }),
})

const data = { x: [[0]], y: [0] }

describe('the observable base', () => {
  it('records nothing until a channel is switched on', () => {
    const fitted = doubler.fit(data)
    expect(fitted.observed).toEqual({})
    expect(fitted.run.events.map((e) => e.type)).toEqual(['run', 'end'])
    const q = fitted.query([1, 2])
    expect(q.observed).toEqual({})
    expect(q.run.events).toEqual([])
    expect(toArray(q.predicted)).toEqual([2, 4])
  })

  it('computes a step once for the answers and the channels, and only when asked', () => {
    const fitted = doubler.withObservables({ predict: { 'query/doubled': true } }).fit(data)
    doublings = 0
    const q = fitted.query([1])
    expect(q.predicted).toBe(q.observed['query/doubled'])
    expect(q.predicted).toBe(q.predicted)
    expect(doublings).toBe(1)
    fitted.withObservables({ predict: {} }).query([1])
    expect(doublings).toBe(1)
  })

  it('reads the fit channels back from the tape, and keeps the choice through with', () => {
    const chosen = doubler.withObservables({ fit: 'all' }).with({})
    // A session records the state it starts from as step 0, then one value per step.
    expect(toArray(chosen.fit(data).observed['solver/rows'].values)).toEqual([0, 1, 2, 3])
    expect(() => chosen.fit(data, { logs: 'off' }).observed['solver/rows']).toThrow(/switched on/)
    expect(toArray(chosen.fit(data, { explain: false }).observed['solver/rows'].values)).toEqual([0, 1, 2, 3])
    expect(() => chosen.revive({ n: 0 }).observed['solver/rows']).toThrow(/switched on/)
    const s = chosen.session(data, { mode: 'eager' })
    s.advance({ steps: 3 })
    expect(s.run().events.filter((e) => e.type === 'metric')).toHaveLength(4)
  })

  it('lists what it can report', () => {
    const listed = [...Object.values(doubler.channels.fit), ...Object.values(doubler.channels.predict)]
    expect(listed.map((c) => [c.name, c.phase, c.written])).toEqual([
      ['solver/rows', 'fit', 'perStep'],
      ['timing', 'fit', 'perStep'],
      ['query/doubled', 'predict', 'once'],
      ['timing', 'predict', 'perStep'],
    ])
    expect(() => doubler.withObservables({ predict: { 'query/nothing': true } as never })).toThrow(/no channel/)
  })
})
