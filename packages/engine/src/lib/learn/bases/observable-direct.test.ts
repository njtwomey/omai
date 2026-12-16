import { describe, expect, it } from 'vitest'
import { full, item, mean, type TensorLike, toFlat } from '../../tensor/index.ts'
import { onceChannel, stepChannel, type TimingSpan, valueTypes } from '../../trace/index.ts'
import { observableEstimator, observableExplained } from './observable-direct.ts'

type Mean = { readonly mean: number }

/** Counts the calls of the work only a channel needs. */
const work = { fit: 0, query: 0 }

const model = observableEstimator({
  name: 'mean',
  kind: 'regressor',
  defaults: { shift: 0 },
  channels: {
    fit: { 'solver/mean': stepChannel('the mean', valueTypes.real()) },
    predict: { 'query/rows': onceChannel('rows asked about', valueTypes.integer()) },
  },
  fit: (data, h, _options, report): Mean => {
    const m = item(mean(data.y as TensorLike)) + h.shift
    report.at(0)('solver/mean', () => {
      work.fit++
      return m
    })
    return { mean: m }
  },
  chain: (p) => (x, step) => {
    const rows = step('rows', () => {
      work.query++
      return (x as number[][]).length
    })
    return {
      answers: { predicted: step('predicted', () => full([(x as number[][]).length], p.mean)) },
      channels: { 'query/rows': rows },
    }
  },
  verbs: (_p, _h, chain) => ({ predict: (x: TensorLike) => chain(x).answers.predicted() }),
})

const data = { x: [[0], [1]], y: [1, 3] }

describe('observableEstimator', () => {
  it('computes nothing for a channel that is off', () => {
    work.fit = 0
    work.query = 0
    const fitted = model.fit(data)
    fitted.query([[5]])
    expect([fitted.observed, fitted.run.events, work.fit, work.query]).toEqual([{}, [], 0, 0])
  })

  it('records what is on, keeps the choice through `with`, and reads it after revival without a tape', () => {
    const on = model.withObservables({ fit: { 'solver/mean': true } }).with({ shift: 1 })
    const fitted = on.fit(data)
    expect(Array.from(toFlat(fitted.observed['solver/mean'].values))).toEqual([3])
    expect(Array.from(toFlat(on.revive(fitted.params).predict([[0]])))).toEqual([3])
    expect(() => on.revive(fitted.params).observed['solver/mean']).toThrow('a revived model has no fit')
  })

  it('writes the tape the caller asks for with `logs`', () => {
    const fitted = model.fit(data, { logs: 'all' })
    expect(fitted.run.events.map((e) => e.type)).toEqual(['run', 'metric', 'end'])
  })

  it('times the fit, and a part of it, on the clock it is given', () => {
    let now = 0
    const timed = observableExplained({
      name: 'timed',
      kind: 'regressor',
      defaults: {},
      channels: { fit: {}, predict: {} },
      fit: (_data, _h, _o, report) => ({ params: {}, exposition: report.span('solve', () => []) }),
      chain: () => (x, step) => ({
        answers: { predicted: step('predicted', () => full([(x as number[]).length], 0)) },
        channels: {},
      }),
      verbs: (_p, _h, chain) => ({ predict: (x: TensorLike) => chain(x).answers.predicted() }),
    }).withObservables({ fit: { timing: { clock: () => now++ } } })
    const fitted = timed.fit(data)
    const spans: readonly TimingSpan[] = fitted.observed.timing.values
    expect(spans.map((s) => [s.label, s.start, s.duration])).toEqual([
      ['solve', 1, 1],
      ['fit', 0, 3],
    ])
    expect(fitted.exposition).toEqual([])
  })
})
