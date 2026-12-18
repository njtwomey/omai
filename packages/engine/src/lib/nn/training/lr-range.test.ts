import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { mse } from '../../losses/index.ts'
import { sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, matmul, tensor, toFlat, treeMap } from '../../tensor/index.ts'
import { policies, recorder } from '../../trace/index.ts'
import { Linear } from '../module/layers.ts'
import { learningRateRangeTest } from './lr-range.ts'
import { lossAndGrads } from './state.ts'

const x = normal(key(1), [32, 3])
const data = xy(x, matmul(x, tensor([[1], [-2], [0.5]])))
const applyTo = <T>(params: T, updates: unknown): T => treeMap((p, u) => add(p, u as never), params, updates) as T
const optimizer = (learningRate: Parameters<typeof sgd>[0]['learningRate']) => sgd({ learningRate })

describe('learningRateRangeTest', () => {
  it('reports the loss of the model at each rate, on the same rows', () => {
    const model = new Linear(3, 1, { key: key(0) })
    const r = learningRateRangeTest(model, data, { loss: mse, optimizer, from: 1e-3, to: 1e-1, steps: 3 })
    const rates = toFlat(r.rates) as number[]
    expect(rates[0]).toBeCloseTo(1e-3, 15)
    expect(rates[1]).toBeCloseTo(1e-2, 15)
    expect(rates[2]).toBeCloseTo(1e-1, 15)
    // The same steps by hand: the loss before each update, then plain gradient descent at that step's rate.
    let params = model.params
    const want: number[] = []
    for (const rate of rates) {
      const step = lossAndGrads(model, params, {}, x, (out) => mse(out, data.y), { key: key(9), step: 0 })
      want.push(step.loss)
      const tx = sgd({ learningRate: rate })
      params = applyTo(params, tx.update(step.grads, tx.init(params), params).updates)
    }
    ;(toFlat(r.losses) as number[]).forEach((loss, i) => {
      expect(loss).toBeCloseTo(want[i] as number, 12)
    })
  })

  it('falls, blows up, stops and suggests a rate between, leaving the model as it was', () => {
    const model = new Linear(3, 1, { key: key(0) })
    const before = toFlat(model.params['weight'] as never)
    const trace = recorder()
    const r = learningRateRangeTest(model, data, {
      loss: mse,
      optimizer,
      from: 1e-4,
      to: 100,
      steps: 60,
      batchSize: 8,
      tracer: trace,
      policy: policies.minimal,
    })
    const losses = toFlat(r.losses) as number[]
    const smoothed = toFlat(r.smoothed) as number[]
    const rates = toFlat(r.rates) as number[]
    expect(r.status).toBe('stopped')
    expect(losses.length).toBeLessThan(60)
    expect(Math.min(...smoothed)).toBeLessThan((smoothed[0] as number) / 2)
    expect(smoothed.at(-1)).toBeGreaterThan(4 * Math.min(...smoothed))
    expect(r.minimum).toBe(rates[smoothed.indexOf(Math.min(...smoothed))])
    expect(r.steepest).toBeGreaterThan(1e-3)
    expect(r.steepest).toBeLessThanOrEqual(r.minimum)
    expect(toFlat(model.params['weight'] as never)).toEqual(before)
    // The tape holds the same series: the loss of each step and the rate it was taken at.
    const series = (name: string): number[] =>
      trace.events.flatMap((e) => (e.type === 'metric' && e.name === name ? [e.value] : []))
    expect(series('loss').slice(-losses.length)).toEqual(losses)
    expect(series('lr')).toEqual(rates)
  })

  it('refuses a range that does not rise', () => {
    const model = new Linear(3, 1)
    expect(() => learningRateRangeTest(model, data, { loss: mse, from: 1, to: 0.1 })).toThrow('rise')
    expect(() => learningRateRangeTest(model, data, { loss: mse, steps: 1 })).toThrow('steps')
    expect(() => learningRateRangeTest(model, data, { loss: mse, smoothing: 1 })).toThrow('smoothing')
  })
})
