import { describe, expect, it } from 'vitest'
import { cases } from '../../../testing/observables-nn-cases.ts'
import { endOf, failureOf } from '../../../testing/runs.ts'
import { grad, gradCheck } from '../../autodiff/index.ts'
import { fewShotTasks, sineTasks } from '../../datasets/index.ts'
import { adam, sgd } from '../../optim/index.ts'
import { key } from '../../random/index.ts'
import { item, mean, square, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { metricSeries, recorder, runAlgorithm } from '../../trace/index.ts'
import { Tanh } from '../module/activations.ts'
import { mlp } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import type { Params } from '../module/module.ts'
import { adapt, lastLayer, type MetaMethod, type MetaTask, metaLearn, metaLearnAlgorithm } from './meta-learning.ts'

const scalarModel = (): Linear => new Linear(1, 1, { bias: false })
const w = (v: number): Params => ({ weight: tensor([[v]]) })
const weightOf = (p: Params): number => item(p['weight'] as Value)

describe('adapt', () => {
  it('takes gradient steps on the support loss (a linear model against its closed recurrence)', () => {
    // mean (w x - y)^2 over x = [1, 2], y = [2, 5]: gradient 2 (a w - b), a = mean x^2, b = mean x y.
    const x = [[1], [2]]
    const y = [[2], [5]]
    const a = (1 + 4) / 2
    const b = (2 + 10) / 2
    const rate = 0.1
    let expected = 0.3
    for (let s = 0; s < 4; s++) expected -= rate * 2 * (a * expected - b)
    expect(weightOf(adapt(scalarModel(), w(0.3), { x, y }, { steps: 4, rate }))).toBeCloseTo(expected, 12)
  })

  it('with no steps returns the parameters it was given', () => {
    expect(weightOf(adapt(scalarModel(), w(0.7), { x: [[1]], y: [[2]] }, { steps: 0 }))).toBe(0.7)
  })

  it('is differentiable in the starting point: d phi / d w = 1 - 2 rate a per step', () => {
    const rate = 0.05
    const steps = 3
    const g = grad((p: Params) =>
      sum(adapt(scalarModel(), p, { x: [[1], [3]], y: [[0], [1]] }, { steps, rate })['weight'] as Value),
    )(w(0.4))
    expect(item((g as Params)['weight'] as Value)).toBeCloseTo((1 - 2 * rate * 5) ** steps, 12)
  })

  it('moves only the selected parameters and leaves the others exactly as they were', () => {
    const net = mlp([1, 3, 1], { activation: () => new Tanh(), key: key(0) })
    const support = { x: [[0.5], [-1]], y: [[1], [2]] }
    const out = adapt(net, net.params, support, { steps: 2, rate: 0.1, only: lastLayer(net.params) })
    expect(toFlat((out['0'] as Params)['weight'] as Value)).toEqual(
      toFlat((net.params['0'] as Params)['weight'] as Value),
    )
    expect(toFlat((out['2'] as Params)['weight'] as Value)).not.toEqual(
      toFlat((net.params['2'] as Params)['weight'] as Value),
    )
    const byPredicate = adapt(net, net.params, support, { steps: 2, rate: 0.1, only: (path) => path.startsWith('2') })
    expect(toFlat((byPredicate['2'] as Params)['bias'] as Value)).toEqual(toFlat((out['2'] as Params)['bias'] as Value))
  })

  it('has a derivative through two steps that matches finite differences (second-order terms included)', () => {
    const net = mlp([1, 3, 1], { activation: () => new Tanh(), key: key(1) })
    const support = { x: [[0.5], [-1], [0.2]], y: [[1], [2], [0.5]] }
    const query = { x: tensor([[0.1], [0.9]]), y: tensor([[0.3], [-0.4]]) }
    const first = net.params['0'] as Params
    const f = (w0: Value): Value => {
      const p = { ...net.params, '0': { ...first, weight: w0 } }
      const adapted = adapt(net, p, support, { steps: 2, rate: 0.2 })
      return mean(square(net.apply(adapted, query.x) as Value))
    }
    expect(gradCheck(f, first['weight'] as Value, { vmap: false }).passed).toBe(true)
  })
})

describe('lastLayer', () => {
  it('names the last top-level entry', () => {
    expect(lastLayer(mlp([1, 4, 4, 1]).params)).toEqual(['4'])
    expect(() => lastLayer({})).toThrow(/empty/)
  })
})

// A task of the model w x: every example has x = 1, support target c, query target q.
const quadraticTask = (support: number, query: number): MetaTask => ({
  support: { x: [[1]], y: [[support]] },
  query: { x: [[1]], y: [[query]] },
})

describe('one meta-iteration against its closed form', () => {
  const alpha = 0.1
  const w0 = 0.3
  const c = 2
  const q = -1
  // phi = w - alpha 2 (w - c) after one step; the query loss is (phi - q)^2.
  const phi = (1 - 2 * alpha) * w0 + 2 * alpha * c
  const run = (method: MetaMethod, extra: object = {}): number =>
    weightOf(
      metaLearn({
        model: scalarModel(),
        params: w(w0),
        sampleTask: () => quadraticTask(c, q),
        method,
        innerRate: alpha,
        iterations: 1,
        metaBatch: 1,
        outerOptimiser: sgd({ learningRate: 1 }),
        ...extra,
      }).params,
    )

  it('MAML steps along the exact meta-gradient 2 (phi - q) (1 - 2 alpha)', () => {
    expect(run('maml')).toBeCloseTo(w0 - 2 * (phi - q) * (1 - 2 * alpha), 12)
  })

  it('first-order MAML drops the (1 - 2 alpha) factor, and so does firstOrder on MAML', () => {
    const expected = w0 - 2 * (phi - q)
    expect(run('fomaml')).toBeCloseTo(expected, 12)
    expect(run('maml', { firstOrder: true })).toBeCloseTo(expected, 12)
  })

  it('Reptile moves a fraction epsilon of the way to the adapted weights, on a constant or a scheduled epsilon', () => {
    expect(run('reptile', { outerOptimiser: undefined, epsilon: 0.5 })).toBeCloseTo(w0 + 0.5 * (phi - w0), 12)
    expect(run('reptile', { outerOptimiser: undefined, epsilon: () => 1 })).toBeCloseTo(phi, 12)
  })

  it('ANIL on a model whose only layer is the head is MAML', () => {
    expect(run('anil')).toBeCloseTo(run('maml'), 12)
  })

  it('averages the tasks of the meta-batch', () => {
    const spec = [
      [2, -1],
      [-3, 4],
    ] as const
    const tasks = spec.map(([s, qq]) => quadraticTask(s, qq))
    let n = 0
    const r = metaLearn({
      model: scalarModel(),
      params: w(w0),
      sampleTask: () => tasks[n++ % 2] as MetaTask,
      method: 'maml',
      innerRate: alpha,
      iterations: 1,
      metaBatch: 2,
      outerOptimiser: sgd({ learningRate: 1 }),
    })
    const grads = spec.map(([cc, qq]) => 2 * ((1 - 2 * alpha) * w0 + 2 * alpha * cc - qq) * (1 - 2 * alpha))
    expect(weightOf(r.params)).toBeCloseTo(w0 - ((grads[0] ?? 0) + (grads[1] ?? 0)) / 2, 12)
  })
})

describe('ANIL', () => {
  it('adapts only the head: the body gets no inner update, yet meta-learns through the features', () => {
    const net = mlp([1, 4, 1], { activation: () => new Tanh(), key: key(2) })
    const sample = fewShotTasks(sineTasks(), { shots: 5, queries: 5 })
    const common = {
      model: net,
      sampleTask: (k: ReturnType<typeof key>): MetaTask => sample(k),
      innerRate: 0.05,
      innerSteps: 2,
      iterations: 1,
      metaBatch: 2,
    }
    const anil = metaLearn({ ...common, method: 'anil' })
    const maml = metaLearn({ ...common, method: 'maml' })
    // The outer step moves the body in both, differently.
    const body = (p: Params): number[] => Array.from(toFlat((p['0'] as Params)['weight'] as Value))
    expect(body(anil.params)).not.toEqual(body(net.params as Params))
    expect(body(anil.params)).not.toEqual(body(maml.params))
    expect(anil.history[0]?.gradNorm).toBeGreaterThan(0)
  })
})

describe('metaLearn on sine tasks', () => {
  const sample = fewShotTasks(sineTasks(), { shots: 10, queries: 10 })
  const net = mlp([1, 16, 1], { activation: () => new Tanh(), key: key(0) })

  it('lowers the query loss after adapting, and records one history entry per iteration with the support loss above it', () => {
    const r = metaLearn({
      model: net,
      sampleTask: (k) => sample(k),
      method: 'maml',
      innerSteps: 2,
      innerRate: 0.05,
      iterations: 120,
      metaBatch: 4,
      outerOptimiser: adam({ learningRate: 0.01 }),
      key: key(7),
    })
    expect(r.history).toHaveLength(120)
    const head = r.history.slice(0, 15).reduce((a, e) => a + e.queryLoss, 0) / 15
    const tail = r.history.slice(-15).reduce((a, e) => a + e.queryLoss, 0) / 15
    expect(tail).toBeLessThan(0.8 * head)
    expect(r.history.every((e) => Number.isFinite(e.gradNorm) && Number.isNaN(e.epsilon))).toBe(true)
  })

  it('runs Reptile with a decaying epsilon and logs it, and the loop is the same algorithm run step by step', () => {
    const alg = metaLearnAlgorithm({
      model: net,
      sampleTask: (k) => sample(k),
      method: 'reptile',
      innerSteps: 3,
      innerRate: 0.05,
      iterations: 6,
      metaBatch: 2,
    })
    expect(alg.name).toBe('reptile')
    const rec = recorder()
    const state = metaLearn({
      model: net,
      sampleTask: (k) => sample(k),
      method: 'reptile',
      innerSteps: 3,
      innerRate: 0.05,
      iterations: 6,
      metaBatch: 2,
    })
    for (const [i, e] of state.history.entries()) expect(e.epsilon).toBeCloseTo(1 - i / 6, 12)
    const { state: ran } = runAlgorithm(alg, { maxSteps: 6, key: key(0), tracer: rec })
    expect(ran.history.map((e) => e.epsilon)).toEqual(state.history.map((e) => e.epsilon))
    expect(metricSeries(rec.run(), 'meta/epsilon').values).toHaveLength(6)
    expect(metricSeries(rec.run(), 'meta/queryLoss').values).toEqual(ran.history.map((e) => e.queryLoss))
  })

  it('rejects an empty meta-batch', () => {
    expect(() => metaLearnAlgorithm({ model: net, sampleTask: (k) => sample(k), iterations: 3, metaBatch: 0 })).toThrow(
      /at least 1/,
    )
  })
})

describe('a loss that is not finite', () => {
  it('ends the run diverged at the iteration that made it', () => {
    const end = endOf(failureOf(cases, 'metaLearnAlgorithm'), 5)
    expect(end).toMatchObject({ status: 'diverged', steps: 1, reason: 'objective or state not finite' })
  })
})
