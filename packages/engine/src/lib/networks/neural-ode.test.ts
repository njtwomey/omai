import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { circles } from '../datasets/index.ts'
import { expm } from '../numerics/linalg/index.ts'
import { key } from '../random/index.ts'
import {
  concat,
  matmul,
  reshape,
  sliceAxis,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  transpose,
  zeros,
} from '../tensor/index.ts'
import { metricSeries, stateFromJson } from '../trace/index.ts'
import { neuralOdeClassifier } from './neural-ode.ts'

// Two circles, one inside the other.
const nested = generate(circles, { knobs: { n: 120, factor: 0.4, noise: 0.03 }, key: key(1) }).data
const data = { x: nested.x, y: nested.y }
const small = {
  x: [
    [-2, 0.3],
    [-1, -0.2],
    [1, 0.1],
    [2, -0.4],
    [-1.5, 0.5],
    [1.5, -0.5],
  ],
  y: [0, 0, 1, 1, 0, 1],
}

describe('neuralOdeClassifier', () => {
  it('separates nested circles with the augmented flow and with a ResNet, and trains a plain neural ODE', () => {
    const accuracy = (kind: 'node' | 'anode' | 'resnet'): number =>
      neuralOdeClassifier({ kind, epochs: 60, learningRate: 0.02, batchSize: 40 })
        .fit(data, { key: key(0) })
        .score?.(data) ?? 0
    expect(accuracy('anode')).toBeGreaterThan(0.97)
    expect(accuracy('resnet')).toBeGreaterThan(0.97)
    expect(accuracy('node')).toBeGreaterThan(0.8)
  })

  it('records the path of every row through the flow, frame by frame, from the row itself', () => {
    const fitted = neuralOdeClassifier({ kind: 'anode', augment: 3, frames: 6, epochs: 2, batchSize: 40 }).fit(data, {
      key: key(2),
    })
    const paths = fitted.paths(data.x) as Tensor
    expect(paths.shape).toEqual([6, 120, 5])
    // The flow starts from the row with the augmented coordinates at zero.
    expect(toArray(sliceAxis(paths, 0, 0, 1))).toEqual([toArray(concat([data.x, zeros([120, 3])], 1))])
    // A plain neural ODE keeps the width, a ResNet shows the state after each block.
    expect(
      (
        neuralOdeClassifier({ epochs: 1 })
          .fit(data, { key: key(2) })
          .paths(data.x) as Tensor
      ).shape,
    ).toEqual([5, 120, 2])
    expect(
      (
        neuralOdeClassifier({ kind: 'resnet', depth: 3, epochs: 1 })
          .fit(data, { key: key(2) })
          .paths(data.x) as Tensor
      ).shape,
    ).toEqual([4, 120, 2])
  })

  it('reports the logits, the paths and the evaluations of the field in a query', () => {
    const estimator = neuralOdeClassifier({ epochs: 1 }).withObservables({ predict: 'all' })
    const q = estimator.fit(data, { key: key(3) }).query(data.x)
    expect(q.observed['query/score'].shape).toEqual([120, 2])
    expect(q.observed['query/paths'].shape).toEqual([5, 120, 2])
    // RK4 evaluates the field four times a step, four steps of 0.25 make the time 1, and the solver looks once at the start.
    expect(q.observed['query/evaluations']).toBe(17)
    const euler = neuralOdeClassifier({ solver: 'Euler', epochs: 1 }).withObservables({ predict: 'all' })
    expect(euler.fit(data, { key: key(3) }).query(data.x).observed['query/evaluations']).toBe(5)
    const resnet = neuralOdeClassifier({ kind: 'resnet', depth: 3, epochs: 1 }).withObservables({ predict: 'all' })
    expect(resnet.fit(data, { key: key(3) }).query(data.x).observed['query/evaluations']).toBe(3)
  })

  it('integrates a linear field to the matrix exponential: the end of the paths is exp(M t) on [x, 1]', () => {
    // With no hidden layers the field is z' = W z + b, whose solution is the top of exp([[W, b], [0, 0]] t) [z0, 1].
    const fitted = neuralOdeClassifier({ hidden: [], solver: 'RK4', dt: 0.05, frames: 2, epochs: 3, batchSize: 6 }).fit(
      small,
      { key: key(0) },
    )
    const tree = stateFromJson(fitted.params.params) as { '0': { field: { '0': { weight: Tensor; bias: Tensor } } } }
    const { weight, bias } = tree['0'].field['0']
    const generator = concat([concat([weight, reshape(bias, [2, 1])], 1), tensor([[0, 0, 0]])], 0)
    const x = tensor(small.x)
    const lifted = concat([x, tensor([[1], [1], [1], [1], [1], [1]])], 1)
    const expected = toFlat(sliceAxis(matmul(lifted, transpose(expm(generator) as Tensor)) as Tensor, 1, 0, 2))
    const paths = fitted.paths(x) as Tensor
    const last = toFlat(sliceAxis(paths, 0, 1, 2))
    expect(Math.max(...last.map((v, i) => Math.abs(v - (expected[i] ?? 0))))).toBeLessThan(1e-6)
  })

  it('has adjoint gradients that agree with backpropagating through the solver', () => {
    const losses = (gradient: 'backprop' | 'adjoint'): number[] => {
      const s = neuralOdeClassifier({
        kind: 'anode',
        hidden: [4],
        gradient,
        dt: 0.1,
        epochs: 6,
        batchSize: 6,
        learningRate: 0.05,
      }).session(small, { key: key(3) })
      s.advance({ steps: 6 })
      return metricSeries(s.run(), 'train/loss').values
    }
    const a = losses('backprop')
    const b = losses('adjoint')
    expect(a).toHaveLength(6)
    expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] ?? 0))))).toBeLessThan(1e-6)
    expect(a.at(-1)).toBeLessThan(a[0] ?? 0)
  })

  it('has the verbs of a classifier and revives from its parameters', () => {
    const estimator = neuralOdeClassifier({ kind: 'anode', hidden: [4], epochs: 5, batchSize: 6 })
    const fitted = estimator.fit(small, { key: key(4) })
    const proba = fitted.predictProba?.(small.x) as Tensor
    expect(proba.shape).toEqual([6, 2])
    const again = estimator.revive(fitted.params)
    expect(toFlat(again.predict?.(small.x) as Tensor)).toEqual(toFlat(fitted.predict?.(small.x) as Tensor))
    expect(toFlat(again.paths(small.x))).toEqual(toFlat(fitted.paths(small.x)))
  })

  it('takes an adaptive solver, and a field that sees the time', () => {
    const adaptive = neuralOdeClassifier({
      solver: 'RK45',
      rtol: 1e-4,
      timeDependent: true,
      hidden: [4],
      epochs: 4,
      batchSize: 6,
    })
    const fitted = adaptive.fit(small, { key: key(5) })
    expect((fitted.paths(small.x) as Tensor).shape).toEqual([5, 6, 2])
    expect(toFlat(fitted.predictProba?.(small.x) as Tensor).every(Number.isFinite)).toBe(true)
  })
})
