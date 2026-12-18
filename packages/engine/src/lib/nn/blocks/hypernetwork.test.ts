import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { mse } from '../../losses/index.ts'
import { adam } from '../../optim/index.ts'
import { foldIn, key, uniform } from '../../random/index.ts'
import {
  add,
  broadcastTo,
  linspace,
  mean,
  mul,
  reshape,
  sin,
  sliceAxis,
  square,
  stack,
  sub,
  type Tensor,
  toArray,
  toFlat,
} from '../../tensor/index.ts'
import { BatchNorm1d, mlp, Tanh } from '../index.ts'
import { layerActivations } from '../named-layers.ts'
import { fit } from '../training/fit.ts'
import { HyperNetwork } from './hypernetwork.ts'

const small = () => new HyperNetwork(mlp([2, 4, 1]), { conditionSize: 3, hidden: [8], key: key(0) })
const x = [
  [0.5, -1],
  [2, 0.3],
]

describe('HyperNetwork', () => {
  it('runs the target with the weights it writes for a condition', () => {
    const net = small()
    const z = [0.2, -0.4, 1]
    const weights = net.weights(z)
    expect(toArray(net.applyTarget(x, weights) as Tensor)).toEqual(toArray(net.forward([x, z]) as Tensor))
    expect(net.generated).toBe(net.target.parameterCount())
    expect(net.outputShape([7, 2])).toEqual([7, 1])
  })

  it('gives every task of a batch weights of its own', () => {
    const net = small()
    const conditions = [
      [1, 0, 0],
      [0, 1, 0],
    ]
    const both = toArray(net.forward([[x, x], conditions]) as Tensor) as number[][][]
    for (const [i, z] of conditions.entries()) {
      const one = toArray(net.forward([x, z]) as Tensor) as number[][]
      for (const [r, row] of one.entries()) expect(both[i]?.[r]?.[0]).toBeCloseTo(row[0] ?? 0, 12)
    }
    expect(both[0]).not.toEqual(both[1])
  })

  it('starts from the weights of a fresh target', () => {
    const net = small()
    const fresh = net.target.initParams(foldIn(key(0), 1))
    const written = net.weights([0, 0, 0])
    const weight = (p: Readonly<Record<string, unknown>>): number[] =>
      toFlat((p['0'] as Record<string, Tensor>)['weight'] as Tensor)
    // The condition moves them only a little before training.
    for (const [i, v] of weight(written).entries()) expect(Math.abs(v - (weight(fresh)[i] ?? 0))).toBeLessThan(0.2)
    const again = net.initParams(key(0))
    expect(toFlat((again['generator'] as Record<string, Record<string, Tensor>>)['2']?.['bias'] as Tensor)).toEqual(
      toFlat(net.stateDict()['generator.2.bias'] as Tensor),
    )
  })

  it('shows the generator, the weights and the target’s layers by name', () => {
    const net = small()
    const z = [0.2, -0.4, 1]
    expect(net.tapNames()).toContain('weights')
    // The layers of the written network, for one condition.
    const layers = layerActivations(net.target, x, { params: net.weights(z) })
    expect(Object.entries(layers).map(([name, a]) => `${name} ${a.shape.join('x')}`)).toEqual([
      '0 2x4',
      '1 2x4',
      '2 2x1',
    ])
  })

  it('says what it cannot do', () => {
    expect(() => new HyperNetwork(new BatchNorm1d(2), { conditionSize: 1 })).toThrow(/running statistics/)
    const net = small()
    expect(() => net.weights([1, 2])).toThrow(/3 numbers/)
    expect(() => net.weights([[1, 2, 3]])).toThrow(/one condition/)
    expect(() =>
      net.forward([
        x,
        [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ],
      ]),
    ).toThrow(/3 conditions/)
  })

  // A family of curves, a sin(t + b): the condition is (a, b), and one small network per task is written from it. On
  // unseen conditions the mean squared error is 0.002, against 0.31 for the mean curve, after a quarter of a second.
  it('learns a family of curves and gets a curve it has not seen', () => {
    const points = 16
    const grid = linspace(-3, 3, points)
    const tasks = (k: number, n: number): { z: Tensor; y: Tensor; t: Tensor } => {
      const z = uniform(key(k), [n, 2], { low: 0, high: 1 })
      const amplitude = add(sliceAxis(z, 1, 0, 1), 0.5)
      const phase = mul(sliceAxis(z, 1, 1, 2), 3)
      const y = mul(amplitude, sin(add(reshape(grid, [1, points]), phase))) as Tensor
      const t = broadcastTo(reshape(grid, [1, points, 1]), [n, points, 1]) as Tensor
      return { z, y, t }
    }
    const train = tasks(1, 256)
    const test = tasks(2, 64)
    const net = new HyperNetwork(mlp([1, 16, 1], { activation: () => new Tanh() }), { conditionSize: 2, key: key(0) })
    const error = (): number => {
      const predicted = reshape(net.forward([test.t, test.z]) as Tensor, [64, points])
      return toFlat(mean(square(sub(predicted, test.y))) as Tensor)[0] ?? Number.NaN
    }
    const result = fit(net as never, xy(train.z, train.y), {
      objective: (params, batch) => {
        const n = batch.x.shape[0] ?? 0
        const t = broadcastTo(reshape(grid, [1, points, 1]), [n, points, 1])
        const predicted = net.apply(params, [t, batch.x])
        return mse(reshape(predicted, [n, points]), batch.y)
      },
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 30,
      batchSize: 32,
      key: key(3),
    })
    // Thirty epochs of eight minibatches.
    expect(result.losses.length).toBe(240)
    // Against the best single curve for every task (the mean curve of the training tasks).
    const usual = mean(train.y, 0)
    const baseline = toFlat(mean(square(sub(stack([usual], 0), test.y))) as Tensor)[0] ?? 0
    expect(error()).toBeLessThan(0.02)
    expect(baseline).toBeGreaterThan(0.2)
  })
})
