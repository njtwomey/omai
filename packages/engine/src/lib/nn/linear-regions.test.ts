import { describe, expect, it } from 'vitest'
import { xy } from '../data/index.ts'
import { mse } from '../losses/index.ts'
import { adam } from '../optim/index.ts'
import { key, uniform } from '../random/index.ts'
import { add, matmul, mul, reshape, sum, type Tensor, take, toArray, toFlat } from '../tensor/index.ts'
import { activationPatterns, linearRegions } from './linear-regions.ts'
import { ReLU, Tanh } from './module/activations.ts'
import { mlp, Residual, Sequential } from './module/containers.ts'
import { Linear } from './module/layers.ts'
import { MaxPool2d } from './module/pooling.ts'
import { fit } from './training/fit.ts'

describe('linear regions', () => {
  it('names the rectifier layers, through residual blocks', () => {
    const net = new Sequential(new Residual(new Sequential(new Linear(2, 2, { key: key(0) }), new ReLU())), new ReLU())
    const read = activationPatterns(net, [[1, -1]])
    expect(read.layers).toEqual([
      { name: '0.body.1', units: 2 },
      { name: '1', units: 2 },
    ])
    expect(read.patterns.shape).toEqual([1, 4])
  })

  it('is one region, with the network’s own matrix, when there is nothing to switch', () => {
    const net = new Sequential(new Linear(2, 3, { key: key(1) }))
    const found = linearRegions(net, [
      [1, 2],
      [-3, 4],
    ])
    expect(found.count).toBe(1)
    expect(toArray(found.patterns)).toEqual([[]])
    expect(toFlat(reshape(found.slopes, [3, 2]) as Tensor)).toEqual(toFlat(net.stateDict()['0.weight'] as Tensor))
  })

  it('refuses a layer that is not piecewise affine in a way it reads', () => {
    const smooth = new Sequential(new Linear(2, 2, { key: key(0) }), new Tanh())
    expect(() => activationPatterns(smooth, [[1, 2]])).toThrow(/1 is a Tanh/)
    expect(() => linearRegions(new MaxPool2d(2), [[[[1, 2]]]])).toThrow(/the network is a MaxPool2d/)
  })

  // A bowl in two dimensions: the regions are counted on a grid while the network trains, and afterwards the affine map
  // of each region gives back the network's own output everywhere on the grid.
  it('follows the regions of a network through its training', () => {
    const x = uniform(key(2), [256, 2], { low: -1, high: 1 })
    const y = reshape(sum(mul(x, x), 1), [256, 1]) as Tensor
    const grid = uniform(key(3), [400, 2], { low: -1, high: 1 })
    const net = mlp([2, 16, 16, 1], { key: key(4) })
    const result = fit(net, xy(x, y), {
      loss: mse,
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 20,
      batchSize: 32,
      key: key(5),
      readouts: { regions: { every: 40, read: (params) => linearRegions(net, grid, { params }).count } },
    })
    const counts = (result.readouts['regions'] ?? []).map((r) => r.value as number)
    expect(counts.length).toBeGreaterThan(3)
    expect(Math.min(...counts)).toBeGreaterThan(1)
    const found = linearRegions(net, grid)
    const region = toFlat(found.region)
    const slopes = take(found.slopes, region, 0) as Tensor
    const offsets = take(found.offsets, region, 0) as Tensor
    const rebuilt = add(reshape(matmul(slopes, reshape(grid, [400, 2, 1])), [400, 1]), offsets) as Tensor
    const predicted = toFlat(net.eval().forward(grid) as Tensor)
    for (const [i, v] of toFlat(rebuilt).entries()) expect(v).toBeCloseTo(predicted[i] ?? 0, 10)
    // Regions are numbered in the order the inputs meet them.
    expect(region[0]).toBe(0)
  })
})
