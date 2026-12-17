import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { digits } from '../../datasets/index.ts'
import { binaryCrossEntropyWithLogits, crossEntropy } from '../../losses/index.ts'
import { adam } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, argmax, cast, div, greater, mul, reshape, type Tensor, take, toFlat, zeros } from '../../tensor/index.ts'
import { layerTable } from '../describe.ts'
import type { Module } from '../module/module.ts'
import { layerActivations } from '../named-layers.ts'
import { fit } from '../training/fit.ts'
import { gMlp, imageNetworks, leNet, resNet, uNet, vgg, visionTransformer } from './image-networks.ts'

const digit = { channels: 1, height: 8, width: 8 }

/** The digits as `[n, 1, 8, 8]` in [0, 1], every fifth row held out (the split of the torch reference run). */
function split(): { train: ReturnType<typeof xy>; test: Tensor; labels: number[] } {
  const d = digits()
  const n = d.x.shape[0] ?? 0
  const images = reshape(div(d.x, 16), [n, 1, 8, 8]) as Tensor
  const y = d.y as Tensor
  const held = Array.from({ length: n }, (_, i) => i).filter((i) => i % 5 === 0)
  const rest = Array.from({ length: n }, (_, i) => i).filter((i) => i % 5 !== 0)
  return {
    train: xy(take(images, rest, 0), take(y, rest, 0)),
    test: take(images, held, 0) as Tensor,
    labels: toFlat(take(y, held, 0) as Tensor),
  }
}

const accuracy = (net: Module, x: Tensor, labels: readonly number[]): number => {
  const predicted = toFlat(argmax(net.eval().forward(x) as Tensor, 1))
  return predicted.reduce((a, v, i) => a + (v === labels[i] ? 1 : 0), 0) / labels.length
}

describe('image networks by name', () => {
  it('builds every network of the table, with a class score per class and a row per layer', () => {
    for (const name of imageNetworks.names) {
      const net = imageNetworks.make({ kind: name })({ channels: 3, height: 16, width: 16 }, 5, key(0))
      expect(net.outputShape([2, 3, 16, 16])).toEqual([2, 5])
      expect(net.eval().forward(zeros([2, 3, 16, 16])).shape).toEqual([2, 5])
      const rows = layerTable(net, [1, 3, 16, 16])
      expect(rows.reduce((s, r) => s + r.params, 0)).toBe(net.parameterCount())
      // Every declared tap name fires, so a measure by name never finds a layer silent.
      const seen = layerActivations(net, zeros([1, 3, 16, 16]))
      for (const tapped of net.tapNames()) expect(Object.keys(seen)).toContain(tapped.replace(/\.output$/, ''))
    }
  })

  it('takes depth and width as knobs', () => {
    expect(
      vgg({ widths: [4, 8, 8], depth: [1, 2, 1] })
        .names()
        .filter((n) => n.startsWith('conv')),
    ).toEqual(['conv1_1', 'conv2_1', 'conv2_2', 'conv3_1'])
    expect(Object.keys(resNet({ widths: [4], depth: 3 }).stateDict())).toContain('layer1.2.conv2.weight')
    expect(visionTransformer({ depth: 3, dim: 8, heads: 2 }).names()).toContain('block3')
    expect(leNet({ filters: [4], hidden: [] }).names()).toEqual(['conv1', 'act1', 'pool1', 'flatten', 'fc1'])
    const wide = imageNetworks.make({ kind: 'resnet', width: 8, stages: 3 })(digit, 10, key(0))
    expect(wide.names()).toContain('layer3')
  })

  it('says why a configuration cannot be built', () => {
    expect(() => leNet({ filters: [2, 2, 2, 2] })).toThrow(/cannot be halved/)
    expect(() => vgg({ depth: [2] })).toThrow(/each of the 2 stages/)
    expect(() => visionTransformer({ patchSize: 3 })).toThrow(/does not cut into 3s/)
    expect(() => visionTransformer({ dim: 10, heads: 4 })).toThrow(/does not divide into 4 heads/)
    expect(() => gMlp({ patchSize: 5 })).toThrow(/does not cut/)
    expect(() => uNet({ widths: [4] })).toThrow(/two levels/)
  })

  it('gives the same network for the same key', () => {
    const a = leNet({ key: key(7) }).stateDict()
    const b = leNet({ key: key(7) }).stateDict()
    expect(toFlat(a['conv1.weight'] as Tensor)).toEqual(toFlat(b['conv1.weight'] as Tensor))
  })

  // PyTorch's LeNet with the same settings (ReLU, max pooling, Adam at 0.01, 8 epochs of minibatches of 64, the same
  // split) reaches 0.931 to 0.983 over five seeds, mean 0.959; this library's over five seeds 0.936 to 0.969, mean 0.953.
  it('trains LeNet on the digits to the accuracy of the torch reference', () => {
    const { train, test, labels } = split()
    const net = leNet({ activation: 'relu', pooling: 'max', key: key(0) })
    const result = fit(net, train, {
      loss: (p, t) => crossEntropy(p, t),
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 8,
      batchSize: 64,
      key: key(1),
    })
    expect(result.status).toBe('completed')
    expect(accuracy(net, test, labels)).toBeGreaterThan(0.93)
  })

  // Strokes out of noisy digits: the mask is where the clean digit is above 0.4, the input is the digit plus noise of
  // standard deviation 0.3. PyTorch's U-Net of the same widths and settings (6489 weights, 3 epochs) reaches an
  // intersection over union of 0.788 to 0.797 over three seeds; this library's 0.790 to 0.802. Thresholding the noisy
  // input, at the best of four levels, reaches 0.68.
  it('trains a U-Net to pick the strokes out of noisy digits', () => {
    const d = digits()
    const n = d.x.shape[0] ?? 0
    const clean = reshape(div(d.x, 16), [n, 1, 8, 8]) as Tensor
    const mask = cast(greater(clean, 0.4), 'float64') as Tensor
    const noisy = add(clean, mul(normal(key(5), [n, 1, 8, 8]), 0.3)) as Tensor
    const rows = toFlat(d.y as Tensor).map((_, i) => i)
    const rest = rows.filter((i) => i % 5 !== 0)
    const held = rows.filter((i) => i % 5 === 0)
    const net = uNet({ widths: [8, 16], key: key(0) })
    fit(net, xy(take(noisy, rest, 0), take(mask, rest, 0)), {
      loss: (p, t) => binaryCrossEntropyWithLogits(p, t),
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 3,
      batchSize: 64,
      key: key(1),
    })
    const predicted = toFlat(net.eval().forward(take(noisy, held, 0)) as Tensor)
    const truth = toFlat(take(mask, held, 0) as Tensor)
    let both = 0
    let either = 0
    for (const [i, logit] of predicted.entries()) {
      const p = logit > 0
      const t = truth[i] === 1
      if (p && t) both++
      if (p || t) either++
    }
    expect(both / either).toBeGreaterThan(0.77)
  })
})
