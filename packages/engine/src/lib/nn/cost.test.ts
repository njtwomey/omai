import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { type LayerSpec, layerCost, networkCost } from './cost.ts'
import { ReLU } from './module/activations.ts'
import { Sequential } from './module/containers.ts'
import { Conv2d } from './module/conv.ts'
import { Flatten, Linear } from './module/layers.ts'
import type { Module } from './module/module.ts'
import { BatchNorm2d } from './module/normalisation.ts'
import { MaxPool2d } from './module/pooling.ts'
import { receptiveFieldOf } from './receptive-field.ts'

const conv = (
  outChannels: number,
  kernel: number,
  more: Partial<Extract<LayerSpec, { kind: 'conv' }>> = {},
): LayerSpec => ({
  kind: 'conv',
  outChannels,
  kernel,
  ...more,
})
const relu: LayerSpec = { kind: 'activation' }
const pool: LayerSpec = { kind: 'pool', kernel: 2 }

// torchvision's VGG-16 (configuration D) and AlexNet, as layer descriptions.
const vgg16: LayerSpec[] = [
  ...[64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'].flatMap((v) =>
    v === 'M' ? [pool] : [conv(v as number, 3, { padding: 1 }), relu],
  ),
  { kind: 'adaptivePool', output: 7 },
  { kind: 'flatten' },
  { kind: 'dense', outFeatures: 4096 },
  relu,
  { kind: 'dropout' },
  { kind: 'dense', outFeatures: 4096 },
  relu,
  { kind: 'dropout' },
  { kind: 'dense', outFeatures: 1000 },
]
const alexnet: LayerSpec[] = [
  conv(64, 11, { stride: 4, padding: 2 }),
  relu,
  { kind: 'pool', kernel: 3, stride: 2 },
  conv(192, 5, { padding: 2 }),
  relu,
  { kind: 'pool', kernel: 3, stride: 2 },
  conv(384, 3, { padding: 1 }),
  relu,
  conv(256, 3, { padding: 1 }),
  relu,
  conv(256, 3, { padding: 1 }),
  relu,
  { kind: 'pool', kernel: 3, stride: 2 },
  { kind: 'adaptivePool', output: 6 },
  { kind: 'flatten' },
  { kind: 'dropout' },
  { kind: 'dense', outFeatures: 4096 },
  relu,
  { kind: 'dropout' },
  { kind: 'dense', outFeatures: 4096 },
  relu,
  { kind: 'dense', outFeatures: 1000 },
]

describe('network cost from a description', () => {
  it("gives torchvision's parameter counts and multiply-adds for VGG-16 and AlexNet at 224 x 224", () => {
    // torchvision's model table: VGG16 138,357,544 parameters and 15.47 G multiply-adds (its "GFLOPS"), AlexNet
    // 61,100,840 and 0.71 G.
    const v = networkCost(vgg16, [3, 224, 224])
    expect(v.params).toBe(138_357_544)
    expect((v.multiplyAdds / 1e9).toFixed(2)).toBe('15.47')
    expect(v.outputShape).toEqual([1000])
    const a = networkCost(alexnet, [3, 224, 224])
    expect(a.params).toBe(61_100_840)
    expect((a.multiplyAdds / 1e9).toFixed(2)).toBe('0.71')
    // Receptive fields of the last pooling layer (Araujo, Norris and Sim 2019, table 1): VGG-16 212, AlexNet 195.
    const lastPool = (rows: typeof v.layers): number[] => [
      ...(rows.filter((r) => r.kind === 'pool').at(-1)?.receptiveField?.size ?? []),
    ]
    expect(lastPool(v.layers)).toEqual([212, 212])
    expect(lastPool(a.layers)).toEqual([195, 195])
    expect(v.layers.find((r) => r.kind === 'dense')?.receptiveField).toBeUndefined()
  })

  it('agrees with the built modules on parameters, output shapes and receptive fields', () => {
    const specs: LayerSpec[] = [
      conv(6, 3, { stride: 2, padding: 1 }),
      { kind: 'norm' },
      relu,
      conv(6, 3, { groups: 3, dilation: 2, bias: false }),
      { kind: 'pool', kernel: 2 },
      { kind: 'flatten' },
      { kind: 'dense', outFeatures: 5 },
    ]
    const modules: Module<never, unknown>[] = [
      new Conv2d(3, 6, 3, { stride: 2, padding: 1, key: key(0) }),
      new BatchNorm2d(6),
      new ReLU(),
      new Conv2d(6, 6, 3, { groups: 3, dilation: 2, bias: false, key: key(1) }),
      new MaxPool2d(2),
      new Flatten(),
      new Linear(6 * 3 * 3, 5, { key: key(2) }),
    ]
    const cost = networkCost(specs, [3, 20, 20])
    let shape = [1, 3, 20, 20]
    for (const [i, m] of modules.entries()) {
      const row = cost.layers[i]
      shape = m.outputShape(shape)
      expect(row?.params).toBe(m.parameterCount())
      expect([1, ...(row?.outputShape ?? [])]).toEqual(shape)
    }
    const fields = receptiveFieldOf(new Sequential(...(modules.slice(0, 5) as Module[])))
    expect(cost.layers[4]?.receptiveField).toEqual(fields.at(-1))
    expect(cost.layers[4]?.receptiveField?.size).toEqual([13, 13])
    expect(cost.layers[6]?.receptiveField).toBeUndefined()
  })

  it('counts multiply-adds by the formulas: depthwise, dense on the last axis, normalisation per element', () => {
    // A depthwise 3 x 3 convolution on [8, 10, 10] with padding 1: 8 x 100 x 9 multiply-adds and 8 x 9 + 8 parameters.
    expect(layerCost(conv(8, 3, { groups: 8, padding: 1 }), [8, 10, 10])).toEqual({
      params: 80,
      multiplyAdds: 7200,
      outputShape: [8, 10, 10],
    })
    expect(layerCost({ kind: 'dense', outFeatures: 3, bias: false }, [5, 4])).toEqual({
      params: 12,
      multiplyAdds: 60,
      outputShape: [5, 3],
    })
    expect(layerCost({ kind: 'norm', over: 'feature' }, [5, 4]).params).toBe(8)
    expect(layerCost({ kind: 'norm' }, [5, 4]).multiplyAdds).toBe(20)
    expect(layerCost(conv(4, 3, { padding: 'same', stride: 1 }), [2, 7, 9]).outputShape).toEqual([4, 7, 9])
    expect(layerCost({ kind: 'sequence', layers: [conv(4, 3), relu, conv(2, 1)] }, [1, 5, 5])).toEqual({
      params: 40 + 10,
      multiplyAdds: 4 * 9 * 9 + 2 * 4 * 9,
      outputShape: [2, 3, 3],
    })
    expect(() => layerCost(conv(4, 7), [1, 5, 5])).toThrow(/does not fit/)
    expect(() => layerCost(conv(4, 3, { groups: 3 }), [4, 5, 5])).toThrow(/groups/)
  })
})
