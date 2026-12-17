import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../../testing/golden.ts'
import type { Tensor } from '../../tensor/index.ts'
import type { Module } from '../module/module.ts'
import { gMlp, leNet, resNet, uNet, vgg, visionTransformer } from './image-networks.ts'

const stateOf = (p: Readonly<Record<string, unknown>>): Record<string, Tensor> =>
  Object.fromEntries(Object.entries(p['state'] as Record<string, unknown>).map(([k, v]) => [k, decode(v) as Tensor]))

const image = (channels: number): { channels: number; height: number; width: number } => ({
  channels,
  height: 8,
  width: 8,
})

/** The small networks the oracle builds in torch, by the same names. */
const networks: Readonly<Record<string, () => Module>> = {
  lenet: () => leNet({ image: image(2), classes: 3, filters: [3, 4], hidden: [8, 6] }),
  vgg: () => vgg({ classes: 3, widths: [3, 4], depth: 2, hidden: [6] }),
  resnet: () => resNet({ classes: 3, widths: [3, 5], depth: 2 }),
  'vit/cls': () =>
    visionTransformer({ image: image(2), classes: 3, patchSize: 4, dim: 8, depth: 2, heads: 2, ffDim: 12 }),
  'vit/mean': () =>
    visionTransformer({
      image: image(2),
      classes: 3,
      patchSize: 4,
      dim: 8,
      depth: 2,
      heads: 2,
      ffDim: 12,
      pooling: 'mean',
    }),
  gmlp: () => gMlp({ image: image(2), classes: 3, patchSize: 4, dim: 8, depth: 2, ffDim: 12 }),
  unet: () => uNet({ outChannels: 2, widths: [2, 4, 6] }),
}

describe('named image networks against torch, with the same weights', () => {
  for (const c of loadFixture('nn/blocks/image_networks').cases) {
    it(c.name, () => {
      const build = networks[c.name.slice(0, c.name.lastIndexOf('/'))] as () => Module
      const net = build().loadStateDict(stateOf(c.params))
      if (c.params['training'] !== true) net.eval()
      expectMatches(net.forward(decode(c.inputs[0]) as Tensor) as Tensor, c.output, c.rtol, c.atol, c.name)
    })
  }
})
