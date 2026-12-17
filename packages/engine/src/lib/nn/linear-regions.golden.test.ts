import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, take, toArray, toFlat } from '../tensor/index.ts'
import { activationPatterns, linearRegions } from './linear-regions.ts'
import { LeakyReLU, ReLU } from './module/activations.ts'
import { Sequential } from './module/containers.ts'
import { Conv2d } from './module/conv.ts'
import { Flatten, Linear } from './module/layers.ts'
import type { Module } from './module/module.ts'
import { AvgPool2d } from './module/pooling.ts'

const stateOf = (p: Readonly<Record<string, unknown>>): Record<string, Tensor> =>
  Object.fromEntries(Object.entries(p['state'] as Record<string, unknown>).map(([k, v]) => [k, decode(v) as Tensor]))

/** The two networks the oracle builds in torch, by the same names. */
const networks: Readonly<Record<string, () => Module>> = {
  dense: () => new Sequential(new Linear(3, 6), new ReLU(), new Linear(6, 5), new LeakyReLU(0.1), new Linear(5, 2)),
  convolutional: () =>
    new Sequential(new Conv2d(1, 2, 3, { padding: 1 }), new ReLU(), new AvgPool2d(2), new Flatten(), new Linear(8, 3)),
}

describe('linear regions against torch patterns and Jacobians', () => {
  for (const c of loadFixture('nn/linear_regions').cases) {
    it(c.name, () => {
      const net = (networks[c.name] as () => Module)().loadStateDict(stateOf(c.params))
      const x = decode(c.inputs[0]) as Tensor
      const wanted = c.output as Readonly<Record<string, unknown>>
      const patterns = toArray(decode(wanted['patterns']) as Tensor) as number[][]
      expect(toArray(activationPatterns(net, x).patterns)).toEqual(patterns)
      const found = linearRegions(net, x)
      expect(found.count).toBe(new Set(patterns.map((row) => row.join())).size)
      const region = toFlat(found.region)
      expect(toArray(take(found.patterns, region, 0) as Tensor)).toEqual(patterns)
      // Every input's own slopes and offsets are those of its region.
      expectMatches(take(found.slopes, region, 0) as Tensor, wanted['slopes'], c.rtol, c.atol, `${c.name} slopes`)
      expectMatches(take(found.offsets, region, 0) as Tensor, wanted['offsets'], c.rtol, c.atol, `${c.name} offsets`)
    })
  }
})
