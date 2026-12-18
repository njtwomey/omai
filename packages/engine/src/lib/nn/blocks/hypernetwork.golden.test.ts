import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../../testing/golden.ts'
import type { Tensor } from '../../tensor/index.ts'
import { Tanh } from '../module/activations.ts'
import { Sequential } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { HyperNetwork } from './hypernetwork.ts'

const stateOf = (p: Readonly<Record<string, unknown>>): Record<string, Tensor> =>
  Object.fromEntries(Object.entries(p['state'] as Record<string, unknown>).map(([k, v]) => [k, decode(v) as Tensor]))

describe('hypernetwork against torch, with the same generator weights', () => {
  for (const c of loadFixture('nn/blocks/hypernetwork').cases) {
    it(c.name, () => {
      const target = new Sequential(new Linear(2, 4), new Tanh(), new Linear(4, 1))
      const net = new HyperNetwork(target, { conditionSize: 3, hidden: [8] }).loadStateDict(stateOf(c.params))
      const y = net.forward([decode(c.inputs[0]) as Tensor, decode(c.inputs[1]) as Tensor]) as Tensor
      expectMatches(y, c.output, c.rtol, c.atol, c.name)
    })
  }
})
