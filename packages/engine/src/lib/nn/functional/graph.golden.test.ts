import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../../testing/golden.ts'
import { item, type Tensor } from '../../tensor/index.ts'
import { attentionPool, diffPool } from './graph.ts'

describe('learnt graph poolings against torch, one graph at a time', () => {
  for (const c of loadFixture('nn/functional/graph_pooling').cases) {
    it(c.name, () => {
      const [x, a, s, present] = c.inputs.map((v) => decode(v as never) as Tensor) as Tensor[]
      const out = c.output as unknown as Record<string, never>
      const made =
        c.fn === 'diffPool'
          ? diffPool(x as Tensor, a as Tensor, s as Tensor, present)
          : attentionPool(x as Tensor, a as Tensor, s as Tensor)
      for (const [name, expected] of Object.entries(out)) {
        const got = made[name as keyof typeof made] as Tensor
        // A loss is one number; the rest are tensors.
        if (typeof expected === 'number') expect(item(got)).toBeCloseTo(expected, 12)
        else expectMatches(got, expected, 1e-12, 1e-12, `${c.name} ${name}`)
      }
    })
  }
})
