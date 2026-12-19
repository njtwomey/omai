import { describe, expect, it } from 'vitest'
import { loadFixture } from '../../testing/golden.ts'
import { gittinsIndices } from '../rl/gittins.ts'
import { toFlat } from '../tensor/index.ts'

describe('Gittins indices against the restart formulation (Katehakis and Veinott)', () => {
  for (const c of loadFixture('agents/gittins').cases) {
    it(c.name, () => {
      const [alpha, beta] = c.inputs.map((x) => (x as { data: number[] }).data) as [number[], number[]]
      const expected = (c.output as { data: number[] }).data
      const found = toFlat(
        gittinsIndices(alpha, beta, {
          discount: c.params['discount'] as number,
          horizon: c.params['horizon'] as number,
          tol: 1e-7,
        }),
      )
      expect(found).toHaveLength(expected.length)
      for (const [i, x] of found.entries()) expect(Math.abs(x - (expected[i] ?? 0))).toBeLessThan(c.atol)
    })
  }
})
