import { describe, expect, it } from 'vitest'
import { decode, loadFixture } from '../../testing/golden.ts'
import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { gittinsIndex, gittinsIndices } from './gittins.ts'

learnGolden('the Gittins index against numpy and scipy', 'rl/gittins', {
  index: (_inputs, p) => ({
    index: [
      gittinsIndex(num(p, 'a'), num(p, 'b'), { discount: num(p, 'discount'), horizon: num(p, 'horizon'), tol: 1e-8 }),
    ],
  }),
})

describe('the Gittins indices of many arms at once, on the same grid of posteriors', () => {
  const cases = loadFixture('rl/gittins').cases
  for (const discount of [...new Set(cases.map((c) => c.params['discount'] as number))]) {
    it(`discount ${discount}`, () => {
      const grid = cases.filter((c) => c.params['discount'] === discount)
      const horizon = grid[0]?.params['horizon'] as number
      const found = toFlat(
        gittinsIndices(
          grid.map((c) => c.params['a'] as number),
          grid.map((c) => c.params['b'] as number),
          { discount, horizon, tol: 1e-8 },
        ),
      ) as number[]
      for (const [i, c] of grid.entries()) {
        const want = toFlat(decode((c.output as { index: unknown }).index) as Tensor)[0] as number
        expect(Math.abs((found[i] as number) - want)).toBeLessThan(1e-6)
      }
    })
  }
})
