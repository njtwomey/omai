import { describe, expect, it } from 'vitest'
import { maxOf } from '../base/index.ts'
import { toFlat } from '../tensor/index.ts'
import { uniform } from './continuous.ts'
import { key } from './key.ts'
import { halton, scrambledHalton, starDiscrepancy } from './sequences.ts'

describe('scrambledHalton', () => {
  it('keeps the stratification of each base', () => {
    const x = scrambledHalton(key(3), 27, 2)
    const v = toFlat(x)
    // Base 2: the first 16 points hold one per sixteenth; base 3: the first 27 one per twenty-seventh.
    const first = Array.from({ length: 16 }, (_, i) => Math.floor((v[2 * i] ?? 0) * 16)).sort((a, b) => a - b)
    expect(first).toEqual(Array.from({ length: 16 }, (_, i) => i))
    const second = Array.from({ length: 27 }, (_, i) => Math.floor((v[2 * i + 1] ?? 0) * 27)).sort((a, b) => a - b)
    expect(second).toEqual(Array.from({ length: 27 }, (_, i) => i))
  })

  it('is keyed, moves the origin and stays low-discrepancy', () => {
    expect(toFlat(scrambledHalton(key(1), 5, 3))).toEqual(toFlat(scrambledHalton(key(1), 5, 3)))
    expect(toFlat(scrambledHalton(key(1), 1, 2))).not.toEqual([0, 0])
    const n = 128
    const quasi = starDiscrepancy(scrambledHalton(key(2), n, 2))
    const plain = starDiscrepancy(halton(n, 2))
    const random = starDiscrepancy(uniform(key(2), [n, 2]))
    expect(quasi).toBeLessThan(random)
    expect(quasi).toBeLessThan(3 * plain)
  })
})

describe('starDiscrepancy', () => {
  it('in one dimension is 1 / (2n) + max |x_(i) - (2i - 1) / (2n)| (Niederreiter, theorem 2.6)', () => {
    for (const seed of [0, 1, 2]) {
      const n = 20
      const x = toFlat(uniform(key(seed), [n, 1])).sort((a, b) => a - b)
      const closed = 1 / (2 * n) + maxOf(x.map((v, i) => Math.abs(v - (2 * i + 1) / (2 * n))))
      expect(starDiscrepancy(x.map((v) => [v]))).toBeCloseTo(closed, 14)
    }
  })

  it('a single point and a refusal of huge sets', () => {
    expect(starDiscrepancy([[0.5, 0.5]])).toBe(0.75)
    expect(starDiscrepancy([[0, 0]])).toBe(1)
    expect(() => starDiscrepancy([[1.5, 0]])).toThrow(/\[0, 1\]/)
    expect(() => starDiscrepancy(uniform(key(0), [500, 3]))).toThrow(/too many/)
  })
})
