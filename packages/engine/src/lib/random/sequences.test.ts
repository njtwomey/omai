import { describe, expect, it } from 'vitest'
import { maxOf } from '../base/index.ts'
import { toFlat } from '../tensor/index.ts'
import { uniform } from './continuous.ts'
import { key } from './key.ts'
import { halton, maxGap, randomShift, scrambledHalton, starDiscrepancy } from './sequences.ts'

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

describe('randomShift', () => {
  const points = [
    [0.1, 0.9],
    [0.4, 0.2],
    [0.75, 0.55],
  ]

  it('adds one vector to every point modulo 1, so the points stay in the cube and keep their differences', () => {
    const shifted = toFlat(randomShift(key(5), points))
    expect(shifted.every((v) => v >= 0 && v < 1)).toBe(true)
    const wrap = (v: number): number => v - Math.floor(v)
    for (const j of [0, 1]) {
      const shift = wrap((shifted[j] ?? 0) - (points[0]?.[j] ?? 0))
      for (let i = 1; i < 3; i++) {
        expect(wrap((shifted[2 * i + j] ?? 0) - (points[i]?.[j] ?? 0))).toBeCloseTo(shift, 12)
      }
    }
  })

  it('is a function of the key, and different keys give different shifts', () => {
    expect(toFlat(randomShift(key(5), points))).toEqual(toFlat(randomShift(key(5), points)))
    expect(toFlat(randomShift(key(5), points))).not.toEqual(toFlat(randomShift(key(6), points)))
  })

  it('has a mean of the shifted points that is uniform: the average of many shifts of one point is a half', () => {
    const draws = Array.from({ length: 400 }, (_, i) => toFlat(randomShift(key(i), [[0.3]]))[0] ?? 0)
    expect(draws.reduce((a, b) => a + b, 0) / draws.length).toBeCloseTo(0.5, 1)
  })

  it('refuses points that are not a matrix', () => {
    expect(() => randomShift(key(0), [0.1, 0.2])).toThrow(expect.objectContaining({ code: 'shape' }))
  })
})

describe('maxGap', () => {
  it('counts the ends of the unit interval and takes the values in any order', () => {
    expect(maxGap([0.125, 0.375, 0.625, 0.875])).toBeCloseTo(0.25, 12)
    expect(maxGap([0.5])).toBe(0.5)
    expect(maxGap([0.9, 0.1, 0.5])).toBeCloseTo(0.4, 12)
    expect(maxGap([0, 1])).toBe(1)
    expect(maxGap([0.2, 0.2, 0.2])).toBeCloseTo(0.8, 12)
  })

  it('is smallest for equispaced midpoints, 1 / n, and larger for any other n points', () => {
    const n = 8
    const mids = Array.from({ length: n }, (_, i) => (i + 0.5) / n)
    expect(maxGap(mids)).toBeCloseTo(1 / n, 12)
    expect(maxGap(toFlat(uniform(key(2), [n])))).toBeGreaterThan(1 / n)
  })

  it('refuses nothing and values outside the interval', () => {
    expect(() => maxGap([])).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => maxGap([0.5, 1.2])).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
