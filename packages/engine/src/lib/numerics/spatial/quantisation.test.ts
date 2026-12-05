// The k-means codebook: the trainer reads the data and the initial centroids from their storage and finds the final nearest centroid
// without a list per row. Whatever it reads, the result must be what Lloyd's algorithm leaves: every point at its nearest centroid, the
// inertia the sum of the squared distances to those centroids, the history never rising, and at a fixed point every centroid the mean of
// its points.

import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { tensor, toFlat } from '../../tensor/index.ts'
import { type Codebook, kmeansCodebook } from './quantisation.ts'

describe('the k-means codebook', () => {
  const x = normal(key(4), [200, 3])
  const points = toFlat(x)
  const squared = (p: number, c: number[]): number => {
    let total = 0
    for (let k = 0; k < 3; k++) total += ((points[p * 3 + k] as number) - (c[k] as number)) ** 2
    return total
  }
  const centroidsOf = (book: Codebook): number[][] => {
    const flat = toFlat(book.centroids)
    return Array.from({ length: flat.length / 3 }, (_, i) => flat.slice(i * 3, i * 3 + 3))
  }

  function check(book: Codebook, converged: boolean): void {
    const centres = centroidsOf(book)
    let inertia = 0
    for (let p = 0; p < 200; p++) {
      const own = squared(p, centres[book.assignments[p] as number] as number[])
      for (const c of centres) expect(own).toBeLessThanOrEqual(squared(p, c) + 1e-12)
      inertia += own
    }
    expect(book.history.length).toBe(book.iterations)
    for (let i = 1; i < book.history.length; i++)
      expect(book.history[i] as number).toBeLessThanOrEqual((book.history[i - 1] as number) + 1e-9)
    if (converged) {
      expect(book.inertia).toBeCloseTo(inertia, 6)
      // A fixed point of Lloyd's step: every centroid is the mean of the points assigned to it.
      for (const [c, centre] of centres.entries()) {
        const mine = Array.from({ length: 200 }, (_, p) => p).filter((p) => book.assignments[p] === c)
        if (mine.length === 0) continue
        for (let k = 0; k < 3; k++) {
          const mean = mine.reduce((a, p) => a + (points[p * 3 + k] as number), 0) / mine.length
          expect(Math.abs((centre[k] as number) - mean)).toBeLessThan(1e-2)
        }
      }
    }
  }

  it('from k-means++ seeding: a Lloyd fixed point, from one key the same codebook', () => {
    const book = kmeansCodebook(x, 6, { key: key(2) })
    check(book, true)
    expect(Array.from(toFlat(kmeansCodebook(x, 6, { key: key(2) }).centroids))).toEqual(
      Array.from(toFlat(book.centroids)),
    )
    expect(new Set(Array.from(book.assignments)).size).toBe(6)
  })

  it('from given centroids and a cap of four iterations: every point at its nearest centroid, the inertia never rising', () => {
    const book = kmeansCodebook(x, 3, {
      init: [
        [0, 0, 0],
        [1, 1, 1],
        [-1, 0, 1],
      ],
      maxIterations: 4,
    })
    expect(book.iterations).toBeLessThanOrEqual(4)
    check(book, false)
  })

  it('one centroid is the mean of everything, and as many centroids as points leave no inertia', () => {
    const one = kmeansCodebook(x, 1, { key: key(1) })
    for (let k = 0; k < 3; k++) {
      let mean = 0
      for (let p = 0; p < 200; p++) mean += (points[p * 3 + k] as number) / 200
      expect(toFlat(one.centroids)[k] as number).toBeCloseTo(mean, 12)
    }
    const few = normal(key(9), [6, 2])
    expect(kmeansCodebook(few, 6, { key: key(1) }).inertia).toBeCloseTo(0, 10)
  })

  it('a NaN distance is the nearest, as argminOf has it', () => {
    const withNaN = tensor([
      [0, 0],
      [Number.NaN, 1],
      [5, 5],
      [5, 6],
    ])
    const book = kmeansCodebook(withNaN, 2, {
      init: [
        [0, 0],
        [5, 5],
      ],
      maxIterations: 3,
    })
    // The NaN row pulls centroid 0 to NaN, whose distance to every row is NaN: every row ends at centroid 0.
    expect(Array.from(book.assignments)).toEqual([0, 0, 0, 0])
    expect(book.inertia).toBeNaN()
    // The NaN row makes the first coordinate of the centroid it joins NaN, and that centroid stays NaN.
    expect(toFlat(book.centroids)[0]).toBeNaN()
  })
})
