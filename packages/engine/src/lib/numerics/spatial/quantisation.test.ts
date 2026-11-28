// The k-means codebook pinned bit for bit: the trainer reads the data and the initial centroids from their storage and finds
// the final nearest centroid without a list per row; the pins were taken from the code before that change.

import { describe, expect, it } from 'vitest'
import { hashOf } from '../../../testing/pins.ts'
import { toJson } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import { tensor } from '../../tensor/index.ts'
import { type Codebook, kmeansCodebook } from './quantisation.ts'

describe('the k-means codebook is pinned bit for bit', () => {
  const bits = (book: Codebook): string =>
    hashOf(JSON.stringify(toJson([book.centroids.data, book.assignments, book.inertia, book.history, book.iterations])))
  const x = normal(key(4), [200, 3])

  it('from k-means++ seeding and from given centroids', () => {
    expect(bits(kmeansCodebook(x, 6, { key: key(2) }))).toBe('e45d14481e59d0a8')
    expect(
      bits(
        kmeansCodebook(x, 3, {
          init: [
            [0, 0, 0],
            [1, 1, 1],
            [-1, 0, 1],
          ],
          maxIterations: 4,
        }),
      ),
    ).toBe('7daec14cd30fde5a')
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
    expect(bits(book)).toBe('d7a9c0843b801718')
  })
})
