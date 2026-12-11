import { describe, expect, it } from 'vitest'
import { key, normal, uniform } from '../random/index.ts'
import { add, concat, mul, tensor, toArray } from '../tensor/index.ts'
import { hopkinsStatistic } from './tendency.ts'

const uniformCloud = uniform(key(1), [300, 2])
// Three tight blobs of 100 points.
const blobs = concat(
  [0, 1, 2].map((c) => add(mul(normal(key(10 + c), [100, 2]), 0.05), tensor([[c * 0.4, (c % 2) * 0.5]]))),
  0,
)
// A grid of 17 by 17 points: more regular than uniform.
const grid = tensor(Array.from({ length: 289 }, (_, i) => [Math.floor(i / 17) / 16, (i % 17) / 16]))

describe('hopkinsStatistic', () => {
  it('is about one half for uniform data, near one for clustered data and below one half for a regular grid', () => {
    const flat = hopkinsStatistic(uniformCloud, { key: key(2), reps: 20 })
    expect(flat.statistic).toBeGreaterThan(0.4)
    expect(flat.statistic).toBeLessThan(0.62)
    expect(hopkinsStatistic(blobs, { key: key(2), reps: 10 }).statistic).toBeGreaterThan(0.85)
    expect(hopkinsStatistic(grid, { key: key(2), reps: 10 }).statistic).toBeLessThan(0.4)
  })

  it('is the ratio of the sums of d-th powers of the two distances, worked by hand on a line', () => {
    // Six points on a line: the replicate is u / (u + w) with u the distance of a reference point and w the nearest-neighbour gaps.
    const line = [[0], [1], [2], [3], [4], [5]]
    const r = hopkinsStatistic(line, { key: key(3), m: 2, reps: 1 })
    expect(r.replicates.length).toBe(1)
    // Every data point has a nearest other point at distance 1; a reference point is at most 0.5 from the data on [0, 5].
    const h = r.statistic
    expect(h).toBeGreaterThan(0)
    expect(h).toBeLessThanOrEqual(0.5 / (0.5 + (2 * 1) / 2 + 1e-300) + 1e-12)
    expect(r.statistic).toBe(r.replicates[0])
  })

  it('averages its replicates, and is a function of the key', () => {
    const a = hopkinsStatistic(uniformCloud, { key: key(5), reps: 6 })
    expect(a.statistic).toBeCloseTo(a.replicates.reduce((s, v) => s + v, 0) / 6, 14)
    expect(hopkinsStatistic(uniformCloud, { key: key(5), reps: 6 }).replicates).toEqual(a.replicates)
    expect(hopkinsStatistic(uniformCloud, { key: key(6), reps: 6 }).replicates).not.toEqual(a.replicates)
  })

  it('does not mistake a tilted uniform strip for clusters when the reference box follows the principal axes', () => {
    // A uniform strip along the diagonal: points (t, t) plus small uniform noise across it.
    const t = toArray(uniform(key(7), [300, 2])) as number[][]
    const strip = tensor(t.map(([a = 0, b = 0]) => [a + 0.05 * b, a - 0.05 * b]))
    const box = hopkinsStatistic(strip, { key: key(8), reps: 20 }).statistic
    const axes = hopkinsStatistic(strip, { key: key(8), reps: 20, reference: 'pca-box' }).statistic
    expect(box).toBeGreaterThan(0.75)
    expect(axes).toBeLessThan(box - 0.1)
    expect(axes).toBeGreaterThan(0.4)
    expect(axes).toBeLessThan(0.62)
  })

  it('validates its inputs', () => {
    expect(() =>
      hopkinsStatistic(
        [
          [1, 2],
          [3, 4],
        ],
        { key: key(0) },
      ),
    ).toThrow(/three points/)
    expect(() => hopkinsStatistic([1, 2, 3, 4], { key: key(0) })).toThrow(/matrix/)
    expect(() => hopkinsStatistic(uniformCloud, { key: key(0), m: 300 })).toThrow(/from 1 to 299/)
  })
})
