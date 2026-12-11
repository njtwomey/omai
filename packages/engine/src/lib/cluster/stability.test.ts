import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { blobs } from '../datasets/index.ts'
import { key, uniform } from '../random/index.ts'
import { toArray } from '../tensor/index.ts'
import { cutTree, linkageMatrix } from './hierarchical.ts'
import { clusterwiseStability } from './stability.ts'

const { data } = generate(blobs, { key: key(3), knobs: { n: 90, centers: 3, clusterStd: 0.5 } })

/** Ward clustering cut at k clusters, as a clusterer for the stability index. */
const ward =
  (k: number) =>
  (rows: number[][]): number[] =>
    cutTree(linkageMatrix(rows, 'ward'), rows.length, { nClusters: k })

describe('clusterwiseStability', () => {
  it('finds three well separated blobs stable under bootstrap and subsampling', () => {
    for (const scheme of ['bootstrap', 'subsample'] as const) {
      const s = clusterwiseStability(data.x, ward(3), { key: key(1), reps: 12, scheme })
      expect(s.clusters).toEqual([0, 1, 2])
      expect(s.size.reduce((a, b) => a + b, 0)).toBe(90)
      for (const j of s.jaccard) expect(j).toBeGreaterThan(0.95)
      expect(s.dissolved).toEqual([0, 0, 0])
      expect(s.recovered).toEqual([12, 12, 12])
    }
  })

  it('finds clusters of structureless data much less stable than clusters of blobs', () => {
    const noise = toArray(uniform(key(4), [90, 2])) as number[][]
    const stableBlobs = clusterwiseStability(data.x, ward(3), { key: key(1), reps: 12 })
    const unstable = clusterwiseStability(noise, ward(3), { key: key(1), reps: 12 })
    const mean = (v: number[]): number => v.reduce((a, b) => a + b, 0) / v.length
    expect(mean(unstable.jaccard)).toBeLessThan(mean(stableBlobs.jaccard) - 0.15)
  })

  it('has Jaccard exactly one for a clusterer that does not depend on the sample', () => {
    const x = [[0], [0.1], [0.2], [0.3], [10], [10.1], [10.2], [10.3]]
    const split = (rows: number[][]): number[] => rows.map((r) => ((r[0] ?? 0) > 5 ? 1 : 0))
    const s = clusterwiseStability(x, split, { key: key(0), reps: 7 })
    expect(s.jaccard).toEqual([1, 1])
    expect(s.size).toEqual([4, 4])
  })

  it('has Jaccard low for labels that are random, and treats negative labels as noise', () => {
    // A clusterer that labels rows by a hash of their value: the clusters of the full data do not reappear in resamples.
    const scatter = (rows: number[][]): number[] => rows.map((r, i) => (Math.floor((r[0] ?? 0) * 1000) + i) % 3)
    const x = Array.from({ length: 40 }, (_, i) => [i * 0.37])
    const s = clusterwiseStability(x, scatter, { key: key(0), reps: 10 })
    for (const j of s.jaccard) expect(j).toBeLessThan(0.7)
    const withNoise = (rows: number[][]): number[] => rows.map((r) => ((r[0] ?? 0) > 5 ? 0 : -1))
    const t = clusterwiseStability([[0], [1], [2], [3], [9], [10], [11], [12]], withNoise, { key: key(0), reps: 4 })
    expect(t.clusters).toEqual([0])
    expect(t.jaccard).toEqual([1])
  })

  it('is a function of the key', () => {
    const a = clusterwiseStability(data.x, ward(4), { key: key(2), reps: 8 })
    const b = clusterwiseStability(data.x, ward(4), { key: key(2), reps: 8 })
    const c = clusterwiseStability(data.x, ward(4), { key: key(3), reps: 8 })
    expect(a.jaccard).toEqual(b.jaccard)
    expect(a.jaccard).not.toEqual(c.jaccard)
  })

  it('validates its inputs', () => {
    expect(() => clusterwiseStability(data.x, ward(3), { key: key(0), reps: 0 })).toThrow(/reps/)
    expect(() => clusterwiseStability(data.x, ward(3), { key: key(0), fraction: 1.5 })).toThrow(/fraction/)
    expect(() => clusterwiseStability(data.x, () => [0, 1], { key: key(0) })).toThrow(/one label per row/)
  })
})
