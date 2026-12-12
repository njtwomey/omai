import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { blobs } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { cutTree, linkageMatrix } from './hierarchical.ts'
import { gapStatistic, stabilityIndex } from './validity.ts'

const { data } = generate(blobs, { key: key(3), knobs: { n: 90, centers: 3, clusterStd: 0.5 } })
const ward = (rows: number[][], k: number): number[] =>
  cutTree(linkageMatrix(rows, 'ward'), rows.length, { nClusters: k })

describe('the validity indices with another clusterer', () => {
  it('finds three blobs by the gap statistic of Ward clustering, with the pooled dispersion of its labels', () => {
    const g = gapStatistic(data.x, [1, 2, 3, 4, 5], key(0), { references: 6, cluster: ward })
    expect(g.best).toBe(3)
    // The pooled within-cluster sum of squares of one cluster is the total sum of squares about the mean.
    const rows = data.x.shape[0] ?? 0
    expect(rows).toBe(90)
    expect(Math.exp(g.logDispersion[0] ?? 0)).toBeGreaterThan(Math.exp(g.logDispersion[2] ?? 0))
  })

  it('has the same pooled dispersion as the inertia of k-means when the clusterer is its labelling', () => {
    // Ward at k and k-means agree on well separated blobs, so the two logDispersion vectors agree at k = 3.
    const viaWard = gapStatistic(data.x, [3], key(0), { references: 2, cluster: ward })
    const viaKMeans = gapStatistic(data.x, [3], key(0), { references: 2 })
    expect(viaWard.logDispersion[0]).toBeCloseTo(viaKMeans.logDispersion[0] ?? 0, 6)
  })

  it('finds the stability index highest at the true k for Ward clustering', () => {
    const s = stabilityIndex(data.x, [2, 3, 5], key(0), { pairs: 5, cluster: ward })
    expect(s.best).toBe(3)
    expect(s.stability[1]).toBeGreaterThan(0.95)
  })
})

describe('a clustering built once per set', () => {
  it('gives the same gaps as cutting a new hierarchy for every k', () => {
    const { data } = generate(blobs, { key: key(3), knobs: { n: 45, centers: 3, clusterStd: 0.5 } })
    const ks = [1, 2, 3, 4]
    let built = 0
    const nested = {
      fit: (x: number[][]) => {
        built++
        const merges = linkageMatrix(x, 'average')
        return (k: number) => cutTree(merges, x.length, { nClusters: k })
      },
    }
    const each = (x: number[][], k: number) => cutTree(linkageMatrix(x, 'average'), x.length, { nClusters: k })
    const once = gapStatistic(data.x, ks, key(0), { references: 3, cluster: nested })
    expect(once).toEqual(gapStatistic(data.x, ks, key(0), { references: 3, cluster: each }))
    expect(built).toBe(4)
  })
})
