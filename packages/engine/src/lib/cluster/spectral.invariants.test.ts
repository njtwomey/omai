// Spectral clustering and the spectral start of kernel k-means: what they must give however often and in whatever order they are asked.
// The embedding does not depend on earlier calls (nothing it memoises may leak), a session read at an earlier step gives the same
// answer after it has moved on, a session run to its end is the fit of its key, and the spectral relaxation separates two rings,
// whatever the key of its k-means.
import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { blobs, circles } from '../datasets/index.ts'
import { adjustedRandScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { kernelKMeans, spectralRelaxation } from './kmeans-variants.ts'
import { spectralClustering, spectralClusteringEmbedding } from './spectral.ts'

/** Three blobs of normal points. */
function threeBlobs(seed: number, n: number): number[][] {
  const g = toFlat(normal(key(seed), [n, 2]))
  return Array.from({ length: n }, (_, i) => {
    const c = i % 3
    return [1.2 * c + 0.8 * (g[2 * i] ?? 0), (c === 1 ? 1 : -0.5) + 0.8 * (g[2 * i + 1] ?? 0)]
  })
}

const B = threeBlobs(3, 45)
const ring = generate(circles, { key: key(4), knobs: { n: 80, noise: 0.03, factor: 0.3 } }).data
const R = toArray(ring.x) as number[][]
const ringTruth = Array.from(toFlat(ring.y))
const ari = (truth: readonly number[], labels: readonly number[]): number =>
  adjustedRandScore(truth, labels).estimate.value
const nn = { nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 } as const

describe('spectral clustering', () => {
  it('the embedding is the same however often it is asked, and in whatever order of the affinities', () => {
    const first = [
      spectralClusteringEmbedding(B, { nClusters: 3, affinity: 'rbf', gamma: 0.5 }),
      spectralClusteringEmbedding(R, nn),
      spectralClusteringEmbedding(B, { nClusters: 2 }),
    ]
    const again = [
      spectralClusteringEmbedding(B, { nClusters: 2 }),
      spectralClusteringEmbedding(R, nn),
      spectralClusteringEmbedding(B, { nClusters: 3, affinity: 'rbf', gamma: 0.5 }),
    ].reverse()
    expect(again.map((e) => e.data)).toEqual(first.map((e) => e.data))
    expect(first[0]?.data.length).toBe(45 * 3)
  })

  it('a fit separates two rings, and the same key gives the same parameters every time', () => {
    const est = spectralClustering.with(nn)
    const f = est.fit({ x: R }, { key: key(4) })
    expect(ari(ringTruth, (f.params as { labels: number[] }).labels)).toBeGreaterThan(0.9)
    expect(stateToJson(est.fit({ x: R }, { key: key(4) }).params as never)).toEqual(stateToJson(f.params as never))
  })

  it('with several starts of the k-means on one embedding, three blobs are found', () => {
    const f = spectralClustering.with({ nClusters: 3, gamma: 0.5, nInit: 2 }).fit({ x: B }, { key: key(9) })
    const labels = Array.from(toFlat(f.predict?.(B) as never))
    expect(
      ari(
        Array.from({ length: 45 }, (_, i) => i % 3),
        labels,
      ),
    ).toBeGreaterThan(0.5)
  })

  it('a session read at an earlier step gives the same state after it has moved on, and run to its end it is the fit', () => {
    const est = spectralClustering.with(nn)
    const s = est.session({ x: R }, { key: key(6), logs: 'all' })
    s.advance({ steps: 2 })
    const early = stateToJson(s.stateAt(1))
    s.advance({ steps: 30 })
    expect(stateToJson(s.stateAt(1))).toEqual(early)
    expect(stateToJson(s.fittedAt(s.t).params as never)).toEqual(
      stateToJson(est.fit({ x: R }, { key: key(6) }).params as never),
    )
  })
})

describe('the spectral start of kernel k-means', () => {
  const sep = generate(blobs, { key: key(3), knobs: { n: 90, centers: 3, clusterStd: 0.5 } }).data
  const S = toArray(sep.x) as number[][]
  const truth = Array.from(toFlat(sep.y))
  const gram = (x: number[][], gamma: number): number[] =>
    x.flatMap((a) =>
      x.map((b) => Math.exp(-gamma * ((a[0] ?? 0) - (b[0] ?? 0)) ** 2 - gamma * ((a[1] ?? 0) - (b[1] ?? 0)) ** 2)),
    )

  it('the relaxation labels separate three blobs, whatever the key, asked twice', () => {
    const labels = (k: number): number[] => spectralRelaxation(gram(S, 0.3), S.length, 3, key(k))
    expect(ari(truth, labels(0))).toBeGreaterThan(0.9)
    // Another key may name the groups differently, but finds the same partition.
    expect(ari(labels(0), labels(7))).toBe(1)
    expect(labels(0)).toEqual(labels(0))
  })

  it('kernel k-means from the spectral start separates the blobs, and its parameters do not change when it is fitted again', () => {
    const est = kernelKMeans.with({ nClusters: 3, gamma: 0.3, init: 'spectral', nInit: 2 })
    const f = est.fit({ x: S }, { key: key(8) })
    expect(ari(truth, (f.params as { labels: number[] }).labels)).toBeGreaterThan(0.9)
    expect(stateToJson(est.fit({ x: S }, { key: key(8) }).params as never)).toEqual(stateToJson(f.params as never))
  })
})
