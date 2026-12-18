import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { circles } from '../datasets/index.ts'
import { spectralEmbedding } from '../graph/index.ts'
import { adjustedRandScore } from '../metrics/index.ts'
import { key } from '../random/index.ts'
import { asTensor, fromStorage, reshape, toArray, toFlat } from '../tensor/index.ts'
import { affinityMatrix, spectralClustering, spectralClusteringEmbedding } from './spectral.ts'

const ring = generate(circles, { key: key(4), knobs: { n: 80, noise: 0.03, factor: 0.3 } }).data

describe('spectral clustering', () => {
  it('takes a precomputed affinity as a matrix or as the flat values affinityMatrix returns', () => {
    const x = [[0], [0.1], [0.3], [5], [5.1], [5.3]]
    const flat = affinityMatrix(x, 'rbf', { gamma: 1 })
    const square = toArray(reshape(asTensor(flat), [6, 6])) as number[][]
    const options = { nClusters: 2, affinity: 'precomputed' } as const
    const e = spectralClusteringEmbedding(flat, options)
    expect(e.data).toEqual(spectralClusteringEmbedding(square, options).data)
    expect(e.rows).toHaveLength(6)
    expect(e.rows.flat()).toEqual(e.data)
    expect(affinityMatrix(flat, 'precomputed')).toEqual(flat)
    expect(() => spectralClusteringEmbedding([1, 2, 3], options)).toThrow(/n \* n/)
  })

  it('separates concentric circles with a neighbour graph; the embedding has one column per cluster', () => {
    const f = spectralClustering
      .with({ nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 })
      .fit(ring, { key: key(5) })
    expect(adjustedRandScore(ring.y, f.params.labels).estimate.value).toBeGreaterThan(0.95)
    const e = spectralClusteringEmbedding(ring.x, { nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 })
    expect(e.data.length).toBe(160)
    expect(toFlat(f.predict(ring.x))).toEqual(f.params.labels)
  })

  it('a session steps the k-means on the embedding and can be probed early', () => {
    const s = spectralClustering.with({ nClusters: 2, gamma: 5 }).session(ring, { key: key(1), logs: 'all' })
    s.advance({ steps: 1 })
    expect((s.probe(1, 'model/assignments') as number[]).length).toBe(80)
  })

  it('the embedding is what the eigenvectors of the Laplacian give, however often it is asked for and whatever is done to the rows', () => {
    const direct = (x: number[][], options: { gamma: number; nClusters: number }): number[] => {
      const n = x.length
      const a = affinityMatrix(x, 'rbf', { gamma: options.gamma })
      for (let i = 0; i < n; i++) a[i * n + i] = 0
      return toFlat(
        spectralEmbedding(fromStorage(Float64Array.from(a), [n, n], 'float64'), options.nClusters, {
          rowNormalise: true,
        }),
      )
    }
    const x = [[0], [0.1], [0.2], [5], [5.1], [5.3], [9], [9.2]]
    const options = { nClusters: 2, gamma: 1 }
    expect(spectralClusteringEmbedding(x, options).data).toEqual(direct(x, options))
    // A caller that edits what it was given leaves the next answer alone.
    spectralClusteringEmbedding(x, options).data.fill(0)
    expect(spectralClusteringEmbedding(x, options).data).toEqual(direct(x, options))
    // The same array edited in place, other options and another number of clusters each have their own embedding.
    x[3] = [4]
    expect(spectralClusteringEmbedding(x, options).data).toEqual(direct(x, options))
    expect(spectralClusteringEmbedding(x, { nClusters: 2, gamma: 3 }).data).toEqual(
      direct(x, { nClusters: 2, gamma: 3 }),
    )
    expect(spectralClusteringEmbedding(x, { nClusters: 3, gamma: 1 }).data).toEqual(
      direct(x, { nClusters: 3, gamma: 1 }),
    )
  })

  it('affinity matrices are symmetric', () => {
    const a = affinityMatrix([[0], [1], [5], [6]], 'nearest_neighbors', { nNeighbors: 2 })
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) expect(a[i * 4 + j]).toBe(a[j * 4 + i])
    expect(() => affinityMatrix([[0], [1]], 'nearest_neighbors', { nNeighbors: 9 })).toThrow()
  })
})
