/** The distance, neighbour, clustering and random-number workloads. */
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'distances'

export const distanceWorkloads: readonly Workload[] = [
  {
    id: 'distances/cdist-500',
    group: g,
    title: 'cdist of 500 x 8 against 500 x 8, x 3',
    setup: async (use) => {
      const { cdist } = await use('numerics/geometry')
      const { key, normal } = await use('random')
      const a = normal(key(1), [500, 8])
      const b = normal(key(2), [500, 8])
      return () => repeat(3, () => cdist(a, b))
    },
  },
  {
    id: 'distances/distance-matrix-1000',
    group: g,
    title: 'distanceMatrix of 1,000 points in 3 dimensions',
    setup: async (use) => {
      const { distanceMatrix } = await use('distances')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000, 3])
      return () => distanceMatrix(x).data
    },
  },
  {
    id: 'distances/brute-knn-500',
    group: g,
    title: 'brute-force 5 nearest neighbours of 500 queries among 1,000 points in 8 dimensions',
    setup: async (use) => {
      const { neighbourIndex } = await use('learn')
      const { key, normal } = await use('random')
      const points = normal(key(1), [1000, 8])
      const queries = normal(key(2), [500, 8])
      const index = neighbourIndex(points, { algorithm: 'brute' })
      return () => index.nearest(queries, 5)
    },
  },
  {
    id: 'distances/dbscan-500',
    group: g,
    title: 'DBSCAN on 500 points in 3 dimensions',
    setup: async (use) => {
      const { dbscan } = await use('cluster')
      const { key, normal } = await use('random')
      const x = normal(key(1), [500, 3])
      return () => dbscan.with({ eps: 0.5, minSamples: 5 }).fit({ x }).params.labels
    },
  },
]

const rg = 'random'

export const randomWorkloads: readonly Workload[] = [
  {
    id: 'random/normal-1e6',
    group: rg,
    title: 'normal draws, 1e6 values',
    setup: async (use) => {
      const { key, normal } = await use('random')
      return () => normal(key(0), [1000000])
    },
  },
  {
    id: 'random/uniform-1e6',
    group: rg,
    title: 'uniform draws, 1e6 values',
    setup: async (use) => {
      const { key, uniform } = await use('random')
      return () => uniform(key(0), [1000000])
    },
  },
]
