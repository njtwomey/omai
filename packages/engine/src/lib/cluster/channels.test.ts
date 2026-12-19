/**
 * Every clustering estimator, held to the channels it lists (`testing/channels.ts`): one row per model, and what each
 * family's query channels must say about its label.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import type { LearnData } from '../estimator/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, mod, mul, stack, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import type { Stepped } from '../trace/index.ts'
import * as cluster from './index.ts'

// Twenty-four points in three blobs: row i lies near the blob i mod 3.
const blob = mod(arange(24), 3)
const x = toArray(add(stack([mul(blob, 6), mul(blob, 4)], 1), mul(normal(key(1), [24, 2]), 0.4))) as number[][]
const points: LearnData = { x }
const queries = toArray(add(stack([mul(mod(arange(5), 3), 6), mul(mod(arange(5), 3), 4)], 1), 0.25)) as number[][]
// A matrix with a block structure, for the biclusterers.
const block = x.slice(0, 12).map((_, i) => [0, 1, 2, 3, 4, 5].map((j) => (i % 2 === j % 2 ? 9 : 1) + 0.01 * i * j))

const row = (name: string, make: () => unknown, data: LearnData = points): ChannelRow => ({ name, make, data, queries })

// The same blobs with a column of levels, for the clusterers of mixed rows.
const mixed: LearnData = { x: x.map((v, i) => [...v, i % 3]) }
const levels: LearnData = { x: x.map((_, i) => [i % 3, (i % 3) + (i % 2), i % 2]) }
const mixedQueries = queries.map((v, i) => [...v, i % 3])
const levelQueries = queries.map((_, i) => [i % 3, i % 3, 0])

const ROWS: readonly ChannelRow[] = [
  row('affinityPropagation', () => cluster.affinityPropagation),
  row('agglomerativeClustering', () => cluster.agglomerativeClustering.with({ nClusters: 3 })),
  row('birch', () => cluster.birch.with({ threshold: 0.5, nClusters: 3 })),
  row('bisectingKMeans', () => cluster.bisectingKMeans.with({ nClusters: 3 })),
  row('consensusClustering', () => cluster.consensusClustering.with({ nClusters: 3, runs: 10 })),
  row('copKMeans', () => cluster.copKMeans.with({ nClusters: 3 })),
  row('dbscan', () => cluster.dbscan.with({ eps: 1.5, minSamples: 3 })),
  row('deepEmbeddedClustering', () =>
    cluster.deepEmbeddedClustering.with({ nClusters: 3, encoder: [8, 2], pretrain: 20, steps: 10 }),
  ),
  row('elkanKMeans', () => cluster.elkanKMeans.with({ nClusters: 3 })),
  row('fuzzyCMeans', () => cluster.fuzzyCMeans.with({ nClusters: 3 })),
  row('hdbscanClustering', () => cluster.hdbscanClustering({ minClusterSize: 4 })),
  row('hdbscanEstimator', () => cluster.hdbscanEstimator.with({ minClusterSize: 4 })),
  row('kMeans', () => cluster.kMeans.with({ nClusters: 3 })),
  row('kMedoids', () => cluster.kMedoids.with({ nClusters: 3 })),
  { name: 'kModes', make: () => cluster.kModes.with({ nClusters: 3 }), data: levels, queries: levelQueries },
  {
    name: 'kPrototypes',
    make: () => cluster.kPrototypes.with({ nClusters: 3, categorical: [2] }),
    data: mixed,
    queries: mixedQueries,
  },
  row('kernelKMeans', () => cluster.kernelKMeans.with({ nClusters: 3 })),
  row('meanShift', () => cluster.meanShift.with({ bandwidth: 2 })),
  row('miniBatchKMeans', () => cluster.miniBatchKMeans.with({ nClusters: 3, batchSize: 8 })),
  row('optics', () => cluster.optics.with({ minSamples: 3 })),
  row('spectralBiclustering', () => cluster.spectralBiclustering.with({ nClusters: 2, nComponents: 3, nBest: 2 }), {
    x: block,
  }),
  row('spectralClustering', () => cluster.spectralClustering.with({ nClusters: 3 })),
  row('sparseSubspaceClustering', () => cluster.sparseSubspaceClustering.with({ nClusters: 3 })),
  row('spectralCoclustering', () => cluster.spectralCoclustering.with({ nClusters: 2 }), { x: block }),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = cluster as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('cluster').filter((name) => made[name] !== undefined && !name.endsWith('Algorithm'))
  expect(ROWS.map((r) => r.name).sort()).toEqual(estimators)
})

/** The column of the smallest (or largest) entry of each row of a matrix, the first on a tie. */
function best(m: Tensor, sign: 1 | -1 = 1): number[] {
  const rows = toArray(m) as number[][]
  return rows.map((r) => r.reduce((at, v, j) => (sign * v < sign * (r[at] as number) ? j : at), 0))
}

describe('what lies behind a label', () => {
  const data = points

  /** What the check below reads of a model with centres, whichever it is. */
  interface Centred {
    readonly name: string
    with(changes: object): Centred
    withObservables(choices: object): Centred
    fit(
      data: LearnData,
      options: object,
    ): { query(x: readonly number[][]): { predicted: Tensor; observed: { 'query/distances': Tensor } } }
  }

  it('is the nearest centre, for the models with centres', () => {
    const models = [
      cluster.kMeans,
      cluster.miniBatchKMeans.with({ batchSize: 8 }),
      cluster.bisectingKMeans,
      cluster.elkanKMeans,
      cluster.kernelKMeans,
      cluster.copKMeans,
      cluster.kMedoids,
      cluster.agglomerativeClustering,
      cluster.fuzzyCMeans,
    ] as unknown as Centred[]
    for (const model of models) {
      const fitted = model
        .with({ nClusters: 3 })
        .withObservables({ predict: { 'query/distances': true } })
        .fit(data, { key: key(3) })
      const q = fitted.query(queries)
      expect(best(q.observed['query/distances']), model.name).toEqual(toFlat(q.predicted))
    }
  })

  it('is the label of the nearest reference point, or -1 outside its reach', () => {
    const fitted = cluster.dbscan.with({ eps: 1.5, minSamples: 3 }).withObservables({ predict: 'all' }).fit(data)
    const q = fitted.query([...queries, [100, 100]])
    const near = toFlat(q.observed['query/nearest'])
    const distances = toArray(q.observed['query/distances']) as number[][]
    const labels = fitted.params.coreSampleIndices.map((i) => fitted.params.labels[i] as number)
    expect(near.at(-1)).toBe(-1)
    expect(toFlat(q.predicted)).toEqual(near.map((j) => (j < 0 ? -1 : (labels[j] as number))))
    for (const [i, j] of near.entries())
      if (j >= 0) expect(distances[i]?.[j]).toBe(Math.min(...(distances[i] as number[])))
  })

  it('gives fuzzy memberships that sum to one and pick the label', () => {
    const fitted = cluster.fuzzyCMeans.with({ nClusters: 3 }).fit(data, { key: key(3) })
    const q = fitted.query(queries)
    for (const r of toArray(q.proba) as number[][]) expect(r.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 12)
    expect(best(q.proba, -1)).toEqual(toFlat(q.predicted))
  })
})

describe('the states a clustering fit used to drop', () => {
  const lastOf = (series: Stepped<readonly Tensor[]>): number[] => toFlat(series.values.at(-1) as Tensor) as number[]

  it('says which rows of a line are core, border and neither', () => {
    // Within 1.1 and counting themselves, the middle two of four points have three rows: the ends border them.
    const line = { x: [[0], [1], [2], [3], [10]] }
    const fitted = cluster.dbscan
      .with({ eps: 1.1, minSamples: 3 })
      .withObservables({ fit: { 'solver/roles': true } })
      .fit(line)
    expect(lastOf(fitted.observed['solver/roles'])).toEqual([1, 2, 2, 1, 0])
    expect(fitted.params.roles).toEqual(['border', 'core', 'core', 'border', 'noise'])
  })

  it('writes the core distances of OPTICS once, those of the fit', () => {
    const line = { x: [[0], [1], [3], [7]] }
    const fitted = cluster.optics
      .with({ minSamples: 2, maxEps: 3 })
      .withObservables({ fit: { 'solver/coreDistances': true } })
      .fit(line)
    // The nearest other row, and none within 3 for the last one.
    expect(toFlat(fitted.observed['solver/coreDistances'])).toEqual([1, 1, 2, -1])
    expect(fitted.params.coreDistances).toEqual([1, 1, 2, -1])
  })

  it('gives the messages whose diagonals name the exemplars of affinity propagation', () => {
    const fitted = cluster.affinityPropagation
      .withObservables({ fit: { 'solver/responsibility': true, 'solver/availability': true } })
      .fit(points)
    const r = lastOf(fitted.observed['solver/responsibility'])
    const a = lastOf(fitted.observed['solver/availability'])
    const n = x.length
    const chosen = x.flatMap((_, k) => ((r[k * n + k] as number) + (a[k * n + k] as number) > 0 ? [k] : []))
    // The fit then takes the best member of each cluster: one of the chosen rows per cluster of the fit.
    expect(chosen.map((k) => fitted.params.labels[k]).sort()).toEqual(fitted.params.exemplarIndices.map((_, j) => j))
  })
})
