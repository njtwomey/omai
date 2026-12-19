/**
 * Spectral clustering (Ng, Jordan and Weiss 2001; as scikit-learn assembles it): an affinity graph from nearest
 * neighbours or an RBF kernel, the rows embedded by the leading eigenvectors of its normalised Laplacian
 * (`graph/spectral.ts`), and k-means on the embedding, which separates clusters that are connected but not convex.
 */

import { OmaiError, toRows } from '../base/index.ts'
import { type ClustererAnswers, matrixView, observable } from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { spectralEmbedding } from '../graph/index.ts'
import { pairwiseKernels } from '../kernels/index.ts'
import { kNearest } from '../numerics/spatial/index.ts'
import type { Key } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { asTensor, fromStorage, reshape, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  withRole,
} from '../trace/index.ts'
import { nearestChain, predictVerbs } from './_chains.ts'
import { matrixMemo } from './_support.ts'
import {
  LLOYD_FIT,
  type LloydFitChannels,
  type NearestPredictChannels,
  nearestPredict,
  type ReferenceClusterer,
} from './channels.ts'
import { initialCentres, type LloydState, lloydAlgorithm } from './kmeans.ts'

/** How the affinity graph is built: symmetrised k-nearest-neighbour connectivity, an RBF kernel, or given. */
export type Affinity = 'nearest_neighbors' | 'rbf' | 'precomputed'

/** A given affinity as a square matrix: flat `n * n` values (as {@link affinityMatrix} returns them) are reshaped. */
function squareAffinity(x: TensorLike): TensorLike {
  const t = asTensor(x)
  if (t.shape.length !== 1) return t
  const size = t.shape[0] as number
  const n = Math.round(Math.sqrt(size))
  if (n * n !== size)
    throw new OmaiError('shape', `a precomputed affinity given flat must hold n * n values, got ${size}`)
  return reshape(t, [n, n])
}

/**
 * The affinity matrix of scikit-learn's spectral methods: 0.5 (A + A^T) for k-nearest-neighbour connectivity A (each
 * row connected to itself and its k - 1 nearest others), or exp(-gamma |x - y|^2).
 *
 * @param x - Points `[n, d]` (with `'precomputed'`, the affinity itself, `[n, n]` or flat).
 * @param affinity - The construction (default nearest_neighbors).
 * @param options - Neighbours (default max(n / 10, 1)) and gamma (default 1 / d).
 * @returns The symmetric affinity `[n, n]`, flat.
 * @example
 * ```ts
 * import { affinityMatrix } from 'omai-engine/cluster'
 * affinityMatrix([[0], [1], [5]], 'nearest_neighbors', { nNeighbors: 2 }) // => [1, 1, 0, 1, 1, 0.5, 0, 0.5, 1]
 * ```
 */
export function affinityMatrix(
  x: TensorLike,
  affinity: Affinity = 'nearest_neighbors',
  options: { readonly nNeighbors?: number; readonly gamma?: number } = {},
): number[] {
  const m = matrixView(affinity === 'precomputed' ? squareAffinity(x) : x, 'affinityMatrix', { minSamples: 2 })
  if (affinity === 'precomputed') return Array.from(m.data)
  if (affinity === 'rbf') return toFlat(pairwiseKernels(x, undefined, 'rbf', { gamma: options.gamma ?? 1 / m.d }))
  const k = options.nNeighbors ?? Math.max(Math.floor(m.n / 10), 1)
  if (!(Number.isInteger(k) && k >= 1 && k <= m.n))
    throw new OmaiError('value', `affinityMatrix: nNeighbors must be in 1..${m.n}`)
  const a = new Array<number>(m.n * m.n).fill(0)
  for (let i = 0; i < m.n; i++) a[i * m.n + i] = 1
  if (k > 1) {
    const idx = kNearest(x, undefined, k - 1, { excludeSelf: true }).indices.data
    for (let i = 0; i < m.n; i++) for (let t = 0; t < k - 1; t++) a[i * m.n + (idx[i * (k - 1) + t] ?? 0)] = 1
  }
  return a.map((_, p) => 0.5 * ((a[p] ?? 0) + (a[(p % m.n) * m.n + Math.floor(p / m.n)] ?? 0)))
}

/** Options of spectral clustering. */
export interface SpectralOptions {
  readonly nClusters: number
  readonly affinity?: Affinity
  readonly nNeighbors?: number
  readonly gamma?: number
}

/** The embeddings computed lately, by the rows and the options: the restarts of a fit and the replays of a session share one. */
const embeddings = matrixMemo<{ readonly n: number; readonly data: number[] }>(4, (e) => ({
  n: e.n,
  data: [...e.data],
}))

/**
 * The spectral embedding of the rows for clustering: the leading eigenvectors of the normalised Laplacian of the
 * affinity graph (self-affinities removed), rows normalised to unit length. The last few embeddings are kept, found by
 * the rows' values and the options, so the restarts of a fit (the k-means on it starts again with another key, the
 * embedding does not change) and the replays of a session solve the eigenproblem once.
 *
 * @param x - Points `[n, d]`.
 * @param options - Clusters (the embedding dimension) and the affinity.
 * @returns The embedding, as `rows` `[n, k]` and flat as `data`, and `n`.
 * @example
 * ```ts
 * import { spectralClusteringEmbedding } from 'omai-engine/cluster'
 * spectralClusteringEmbedding([[0], [0.1], [5], [5.1]], { nClusters: 2, affinity: 'rbf', gamma: 1 }).n // => 4
 * ```
 */
export function spectralClusteringEmbedding(
  x: TensorLike,
  options: SpectralOptions,
): { readonly n: number; readonly data: number[]; readonly rows: number[][] } {
  const affinity = options.affinity ?? 'rbf'
  const given = affinity === 'precomputed' ? squareAffinity(x) : x
  const m = matrixView(given, 'spectralClustering', { minSamples: 3 })
  // A given affinity is a matrix of n^2 values: it is not kept.
  const settings = [m.n, m.d, options.nClusters, affinity, options.nNeighbors, options.gamma].map(String).join('|')
  const known = affinity === 'precomputed' ? undefined : embeddings.get(m.data, settings)
  const withRows = (e: { readonly n: number; readonly data: number[] }) => ({
    ...e,
    rows: toRows(e.data, e.n, options.nClusters),
  })
  if (known !== undefined) return withRows(known)
  const a = affinityMatrix(given, affinity, {
    ...(options.nNeighbors === undefined ? {} : { nNeighbors: options.nNeighbors }),
    ...(options.gamma === undefined ? {} : { gamma: options.gamma }),
  })
  for (let i = 0; i < m.n; i++) a[i * m.n + i] = 0
  const y = spectralEmbedding(fromStorage(Float64Array.from(a), [m.n, m.n], 'float64'), options.nClusters, {
    rowNormalise: true,
  })
  const embedding = { n: m.n, data: toFlat(y) }
  if (affinity !== 'precomputed') embeddings.set(m.data, settings, embedding)
  return withRows(embedding)
}

/** What {@link spectralClusteringAlgorithm} writes. */
export interface SpectralClusteringChannels {
  readonly inertia: RealSteps
  readonly moved: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of {@link spectralClusteringAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { spectralClusteringChannels } from 'omai-engine/cluster'
 * Object.keys(spectralClusteringChannels) // => ['inertia', 'moved', 'centres', 'labels']
 * ```
 */
export const spectralClusteringChannels: ChannelTable<SpectralClusteringChannels> = {
  inertia: stepChannels.real('sum of squared distances of the rows to their nearest centre', 'lower', 'objective'),
  moved: stepChannels.real(
    'squared distance the centres moved this step (none before the first step)',
    undefined,
    'change',
  ),
  centres: withRole('state', stepChannels.float64('the cluster centres', 'k', 'd')),
  labels: withRole('state', stepChannels.int32('the nearest centre of each row', 'n')),
}

/**
 * Spectral clustering as a traced {@link Algorithm}: the spectral embedding of the rows, then Lloyd's algorithm on it,
 * one iteration per step. The centres and labels it observes live in the embedding; the labels are the clusters.
 *
 * @param x - Points `[n, d]`.
 * @param options - Clusters and the affinity.
 * @param key - Randomness for the k-means start.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { spectralClusteringAlgorithm } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.1], [0.2], [5], [5.1], [5.2]]
 * const alg = spectralClusteringAlgorithm(x, { nClusters: 2, affinity: 'rbf', gamma: 1 }, key(0))
 * runAlgorithm(alg, { maxSteps: 20 }).state.labels // => [0, 0, 0, 1, 1, 1]
 * ```
 */
export function spectralClusteringAlgorithm(
  x: TensorLike,
  options: SpectralOptions,
  key: Key,
): Algorithm<LloydState, keyof SpectralClusteringChannels> {
  const { n, data } = spectralClusteringEmbedding(x, options)
  const embedding = toRows(data, n, options.nClusters)
  return {
    ...lloydAlgorithm(embedding, initialCentres(embedding, options.nClusters, 'k-means++', key)),
    name: 'spectral-clustering',
  }
}

/** Hyperparameters of {@link spectralClustering}. */
export interface SpectralClusteringHyper {
  readonly nClusters: number
  readonly affinity: 'nearest_neighbors' | 'rbf'
  readonly nNeighbors: number
  readonly gamma: number
  /** Starts of the k-means on the embedding; the lowest inertia wins. */
  readonly nInit: number
}

/** The fitted parameters of {@link spectralClustering}: the labels, and the training rows (new rows take their nearest row's label). */
export type SpectralClusteringParams = {
  readonly labels: number[]
  readonly data: number[][]
}

/** The verbs of fitted spectral clustering. */
export interface SpectralVerbs {
  readonly predict: (x: TensorLike) => Tensor
}

/**
 * Spectral clustering (sklearn.cluster.SpectralClustering) on the iterative base: the embedding is computed once and
 * the k-means on it runs a step at a time. Spectral clustering has no out-of-sample extension: `predict` gives a new
 * row the label of its nearest training row.
 *
 * @index estimator Spectral clustering on an affinity graph.
 * @example
 * ```ts
 * import { spectralClustering } from 'omai-engine/cluster'
 * spectralClustering({ nClusters: 2, gamma: 1 }).fit({ x: [[0], [0.1], [0.2], [5], [5.1], [5.2]] }).params.labels.length // => 6
 * ```
 */
export const spectralClustering: EstimatorFactory<
  ReferenceClusterer<SpectralClusteringHyper, LloydState, SpectralClusteringParams, SpectralVerbs, LloydFitChannels>
> = estimatorFactory(
  observable<
    SpectralClusteringHyper,
    LloydState,
    SpectralClusteringParams,
    SpectralVerbs,
    never,
    ClustererAnswers,
    LloydFitChannels,
    NearestPredictChannels
  >({
    name: 'cluster/spectral',
    kind: 'clusterer',
    defaults: { nClusters: 2, affinity: 'rbf', nNeighbors: 10, gamma: 1, nInit: 4 },
    hyperSpace: (h) =>
      dict({
        nClusters: int(2, 20, { default: h.nClusters, label: 'clusters' }),
        affinity: choice(['rbf', 'nearest_neighbors'] as const, { default: h.affinity }),
        nNeighbors: int(2, 50, { default: h.nNeighbors, label: 'neighbours' }),
        gamma: real(1e-3, 100, { log: true, default: h.gamma, label: 'kernel gamma' }),
      }),
    algorithm: (data, h, key) =>
      spectralClusteringAlgorithm(
        data.x,
        { nClusters: h.nClusters, affinity: h.affinity, nNeighbors: h.nNeighbors, gamma: h.gamma },
        key,
      ),
    maxSteps: () => 300,
    restarts: { count: (h) => h.nInit, better: (a, b) => a.inertia < b.inertia },
    params: (s, data) => {
      const m = matrixView(data.x, 'spectralClustering')
      return { labels: s.labels, data: toRows(m.data, m.n, m.d) }
    },
    channels: { fit: LLOYD_FIT, predict: nearestPredict('training row') },
    chain: (p) => nearestChain(p.data, p.labels, Number.POSITIVE_INFINITY, 'euclidean', p.data[0]?.length ?? 0),
    verbs: (_p, _h, chain) => predictVerbs(chain),
  }),
  {
    nClusters: 'number',
    affinity: ['rbf', 'nearest_neighbors'],
    nNeighbors: 'number',
    gamma: 'number',
    nInit: 'number',
  },
)
