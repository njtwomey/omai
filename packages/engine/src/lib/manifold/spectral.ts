/**
 * Graph-spectral embeddings: Laplacian eigenmaps (Belkin and Niyogi 2003; scikit-learn's `SpectralEmbedding`), the bottom
 * eigenvectors of the normalised Laplacian of a neighbour or kernel graph, and diffusion maps (Coifman and Lafon 2006),
 * which embed by the leading eigenvectors of a random walk on the data so distances reflect diffusion over `t` steps.
 */

import { OmaiError } from '../base/index.ts'
import { type Affinity, affinityMatrix } from '../cluster/index.ts'
import { distanceMatrix } from '../distances/index.ts'
import {
  matrixView,
  NO_CHANNELS,
  type NoChannels,
  observableEstimator,
  type TransformerAnswers,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { spectralEmbedding as graphSpectralEmbedding, normalisedLaplacian } from '../graph/index.ts'
import { linalg } from '../numerics/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { fromStorage, matmul, mul, sum, type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import { embeddingChain, embeddingVerbs } from './_chains.ts'
import { type EmbeddingParams, type EmbeddingVerbs, trainingRows } from './_support.ts'
import { EMBEDDING_PREDICT, type EmbeddingModel, type EmbeddingPredictChannels } from './channels.ts'
import { neighbourEdges } from './isomap.ts'

/** Hyperparameters of {@link spectralEmbedding}. */
export interface SpectralEmbeddingHyper {
  readonly nComponents: number
  /** A scikit-learn affinity, or `'heat'`: heat-kernel weights on the neighbour graph (Belkin and Niyogi). */
  readonly affinity: Affinity | 'heat'
  readonly nNeighbors: number
  readonly gamma: number | null
  /** The t of the heat weights exp(−‖xᵢ − xⱼ‖² / t) (`null`: the median squared edge length). */
  readonly heatWidth: number | null
}

/**
 * Laplacian eigenmaps (sklearn.manifold.SpectralEmbedding): the bottom non-trivial eigenvectors of the normalised graph
 * Laplacian (`graph`'s spectral embedding), divided by the square roots of the degrees as sklearn does. With
 * `affinity: 'heat'` the symmetrised k-nearest-neighbour edges carry heat-kernel weights instead of 0 or 1. The
 * fitted `eigenvalues` are those of the normalised Laplacian.
 *
 * @param hyper - Dimension and the affinity.
 * @returns The estimator.
 * @index estimator Laplacian eigenmaps.
 * @example
 * ```ts
 * import { spectralEmbedding } from 'omai-engine/manifold'
 * const x = Array.from({ length: 10 }, (_, i) => [i, (i % 3) * 0.1])
 * spectralEmbedding({ nNeighbors: 3 }).fit({ x }).params.embedding.length // => 10
 * ```
 */
export function spectralEmbedding(hyper: Partial<SpectralEmbeddingHyper> = {}): EmbeddingModel<SpectralEmbeddingHyper> {
  checkOptions('manifold/spectral-embedding', hyper, {
    nComponents: 'number',
    affinity: ['rbf', 'nearest_neighbors', 'precomputed', 'heat'],
    nNeighbors: 'number',
    gamma: 'number',
    heatWidth: 'number',
  })
  const full: SpectralEmbeddingHyper = {
    nComponents: 2,
    affinity: 'nearest_neighbors',
    nNeighbors: 10,
    gamma: null,
    heatWidth: null,
    ...hyper,
  }
  return observableEstimator<
    SpectralEmbeddingHyper,
    EmbeddingParams,
    EmbeddingVerbs,
    TransformerAnswers,
    NoChannels,
    EmbeddingPredictChannels
  >(
    {
      name: 'manifold/spectral-embedding',
      kind: 'transformer',
      defaults: full,
      channels: { fit: NO_CHANNELS, predict: EMBEDDING_PREDICT },
      hyperSpace: (h) =>
        dict({
          nComponents: int(1, 3, { default: h.nComponents, label: 'dimensions' }),
          affinity: choice(['nearest_neighbors', 'rbf', 'heat'] as const, {
            default: h.affinity === 'precomputed' ? 'nearest_neighbors' : h.affinity,
          }),
          nNeighbors: int(2, 50, { default: h.nNeighbors, label: 'neighbours' }),
        }),
      fit: (data, h) => {
        // A closed form, in one call.

        const m = matrixView(data.x, 'spectralEmbedding', { minSamples: 3 })
        const a =
          h.affinity === 'heat'
            ? heatAffinity(data.x, h.nNeighbors, h.heatWidth)
            : affinityMatrix(data.x, h.affinity, {
                nNeighbors: h.nNeighbors,
                ...(h.gamma === null ? {} : { gamma: h.gamma }),
              })
        // sklearn's laplacian ignores self-loops.
        for (let i = 0; i < m.n; i++) a[i * m.n + i] = 0
        const degree = Array.from({ length: m.n }, (_, i) => {
          let s = 0
          for (let j = 0; j < m.n; j++) s += a[i * m.n + j] ?? 0
          return Math.sqrt(s)
        })
        if (degree.some((v) => v === 0)) throw new OmaiError('value', 'spectralEmbedding: a row has no neighbours')
        const affinities = fromStorage(Float64Array.from(a), [m.n, m.n], 'float64')
        const vectors = graphSpectralEmbedding(affinities, h.nComponents, { dropFirst: true })
        const u = toArray(vectors) as number[][]
        // Rayleigh quotients: the columns are unit eigenvectors.
        const eigenvalues = toFlat(sum(mul(vectors, matmul(normalisedLaplacian(affinities), vectors)), 0))
        return {
          eigenvalues,
          embedding: u.map((r, i) => r.map((v) => v / (degree[i] ?? 1))),
          data: trainingRows(data.x, 'spectralEmbedding'),
          objective: 0,
        }
      },
      chain: (p) => embeddingChain(p),
      verbs: (p, _h, query) => embeddingVerbs(p, 'spectral', query),
    },
    full,
  )
}

/** Heat-kernel weights on the symmetrised k-nearest-neighbour edges, row-major [n, n]. */
function heatAffinity(x: TensorLike, k: number, width: number | null): number[] {
  const { edges } = neighbourEdges(x, k)
  const n = matrixView(x, 'spectralEmbedding').n
  const squared = edges.map(([, , d = 0]) => d * d).sort((a, b) => a - b)
  const t = width ?? (squared[Math.floor(squared.length / 2)] || 1)
  if (!(t > 0)) throw new OmaiError('value', 'spectralEmbedding: heatWidth must be > 0')
  const a = Array.from({ length: n * n }, () => 0)
  for (const [i = 0, j = 0, d = 0] of edges) a[i * n + j] = a[j * n + i] = Math.exp(-(d * d) / t)
  return a
}

/** Hyperparameters of {@link diffusionMap}. */
export interface DiffusionMapHyper {
  readonly nComponents: number
  /** The kernel width k(x, y) = exp(-|x - y|^2 / epsilon) (`null`: `bandwidth` times the median squared distance). */
  readonly epsilon: number | null
  /** The kernel width as a multiple of the median squared distance, when `epsilon` is `null`. */
  readonly bandwidth: number
  /** Diffusion time t. */
  readonly time: number
  /** Density normalisation exponent (0 graph Laplacian, 1 Laplace-Beltrami). */
  readonly alpha: number
  /** Keep the kernel only on the symmetrised k-nearest-neighbour graph (`null`: every pair). */
  readonly nNeighbors: number | null
}

/**
 * Diffusion maps (Coifman and Lafon 2006): a Gaussian kernel, alpha-normalised for density, made a Markov matrix; the
 * embedding is its leading non-trivial right eigenvectors scaled by eigenvalue^t. The fitted `eigenvalues` are λ and
 * `psi` the eigenvectors before the scaling. A sparse kernel (`nNeighbors`) cannot jump across the gaps of a curled
 * manifold as a wide dense one does.
 *
 * @param hyper - Dimension, kernel width, diffusion time and density normalisation.
 * @returns The estimator.
 * @index estimator Diffusion map embedding.
 * @example
 * ```ts
 * import { diffusionMap } from 'omai-engine/manifold'
 * const x = Array.from({ length: 10 }, (_, i) => [i, (i % 3) * 0.1])
 * diffusionMap({ nComponents: 2 }).fit({ x }).params.embedding.length // => 10
 * ```
 */
export function diffusionMap(hyper: Partial<DiffusionMapHyper> = {}): EmbeddingModel<DiffusionMapHyper> {
  checkOptions('manifold/diffusion-map', hyper, {
    nComponents: 'number',
    epsilon: 'number',
    bandwidth: 'number',
    time: 'number',
    alpha: 'number',
    nNeighbors: 'number',
  })
  const full: DiffusionMapHyper = {
    nComponents: 2,
    epsilon: null,
    bandwidth: 1,
    time: 1,
    alpha: 1,
    nNeighbors: null,
    ...hyper,
  }
  return observableEstimator<
    DiffusionMapHyper,
    EmbeddingParams,
    EmbeddingVerbs,
    TransformerAnswers,
    NoChannels,
    EmbeddingPredictChannels
  >(
    {
      name: 'manifold/diffusion-map',
      kind: 'transformer',
      defaults: full,
      channels: { fit: NO_CHANNELS, predict: EMBEDDING_PREDICT },
      hyperSpace: (h) =>
        dict({
          nComponents: int(1, 3, { default: h.nComponents, label: 'dimensions' }),
          time: int(1, 20, { default: h.time, label: 'diffusion time' }),
          alpha: real(0, 1, { default: h.alpha, label: 'density normalisation' }),
          bandwidth: real(0.01, 10, { log: true, default: h.bandwidth, label: 'kernel width' }),
        }),
      fit: (data, h) => {
        // A closed form, in one call.

        const m = matrixView(data.x, 'diffusionMap', { minSamples: 3 })
        const k = h.nComponents
        const { n, data: d } = distanceMatrix(data.x, 'squaredEuclidean')
        const upper: number[] = []
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) upper.push(d[i * n + j] ?? 0)
        upper.sort((a, b) => a - b)
        const eps = h.epsilon ?? h.bandwidth * (upper[Math.floor(upper.length / 2)] ?? 1)
        const kept =
          h.nNeighbors === null
            ? null
            : new Set(neighbourEdges(data.x, h.nNeighbors).edges.flatMap(([i, j]) => [i * n + j, j * n + i]))
        const kern = Array.from({ length: n }, (_, i) =>
          Array.from({ length: n }, (_, j) =>
            kept === null || i === j || kept.has(i * n + j) ? Math.exp(-(d[i * n + j] ?? 0) / eps) : 0,
          ),
        )
        const q = kern.map((r) => r.reduce((s, v) => s + v, 0) ** h.alpha)
        const ka = kern.map((r, i) => r.map((v, j) => v / ((q[i] ?? 1) * (q[j] ?? 1))))
        const deg = ka.map((r) => r.reduce((s, v) => s + v, 0))
        const sym = ka.map((r, i) => r.map((v, j) => v / Math.sqrt((deg[i] ?? 1) * (deg[j] ?? 1))))
        const { eigenvalues: spectrum, eigenvectors } = linalg.eigh(sym)
        const values = toFlat(spectrum)
        const vectors = toArray(eigenvectors) as number[][]
        const top = Array.from({ length: k }, (_, c) => m.n - 2 - c)
        const eigenvalues = top.map((c) => values[c] ?? 0)
        const psi = vectors.map((r, i) => top.map((c) => (r[c] ?? 0) / Math.sqrt(deg[i] ?? 1)))
        return {
          eigenvalues,
          psi,
          embedding: psi.map((r) => r.map((v, c) => v * (eigenvalues[c] ?? 0) ** h.time)),
          data: trainingRows(data.x, 'diffusionMap'),
          objective: 0,
        }
      },
      chain: (p) => embeddingChain(p),
      verbs: (p, _h, query) => embeddingVerbs(p, 'diffusion', query),
    },
    full,
  )
}
