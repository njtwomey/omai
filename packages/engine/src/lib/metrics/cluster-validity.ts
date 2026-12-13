/**
 * Internal cluster validity indices, which judge a clustering from the data alone without reference labels: the
 * silhouette coefficient per sample and on average, the Calinski-Harabasz variance ratio, the Davies-Bouldin index and
 * the Dunn index, as in scikit-learn.
 */

import { type MetricResult, OmaiError } from '../base/index.ts'
import { cdist, type DistanceMetric as DistanceName, resolveMetricOptions } from '../numerics/geometry/index.ts'
import { asTensor, concat, fromStorage, primalOf, sliceAxis, type Tensor, type TensorLike } from '../tensor/index.ts'
import { labelValues, sortLabels } from './_labels.ts'
import { specOf } from './_spec.ts'
import { defineMetric, type MetricFunction, type MetricInput, metricResult, shapedArray } from './metric.ts'

const spec = specOf('clustering', 'values', 'cluster-validity')

/** Options of the internal validity indices. */
export interface ValidityOptions {
  /** The distance between samples (any scipy metric; default 'euclidean'), or 'precomputed' when x is a distance matrix. */
  readonly metric?: DistanceName | 'precomputed'
}

/** Points, their cluster indices and the cluster count. */
function clusters(
  name: string,
  x: TensorLike,
  labels: MetricInput,
): { points: { shape: readonly number[]; data: Float64Array }; idx: Int32Array; k: number; n: number } {
  const points = shapedArray(x)
  const l = labelValues(labels)
  const n = points.shape[0] ?? 0
  if (l.length !== n) throw new OmaiError('shape', `${name}: one label per sample`)
  const classes = sortLabels(l)
  const pos = new Map(classes.map((c, i) => [c, i]))
  return { points, idx: Int32Array.from(l, (v) => pos.get(v) ?? 0), k: classes.length, n }
}

/** The rows of distances handed out at once: 256 samples against all of them. */
const DISTANCE_BLOCK = 256

/**
 * Calls `visit(i, d, at)` for each sample i in order, where `d[at + j]` is its distance to sample j, with the distances
 * computed a block of rows at a time (`DISTANCE_BLOCK` samples against all of them through the same `cdist`) so the n by n
 * matrix is never held: memory block * n instead of n^2, and a block's values are read from its storage in place. A
 * distance is the same whatever block its row is in (`cdist` works pair by pair); seuclidean and mahalanobis take their
 * statistics from both inputs stacked, as one call on the whole matrix would, so they are resolved once on the stacked
 * samples and passed to every block. A precomputed matrix is read in place.
 */
function eachDistanceRow(
  x: TensorLike,
  n: number,
  metric: DistanceName | 'precomputed' | undefined,
  visit: (i: number, d: ArrayLike<number>, at: number) => void,
): void {
  if (metric === 'precomputed') {
    const d = shapedArray(x).data
    for (let i = 0; i < n; i++) visit(i, d, i * n)
    return
  }
  const name = metric ?? 'euclidean'
  const points = asTensor(x)
  const options =
    name === 'seuclidean' || name === 'mahalanobis' ? resolveMetricOptions(name, concat([points, points], 0)) : {}
  for (let first = 0; first < n; first += DISTANCE_BLOCK) {
    const last = Math.min(n, first + DISTANCE_BLOCK)
    // The block's own storage, read in place: its values are what `toFlat` would copy out of it.
    const d = primalOf(cdist(sliceAxis(points, 0, first, last), points, name, options)).data
    if (d.length !== (last - first) * n) throw new OmaiError('shape', 'distance matrix has the wrong size')
    for (let i = first; i < last; i++) visit(i, d, (i - first) * n)
  }
}

/**
 * Silhouette coefficient of each sample (sklearn.metrics.silhouette_samples): (b - a) / max(a, b) with a the mean
 * distance to the other members of its cluster and b the smallest mean distance to another cluster; 0 for samples
 * alone in their cluster. Returns a tensor (migration, D-009: was `number[]`).
 *
 * @param x - Samples `[N, D]` (or a distance matrix with metric 'precomputed').
 * @param labels - Cluster labels `[N]` (between 2 and N - 1 clusters).
 * @param options - The distance metric.
 * @returns A float64 tensor of shape `[N]`: one coefficient per sample.
 * @throws OmaiError with code `value` for fewer than 2 or more than N - 1 clusters.
 * @index function Silhouette coefficient of each sample.
 * @example
 * ```ts
 * import { silhouetteSamples } from 'omai-engine/metrics'
 * silhouetteSamples([[0], [1], [10], [11]], [0, 0, 1, 1]).data[0] // => 0.9047619047619048
 * ```
 */
export function silhouetteSamples(
  x: TensorLike,
  labels: MetricInput,
  options: ValidityOptions = {},
): Tensor<'float64'> {
  const s = silhouettes(x, labels, options)
  return fromStorage(s, [s.length], 'float64')
}

/** The silhouette coefficient of each sample, the plain-number kernel of {@link silhouetteSamples}. */
function silhouettes(x: TensorLike, labels: MetricInput, options: ValidityOptions): Float64Array {
  const c = clusters('silhouetteSamples', x, labels)
  if (c.k < 2 || c.k > c.n - 1) throw new OmaiError('value', `silhouette: ${c.k} clusters; needs 2 to n_samples - 1`)
  const sizes = new Float64Array(c.k)
  for (const i of c.idx) sizes[i] = (sizes[i] ?? 0) + 1
  const out = new Float64Array(c.n)
  const sums = new Float64Array(c.k)
  eachDistanceRow(x, c.n, options.metric, (i, d, at) => {
    sums.fill(0)
    for (let j = 0; j < c.n; j++) sums[c.idx[j] ?? 0] = (sums[c.idx[j] ?? 0] ?? 0) + (d[at + j] ?? 0)
    const own = c.idx[i] ?? 0
    const size = sizes[own] ?? 1
    if (size <= 1) return
    const a = (sums[own] ?? 0) / (size - 1)
    let b = Number.POSITIVE_INFINITY
    for (let q = 0; q < c.k; q++) if (q !== own) b = Math.min(b, (sums[q] ?? 0) / (sizes[q] ?? 1))
    const m = Math.max(a, b)
    out[i] = m === 0 ? 0 : (b - a) / m
  })
  return out
}

/**
 * The mean silhouette coefficient (Rousseeuw, 1987; sklearn.metrics.silhouette_score), in [-1, 1].
 *
 * @param x - Samples `[N, D]` (or a distance matrix with metric 'precomputed').
 * @param labels - Cluster labels `[N]`.
 * @param options - The distance metric.
 * @returns The metric result.
 * @concept cluster-validity
 * @example
 * ```ts
 * import { silhouetteScore } from 'omai-engine/metrics'
 * Number(silhouetteScore([[0], [1], [10], [11]], [0, 0, 1, 1]).estimate.value.toFixed(4)) // => 0.8997
 * ```
 */
export const silhouetteScore: MetricFunction<[TensorLike, MetricInput, ValidityOptions?]> = defineMetric(
  spec('silhouetteScore', 'higher', [-1, 1]),
  (x: TensorLike, labels: MetricInput, options: ValidityOptions = {}): MetricResult => {
    const s = silhouettes(x, labels, options)
    return metricResult('silhouetteScore', s.reduce((a, b) => a + b, 0) / s.length, s.length)
  },
)

/** Cluster centroids `[K, D]` and the overall mean. */
function centroids(
  points: { shape: readonly number[]; data: Float64Array },
  idx: Int32Array,
  k: number,
): { c: Float64Array; mean: Float64Array; sizes: Float64Array; d: number } {
  const n = points.shape[0] ?? 0
  const d = points.shape[1] ?? 1
  const c = new Float64Array(k * d)
  const mean = new Float64Array(d)
  const sizes = new Float64Array(k)
  for (let i = 0; i < n; i++) {
    const q = idx[i] ?? 0
    sizes[q] = (sizes[q] ?? 0) + 1
    for (let j = 0; j < d; j++) {
      c[q * d + j] = (c[q * d + j] ?? 0) + (points.data[i * d + j] ?? 0)
      mean[j] = (mean[j] ?? 0) + (points.data[i * d + j] ?? 0) / n
    }
  }
  for (let q = 0; q < k; q++) for (let j = 0; j < d; j++) c[q * d + j] = (c[q * d + j] ?? 0) / (sizes[q] ?? 1)
  return { c, mean, sizes, d }
}

/**
 * The Calinski-Harabasz index (variance ratio criterion; sklearn.metrics.calinski_harabasz_score):
 * [tr(B) / (k - 1)] / [tr(W) / (n - k)] for between- and within-cluster dispersion; 1 when W is zero.
 *
 * @param x - Samples `[N, D]`.
 * @param labels - Cluster labels `[N]`.
 * @returns The metric result (higher is better).
 * @example
 * ```ts
 * import { calinskiHarabaszScore } from 'omai-engine/metrics'
 * calinskiHarabaszScore([[0], [2], [10], [12]], [0, 0, 1, 1]).estimate.value // => 50
 * ```
 */
export const calinskiHarabaszScore: MetricFunction<[TensorLike, MetricInput]> = defineMetric(
  spec('calinskiHarabaszScore', 'higher', [0, Infinity]),
  (x: TensorLike, labels: MetricInput): MetricResult => {
    const c = clusters('calinskiHarabaszScore', x, labels)
    if (c.k < 2 || c.k > c.n - 1) throw new OmaiError('value', 'calinskiHarabaszScore: needs 2 to n - 1 clusters')
    const { c: mu, mean, sizes, d } = centroids(c.points, c.idx, c.k)
    let between = 0
    for (let q = 0; q < c.k; q++) {
      let s = 0
      for (let j = 0; j < d; j++) s += ((mu[q * d + j] ?? 0) - (mean[j] ?? 0)) ** 2
      between += (sizes[q] ?? 0) * s
    }
    let within = 0
    for (let i = 0; i < c.n; i++) {
      const q = c.idx[i] ?? 0
      for (let j = 0; j < d; j++) within += ((c.points.data[i * d + j] ?? 0) - (mu[q * d + j] ?? 0)) ** 2
    }
    const value = within === 0 ? 1 : (between * (c.n - c.k)) / (within * (c.k - 1))
    return metricResult('calinskiHarabaszScore', value, c.n)
  },
)

/**
 * The Davies-Bouldin index (sklearn.metrics.davies_bouldin_score): the mean over clusters of the worst ratio
 * (s_i + s_j) / d(c_i, c_j) of within-cluster scatter to centroid separation (lower is better).
 *
 * @param x - Samples `[N, D]`.
 * @param labels - Cluster labels `[N]`.
 * @returns The metric result.
 * @example
 * ```ts
 * import { daviesBouldinScore } from 'omai-engine/metrics'
 * daviesBouldinScore([[0], [2], [10], [12]], [0, 0, 1, 1]).estimate.value // => 0.2
 * ```
 */
export const daviesBouldinScore: MetricFunction<[TensorLike, MetricInput]> = defineMetric(
  spec('daviesBouldinScore', 'lower', [0, Infinity]),
  (x: TensorLike, labels: MetricInput): MetricResult => {
    const c = clusters('daviesBouldinScore', x, labels)
    if (c.k < 2 || c.k > c.n - 1) throw new OmaiError('value', 'daviesBouldinScore: needs 2 to n - 1 clusters')
    const { c: mu, sizes, d } = centroids(c.points, c.idx, c.k)
    const scatter = new Float64Array(c.k)
    for (let i = 0; i < c.n; i++) {
      const q = c.idx[i] ?? 0
      let s = 0
      for (let j = 0; j < d; j++) s += ((c.points.data[i * d + j] ?? 0) - (mu[q * d + j] ?? 0)) ** 2
      scatter[q] = (scatter[q] ?? 0) + Math.sqrt(s) / (sizes[q] ?? 1)
    }
    const sep = (a: number, b: number): number => {
      let s = 0
      for (let j = 0; j < d; j++) s += ((mu[a * d + j] ?? 0) - (mu[b * d + j] ?? 0)) ** 2
      return Math.sqrt(s)
    }
    let allScatterZero = true
    let allSepZero = true
    for (const v of scatter) if (Math.abs(v) > 1e-8) allScatterZero = false
    let total = 0
    for (let a = 0; a < c.k; a++) {
      let worst = 0
      for (let b = 0; b < c.k; b++) {
        if (a === b) continue
        const s = sep(a, b)
        if (Math.abs(s) > 1e-8) allSepZero = false
        // sklearn replaces zero separations with infinity, so the pair contributes 0.
        const r = s === 0 ? 0 : ((scatter[a] ?? 0) + (scatter[b] ?? 0)) / s
        worst = Math.max(worst, r)
      }
      total += worst
    }
    const value = allScatterZero || allSepZero ? 0 : total / c.k
    return metricResult('daviesBouldinScore', value, c.n)
  },
)

/**
 * The Dunn index (Dunn, 1974): the smallest distance between points of different clusters divided by the largest
 * cluster diameter (higher is better: compact, well-separated clusters).
 *
 * @param x - Samples `[N, D]` (or a distance matrix with metric 'precomputed').
 * @param labels - Cluster labels `[N]`.
 * @param options - The distance metric.
 * @returns The metric result.
 * @example
 * ```ts
 * import { dunnIndex } from 'omai-engine/metrics'
 * dunnIndex([[0], [2], [10], [12]], [0, 0, 1, 1]).estimate.value // => 4
 * ```
 */
export const dunnIndex: MetricFunction<[TensorLike, MetricInput, ValidityOptions?]> = defineMetric(
  spec('dunnIndex', 'higher', [0, Infinity]),
  (x: TensorLike, labels: MetricInput, options: ValidityOptions = {}): MetricResult => {
    const c = clusters('dunnIndex', x, labels)
    if (c.k < 2) throw new OmaiError('value', 'dunnIndex: needs at least 2 clusters')
    let separation = Number.POSITIVE_INFINITY
    let diameter = 0
    eachDistanceRow(x, c.n, options.metric, (i, d, at) => {
      for (let j = i + 1; j < c.n; j++) {
        const v = d[at + j] ?? 0
        if (c.idx[i] === c.idx[j]) diameter = Math.max(diameter, v)
        else separation = Math.min(separation, v)
      }
    })
    return metricResult('dunnIndex', diameter === 0 ? Number.POSITIVE_INFINITY : separation / diameter, c.n)
  },
)
