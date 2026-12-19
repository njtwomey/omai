/**
 * Estimators of the intrinsic dimension of a point cloud, built on nearest-neighbour distances: TwoNN (Facco et al.
 * 2017), which reads the dimension off the ratio of each point's second to first neighbour distance, the maximum
 * likelihood estimator of Levina and Bickel (2004) at each neighbourhood size with MacKay and Ghahramani's averaging of
 * inverse estimates, and the correlation dimension of Grassberger and Procaccia (1983) from the pair counts at two
 * scales. They are the scikit-dimension `TwoNN`, `MLE` and `CorrInt` estimators; `datasets` carries the true dimension of its
 * manifolds in `truth.extra.intrinsicDimension` to test them against.
 */

import { OmaiError } from '../base/index.ts'
import { matrixView } from '../estimator/validation.ts'
import { cdist, type DistanceMetric, type MetricOptions } from '../numerics/geometry/index.ts'
import { kNearest } from '../numerics/spatial/index.ts'
import type { TensorLike } from '../tensor/index.ts'
import {
  arange,
  cast,
  cumsum,
  lessEqual,
  log,
  maximum,
  mean,
  sliceAxis,
  sum,
  toFlat,
  type Value,
} from '../tensor/index.ts'

/** The estimators of {@link intrinsicDimension}. */
export type IntrinsicDimensionMethod = 'twoNn' | 'mle' | 'mleCorrected' | 'correlation'

/** Options of {@link intrinsicDimension}. */
export interface IntrinsicDimensionOptions extends MetricOptions {
  /** The estimator (default `'twoNn'`). */
  readonly method?: IntrinsicDimensionMethod
  /**
   * The neighbourhood sizes. For `'mle'` and `'mleCorrected'`, one k or a list of them (default 10 to 20, the range
   * Levina and Bickel average over); the estimate is the mean over the list and `curve` has one value per k. For
   * `'correlation'`, the two sizes that fix the scales (default [10, 20]). Ignored by `'twoNn'`.
   */
  readonly k?: number | readonly number[]
  /** For `'twoNn'`: the share of the largest ratios left out of the fit (default 0.1). */
  readonly discard?: number
  /** The distance (default Euclidean). */
  readonly metric?: DistanceMetric
}

/** What {@link intrinsicDimension} returns. */
export interface IntrinsicDimensionResult {
  /** The estimate. */
  readonly dimension: number
  /** `'mle'` and `'mleCorrected'`: each point's own estimate (averaged over the listed k); duplicate points have none (NaN). */
  readonly local?: number[]
  /** `'mle'` and `'mleCorrected'`: the estimate at each k. */
  readonly curve?: { readonly k: number[]; readonly dimension: number[] }
  /** `'twoNn'`: the kept points of the fit, log of the ratio r2 / r1 and -log(1 - F) at its empirical quantile F; the slope through the origin is the dimension. */
  readonly fit?: { readonly logRatio: number[]; readonly logSurvival: number[] }
}

const DEFAULT_RANGE: readonly number[] = toFlat(arange(10, 21))

function ks(option: number | readonly number[] | undefined, fallback: readonly number[], n: number): number[] {
  const wanted = option === undefined ? fallback : typeof option === 'number' ? [option] : option
  const out = [...new Set(wanted.map((k) => Math.min(k, n - 1)))].sort((a, b) => a - b)
  if (out.length === 0 || out.some((k) => !Number.isInteger(k) || k < 2))
    throw new OmaiError(
      'value',
      'intrinsicDimension: every k must be an integer of at least 2 and below the number of points',
    )
  return out
}

/** TwoNN: the slope through the origin of -log(1 - F) against log(r2 / r1). */
function twoNn(distances: Value, discard: number): IntrinsicDimensionResult {
  const rows = toFlat(distances)
  const n = (distances.shape[0] as number) ?? 0
  const width = (distances.shape[1] as number) ?? 2
  const ratios: number[] = []
  for (let i = 0; i < n; i++) {
    const r1 = rows[i * width] ?? 0
    const r2 = rows[i * width + 1] ?? 0
    if (r1 > 0 && Number.isFinite(r2) && r2 >= r1) ratios.push(r2 / r1)
  }
  ratios.sort((a, b) => a - b)
  const m = ratios.length
  if (m < 3)
    throw new OmaiError('value', 'intrinsicDimension: TwoNN needs at least three points that are not duplicates')
  const keep = Math.max(2, Math.floor(m * (1 - discard)))
  const logRatio = ratios.slice(0, keep).map((r) => Math.log(r))
  const logSurvival = logRatio.map((_, i) => -Math.log(1 - (i + 1) / m))
  let sxy = 0
  let sxx = 0
  for (const [i, x] of logRatio.entries()) {
    sxy += x * (logSurvival[i] ?? 0)
    sxx += x * x
  }
  return { dimension: sxy / sxx, fit: { logRatio, logSurvival } }
}

/**
 * Levina-Bickel at each k, direct (the mean over points of the estimates 1 / m, m = the mean log ratio of the k-th to the
 * nearer neighbour distances) or, as MacKay and Ghahramani do, the inverse of the mean over points of m itself. m has
 * k - 1 terms and its expectation is exactly 1 / d, so its average is unbiased for 1 / d; the mean of 1 / m is biased
 * upwards by (k - 1) / (k - 2) (Levina and Bickel's own remedy is the k - 2 in the denominator of the estimate of d).
 */
function maximumLikelihood(distances: Value, sizes: readonly number[], corrected: boolean): IntrinsicDimensionResult {
  const n = (distances.shape[0] as number) ?? 0
  const first = toFlat(sliceAxis(distances, 1, 0, 1))
  const alive = first.map((v) => v > 0)
  const rows = alive.flatMap((a, i) => (a ? [i] : []))
  if (rows.length === 0) throw new OmaiError('value', 'intrinsicDimension: every point has a duplicate')
  const logT = log(maximum(distances, 1e-300))
  const running = cumsum(logT, 1)
  // inverse[i, k] = ((k - 1) log T_k - sum_{j < k} log T_j) / (k - 1): the mean log ratio to the k-th neighbour.
  const inverseAt = (k: number): number[] => {
    const top = toFlat(sliceAxis(logT, 1, k - 1, k))
    const below = toFlat(sliceAxis(running, 1, k - 2, k - 1))
    return top.map((t, i) => ((k - 1) * t - (below[i] ?? 0)) / (k - 1))
  }
  const inverses = sizes.map(inverseAt)
  const curve = inverses.map((inv) => {
    const live = rows.map((i) => inv[i] ?? Number.NaN)
    if (corrected) return 1 / (live.reduce((a, v) => a + v, 0) / live.length)
    return live.reduce((a, v) => a + 1 / v, 0) / live.length
  })
  const local = Array.from({ length: n }, (_, i) => {
    if (!alive[i]) return Number.NaN
    const per = inverses.map((inv) => inv[i] ?? Number.NaN)
    return corrected
      ? 1 / (per.reduce((a, v) => a + v, 0) / per.length)
      : per.reduce((a, v) => a + 1 / v, 0) / per.length
  })
  return {
    dimension: curve.reduce((a, v) => a + v, 0) / curve.length,
    local,
    curve: { k: [...sizes], dimension: curve },
  }
}

/** Grassberger-Procaccia: the log ratio of the pair fractions within the mean k1-th and k2-th neighbour distances. */
function correlation(
  x: TensorLike,
  distances: Value,
  sizes: readonly number[],
  options: IntrinsicDimensionOptions,
): IntrinsicDimensionResult {
  const [k1, k2] = sizes
  if (sizes.length !== 2 || k1 === undefined || k2 === undefined)
    throw new OmaiError('value', "intrinsicDimension: 'correlation' takes exactly two neighbourhood sizes k")
  const r1 = toFlat(mean(sliceAxis(distances, 1, k1 - 1, k1)))[0] ?? Number.NaN
  const r2 = toFlat(mean(sliceAxis(distances, 1, k2 - 1, k2)))[0] ?? Number.NaN
  const all = cdist(x, x, options.metric ?? 'euclidean', options)
  const n = (all.shape[0] as number) ?? 0
  const within = (r: number): number => (toFlat(sum(cast(lessEqual(all, r), 'float64')))[0] ?? 0) - n
  const c1 = within(r1) / (n * (n - 1))
  const c2 = within(r2) / (n * (n - 1))
  if (!(r2 > r1 && c1 > 0))
    throw new OmaiError('value', "intrinsicDimension: 'correlation' found no pairs at the smaller scale")
  return { dimension: Math.log(c2 / c1) / Math.log(r2 / r1) }
}

/**
 * The intrinsic dimension of a point cloud: the number of free parameters the points vary over, which is below the
 * ambient dimension when they lie near a curved sheet (the manifold hypothesis).
 *
 * - `'twoNn'` (Facco, d'Errico, Rodriguez and Laio 2017): the ratio mu = r2 / r1 of a point's two nearest-neighbour
 *   distances follows a Pareto law with exponent d whatever the density, so -log(1 - F(mu)) = d log mu; the slope through
 *   the origin of that line, leaving out the largest `discard` share of the ratios, is the estimate.
 * - `'mle'` (Levina and Bickel 2004): at each point the maximum likelihood estimate from the distances to its k nearest
 *   neighbours, [1 / (k - 1) sum_j log(T_k / T_j)]^-1, averaged over points and over the listed k. The mean of the
 *   inverses is biased upwards by (k - 1) / (k - 2) (the paper's remedy, k - 2 in place of k - 1, is not applied here), so
 *   small k read high.
 * - `'mleCorrected'` (MacKay and Ghahramani 2005): the same per-point quantity m = 1 / d-hat, averaged over the points
 *   before it is inverted, d = 1 / mean(m). m has k - 1 terms, so its mean is unbiased for 1 / d at any k (k of at least 2)
 *   and the estimate is near the true dimension from k = 3 on, where `'mle'` is not. With `k - 2` in the denominator (an
 *   earlier version of this function, mixing the two papers) a plane read 1.0 at k = 3 and 1.5 at k = 5.
 * - `'correlation'` (Grassberger and Procaccia 1983): the log ratio of the fractions of pairs closer than r2 and r1, taken at
 *   the mean distances to the k2-th and k1-th nearest neighbour.
 *
 * Points with a duplicate (a nearest-neighbour distance of 0) are left out of the TwoNN fit and of the means of the
 * likelihood estimators. Noise raises the estimates at small k and the ambient dimension at large k: read `curve` over a
 * range of k rather than one value.
 *
 * @param x - Points `[n, d]`.
 * @param options - The method, the neighbourhood sizes, the discarded share and the metric.
 * @returns The estimate, with the per-point estimates and the curve over k (likelihood methods) or the fitted points (TwoNN).
 * @throws OmaiError with code `value` when there are too few distinct points for the neighbourhood sizes.
 * @concept manifold-learning
 * @index function Intrinsic dimension by TwoNN, maximum likelihood or correlation dimension.
 * @example
 * ```ts
 * import { intrinsicDimension } from 'omai-engine/manifold'
 * import { generate } from 'omai-engine/data'
 * import { swissRoll } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * // A Swiss roll in three dimensions is a sheet: two free parameters.
 * const { data } = generate(swissRoll, { key: key(0), knobs: { n: 500, noise: 0 } })
 * Math.round(intrinsicDimension(data.x).dimension) // => 2
 * ```
 */
export function intrinsicDimension(x: TensorLike, options: IntrinsicDimensionOptions = {}): IntrinsicDimensionResult {
  const { n } = matrixView(x, 'intrinsicDimension', { minSamples: 4 })
  const method = options.method ?? 'twoNn'
  const metricOptions = { ...(options.metric === undefined ? {} : { metric: options.metric }) }
  if (method === 'twoNn') {
    const discard = options.discard ?? 0.1
    if (!(discard >= 0 && discard < 1)) throw new OmaiError('value', 'intrinsicDimension: discard must be in [0, 1)')
    return twoNn(kNearest(x, undefined, 2, { ...metricOptions, excludeSelf: true }).distances, discard)
  }
  const sizes = ks(options.k, method === 'correlation' ? [10, 20] : DEFAULT_RANGE, n)
  const distances = kNearest(x, undefined, sizes[sizes.length - 1] as number, {
    ...metricOptions,
    excludeSelf: true,
  }).distances
  if (method === 'correlation') return correlation(x, distances, sizes, options)
  return maximumLikelihood(distances, sizes, method === 'mleCorrected')
}
