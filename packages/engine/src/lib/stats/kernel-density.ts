/**
 * Kernel density estimates beyond the fixed Gaussian one of `gaussianKde`: the estimate with a Gaussian, Epanechnikov or
 * flat (top-hat) kernel and a scalar or full bandwidth matrix (`kde`), the k-nearest-neighbour density estimate
 * (`knnDensity`, the balloon estimator k / (n c_d r_k^d)) and Abramson's sample-point estimate whose kernel at each
 * observation shrinks where a pilot density is high (`variableKde`).
 */

import { OmaiError } from '../base/index.ts'
import { dpotrf } from '../numerics/linalg/index.ts'
import { kNearest } from '../numerics/spatial/index.ts'
import { gamma } from '../numerics/special/index.ts'
import { fromStorage, item, type Tensor, type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import { rowsOf, vec } from './_util.ts'
import { gaussianKde, type KdeOptions } from './density.ts'

/** The kernel of {@link kde}: a Gaussian, the Epanechnikov parabola on the unit ball, or the flat kernel on it. */
export type KernelName = 'gaussian' | 'epanechnikov' | 'tophat'

/** Options of {@link kde}. */
export interface KernelDensityOptions {
  /**
   * A scalar h (the kernel's covariance is h^2 I, so h is its standard deviation for the Gaussian and its radius for the
   * compact kernels) or a bandwidth matrix H `[D, D]` (covariance H; the compact kernels are the ellipsoid of H).
   */
  readonly bandwidth: number | TensorLike
  /** The kernel (default `'gaussian'`). */
  readonly kernel?: KernelName
}

/** A kernel density estimate with a chosen kernel and bandwidth. */
export interface KernelDensity {
  readonly n: number
  readonly d: number
  readonly kernel: KernelName
  /** The bandwidth matrix H `[D, D]`. */
  readonly bandwidth: Tensor
  /** The density at points `[M]` (one-dimensional data) or `[M, D]`, as a vector `[M]`. */
  evaluate(points: TensorLike): Tensor
}

/** The volume of the unit ball in d dimensions, pi^(d/2) / Gamma(d / 2 + 1). */
function unitBallVolume(d: number): number {
  return Math.PI ** (d / 2) / item(gamma(d / 2 + 1))
}

/** Scalar h or matrix H to a row-major `d x d` covariance. */
function bandwidthMatrixOf(name: string, bandwidth: number | TensorLike, d: number): Float64Array {
  const h = new Float64Array(d * d)
  if (typeof bandwidth === 'number') {
    if (!(bandwidth > 0)) throw new OmaiError('value', `${name}: the bandwidth must be positive`)
    for (let i = 0; i < d; i++) h[i * d + i] = bandwidth * bandwidth
    return h
  }
  const b = rowsOf(name, bandwidth)
  if (b.rows !== d || b.cols !== d) throw new OmaiError('shape', `${name}: the bandwidth matrix must be ${d} by ${d}`)
  return Float64Array.from(b.data)
}

/**
 * A kernel density estimate f(x) = (1 / n) sum_i K_H(x - x_i), K_H(u) = |H|^(-1/2) K(H^(-1/2) u), with a Gaussian,
 * Epanechnikov (3/4 (1 - u^2) in one dimension, (d + 2) / (2 c_d) (1 - |u|^2) in d) or top-hat (1 / c_d) kernel on the
 * unit ball, c_d the volume of the unit ball. The Gaussian is `gaussianKde` with a bandwidth matrix. The cost is
 * O(n M d^2) for M query points.
 *
 * @param data - Observations `[N]` or `[N, D]`.
 * @param options - `bandwidth` (a scalar or a matrix) and `kernel`.
 * @returns The estimate.
 * @throws OmaiError with code `value` for fewer than two observations or a bandwidth that is not positive (definite),
 *   and `shape` when the matrix or the query points do not match the data.
 * @index function Kernel density estimate with Gaussian, Epanechnikov or flat kernels and bandwidth matrices.
 * @example
 * ```ts
 * import { kde } from 'omai-engine/stats'
 * kde([0, 1], { bandwidth: 1, kernel: 'epanechnikov' }).evaluate([0.5]) // => [0.5625]
 * ```
 */
export function kde(data: TensorLike, options: KernelDensityOptions): KernelDensity {
  const m = rowsOf('kde', data)
  const { rows: n, cols: d } = m
  if (n < 2) throw new OmaiError('value', 'kde: needs at least two observations')
  const kernel = options.kernel ?? 'gaussian'
  const H = bandwidthMatrixOf('kde', options.bandwidth, d)
  const bandwidth = fromStorage(H, [d, d], 'float64')
  if (kernel === 'gaussian') {
    const inner = gaussianKde(data, { bandwidthMatrix: bandwidth } satisfies KdeOptions)
    return { n, d, kernel, bandwidth, evaluate: (points) => inner.evaluate(points) }
  }
  const { factor: U, info } = dpotrf(Float64Array.from(H), d)
  if (info !== 0) throw new OmaiError('value', 'kde: the bandwidth matrix must be positive definite')
  let logDet = 0
  for (let i = 0; i < d; i++) logDet += Math.log(U[i * d + i] ?? 1)
  const volume = unitBallVolume(d)
  // The kernel's value at squared radius r2 < 1 (0 beyond), with its normalising constant and the Jacobian |H|^(-1/2).
  const peak = kernel === 'epanechnikov' ? (d + 2) / (2 * volume) : 1 / volume
  const scale = peak / (n * Math.exp(logDet))
  return {
    n,
    d,
    kernel,
    bandwidth,
    evaluate: (points) => {
      const q = rowsOf('kde', points)
      if (q.cols !== d) throw new OmaiError('shape', `kde: points must have dimension ${d}`)
      const out = new Float64Array(q.rows)
      // A hot loop over every pair of query and observation: the squared radius by forward substitution with U^T.
      const y = new Float64Array(d)
      for (let j = 0; j < q.rows; j++) {
        let sum = 0
        for (let i = 0; i < n; i++) {
          let r2 = 0
          for (let r = 0; r < d && r2 < 1; r++) {
            let v = (q.data[j * d + r] ?? 0) - (m.data[i * d + r] ?? 0)
            for (let c = 0; c < r; c++) v -= (U[c * d + r] ?? 0) * (y[c] ?? 0)
            const yr = v / (U[r * d + r] ?? 1)
            y[r] = yr
            r2 += yr * yr
          }
          if (r2 < 1) sum += kernel === 'epanechnikov' ? 1 - r2 : 1
        }
        out[j] = sum * scale
      }
      return vec(out)
    },
  }
}

/** The metric of {@link knnDensity}: the unit ball's volume is known for these. */
export type KnnMetric = 'euclidean' | 'manhattan' | 'chebyshev'

/** Options of {@link knnDensity}. */
export interface KnnDensityOptions {
  /** The number of neighbours, from 1 to the sample size (to one fewer when the queries are the data). */
  readonly k: number
  /** The distance (default `'euclidean'`). */
  readonly metric?: KnnMetric
  /** Use k - 1 in the numerator, which makes the estimate unbiased for the uniform density (Loftsgaarden and Quesenberry's correction). */
  readonly unbiased?: boolean
}

/** The estimate of {@link knnDensity}. */
export interface KnnDensityResult {
  /** The density at each query, `[M]`. */
  readonly density: Tensor
  /** The distance to the k-th nearest observation, `[M]`. */
  readonly radius: Tensor
  /** The indices of the k neighbours of each query, nearest first. */
  readonly neighbours: number[][]
}

function ballVolume(metric: KnnMetric, d: number): number {
  if (metric === 'euclidean') return unitBallVolume(d)
  if (metric === 'chebyshev') return 2 ** d
  return 2 ** d / item(gamma(d + 1))
}

/**
 * The k-nearest-neighbour (balloon) density estimate f(x) = k / (n c_d r_k(x)^d) of Loftsgaarden and Quesenberry
 * (1965), with r_k(x) the distance from x to its k-th nearest observation and c_d the volume of the unit ball of the
 * metric. With no queries the estimate is at the observations leaving each one out (n - 1 in the denominator).
 *
 * @param data - Observations `[N]` or `[N, D]`.
 * @param queries - Where to estimate (`[M]` or `[M, D]`), or `undefined` for the observations themselves, leaving one out.
 * @param options - `k`, `metric` and `unbiased`.
 * @returns The density, the radius and the neighbours of each query.
 * @throws OmaiError with code `value` when k is not an integer from 1 to the number of candidates.
 * @index function k-nearest-neighbour density estimate: k over n times the ball volume.
 * @example
 * ```ts
 * import { knnDensity } from 'omai-engine/stats'
 * knnDensity([0, 1, 3, 6], [2], { k: 2 }).density // => [0.25]
 * ```
 */
export function knnDensity(
  data: TensorLike,
  queries: TensorLike | undefined,
  options: KnnDensityOptions,
): KnnDensityResult {
  const m = rowsOf('knnDensity', data)
  const { rows: n, cols: d } = m
  const { k, metric = 'euclidean', unbiased = false } = options
  const leaveOut = queries === undefined
  const candidates = leaveOut ? n - 1 : n
  if (!Number.isInteger(k) || k < 1 || k > candidates)
    throw new OmaiError('value', `knnDensity: k = ${k} must be an integer from 1 to ${candidates}`)
  const points = fromStorage(m.data, [n, d], 'float64')
  const q = leaveOut ? undefined : rowsOf('knnDensity', queries)
  if (q !== undefined && q.cols !== d) throw new OmaiError('shape', `knnDensity: queries must have dimension ${d}`)
  const hits = kNearest(points, q === undefined ? undefined : fromStorage(q.data, [q.rows, d], 'float64'), k, {
    metric: metric === 'euclidean' ? 'euclidean' : metric === 'manhattan' ? 'cityblock' : 'chebyshev',
    excludeSelf: leaveOut,
  })
  const distances = toArray(hits.distances) as number[][]
  const radius = Float64Array.from(distances, (row) => row[k - 1] ?? Number.NaN)
  const volume = ballVolume(metric, d)
  const density = Float64Array.from(radius, (r) => (unbiased ? k - 1 : k) / (candidates * volume * r ** d))
  return { density: vec(density), radius: vec(radius), neighbours: toArray(hits.indices) as number[][] }
}

/** Options of {@link variableKde}. */
export interface VariableKdeOptions {
  /** The global bandwidth as for `gaussianKde`: a rule or a factor (default `'scott'`). */
  readonly bandwidth?: 'scott' | 'silverman' | number
  /** The sensitivity exponent: the kernel at x_i has covariance (f(x_i) / g)^(-2 alpha) H (default 1/2, Abramson). */
  readonly alpha?: number
  /** The pilot density: `'knn'` (default, leaving one out, with `k`) or `'kde'` (the fixed Gaussian estimate). */
  readonly pilot?: 'knn' | 'kde'
  /** The neighbours of the `'knn'` pilot (default the square root of n, rounded). */
  readonly k?: number
}

/** The estimate of {@link variableKde}. */
export interface VariableKde {
  readonly n: number
  readonly d: number
  /** The pilot density at the observations, `[N]`. */
  readonly pilot: Tensor
  /** The local factors lambda_i = (pilot_i / g)^(-alpha) multiplying the global bandwidth at each observation, `[N]`. */
  readonly factors: Tensor
  /** The density at points `[M]` or `[M, D]`, as a vector `[M]`. */
  evaluate(points: TensorLike): Tensor
}

/**
 * Abramson's (1982) sample-point adaptive kernel density estimate: a Gaussian at each observation with covariance
 * lambda_i^2 H, where H is the global kernel covariance of `gaussianKde` and lambda_i = (f_pilot(x_i) / g)^(-alpha), g the
 * geometric mean of the pilot over the sample. Kernels narrow where the pilot density is high and widen in the tails;
 * with alpha = 0 it is the fixed-bandwidth estimate.
 *
 * @param data - Observations `[N]` or `[N, D]`.
 * @param options - `bandwidth`, `alpha`, `pilot` and `k`.
 * @returns The estimate, with its pilot and local factors.
 * @throws OmaiError with code `value` for fewer than three observations or an `alpha` below zero.
 * @index function Abramson variable-bandwidth kernel density estimate from a pilot density.
 * @example
 * ```ts
 * import { variableKde } from 'omai-engine/stats'
 * variableKde([0, 0.1, 0.2, 5], { alpha: 0 }).evaluate([0.1]).shape // => [1]
 * ```
 */
export function variableKde(data: TensorLike, options: VariableKdeOptions = {}): VariableKde {
  const m = rowsOf('variableKde', data)
  const { rows: n, cols: d } = m
  if (n < 3) throw new OmaiError('value', 'variableKde: needs at least three observations')
  const alpha = options.alpha ?? 0.5
  if (!(alpha >= 0)) throw new OmaiError('value', 'variableKde: alpha must not be negative')
  const base = gaussianKde(data, { bandwidth: options.bandwidth ?? 'scott' })
  const pilotTensor =
    (options.pilot ?? 'knn') === 'kde'
      ? base.evaluate(data)
      : knnDensity(data, undefined, { k: Math.min(n - 1, options.k ?? Math.max(2, Math.round(Math.sqrt(n)))) }).density
  const pilotValues = toFlat(pilotTensor)
  let logSum = 0
  for (const v of pilotValues) {
    if (!(v > 0 && Number.isFinite(v)))
      throw new OmaiError('value', 'variableKde: the pilot density must be positive and finite')
    logSum += Math.log(v)
  }
  const geometricMean = Math.exp(logSum / n)
  const lambda = Float64Array.from(pilotValues, (v) => (v / geometricMean) ** -alpha)
  const { factor: U, info } = dpotrf(Float64Array.from(toFlat(base.covariance)), d)
  if (info !== 0) throw new OmaiError('singular', 'variableKde: the data covariance is singular')
  let logDet = 0
  for (let i = 0; i < d; i++) logDet += Math.log(U[i * d + i] ?? 1)
  const norm = 1 / (n * (2 * Math.PI) ** (d / 2) * Math.exp(logDet))
  return {
    n,
    d,
    pilot: pilotTensor,
    factors: vec(lambda),
    evaluate: (points) => {
      const q = rowsOf('variableKde', points)
      if (q.cols !== d) throw new OmaiError('shape', `variableKde: points must have dimension ${d}`)
      const out = new Float64Array(q.rows)
      // A hot loop over every pair of query and observation: the squared Mahalanobis distance by forward substitution.
      const y = new Float64Array(d)
      for (let j = 0; j < q.rows; j++) {
        let sum = 0
        for (let i = 0; i < n; i++) {
          let r2 = 0
          for (let r = 0; r < d; r++) {
            let v = (q.data[j * d + r] ?? 0) - (m.data[i * d + r] ?? 0)
            for (let c = 0; c < r; c++) v -= (U[c * d + r] ?? 0) * (y[c] ?? 0)
            const yr = v / (U[r * d + r] ?? 1)
            y[r] = yr
            r2 += yr * yr
          }
          const l = lambda[i] ?? 1
          sum += Math.exp(-r2 / (2 * l * l)) / l ** d
        }
        out[j] = sum * norm
      }
      return vec(out)
    },
  }
}
