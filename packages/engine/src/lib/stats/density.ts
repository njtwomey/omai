/**
 * Kernel density estimation, the smooth estimate of a density by placing a kernel at every data point: Gaussian KDE in
 * any dimension (scipy.stats.gaussian_kde) with optional weights and boundary correction, and bandwidth selection by
 * Scott's and Silverman's rules or by likelihood and least-squares cross-validation (as statsmodels).
 */

import { OmaiError, varianceOf } from '../base/index.ts'
import { cdist } from '../numerics/geometry/index.ts'
import { cholesky, dpotrf, solveTriangular } from '../numerics/linalg/index.ts'
import { categorical, foldIn, type Key, normal as normalNoise } from '../random/index.ts'
import {
  add,
  asTensor,
  eye,
  fromStorage,
  log,
  log1p,
  logsumexp,
  mul,
  neg,
  reshape,
  sub,
  swapaxes,
  type Tensor,
  type TensorLike,
  where,
} from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { bandwidthCriterionFunctions } from './_bandwidth.ts'
import { maximiseSmooth } from './_optimise.ts'
import { mat, normCdf, rowsOf, sample, vec } from './_util.ts'
import { bandwidthImprovedSheatherJones, bandwidthSheatherJones } from './bandwidth-plugin.ts'
import { kdeBandwidthAlgorithm } from './kde-bandwidth.ts'
import { iqr } from './quantiles.ts'

/**
 * Scott's bandwidth factor neff^(-1 / (d + 4)) (scipy.stats.gaussian_kde.scotts_factor).
 *
 * @param n - The (effective) sample size.
 * @param d - The dimension (default 1).
 * @returns The factor multiplying the data's standard deviation.
 * @example
 * ```ts
 * import { scottFactor } from 'omai-engine/stats'
 * scottFactor(32) // => 0.5
 * ```
 */
export function scottFactor(n: number, d = 1): number {
  return n ** (-1 / (d + 4))
}

/**
 * Silverman's bandwidth factor (n (d + 2) / 4)^(-1 / (d + 4)) (scipy.stats.gaussian_kde.silverman_factor).
 *
 * @param n - The (effective) sample size.
 * @param d - The dimension (default 1).
 * @returns The factor.
 * @example
 * ```ts
 * import { silvermanFactor } from 'omai-engine/stats'
 * silvermanFactor(4 / 3) // => 1
 * ```
 */
export function silvermanFactor(n: number, d = 1): number {
  return ((n * (d + 2)) / 4) ** (-1 / (d + 4))
}

function spread(x: Float64Array): number {
  const sd = Math.sqrt(varianceOf(x, 1))
  const r = iqr(x) / 1.349
  return r > 0 ? Math.min(sd, r) : sd
}

/**
 * Scott's rule-of-thumb bandwidth for a univariate Gaussian kernel, 1.059 A n^(-1/5) with A = min(sd, IQR / 1.349)
 * (statsmodels.nonparametric.bandwidths.bw_scott).
 *
 * @param x - The sample.
 * @returns The bandwidth.
 * @example
 * ```ts
 * import { bandwidthScott } from 'omai-engine/stats'
 * bandwidthScott([1, 2, 3, 4, 5]) // => 1.137942
 * ```
 */
export function bandwidthScott(x: TensorLike): number {
  const a = sample('bandwidthScott', x, 2)
  return 1.059 * spread(a) * a.length ** -0.2
}

/**
 * Silverman's rule-of-thumb bandwidth, 0.9 A n^(-1/5) (statsmodels.nonparametric.bandwidths.bw_silverman).
 *
 * @param x - The sample.
 * @returns The bandwidth.
 * @example
 * ```ts
 * import { bandwidthSilverman } from 'omai-engine/stats'
 * bandwidthSilverman([1, 2, 3, 4, 5]) // => 0.967089
 * ```
 */
export function bandwidthSilverman(x: TensorLike): number {
  const a = sample('bandwidthSilverman', x, 2)
  return 0.9 * spread(a) * a.length ** -0.2
}

/** A cross-validation criterion for a univariate Gaussian kernel bandwidth. */
export type BandwidthCriterion = 'likelihood' | 'least-squares'

/**
 * The cross-validation criterion of a univariate Gaussian kernel density estimate at a bandwidth, to be maximised:
 * the leave-one-out log-likelihood sum log f_(-i)(x_i), or minus the least-squares criterion (the integral of f^2
 * minus 2 / n sum f_(-i)(x_i)).
 *
 * @param x - The sample.
 * @param bandwidth - The bandwidth h > 0.
 * @param options - method (default `'likelihood'`).
 * @returns The criterion.
 * @example
 * ```ts
 * import { bandwidthCriterion } from 'omai-engine/stats'
 * bandwidthCriterion([0, 1], 1) // => -2.837877
 * ```
 */
export function bandwidthCriterion(
  x: TensorLike,
  bandwidth: number,
  options: { readonly method?: BandwidthCriterion } = {},
): number {
  const a = sample('bandwidthCriterion', x, 2)
  return bandwidthCriterionFunctions(a, options.method ?? 'likelihood').value(Math.log(bandwidth))
}

/**
 * A univariate Gaussian kernel bandwidth by cross-validation: maximum leave-one-out likelihood (`'likelihood'`, as
 * statsmodels' cv_ml) or least-squares cross-validation (`'least-squares'`, cv_ls, minimising the estimated integrated
 * squared error); searched on a log scale within a factor of ten of Silverman's bandwidth and refined at a root of the
 * criterion's derivative.
 *
 * @param x - The sample.
 * @param options - method (default `'likelihood'`).
 * @returns The bandwidth.
 * @example
 * ```ts
 * import { bandwidthCrossValidation } from 'omai-engine/stats'
 * bandwidthCrossValidation([0, 0.5, 1.1, 1.4, 2.2, 2.3, 3.1, 4]) > 0 // => true
 * ```
 */
export function bandwidthCrossValidation(
  x: TensorLike,
  options: { readonly method?: BandwidthCriterion } = {},
): number {
  const a = sample('bandwidthCrossValidation', x, 3)
  const { value, slope } = bandwidthCriterionFunctions(a, options.method ?? 'likelihood')
  const h0 = Math.log(bandwidthSilverman(a))
  return Math.exp(maximiseSmooth(value, slope, h0 - Math.LN10, h0 + Math.LN10, 80))
}

/** A boundary correction for a univariate density on [lower, upper]. */
export interface KdeBoundary {
  readonly lower?: number
  readonly upper?: number
  /**
   * `'reflection'` (default) adds the mirror images of the kernels across each boundary; `'renormalisation'` divides by
   * the kernel mass inside the support (Jones 1993).
   */
  readonly method?: 'reflection' | 'renormalisation'
}

/** Options of {@link gaussianKde}. */
export interface KdeOptions {
  /**
   * `'scott'` (default) or `'silverman'` factors, a numeric factor, a cross-validated bandwidth `'cv-likelihood'` (in any
   * dimension, without weights beyond one), or (univariate only) `'cv-least-squares'` or a plug-in bandwidth, `'sheather-jones'` (R's `bw.SJ`, solve the
   * equation) or `'isj'` (the improved Sheather-Jones of Botev et al.).
   */
  readonly bandwidth?: 'scott' | 'silverman' | 'cv-likelihood' | 'cv-least-squares' | 'sheather-jones' | 'isj' | number
  /**
   * The kernel covariance `[D, D]` itself (a bandwidth matrix H, so the estimate is the mixture of N(x_i, H)), instead of
   * a factor times the data covariance; not with `bandwidth`. `factor` then reports (det H / det S)^(1 / 2D) for the
   * data covariance S.
   */
  readonly bandwidthMatrix?: TensorLike
  /** Observation weights (normalised to sum to one). */
  readonly weights?: TensorLike
  /** Boundary correction (univariate only). */
  readonly boundary?: KdeBoundary
}

/** A fitted Gaussian kernel density estimate. */
export interface GaussianKde {
  readonly d: number
  readonly n: number
  /** Effective sample size (sum w)^2 / sum w^2. */
  readonly neff: number
  /** The bandwidth factor multiplying the data covariance's square root (for a given bandwidth matrix, its equivalent). */
  readonly factor: number
  /** The kernel covariance: the (weighted) data covariance times factor^2. */
  readonly covariance: Tensor
  /** Density at points `[M]` (univariate) or `[M, D]`. */
  evaluate(points: TensorLike): Tensor
  /** Log density at points. */
  logpdf(points: TensorLike): Tensor
  /**
   * The log density each observation is given by the kernels of all the others `[n]` (their weights renormalised), at this
   * bandwidth; not with a boundary correction.
   */
  logpdfLeaveOneOut(): Tensor
  /** Draw `size` points from the estimate (without boundary correction). */
  resample(key: Key, size: number): Tensor
}

/**
 * Gaussian kernel density estimation (scipy.stats.gaussian_kde): a weighted mixture of Gaussians at the data with
 * covariance factor^2 times the data covariance, the factor by Scott's or Silverman's rule (or cross-validation for one
 * dimension), with optional boundary correction by reflection or renormalisation.
 *
 * @param data - Observations `[N]` or `[N, D]`.
 * @param options - bandwidth, weights and boundary.
 * @returns The estimate.
 * @index function Gaussian kernel density estimate with bandwidth rules.
 * @example
 * ```ts
 * import { gaussianKde } from 'omai-engine/stats'
 * const kde = gaussianKde([-1, 0, 1])
 * kde.evaluate([0]) // => [0.318156]
 * ```
 */
export function gaussianKde(data: TensorLike, options: KdeOptions = {}): GaussianKde {
  const m = rowsOf('gaussianKde', data)
  const n = m.rows
  const d = m.cols
  if (n < 2) throw new OmaiError('value', 'gaussianKde: needs at least two observations')
  const w = options.weights === undefined ? new Float64Array(n).fill(1 / n) : sample('gaussianKde', options.weights)
  if (w.length !== n) throw new OmaiError('shape', 'gaussianKde: weights must match the data')
  let ws = 0
  for (const v of w) ws += v
  for (let i = 0; i < n; i++) w[i] = (w[i] ?? 0) / ws
  let w2 = 0
  for (const v of w) w2 += v * v
  const neff = 1 / w2
  // The weighted data covariance (numpy.cov with aweights, ddof 1).
  const mu = new Float64Array(d)
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mu[j] = (mu[j] ?? 0) + (w[i] ?? 0) * (m.data[i * d + j] ?? 0)
  const C = new Float64Array(d * d)
  for (let i = 0; i < n; i++)
    for (let a = 0; a < d; a++)
      for (let b = 0; b < d; b++)
        C[a * d + b] =
          (C[a * d + b] ?? 0) +
          (w[i] ?? 0) * ((m.data[i * d + a] ?? 0) - (mu[a] ?? 0)) * ((m.data[i * d + b] ?? 0) - (mu[b] ?? 0))
  for (let k = 0; k < d * d; k++) C[k] = (C[k] ?? 0) / (1 - w2)
  const bw = options.bandwidth ?? 'scott'
  const given = options.bandwidthMatrix === undefined ? undefined : rowsOf('gaussianKde', options.bandwidthMatrix)
  if (given !== undefined) {
    if (options.bandwidth !== undefined)
      throw new OmaiError('value', 'gaussianKde: give a bandwidth or a bandwidthMatrix, not both')
    if (given.rows !== d || given.cols !== d)
      throw new OmaiError('shape', `gaussianKde: the bandwidth matrix must be ${d} by ${d}`)
  }
  const bandwidthFactor = (rule: NonNullable<KdeOptions['bandwidth']>): number => {
    if (typeof rule === 'number') return rule
    if (rule === 'scott') return scottFactor(neff, d)
    if (rule === 'silverman') return silvermanFactor(neff, d)
    if (d !== 1) {
      // In more dimensions the likelihood search runs over the factor of the data covariance.
      if (rule !== 'cv-likelihood' || options.weights !== undefined)
        throw new OmaiError(
          'value',
          `gaussianKde: the ${rule} bandwidth is univariate${rule === 'cv-likelihood' ? ' when weighted' : ''}`,
        )
      return runAlgorithm(kdeBandwidthAlgorithm(reshape(asTensor(m.data), [n, d])), { maxSteps: 100 }).state.factor
    }
    let h: number
    if (rule === 'sheather-jones') h = bandwidthSheatherJones(m.data)
    else if (rule === 'isj') h = bandwidthImprovedSheatherJones(m.data)
    else h = bandwidthCrossValidation(m.data, { method: rule === 'cv-likelihood' ? 'likelihood' : 'least-squares' })
    return h / Math.sqrt(C[0] ?? 1)
  }
  let factor = 1
  if (given === undefined) factor = bandwidthFactor(bw)
  if (!(factor > 0)) throw new OmaiError('value', 'gaussianKde: the bandwidth factor must be positive')
  const cov = given === undefined ? Float64Array.from(C, (v) => v * factor * factor) : Float64Array.from(given.data)
  const { factor: U, info } = dpotrf(cov, d)
  if (info !== 0)
    throw new OmaiError(
      'singular',
      given === undefined
        ? 'gaussianKde: the data covariance is singular'
        : 'gaussianKde: the bandwidth matrix is not positive definite',
    )
  if (given !== undefined) {
    // The factor equivalent to the matrix: (det H / det S)^(1 / 2d), from the diagonals of the two Cholesky factors.
    const data = dpotrf(Float64Array.from(C), d)
    if (data.info !== 0) throw new OmaiError('singular', 'gaussianKde: the data covariance is singular')
    let logRatio = 0
    for (let i = 0; i < d; i++) logRatio += Math.log((U[i * d + i] ?? 1) / (data.factor[i * d + i] ?? 1))
    factor = Math.exp(logRatio / d)
  }
  // Lower Cholesky factor L = U^T; log normaliser log((2 pi)^(d/2) det L).
  let logNorm = (d / 2) * Math.log(2 * Math.PI)
  for (let i = 0; i < d; i++) logNorm += Math.log(U[i * d + i] ?? 1)
  const boundary = options.boundary
  if (boundary !== undefined && d !== 1) throw new OmaiError('value', 'gaussianKde: boundary correction is univariate')
  const h = Math.sqrt(cov[0] ?? 0)
  // The log weights, taken once, and the buffers of the evaluation of one point (a point is evaluated at a time).
  const logw = Float64Array.from(w, (v) => Math.log(v))
  const terms = new Float64Array(n)
  const solved = new Float64Array(d)
  // The density of z without its boundary correction: the logarithms t_i = log w_i - m_i / 2 of the terms, with m_i the squared
  // Mahalanobis distance of z to x_i by forward substitution with L, then the sum of exp(t_i - max t) in two passes.
  const logRaw = (z: ArrayLike<number>): number => {
    let top = Number.NEGATIVE_INFINITY
    if (d === 1) {
      const z0 = z[0] ?? 0
      const l = U[0] ?? 1
      for (let i = 0; i < n; i++) {
        const y = (z0 - (m.data[i] ?? 0)) / l
        const t = (logw[i] ?? 0) - 0.5 * (y * y)
        terms[i] = t
        if (t > top) top = t
      }
    } else {
      for (let i = 0; i < n; i++) {
        const row = i * d
        let s = 0
        for (let r = 0; r < d; r++) {
          let v = (z[r] ?? 0) - (m.data[row + r] ?? 0)
          for (let c = 0; c < r; c++) v -= (U[c * d + r] ?? 0) * (solved[c] ?? 0)
          const yr = v / (U[r * d + r] ?? 1)
          solved[r] = yr
          s += yr * yr
        }
        const t = (logw[i] ?? 0) - 0.5 * s
        terms[i] = t
        if (t > top) top = t
      }
    }
    if (top === Number.NEGATIVE_INFINITY) return Number.NEGATIVE_INFINITY
    let s = 0
    for (let i = 0; i < n; i++) s += Math.exp((terms[i] ?? 0) - top)
    return top + Math.log(s) - logNorm
  }
  const raw = (z: ArrayLike<number>): number => Math.exp(logRaw(z))
  const density = (z: ArrayLike<number>): number => {
    if (boundary === undefined) return raw(z)
    const x0 = z[0] ?? 0
    const lo = boundary.lower ?? Number.NEGATIVE_INFINITY
    const hi = boundary.upper ?? Number.POSITIVE_INFINITY
    if (x0 < lo || x0 > hi) return 0
    if ((boundary.method ?? 'reflection') === 'reflection') {
      let f = raw([x0])
      if (Number.isFinite(lo)) f += raw([2 * lo - x0])
      if (Number.isFinite(hi)) f += raw([2 * hi - x0])
      return f
    }
    // Renormalisation: divide by the mass of the kernel centred at x that lies inside the support.
    return raw([x0]) / (normCdf((x0 - lo) / h) - normCdf((x0 - hi) / h))
  }
  const pointsOf = (points: TensorLike): Float64Array[] => {
    const p = rowsOf('gaussianKde', points)
    if (p.cols !== d) throw new OmaiError('shape', `gaussianKde: points must have dimension ${d}`)
    return Array.from({ length: p.rows }, (_, i) => p.data.subarray(i * d, (i + 1) * d))
  }
  return {
    d,
    n,
    neff,
    factor,
    covariance: mat(cov, d, d),
    evaluate: (points) => vec(pointsOf(points).map(density)),
    logpdf: (points) => vec(pointsOf(points).map((z) => Math.log(density(z)))),
    logpdfLeaveOneOut: () => {
      if (boundary !== undefined)
        throw new OmaiError('value', 'gaussianKde: leave-one-out densities have no boundary correction')
      // In the coordinates where the kernel is round: every kernel at every row, each row's own left out.
      const rows = reshape(asTensor(m.data), [n, d])
      const lower = cholesky(mat(cov, d, d))
      const round = swapaxes(solveTriangular(lower, swapaxes(rows, 0, 1), { lower: true }), 0, 1)
      const weights = asTensor(w)
      const terms = sub(log(weights), mul(0.5, cdist(round, round, 'sqeuclidean')))
      const others = logsumexp(where(eye(n), Number.NEGATIVE_INFINITY, terms), 1)
      return sub(others, add(log1p(neg(weights)), logNorm)) as Tensor
    },
    resample: (key, size) => {
      const idx = categorical(foldIn(key, 0), Array.from(w), [size]).data
      const eps = normalNoise(foldIn(key, 1), [size, d]).data
      const out = new Float64Array(size * d)
      for (let s = 0; s < size; s++)
        for (let r = 0; r < d; r++) {
          let v = m.data[(idx[s] ?? 0) * d + r] ?? 0
          for (let c = 0; c <= r; c++) v += (U[c * d + r] ?? 0) * (eps[s * d + c] ?? 0)
          out[s * d + r] = v
        }
      return d === 1 ? vec(out) : fromStorage(out, [size, d], 'float64')
    },
  }
}
