/**
 * Robust scatter by fixed-point iteration: Tyler's (1987) distribution-free M-estimator of the shape of an elliptical
 * distribution, in which every observation counts through its direction only, and Maronna's (1976) general M-estimators
 * of scatter, V = (1 / n) sum u(d_i^2) (x_i - mu)(x_i - mu)^T with d_i^2 the squared Mahalanobis distance under V. Weight
 * functions for the multivariate Student t (its maximum-likelihood scatter for known degrees of freedom) and for Huber's
 * estimator are given. The location is fixed beforehand (the spatial or coordinate-wise median, the mean, or a point), or,
 * for the general estimator, estimated jointly as the weighted mean.
 */

import { OmaiError } from '../base/index.ts'
import { chi2 } from '../dists/index.ts'
import { dpotrf, dpotrs } from '../numerics/linalg/index.ts'
import { quantile } from '../stats/index.ts'
import {
  abs,
  add,
  asTensor,
  diagonal,
  div,
  eye,
  fromStorage,
  item,
  matmul,
  max,
  maximum,
  mean,
  mul,
  norm,
  reshape,
  sliceAxis,
  sort,
  sub,
  sum,
  type TensorLike,
  take,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { channels, nullTracer, type RunHandle, startRun, type TraceTarget } from '../trace/index.ts'

/** Where the scatter is taken about: a rule, or a point `[p]`. */
export type ScatterLocation = 'spatial-median' | 'median' | 'mean' | TensorLike

/** Options shared by {@link tylerScatter} and {@link mEstimatorScatter}. */
export interface ScatterOptions extends TraceTarget {
  /** The location (default `'spatial-median'`, the geometric median by Weiszfeld's iteration). */
  readonly location?: ScatterLocation
  /** Stop when the largest change of the scatter, relative to its largest entry, is below this (default 1e-9). */
  readonly tol?: number
  /** The most iterations (default 500). */
  readonly maxIter?: number
}

/** The result of a robust scatter fit. */
export interface ScatterFit {
  /** The scatter matrix `[p, p]`. */
  readonly scatter: Value
  /** The location `[p]` it is taken about. */
  readonly location: Value
  /** The squared Mahalanobis distances of the observations under the returned scatter `[n]`. */
  readonly distances: Value
  readonly iterations: number
  readonly converged: boolean
}

function dataMatrix(who: string, x: TensorLike): { t: Value; n: number; p: number } {
  const t = asTensor(x)
  if (t.shape.length !== 2) throw new OmaiError('shape', `${who}: x must be a matrix [n, p]`)
  const [n = 0, p = 0] = t.shape
  return { t, n, p }
}

/** The geometric median by Weiszfeld's algorithm: the point minimising the sum of Euclidean distances to the rows. */
function spatialMedian(x: Value): Value {
  let mu = mean(x, 0)
  for (let k = 0; k < 500; k++) {
    // A row at the current point would divide by zero: its distance is floored, so it takes nearly all the weight.
    const w = div(1, maximum(norm(sub(x, mu), 2, 1), 1e-12))
    const next = div(sum(mul(x, reshape(w, [-1, 1])), 0), sum(w))
    const step = item(norm(sub(next, mu), 2))
    mu = next
    if (step < 1e-12) break
  }
  return mu
}

function locationOf(who: string, x: Value, n: number, p: number, rule: ScatterLocation): Value {
  if (rule === 'mean') return mean(x, 0)
  if (rule === 'spatial-median') return spatialMedian(x)
  if (rule === 'median') {
    const sorted = sort(x, 0)
    const m = n >> 1
    const upper = reshape(sliceAxis(sorted, 0, m, m + 1), [p])
    return n % 2 === 1 ? upper : mul(add(reshape(sliceAxis(sorted, 0, m - 1, m), [p]), upper), 0.5)
  }
  const point = asTensor(rule)
  if (point.shape.length !== 1 || point.shape[0] !== p)
    throw new OmaiError('shape', `${who}: the location must have ${p} entries`)
  return point
}

/** The inverse of a symmetric positive definite matrix by its Cholesky factor, with the log of its determinant. */
function invert(who: string, v: Value, p: number): { inverse: Value; logDet: number } {
  const { factor, info } = dpotrf(toFlat(v), p)
  if (info !== 0)
    throw new OmaiError(
      'singular',
      `${who}: the scatter matrix became singular (too few observations for ${p} variables?)`,
    )
  let logDet = 0
  for (let i = 0; i < p; i++) logDet += 2 * Math.log(factor[i * p + i] ?? 1)
  return { inverse: fromStorage(dpotrs(factor, toFlat(eye(p)), p, p), [p, p], 'float64'), logDet }
}

interface Loop {
  readonly who: string
  readonly weight: (d2: number) => number
  /** Rescale the scatter to trace p at every step (Tyler's, which fixes the shape only). */
  readonly tracePinned: boolean
  readonly location: ScatterLocation | 'joint'
  readonly tol: number
  readonly maxIter: number
  /** Where the iterations are recorded. */
  readonly trace: TraceTarget
}

/** The run that records the iterations, when a tracer or a parent run is given. */
function scatterRun(o: Loop): RunHandle | undefined {
  const { tracer, policy, parent } = o.trace
  if (tracer === undefined && parent === undefined) return undefined
  const info = {
    name: o.who,
    seed: null,
    config: { tol: o.tol, maxIter: o.maxIter },
    schema: channels({
      metrics: {
        change: {
          description: 'the largest change of the scatter, relative to its largest entry',
          direction: 'lower',
          quantity: 'change',
        },
      },
      tensors: { scatter: { role: 'param', description: 'the scatter matrix', shape: ['p', 'p'] } },
    }),
    ...(policy === undefined ? {} : { policy }),
  }
  return parent !== undefined ? parent.child(info) : startRun(tracer ?? nullTracer, info)
}

/** The fixed point, under its run: a run that throws ends `failed`. */
function fixedPoint(x: Value, n: number, p: number, o: Loop): ScatterFit & { logDet: number } {
  const run = scatterRun(o)
  try {
    const fit = iterate(x, n, p, o, run)
    const [status, reason] = fit.converged
      ? (['converged', 'the scatter stopped changing'] as const)
      : Number.isFinite(sumOf(fit.scatter))
        ? (['completed', `maximum number of iterations (${o.maxIter}) reached`] as const)
        : (['diverged', 'the scatter is not finite'] as const)
    run?.end(status, fit.iterations, {}, reason)
    return fit
  } catch (error) {
    run?.end('failed', 0, {}, error instanceof Error ? error.message : String(error))
    throw error
  }
}

const sumOf = (v: Value): number => item(sum(v))

function iterate(x: Value, n: number, p: number, o: Loop, run: RunHandle | undefined): ScatterFit & { logDet: number } {
  const joint = o.location === 'joint'
  let mu = joint ? mean(x, 0) : locationOf(o.who, x, n, p, o.location as ScatterLocation)
  let z = sub(x, mu)
  // A row at the location has no direction (Tyler) and no leverage: it is left out of the scatter.
  const lengths = toFlat(norm(z, 2, 1))
  const away = Array.from(lengths.keys()).filter((i) => (lengths[i] ?? 0) > 0)
  if (away.length <= p)
    throw new OmaiError('value', `${o.who}: needs more than ${p} observations away from the location`)
  let rows = x
  if (away.length < n) {
    rows = take(x, away, 0)
    z = take(z, away, 0)
  }
  const m = away.length
  let v: Value = o.tracePinned ? eye(p) : div(matmul(transpose(z), z), m)
  let iterations = 0
  let converged = false
  let inverse = invert(o.who, v, p)
  for (; iterations < o.maxIter && !converged; iterations++) {
    const d2 = toFlat(sum(mul(matmul(z, inverse.inverse), z), 1))
    const u = fromStorage(Float64Array.from(d2, o.weight), [m], 'float64')
    const column = reshape(u, [m, 1])
    let next = div(matmul(transpose(mul(z, column)), z), m)
    if (o.tracePinned) next = mul(next, p / item(sum(diagonal(next))))
    if (joint) {
      mu = div(sum(mul(rows, column), 0), sum(u))
      z = sub(rows, mu)
    }
    const change = item(max(abs(sub(next, v)))) / item(max(abs(next)))
    v = next
    inverse = invert(o.who, v, p)
    converged = change < o.tol
    run?.metric(iterations + 1, 'change', change)
    run?.tensor(iterations + 1, 'scatter', 'param', v, [p, p])
  }
  const distances = sum(mul(matmul(z, inverse.inverse), z), 1)
  return { scatter: v, location: mu, distances, iterations, converged, logDet: inverse.logDet }
}

/** How Tyler's shape matrix is scaled: median distance equal to the chi-squared median, trace p, or determinant 1. */
export type TylerNormalisation = 'chi2-median' | 'trace' | 'determinant'

/** Options of {@link tylerScatter}. */
export interface TylerOptions extends ScatterOptions {
  /**
   * `'chi2-median'` (default) scales so that the median squared Mahalanobis distance is the median of chi-squared with p
   * degrees of freedom, which makes the result consistent for the covariance of Gaussian data; `'trace'` (trace p) and
   * `'determinant'` (determinant 1) fix the shape alone.
   */
  readonly normalise?: TylerNormalisation
}

/**
 * Tyler's M-estimator of scatter (Tyler 1987): the fixed point of V = (p / n) sum (x_i - mu)(x_i - mu)^T / ((x_i -
 * mu)^T V^-1 (x_i - mu)), each observation counting through its direction alone, so that a far outlier weighs no more than
 * a near point. It is distribution free over elliptical laws and determines the shape of V, not its size; the size is set
 * by `normalise`. Rows at the location are left out; it needs more than p rows away from it.
 *
 * @param x - Observations `[n, p]`.
 * @param options - `location`, `normalise`, `tol`, `maxIter`.
 * @returns The scatter, the location, the squared distances, the iterations and whether it converged.
 * @throws OmaiError with code `shape` unless `x` is a matrix and `value` for too few rows.
 * @index estimator Tyler's distribution-free M-estimator of scatter, robust to heavy tails.
 * @example
 * ```ts
 * import { tylerScatter } from 'omai-engine/covariance'
 * tylerScatter([[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]], { location: [0, 0], normalise: 'trace' }).converged // => true
 * ```
 */
export function tylerScatter(x: TensorLike, options: TylerOptions = {}): ScatterFit {
  const { t, n, p } = dataMatrix('tylerScatter', x)
  const fit = fixedPoint(t, n, p, {
    who: 'tylerScatter',
    weight: (d2) => p / d2,
    tracePinned: true,
    location: options.location ?? 'spatial-median',
    tol: options.tol ?? 1e-9,
    maxIter: options.maxIter ?? 500,
    trace: options,
  })
  const rule = options.normalise ?? 'chi2-median'
  // The factor that multiplies the trace-p scatter; the squared distances divide by it.
  let scale = 1
  if (rule === 'chi2-median') scale = quantile(fit.distances, 0.5) / item(chi2(p).ppf(0.5))
  else if (rule === 'determinant') scale = Math.exp(-fit.logDet / p)
  return {
    scatter: mul(fit.scatter, scale),
    location: fit.location,
    distances: div(fit.distances, scale),
    iterations: fit.iterations,
    converged: fit.converged,
  }
}

/** Options of {@link mEstimatorScatter}. */
export interface MEstimatorOptions extends Omit<ScatterOptions, 'location'> {
  /** The weight u(d^2) of an observation at squared Mahalanobis distance d^2 (non-increasing, positive). */
  readonly weight: (squaredDistance: number) => number
  /** A location rule or point, as for Tyler's; `'joint'` re-estimates the location as the weighted mean at every step (default). */
  readonly location?: ScatterLocation | 'joint'
}

/**
 * Maronna's M-estimator of scatter (1976): the fixed point V = (1 / n) sum u(d_i^2) (x_i - mu)(x_i - mu)^T, d_i^2 the
 * squared Mahalanobis distance of x_i under V, started from the second-moment matrix about the location. A weight that falls
 * with distance limits the influence of far points; `weight: () => 1` gives the sample covariance, {@link studentTWeight} the
 * maximum-likelihood estimate under a multivariate t, {@link huberWeight} Huber's.
 *
 * @param x - Observations `[n, p]`.
 * @param options - `weight`, `location`, `tol`, `maxIter`.
 * @returns The scatter, the location, the squared distances, the iterations and whether it converged.
 * @throws OmaiError with code `shape` unless `x` is a matrix and `value` for too few rows.
 * @index estimator Maronna's M-estimator of scatter for any weight function of the distance.
 * @example
 * ```ts
 * import { mEstimatorScatter } from 'omai-engine/covariance'
 * mEstimatorScatter([[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]], { weight: () => 1, location: [0, 0] }).scatter // => [[0.666667, 0.333333], [0.333333, 1.666667]]
 * ```
 */
export function mEstimatorScatter(x: TensorLike, options: MEstimatorOptions): ScatterFit {
  const { t, n, p } = dataMatrix('mEstimatorScatter', x)
  const { logDet: _unused, ...fit } = fixedPoint(t, n, p, {
    who: 'mEstimatorScatter',
    weight: options.weight,
    tracePinned: false,
    location: options.location ?? 'joint',
    tol: options.tol ?? 1e-9,
    maxIter: options.maxIter ?? 500,
    trace: options,
  })
  return fit
}

/**
 * The weight of the multivariate Student t with known degrees of freedom, u(d^2) = (nu + p) / (nu + d^2): the fixed point is
 * its maximum-likelihood scatter (the EM iteration of a scale mixture), and tends to the sample covariance as nu grows.
 *
 * @param nu - The degrees of freedom.
 * @param p - The number of variables.
 * @returns The weight function.
 * @index function Student t weight function for robust scatter estimation.
 * @example
 * ```ts
 * import { studentTWeight } from 'omai-engine/covariance'
 * studentTWeight(3, 2)(2) // => 1
 * ```
 */
export function studentTWeight(nu: number, p: number): (squaredDistance: number) => number {
  if (!(nu > 0)) throw new OmaiError('value', 'studentTWeight: nu must be positive')
  return (d2) => (nu + p) / (nu + d2)
}

/**
 * Huber's weight u(d^2) = min(1, c^2 / d^2): full weight within distance c, falling as c^2 / d^2 beyond. The scatter keeps
 * the scale of the fixed point; it is not calibrated to the Gaussian covariance.
 *
 * @param c - The distance beyond which weight falls (c > 0).
 * @returns The weight function.
 * @index function Huber weight function for robust scatter estimation.
 * @example
 * ```ts
 * import { huberWeight } from 'omai-engine/covariance'
 * huberWeight(2)(16) // => 0.25
 * ```
 */
export function huberWeight(c: number): (squaredDistance: number) => number {
  if (!(c > 0)) throw new OmaiError('value', 'huberWeight: c must be positive')
  return (d2) => (d2 <= c * c ? 1 : (c * c) / d2)
}
