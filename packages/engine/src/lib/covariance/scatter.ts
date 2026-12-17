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
import { type SteppedEstimator, steppedEstimator } from '../learn/index.ts'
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
  segmentSum,
  sliceAxis,
  sort,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  channels,
  nullTracer,
  type RunHandle,
  type Span,
  startRun,
  type TraceTarget,
  traceTarget,
  untimed,
} from '../trace/index.ts'
import { covarianceChain } from './_chains.ts'
import {
  MAHALANOBIS_PREDICT,
  type MahalanobisAnswers,
  type MahalanobisPredictChannels,
  SCATTER_FIT,
  type ScatterFitChannels,
} from './channels.ts'
import { type CovarianceParams, type CovarianceVerbs, covarianceVerbs } from './shrinkage.ts'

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
  /** Told the change and the scatter of every iteration. */
  readonly onStep?: OnStep
  /** Times the set-up and each iteration, when a fit's `timing` channel is on. */
  readonly span?: Span
}

/** What an estimator hears of each iteration; the rows' weights are computed only when it asks. */
type OnStep = (iteration: number, change: number, scatter: Value, weights: () => Value) => void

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

/** What the iteration keeps: everything a step reads, so that a session can go back to any step. */
type ScatterState = {
  readonly v: Value
  readonly mu: Value
  /** The indices, among all the rows, of those the scatter is taken over. */
  readonly kept: readonly number[]
  /** The rows the scatter is taken over (those away from the location) and the same about the location. */
  readonly rows: Value
  readonly z: Value
  readonly inverse: Value
  readonly logDet: number
  readonly iterations: number
  readonly change: number
  readonly converged: boolean
}

// The state before the first iteration.
function startScatter(x: Value, n: number, p: number, o: Loop): ScatterState {
  const joint = o.location === 'joint'
  const mu = joint ? mean(x, 0) : locationOf(o.who, x, n, p, o.location as ScatterLocation)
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
  const v: Value = o.tracePinned ? eye(p) : div(matmul(transpose(z), z), away.length)
  const { inverse, logDet } = invert(o.who, v, p)
  return {
    v,
    mu,
    kept: away,
    rows,
    z,
    inverse,
    logDet,
    iterations: 0,
    change: Number.POSITIVE_INFINITY,
    converged: false,
  }
}

// The weight of every row under the scatter of a state (0 for a row left out at the location).
function rowWeights(s: ScatterState, n: number, o: Loop): Value {
  const d2 = toFlat(sum(mul(matmul(s.z, s.inverse), s.z), 1))
  return segmentSum(fromStorage(Float64Array.from(d2, o.weight), [s.kept.length], 'float64'), [...s.kept], n)
}

// One iteration of the fixed point.
function advanceScatter(s: ScatterState, p: number, o: Loop): ScatterState {
  const { rows } = s
  let { mu, z } = s
  const m = rows.shape[0] ?? 0
  const d2 = toFlat(sum(mul(matmul(z, s.inverse), z), 1))
  const u = fromStorage(Float64Array.from(d2, o.weight), [m], 'float64')
  const column = reshape(u, [m, 1])
  let next = div(matmul(transpose(mul(z, column)), z), m)
  if (o.tracePinned) next = mul(next, p / item(sum(diagonal(next))))
  if (o.location === 'joint') {
    mu = div(sum(mul(rows, column), 0), sum(u))
    z = sub(rows, mu)
  }
  const change = item(max(abs(sub(next, s.v)))) / item(max(abs(next)))
  const { inverse, logDet } = invert(o.who, next, p)
  const { kept } = s
  const converged = change < o.tol
  return { v: next, mu, kept, rows, z, inverse, logDet, iterations: s.iterations + 1, change, converged }
}

// The result of a state: the scatter there, with the squared distances under it.
function scatterFit(s: ScatterState): ScatterFit & { logDet: number } {
  const distances = sum(mul(matmul(s.z, s.inverse), s.z), 1)
  return {
    scatter: s.v,
    location: s.mu,
    distances,
    iterations: s.iterations,
    converged: s.converged,
    logDet: s.logDet,
  }
}

function iterate(x: Value, n: number, p: number, o: Loop, run: RunHandle | undefined): ScatterFit & { logDet: number } {
  const span = o.span ?? untimed
  let s = span('init', () => startScatter(x, n, p, o))
  while (s.iterations < o.maxIter && !s.converged) {
    s = span('step', () => advanceScatter(s, p, o))
    run?.metric(s.iterations, 'change', s.change)
    run?.tensor(s.iterations, 'scatter', 'param', s.v, [p, p])
    const reached = s
    o.onStep?.(s.iterations, s.change, s.v, () => rowWeights(reached, n, o))
  }
  return scatterFit(s)
}

/** A fixed point set up over its data: the rule of its iteration and what its result is made of. */
interface Prepared {
  readonly t: Value
  readonly n: number
  readonly p: number
  readonly o: Loop
  /** The estimate from the fixed point's state (Tyler's is rescaled). */
  result(fit: ScatterFit & { logDet: number }): ScatterFit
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
 * @index function Tyler's distribution-free M-estimator of scatter, robust to heavy tails.
 * @example
 * ```ts
 * import { tylerScatter } from 'omai-engine/covariance'
 * tylerScatter([[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]], { location: [0, 0], normalise: 'trace' }).converged // => true
 * ```
 */
export function tylerScatter(x: TensorLike, options: TylerOptions = {}): ScatterFit {
  return solvePrepared(tylerPrepare(x, options))
}

function tylerPrepare(x: TensorLike, options: TylerOptions): Prepared {
  const { t, n, p } = dataMatrix('tylerScatter', x)
  return {
    t,
    n,
    p,
    o: {
      who: 'tylerScatter',
      weight: (d2) => p / d2,
      tracePinned: true,
      location: options.location ?? 'spatial-median',
      tol: options.tol ?? 1e-9,
      maxIter: options.maxIter ?? 500,
      trace: options,
    },
    result: (fit) => {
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
    },
  }
}

// The whole of a prepared fixed point, with the listener of an estimator.
function solvePrepared({ t, n, p, o, result }: Prepared, onStep?: OnStep, span?: Span): ScatterFit {
  return result(
    fixedPoint(t, n, p, { ...o, ...(onStep === undefined ? {} : { onStep }), ...(span === undefined ? {} : { span }) }),
  )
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
 * @index function Maronna's M-estimator of scatter for any weight function of the distance.
 * @example
 * ```ts
 * import { mEstimatorScatter } from 'omai-engine/covariance'
 * mEstimatorScatter([[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]], { weight: () => 1, location: [0, 0] }).scatter // => [[0.666667, 0.333333], [0.333333, 1.666667]]
 * ```
 */
export function mEstimatorScatter(x: TensorLike, options: MEstimatorOptions): ScatterFit {
  return solvePrepared(mEstimatorPrepare(x, options))
}

function mEstimatorPrepare(x: TensorLike, options: MEstimatorOptions): Prepared {
  const { t, n, p } = dataMatrix('mEstimatorScatter', x)
  return {
    t,
    n,
    p,
    o: {
      who: 'mEstimatorScatter',
      weight: options.weight,
      tracePinned: false,
      location: options.location ?? 'joint',
      tol: options.tol ?? 1e-9,
      maxIter: options.maxIter ?? 500,
      trace: options,
    },
    result: ({ logDet: _unused, ...fit }) => fit,
  }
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

/** The learnt parameters of a robust scatter estimator: the scatter in the place of the covariance. */
export type ScatterParams = CovarianceParams & {
  readonly iterations: number
  readonly converged: boolean
}

/** A robust scatter estimator with observables, whose iterations can be stepped as a session. */
export type ScatterEstimator<H extends object> = SteppedEstimator<
  H,
  ScatterParams,
  CovarianceVerbs,
  MahalanobisAnswers,
  ScatterFitChannels,
  MahalanobisPredictChannels
>

// What a fit keeps of a scatter fit: the location, the scatter and its inverse.
function scatterParams(who: string, fit: ScatterFit): ScatterParams {
  const p = fit.scatter.shape[0] ?? 0
  return {
    location: toArray(fit.location as Tensor) as number[],
    covariance: toArray(fit.scatter as Tensor) as number[][],
    precision: toArray(invert(who, fit.scatter, p).inverse as Tensor) as number[][],
    shrinkage: 0,
    iterations: fit.iterations,
    converged: fit.converged,
  }
}

// The estimator of a fixed point: one call runs it, a session steps it.
function scatterEstimator<H extends object>(
  name: string,
  hyper: H,
  prepare: (x: TensorLike, h: H, trace: TraceTarget) => Prepared,
): ScatterEstimator<H> {
  return steppedEstimator<
    H,
    ScatterParams,
    CovarianceVerbs,
    MahalanobisAnswers,
    ScatterFitChannels,
    MahalanobisPredictChannels,
    ScatterState
  >(
    {
      name,
      kind: 'density',
      defaults: hyper,
      channels: { fit: SCATTER_FIT, predict: MAHALANOBIS_PREDICT },
      fit: (data, h, options, report) =>
        scatterParams(
          name,
          solvePrepared(
            prepare(data.x, h, traceTarget(options)),
            (iteration, change, scatter, weights) => {
              const at = report.at(iteration)
              at('solver/change', () => change)
              at('solver/scatter', () => scatter as Tensor<'float64'>)
              at('solver/weights', () => weights() as Tensor<'float64'>)
            },
            report.span,
          ),
        ),
      chain: (p) => covarianceChain(p),
      verbs: (p) => covarianceVerbs(p),
    },
    {
      quantities: { 'solver/change': 'change' },
      open: (data, h) => {
        const { t, n, p, o, result } = prepare(data.x, h, {})
        return {
          algorithm: {
            name: o.who,
            config: { tol: o.tol, maxIter: o.maxIter },
            init: () => startScatter(t, n, p, o),
            step: (s) => advanceScatter(s, p, o),
            done: (s) => (s.converged ? 'converged' : Number.isFinite(sumOf(s.v)) ? undefined : 'diverged'),
            reason: (_s, _t, status) =>
              status === 'converged'
                ? 'the scatter stopped changing'
                : status === 'diverged'
                  ? 'the scatter is not finite'
                  : undefined,
          },
          params: (s) => scatterParams(name, result(scatterFit(s))),
          observe: (s) =>
            s.iterations === 0
              ? {}
              : { 'solver/change': s.change, 'solver/scatter': s.v, 'solver/weights': rowWeights(s, n, o) },
          maxSteps: o.maxIter,
        }
      },
    },
    hyper,
  )
}

/**
 * Tyler's M-estimator of scatter as an estimator: {@link tylerScatter} on the rows of a fit, whose verbs give the squared
 * Mahalanobis distances under the fitted scatter. It records the change and the scatter at every iteration, and for a
 * query what each feature adds to the distance.
 *
 * @param hyper - `location`, `normalise`, `tol` and `maxIter`, as for {@link tylerScatter}.
 * @returns The estimator.
 * @concept covariance-estimation
 * @index estimator Tyler's distribution-free robust scatter, with Mahalanobis distances.
 * @example
 * ```ts
 * import { tylerScatterEstimator } from 'omai-engine/covariance'
 * const x = [[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]]
 * tylerScatterEstimator({ location: [0, 0], normalise: 'trace' }).fit({ x }).params.converged // => true
 * ```
 */
export function tylerScatterEstimator(
  hyper: Omit<TylerOptions, keyof TraceTarget> = {},
): ScatterEstimator<Omit<TylerOptions, keyof TraceTarget>> {
  return scatterEstimator('tyler-scatter', hyper, (x, h, trace) => tylerPrepare(x, { ...h, ...trace }))
}

/**
 * Maronna's M-estimator of scatter as an estimator: {@link mEstimatorScatter} on the rows of a fit with the weight
 * function given, recording the change and the scatter at every iteration.
 *
 * @param hyper - `weight`, `location`, `tol` and `maxIter`, as for {@link mEstimatorScatter}.
 * @returns The estimator.
 * @concept covariance-estimation
 * @index estimator Maronna's robust scatter for any weight function, with Mahalanobis distances.
 * @example
 * ```ts
 * import { huberWeight, mEstimatorScatterEstimator } from 'omai-engine/covariance'
 * const x = [[1, 0], [-1, 0], [0, 2], [0, -2], [1, 1], [-1, -1]]
 * mEstimatorScatterEstimator({ weight: huberWeight(2), location: [0, 0] }).fit({ x }).params.location // => [0, 0]
 * ```
 */
export function mEstimatorScatterEstimator(
  hyper: Omit<MEstimatorOptions, keyof TraceTarget>,
): ScatterEstimator<Omit<MEstimatorOptions, keyof TraceTarget>> {
  return scatterEstimator('m-estimator-scatter', hyper, (x, h, trace) => mEstimatorPrepare(x, { ...h, ...trace }))
}
