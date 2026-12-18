/**
 * Smoothing splines for noisy data: the cubic smoothing spline that trades fit against curvature by a penalty (scipy's
 * `make_smoothing_spline`, by Reinsch's method), and FITPACK-style `univariateSpline`, which inserts knots where the
 * residual is largest until the residual sum of squares meets a smoothing factor.
 */

import { grad } from '../../autodiff/index.ts'
import { type Json, OmaiError } from '../../base/index.ts'
import {
  concreteOrThrow,
  ones,
  primalOf,
  promoteFloat,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  toVector,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  numberFromJson,
  numbersFromJson,
  numbersToJson,
  numberToJson,
  type RealSteps,
  runAlgorithm,
  scalar,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../../trace/index.ts'
import { type TraceOptions, tracingOf } from '../_trace.ts'
import { assertPositiveWeights, reinschFitted, reinschQt, reinschScore, reinschSystem } from './_reinsch.ts'
import type { PPoly } from './piecewise.ts'
import { type BSpline, cubicSpline, makeLsqSpline } from './splines.ts'

/** Result of {@link makeSmoothingSpline}. */
export interface SmoothingSpline {
  readonly spline: PPoly
  /** The penalty used (chosen by GCV when not given). */
  readonly lam: number
  /** The generalised cross-validation score at lam. */
  readonly gcv: number
  /** The effective degrees of freedom, trace of the smoother matrix. */
  readonly degreesOfFreedom: number
  /**
   * The weight every observation carries in the fitted value at `at`: the spline is linear in `y`, so its value there is
   * the sum of these times `y` (the equivalent kernel), at the same `lam`. One solve, not one refit per observation.
   */
  readonly influence: (at: number) => number[]
}

/**
 * The cubic smoothing spline (scipy.interpolate.make_smoothing_spline): the natural cubic spline g minimising
 * sum w_i (y_i - g(x_i))^2 + lam * integral g''^2, computed by Reinsch's method: the fitted values are
 * g = y - lam W^{-1} Q gamma, where gamma solves the pentadiagonal system (R + lam Q^T W^{-1} Q) gamma = Q^T y (Q and R of
 * Green and Silverman), then g is interpolated with natural ends. One penalty costs O(n): the system is factored as a banded
 * LDL^T, and the trace of the smoother matrix (the degrees of freedom, and the denominator of the GCV score) comes from the
 * band of the inverse (Hutchinson and de Hoog), where the dense route solved an n x n system, O(n^3). Without lam, it is
 * chosen by generalised cross-validation (golden-section search in log lam). Linear in y, so differentiable in the data
 * (the penalty chosen by GCV is held fixed under differentiation). Takes the weights as a tensor-like (migration,
 * D-009: `w` was `readonly number[]`, here and in {@link UnivariateSplineOptions}).
 *
 * @param x - Points `[n]`, strictly increasing (n >= 3; scipy asks for five, the method does not).
 * @param y - Values `[n]`.
 * @param options - Weights `[n]` (finite and positive) and the penalty (zero or more; required for three points, where the GCV
 *   score does not depend on it). With a penalty near 0 the spline interpolates, with a large one it is the least-squares line.
 * @returns The spline, the penalty, its GCV score and degrees of freedom.
 * @throws OmaiError with code `value` for fewer than three points, three points without a penalty, x not strictly increasing, a weight that is not finite and
 *   positive, or a penalty that is negative or not a number.
 * @throws OmaiError with code `shape` when y or the weights are not `[n]`.
 * @concept smoothing-splines
 * @example
 * ```ts
 * import { makeSmoothingSpline } from 'omai-engine/numerics/interpolate'
 * import { item } from 'omai-engine/tensor'
 * // A straight line is never penalised.
 * Math.abs(item(makeSmoothingSpline([0, 1, 2, 3, 4, 5], [1, 3, 5, 7, 9, 11], { lam: 10 }).spline.evaluate(2.5)) - 6) < 1e-10 // => true
 * ```
 */
export function makeSmoothingSpline(
  x: TensorLike,
  y: TensorLike,
  options: { readonly w?: TensorLike; readonly lam?: number } = {},
): SmoothingSpline {
  const xs = toFlat(concreteOrThrow(promoteFloat(x)[0] as Tensor, 'makeSmoothingSpline'))
  const [yv] = promoteFloat(y) as [Value]
  const n = xs.length
  if (n < 3) throw new OmaiError('value', 'makeSmoothingSpline: at least three points are needed')
  if (yv.shape.length !== 1 || yv.shape[0] !== n) throw new OmaiError('shape', 'makeSmoothingSpline: y must be [n]')
  const w = options.w === undefined ? toFlat(ones([n])) : toVector(options.w, 'makeSmoothingSpline')
  if (w.length !== n) throw new OmaiError('shape', 'makeSmoothingSpline: the weights must be [n]')
  if (xs.some((v, i) => i > 0 && !(v > (xs[i - 1] ?? 0))))
    throw new OmaiError('value', 'makeSmoothingSpline: x must be strictly increasing')
  assertPositiveWeights(w, 'makeSmoothingSpline')
  if (options.lam !== undefined && !(options.lam >= 0))
    throw new OmaiError('value', 'makeSmoothingSpline: lam must be zero or more')
  if (n === 3 && options.lam === undefined)
    throw new OmaiError(
      'value',
      'makeSmoothingSpline: with three points the GCV score is the same for every penalty, so give lam',
    )
  const system = reinschSystem(xs, w)
  const qty = reinschQt(system, toFlat(primalOf(yv)))
  const score = (lam: number): { gcv: number; df: number } => {
    const { rss, trace, deficit } = reinschScore(system, lam, qty)
    return { gcv: rss / n / (deficit / n) ** 2, df: trace }
  }
  let lam = options.lam
  if (lam === undefined) {
    // Golden-section search on log10 lam over a range scaled to the data spacing.
    const scale = Math.log10(((xs[n - 1] ?? 0) - (xs[0] ?? 0)) ** 3 / n)
    let a = scale - 12
    let b = scale + 6
    const phi = (Math.sqrt(5) - 1) / 2
    let c = b - phi * (b - a)
    let d = a + phi * (b - a)
    let fc = score(10 ** c).gcv
    let fd = score(10 ** d).gcv
    for (let it = 0; it < 80 && b - a > 1e-6; it++) {
      if (fc < fd) {
        b = d
        d = c
        fd = fc
        c = b - phi * (b - a)
        fc = score(10 ** c).gcv
      } else {
        a = c
        c = d
        fc = fd
        d = a + phi * (b - a)
        fd = score(10 ** d).gcv
      }
    }
    lam = 10 ** ((a + b) / 2)
  }
  const chosen = lam
  const { gcv, df } = score(chosen)
  const influence = (at: number): number[] =>
    toFlat(
      grad((values: Value) => sum(cubicSpline(xs, reinschFitted(system, chosen, values), 'natural').evaluate(at)))(
        zeros([n]),
      ) as Tensor,
    )
  return {
    spline: cubicSpline(xs, reinschFitted(system, chosen, yv), 'natural'),
    lam: chosen,
    gcv,
    degreesOfFreedom: df,
    influence,
  }
}

/** Result of {@link univariateSpline}. */
export interface UnivariateSplineResult {
  readonly spline: BSpline
  /** The weighted residual sum of squares. */
  readonly residual: number
  /** The interior knots chosen. */
  readonly interiorKnots: readonly number[]
}

/** The paths the smoothing-spline algorithm logs, as a type. */
export type SplinePath = 'spline/knots' | 'spline/residual' | 'spline/split'

/** What the knot-insertion smoothing spline logs: the interior knots, the residual and the knot just inserted. */
export const splineContract: Contract<unknown, SplinePath> = defineContract({
  'spline/knots': tensor({ role: 'state', shape: ['knots'], description: 'the interior knots, increasing' }),
  'spline/residual': scalar({
    description: 'the weighted residual sum of squares',
    quantity: 'objective',
    direction: 'lower',
  }),
  'spline/split': scalar({ description: 'the knot inserted at this step' }),
})

/** Options of {@link univariateSplineAlgorithm} and {@link univariateSpline}. */
export interface UnivariateSplineOptions {
  /** The degree (default 3). */
  readonly k?: number
  /** The smoothing factor: stop once the weighted residual sum of squares is at most s (default m, the number of points). */
  readonly s?: number
  /** Weights `[m]` (default ones): a vector (a tensor, a typed array or an array). */
  readonly w?: TensorLike
}

/**
 * The state of {@link univariateSplineAlgorithm}: the interior knots, the squared weighted residuals of the
 * least-squares spline on them and their sum.
 */
export interface UnivariateSplineState {
  readonly interior: number[]
  readonly residuals: number[]
  /** The weighted residual sum of squares. */
  readonly total: number
  /** True when no span could be split. */
  readonly stalled: boolean
  /** True once the knots were replaced by the interpolating (not-a-knot) knots. */
  readonly interpolated: boolean
}

/** What {@link univariateSplineAlgorithm} writes. */
export interface UnivariateSplineChannels {
  readonly 'spline/residual': RealSteps
  readonly 'spline/split': RealSteps
  readonly 'spline/knots': TensorSteps<'float64'>
}

/**
 * The channels of {@link univariateSplineAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { univariateSplineChannels } from 'omai-engine/numerics/interpolate'
 * Object.keys(univariateSplineChannels) // => ['spline/residual', 'spline/split', 'spline/knots']
 * ```
 */
export const univariateSplineChannels: ChannelTable<UnivariateSplineChannels> = {
  'spline/residual': stepChannels.real(splineContract['spline/residual'].description, 'lower'),
  'spline/split': stepChannels.real(splineContract['spline/split'].description),
  'spline/knots': stepChannels.float64(splineContract['spline/knots'].description, 'knots'),
}

/**
 * The knot-insertion smoothing spline of FITPACK's curfit as a stepped algorithm: it starts from the least-squares
 * polynomial (no interior knots), and each step inserts a knot at the middle data point of the span with the largest
 * residual and refits, until the weighted residual sum of squares is at most the smoothing factor s. With s = 0 the last
 * step puts the knots at the data (not-a-knot interpolation). It logs the knots, the residual and the knot inserted, and
 * is done (`converged`) when the residual is at most s (or no more knots can be added). The state serialises; {@link univariateSpline}
 * builds the spline on the final knots.
 *
 * @param x - Points `[m]`, increasing.
 * @param y - Values `[m]`.
 * @param options - Degree k (default 3), smoothing factor s (default m), weights.
 * @returns The algorithm.
 * @throws OmaiError with code `value` unless there are more than k points.
 * @index algorithm FITPACK smoothing spline by knot insertion.
 * @example
 * ```ts
 * import { univariateSplineAlgorithm } from 'omai-engine/numerics/interpolate'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const xs = Array.from({ length: 30 }, (_, i) => i / 5)
 * const run = runAlgorithm(univariateSplineAlgorithm(xs, xs.map(Math.sin), { s: 1e-4 }), { maxSteps: 40 })
 * [run.status, run.state.total <= 1e-4] // => ['converged', true]
 * ```
 */
export function univariateSplineAlgorithm(
  x: TensorLike,
  y: TensorLike,
  options: UnivariateSplineOptions = {},
): Algorithm<UnivariateSplineState, SplinePath> {
  const xs = toFlat(concreteOrThrow(promoteFloat(x)[0] as Tensor, 'univariateSpline'))
  const [yv] = promoteFloat(y) as [Value]
  const m = xs.length
  const k = options.k ?? 3
  const s = options.s ?? m
  const w = options.w === undefined ? new Array<number>(m).fill(1) : toVector(options.w, 'univariateSpline')
  if (m <= k) throw new OmaiError('value', `univariateSpline: degree ${k} needs more than ${k} points`)
  const yp = toFlat(primalOf(yv))
  const maxInterior = m - k - 1
  const fit = (interior: readonly number[]): { spline: BSpline; residuals: number[] } =>
    fitSpline(xs, yv, yp, w, k, interior)
  const sum = (r: readonly number[]): number => r.reduce((p, q) => p + q, 0)
  const wantsMore = (st: UnivariateSplineState): boolean =>
    !st.stalled && st.total > s && (st.interior.length < maxInterior || (s === 0 && !st.interpolated))
  return {
    name: 'numerics/univariate-spline',
    config: { m, k, s },
    schema: withContract(channels({}), splineContract),
    init: () => {
      const residuals = fit([]).residuals
      return { interior: [], residuals, total: sum(residuals), stalled: false, interpolated: false }
    },
    step: (st, ctx) => {
      if (st.interior.length >= maxInterior) {
        // Interpolation: the not-a-knot knots at the data.
        const interior = xs.slice(Math.floor((k + 1) / 2), m - Math.floor((k + 1) / 2))
        const residuals = fit(interior).residuals
        ctx.log('spline/knots', interior)
        ctx.log('spline/residual', sum(residuals))
        return { interior, residuals, total: sum(residuals), stalled: false, interpolated: true }
      }
      // The span between consecutive knots with the largest residual sum, split at its middle data point.
      const all = [xs[0] ?? 0, ...st.interior, xs[m - 1] ?? 0]
      let best = -1
      let bestSum = -1
      let split = Number.NaN
      for (let j = 0; j + 1 < all.length; j++) {
        const inside = xs.map((v, i) => ({ v, i })).filter(({ v }) => v > (all[j] ?? 0) && v < (all[j + 1] ?? 0))
        if (inside.length === 0) continue
        const sumHere = inside.reduce((acc, { i }) => acc + (st.residuals[i] ?? 0), 0)
        if (sumHere > bestSum) {
          bestSum = sumHere
          best = j
          split = inside[Math.floor(inside.length / 2)]?.v ?? Number.NaN
        }
      }
      if (best < 0 || Number.isNaN(split)) return { ...st, stalled: true }
      const interior = [...st.interior, split].sort((p, q) => p - q)
      const residuals = fit(interior).residuals
      ctx.log('spline/split', split)
      ctx.log('spline/knots', interior)
      ctx.log('spline/residual', sum(residuals))
      return { interior, residuals, total: sum(residuals), stalled: false, interpolated: false }
    },
    done: (st) => {
      if (!Number.isFinite(st.total)) return 'diverged'
      return wantsMore(st) ? undefined : st.total <= s ? 'converged' : 'completed'
    },
    reason: (st, _t, status) => {
      if (status === 'diverged') return 'the residual sum of squares is not finite'
      return status === 'completed' && !wantsMore(st)
        ? `no knot is left to insert with the residual above ${s}`
        : undefined
    },
    serialise: (st) => ({
      interior: st.interior,
      residuals: numbersToJson(st.residuals),
      total: numberToJson(st.total),
      stalled: st.stalled,
      interpolated: st.interpolated,
    }),
    deserialise: (j) => {
      const o = j as unknown as Record<string, Json>
      return {
        interior: numbersFromJson(o['interior']),
        residuals: numbersFromJson(o['residuals']),
        total: numberFromJson(o['total']),
        stalled: o['stalled'] as boolean,
        interpolated: o['interpolated'] as boolean,
      }
    },
  }
}

/** The least-squares spline on the given interior knots and its squared weighted residuals. */
function fitSpline(
  xs: readonly number[],
  yv: Value,
  yp: readonly number[],
  w: readonly number[],
  k: number,
  interior: readonly number[],
): { spline: BSpline; residuals: number[] } {
  const lo = xs[0] ?? 0
  const hi = xs[xs.length - 1] ?? 0
  const t = [...new Array<number>(k + 1).fill(lo), ...interior, ...new Array<number>(k + 1).fill(hi)]
  const spline = makeLsqSpline(xs, yv, t, k, w)
  const values = toFlat(primalOf(spline.evaluate(xs)))
  return { spline, residuals: values.map((v, i) => ((w[i] ?? 1) * ((yp[i] ?? 0) - v)) ** 2) }
}

/**
 * A smoothing spline with automatic knots in the manner of FITPACK's curfit (scipy.interpolate.UnivariateSpline): start
 * from the least-squares polynomial (no interior knots) and insert a knot in the span with the largest residual until
 * the weighted residual sum of squares, sum (w_i (y_i - s(x_i)))^2, is at most the smoothing factor s. FITPACK then
 * also tunes a smoothing parameter on the final knots; this keeps the least-squares fit on them. s = 0 interpolates
 * (knots at the data, not-a-knot). {@link univariateSplineAlgorithm} run to the end.
 *
 * @param x - Points `[m]`, increasing.
 * @param y - Values `[m]`.
 * @param options - Degree k (default 3), smoothing factor s (default m, as FITPACK with unit weights), weights.
 *   With `tracer` and `policy` (or a `parent` run) the run is recorded.
 * @returns The spline, its residual and knots.
 * @example
 * ```ts
 * import { univariateSpline } from 'omai-engine/numerics/interpolate'
 * const xs = Array.from({ length: 30 }, (_, i) => i / 5)
 * univariateSpline(xs, xs.map(Math.sin), { s: 1e-4 }).residual <= 1e-4 // => true
 * ```
 */
export function univariateSpline(
  x: TensorLike,
  y: TensorLike,
  options: UnivariateSplineOptions & TraceOptions = {},
): UnivariateSplineResult {
  const xs = toFlat(concreteOrThrow(promoteFloat(x)[0] as Tensor, 'univariateSpline'))
  const [yv] = promoteFloat(y) as [Value]
  const k = options.k ?? 3
  const w = options.w === undefined ? new Array<number>(xs.length).fill(1) : toVector(options.w, 'univariateSpline')
  const run = runAlgorithm(univariateSplineAlgorithm(x, y, options), {
    ...tracingOf(options),
    maxSteps: Number.MAX_SAFE_INTEGER,
  })
  const { spline } = fitSpline(xs, yv, toFlat(primalOf(yv)), w, k, run.state.interior)
  return { spline, residual: run.state.total, interiorKnots: run.state.interior }
}
