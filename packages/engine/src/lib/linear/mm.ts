/**
 * High-breakdown regression with a smooth objective: the S estimator, which minimises an M-scale of the residuals, and the
 * MM estimator, which takes the S estimate's scale and coefficients as the start of a redescending M-estimate with a
 * tuning constant chosen for a given efficiency at the normal model (Yohai 1987). The S estimate resists nearly half the
 * rows being wild (breakdown 0.5 at the default) and the MM step buys back the efficiency: 95% of least squares' at
 * normal errors, with the same breakdown. The search is Salibian-Barrera and Yohai's fast S: many random elemental fits,
 * a couple of reweighted-least-squares steps each, the best few refined to convergence. `mScale` is the scale on its
 * own, `biweightConstant` and `biweightEfficiencyConstant` give the two tuning constants in closed form.
 */

import { OmaiError } from '../base/index.ts'
import { observable, type RegressorAnswers } from '../learn/index.ts'
import { ndtr } from '../numerics/special/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import { median } from '../stats/index.ts'
import { asTensor, item, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { affineChain } from './_chains.ts'
import { elementalRows, fitOnRows, residualsOf } from './_high-breakdown.ts'
import { type AffineVerbs, affineVerbs } from './_verbs.ts'
import {
  LINEAR_PREDICT,
  type LinearEstimator,
  type LinearPredictChannels,
  MM_FIT,
  type MmFitChannels,
  S_FIT,
  type SFitChannels,
} from './channels.ts'
import { type Design, designOf } from './design.ts'
import { type RobustLinearState, robustLinearAlgorithm, robustWeight } from './robust-m.ts'
import { leastSquaresSolve } from './solvers.ts'

const SQRT_2PI = Math.sqrt(2 * Math.PI)

/** E[Z^(2j); |Z| <= c] of a standard normal, for j = 0 to `count` (by the recurrence of the truncated moments). */
function truncatedMoments(c: number, count: number): number[] {
  const density = Math.exp(-0.5 * c * c) / SQRT_2PI
  const moments = [2 * item(ndtr(c)) - 1]
  for (let j = 1; j <= count; j++) {
    const k = 2 * j
    moments.push((k - 1) * (moments[j - 1] as number) - 2 * c ** (k - 1) * density)
  }
  return moments
}

/**
 * Tukey's biweight loss scaled to rise from 0 to 1: `1 - (1 - (u / c)^2)^3` inside `|u| <= c` and 1 beyond, the bounded
 * loss whose mean defines the M-scale.
 *
 * @param u - A residual over a scale.
 * @param c - The cut-off (see {@link biweightConstant}).
 * @returns The loss in [0, 1].
 * @index function Tukey biweight loss scaled from 0 to 1.
 * @example
 * ```ts
 * import { biweightRho } from 'omai-engine/linear'
 * [biweightRho(0, 1.5), biweightRho(1.5, 1.5), biweightRho(9, 1.5)] // => [0, 1, 1]
 * ```
 */
export function biweightRho(u: number, c: number): number {
  const a = Math.abs(u) / c
  if (a >= 1) return 1
  const t = 1 - a * a
  return 1 - t * t * t
}

/**
 * The cut-off `c0` of the biweight loss for which the M-scale, the solution of `mean rho(r / s) = breakdown`, is
 * consistent for the standard deviation of normal errors: `E rho(Z / c0) = breakdown`, solved exactly from the moments of
 * the truncated normal. A breakdown of 0.5 gives 1.5476, as in the literature.
 *
 * @param breakdown - The breakdown point of the S estimate, in (0, 0.5].
 * @returns The cut-off.
 * @throws OmaiError with code `value` for a breakdown outside (0, 0.5].
 * @index function Biweight cut-off matching an M-scale breakdown point.
 * @example
 * ```ts
 * import { biweightConstant } from 'omai-engine/linear'
 * biweightConstant(0.5).toFixed(4) // => '1.5476'
 * ```
 */
export function biweightConstant(breakdown = 0.5): number {
  if (!(breakdown > 0 && breakdown <= 0.5))
    throw new OmaiError('value', `biweightConstant: breakdown must be in (0, 0.5], got ${breakdown}`)
  const expected = (c: number): number => {
    const m = truncatedMoments(c, 3)
    return (
      (3 * (m[1] as number)) / c ** 2 -
      (3 * (m[2] as number)) / c ** 4 +
      (m[3] as number) / c ** 6 +
      1 -
      (m[0] as number)
    )
  }
  let lo = 0.3
  let hi = 40
  for (let i = 0; i < 200 && hi - lo > 1e-14 * hi; i++) {
    const mid = (lo + hi) / 2
    if (expected(mid) > breakdown) lo = mid
    else hi = mid
  }
  return (lo + hi) / 2
}

/**
 * The asymptotic efficiency of the biweight M-estimate of location (and of regression) at normal errors relative to the
 * mean, `(E psi')^2 / E psi^2` with `psi(u) = u (1 - (u / c)^2)^2`, in closed form from the truncated moments.
 *
 * @param c - The tuning constant.
 * @returns The efficiency in (0, 1).
 * @index function Asymptotic efficiency of the biweight M-estimator.
 * @example
 * ```ts
 * import { biweightEfficiency } from 'omai-engine/linear'
 * biweightEfficiency(4.685).toFixed(3) // => '0.950'
 * ```
 */
export function biweightEfficiency(c: number): number {
  const m = truncatedMoments(c, 5)
  const derivative = (m[0] as number) - (6 * (m[1] as number)) / c ** 2 + (5 * (m[2] as number)) / c ** 4
  const square =
    (m[1] as number) -
    (4 * (m[2] as number)) / c ** 2 +
    (6 * (m[3] as number)) / c ** 4 -
    (4 * (m[4] as number)) / c ** 6 +
    (m[5] as number) / c ** 8
  return derivative ** 2 / square
}

/**
 * The tuning constant of the biweight M-estimate that gives a stated efficiency at the normal model (0.95 gives 4.685,
 * the usual default), by bisection on {@link biweightEfficiency}, which rises with the constant.
 *
 * @param efficiency - The efficiency, between 0.5 and 0.999.
 * @returns The constant.
 * @throws OmaiError with code `value` for an efficiency outside (0.5, 0.999).
 * @index function Biweight tuning constant for a stated efficiency.
 * @example
 * ```ts
 * import { biweightEfficiencyConstant } from 'omai-engine/linear'
 * biweightEfficiencyConstant(0.95).toFixed(3) // => '4.685'
 * ```
 */
export function biweightEfficiencyConstant(efficiency = 0.95): number {
  if (!(efficiency > 0.5 && efficiency < 0.999))
    throw new OmaiError('value', `biweightEfficiencyConstant: efficiency must be in (0.5, 0.999), got ${efficiency}`)
  let lo = 0.8
  let hi = 30
  for (let i = 0; i < 200 && hi - lo > 1e-14 * hi; i++) {
    const mid = (lo + hi) / 2
    if (biweightEfficiency(mid) < efficiency) lo = mid
    else hi = mid
  }
  return (lo + hi) / 2
}

const MAD_CONSISTENCY = 0.6744897501960817

/**
 * The M-scale of a raw buffer of residuals by the fixed-point iteration `s <- s sqrt(mean rho(r / s) / breakdown)`, which
 * moves monotonically to the root; 0 when no more than a share `breakdown` of the residuals is non-zero (the fit is exact
 * for the rest). A hot loop over raw buffers: it runs for every candidate of the search at every step.
 */
function mScaleOf(r: ArrayLike<number>, c: number, breakdown: number, tol = 1e-10, maxIter = 200): number {
  const n = r.length
  let nonzero = 0
  for (let i = 0; i < n; i++) if (r[i] !== 0) nonzero++
  if (nonzero / n <= breakdown) return 0
  const magnitude = Float64Array.from({ length: n }, (_, i) => Math.abs(r[i] ?? 0))
  let s = median(magnitude) / MAD_CONSISTENCY
  if (!(s > 0)) s = magnitude.reduce((a, v) => a + v, 0) / n
  for (let it = 0; it < maxIter; it++) {
    let sum = 0
    for (let i = 0; i < n; i++) sum += biweightRho((r[i] ?? 0) / s, c)
    const next = s * Math.sqrt(sum / n / breakdown)
    if (!(next > 0) || !Number.isFinite(next)) return next
    const settled = Math.abs(next - s) <= tol * s
    s = next
    if (settled) break
  }
  return s
}

/** Options of {@link mScale}. */
export interface MScaleOptions {
  /** The target mean loss, which is also the breakdown point of an S estimate (default 0.5). */
  readonly breakdown?: number
  /** The cut-off of the loss (default {@link biweightConstant} of the breakdown, which makes the scale consistent). */
  readonly c?: number
  /** Relative change at which the iteration stops (default 1e-10). */
  readonly tol?: number
  readonly maxIter?: number
}

/**
 * The M-scale of residuals: the `s` with `mean rho(r / s) = breakdown` for the bounded biweight loss, so that at most a
 * share `breakdown` of wild residuals cannot move it far. It is equivariant (`mScale(a r) = a mScale(r)`) and, at the
 * default constants, consistent for the standard deviation of normal errors.
 *
 * @param residuals - The residuals.
 * @param options - `breakdown`, `c`, `tol` and `maxIter`.
 * @returns The scale (0 when the residuals are zero in all but a share `breakdown` of places).
 * @throws OmaiError with code `value` for no residuals or a breakdown outside (0, 0.5].
 * @index function M-scale of residuals with Tukey's biweight, breakdown up to 0.5.
 * @example
 * ```ts
 * import { mScale } from 'omai-engine/linear'
 * mScale([1, -1, 1, -1, 1, -1, 1, -1]).toFixed(4) // => '1.4226'
 * mScale([1, -1, 1, -1, 1, -1, 1, -1, 500, -500, 500]) < 3 // => true
 * ```
 */
export function mScale(residuals: TensorLike, options: MScaleOptions = {}): number {
  const r = Float64Array.from(toFlat(asTensor(residuals)))
  if (r.length === 0) throw new OmaiError('value', 'mScale: needs at least one residual')
  const breakdown = options.breakdown ?? 0.5
  const c = options.c ?? biweightConstant(breakdown)
  return mScaleOf(r, c, breakdown, options.tol, options.maxIter)
}

/** Options of {@link sAlgorithm}. */
export interface SOptions {
  /** The breakdown point of the estimate, in (0, 0.5] (default 0.5). */
  readonly breakdown?: number
  /** Random elemental starts (default 500). */
  readonly starts?: number
  /** Reweighted-least-squares steps every start gets before the best few are kept (default 2). */
  readonly initialSteps?: number
  /** Starts kept after those steps (default 10). */
  readonly keep?: number
  /** Further steps allowed for the kept starts (default 50). */
  readonly cSteps?: number
  /** A start settles when a step lowers its scale by less than this share (default 1e-8). */
  readonly tol?: number
  readonly fitIntercept?: boolean
}

/** One fit of the search: its coefficients and the M-scale of its residuals. */
export type SCandidate = {
  readonly coef: number[]
  readonly intercept: number
  /** The M-scale of the residuals, the objective of the S estimate. */
  readonly scale: number
  /** True once a step no longer lowered the scale. */
  readonly settled: boolean
}

/** The state of {@link sAlgorithm}: the live candidates and the best of them. */
export type SState = {
  readonly candidates: SCandidate[]
  /** The index in `candidates` of the one with the smallest scale. */
  readonly best: number
  readonly iterations: number
}

/** The biweight weights of a fit's rows at its scale (1 for a zero scale where the residual is zero, else 0). */
function biweightWeights(r: Float64Array, scale: number, c: number): Float64Array {
  return Float64Array.from(r, (v) => (scale > 0 ? robustWeight('tukey', v / scale, c) : v === 0 ? 1 : 0))
}

/** What {@link sAlgorithm} writes. */
export interface SChannels {
  readonly scale: RealSteps
  readonly active: CountSteps
  readonly coefficients: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of {@link sAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { sChannels } from 'omai-engine/linear'
 * Object.keys(sChannels) // => ['scale', 'active', 'coefficients', 'weights']
 * ```
 */
export const sChannels: ChannelTable<SChannels> = {
  scale: stepChannels.real('the M-scale of the residuals of the best fit', 'lower'),
  active: stepChannels.integer('candidates still improving'),
  coefficients: stepChannels.float64('the slopes of the best fit', 'coefficients'),
  weights: stepChannels.float64('the biweight weight of each row at the best fit', 'weights'),
}

/**
 * The S estimator by the fast-S search of Salibian-Barrera and Yohai (2006) as a traced algorithm: the state starts with
 * elemental fits (a random subset of as many rows as there are coefficients each, fitted exactly, scored by the M-scale of
 * their residuals); each step applies one reweighted-least-squares step (weights from the biweight at the current scale,
 * which never raises the scale) to every candidate that is still improving, and after the first `initialSteps` only the
 * best `keep` go on. It logs the best `scale`, how many candidates are still `active`, and the tensors `coefficients` and
 * `weights` (the biweight weight of each row at the best fit). Sample weights are ignored.
 *
 * @param design - Features and targets.
 * @param options - The breakdown, the number of starts, the step counts, the tolerance and the intercept.
 * @param key - Randomness for the elemental starts.
 * @returns The algorithm.
 * @throws OmaiError `value` for a breakdown outside (0, 0.5] or fewer rows than coefficients.
 * @reference M. Salibian-Barrera and V. Yohai, A fast algorithm for S-regression estimates, Journal of Computational
 * and Graphical Statistics 15 (2006); P. Rousseeuw and V. Yohai, Robust regression by means of S-estimators (1984).
 * @example
 * ```ts
 * import { designOf, sAlgorithm } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const design = designOf({ x, y: [0, 2, 4, 6, 8, 10, 70, 80] }, 'demo')
 * const s = runAlgorithm(sAlgorithm(design, { starts: 30 }, key(0)), { maxSteps: 80 }).state
 * s.candidates[s.best]?.coef.map(Math.round) // => [2]
 * ```
 */
export function sAlgorithm(
  design: Design,
  options: SOptions = {},
  key: Key = makeKey(0),
): Algorithm<SState, keyof SChannels> {
  const fitIntercept = options.fitIntercept ?? true
  const breakdown = options.breakdown ?? 0.5
  const starts = options.starts ?? 500
  const initialSteps = options.initialSteps ?? 2
  const keep = options.keep ?? 10
  const cSteps = options.cSteps ?? 50
  const tol = options.tol ?? 1e-8
  const { n, d } = design.x
  const p = d + (fitIntercept ? 1 : 0)
  const c = biweightConstant(breakdown)
  if (n < p) throw new OmaiError('value', `sAlgorithm: ${n} rows cannot fit ${p} coefficients`)
  if (!(starts >= 1)) throw new OmaiError('value', 'sAlgorithm: starts must be at least 1')
  const scoreOf = (fit: { readonly coef: number[]; readonly intercept: number }): SCandidate => {
    const scale = mScaleOf(residualsOf(design, fit.coef, fit.intercept), c, breakdown)
    return { ...fit, scale: Number.isFinite(scale) ? scale : Number.POSITIVE_INFINITY, settled: false }
  }
  const improve = (cand: SCandidate): SCandidate => {
    if (cand.settled) return cand
    if (cand.scale === 0 || !Number.isFinite(cand.scale)) return { ...cand, settled: true }
    const w = biweightWeights(residualsOf(design, cand.coef, cand.intercept), cand.scale, c)
    if (w.reduce((a, v) => a + (v > 0 ? 1 : 0), 0) < p) return { ...cand, settled: true }
    const fit = leastSquaresSolve({ ...design, w }, 0, fitIntercept, 'cholesky')
    const next = scoreOf({ coef: Array.from(fit.coef), intercept: fit.intercept })
    // The step cannot raise the scale in exact arithmetic; if rounding says it did, keep the old fit.
    if (!(next.scale < cand.scale)) return { ...cand, settled: true }
    return { ...next, settled: cand.scale - next.scale <= tol * cand.scale }
  }
  const bestOf = (cs: readonly SCandidate[]): number =>
    cs.reduce((b, cand, i) => (cand.scale < (cs[b]?.scale ?? Number.POSITIVE_INFINITY) ? i : b), 0)
  return {
    name: 's-estimator',
    config: { breakdown, starts, initialSteps, keep, cSteps, tol, fitIntercept },
    schema: channels({
      metrics: {
        scale: {
          description: sChannels.scale.description,
          direction: 'lower',
          quantity: 'objective',
        },
        active: { description: sChannels.active.description },
      },
      tensors: {
        coefficients: { role: 'param', description: sChannels.coefficients.description, shape: [d] },
        weights: { role: 'output', description: sChannels.weights.description, shape: [n] },
      },
    }),
    init: () => {
      const candidates = Array.from({ length: starts }, (_, i) =>
        scoreOf(fitOnRows(design, elementalRows(key, i, n, p), fitIntercept, 'svd')),
      )
      return { candidates, best: bestOf(candidates), iterations: 0 }
    },
    step: (s) => {
      const base =
        s.iterations === initialSteps
          ? [...s.candidates].sort((a, b) => a.scale - b.scale).slice(0, keep)
          : s.candidates
      const candidates = base.map(improve)
      return { candidates, best: bestOf(candidates), iterations: s.iterations + 1 }
    },
    done: (s) =>
      s.iterations >= initialSteps &&
      (s.iterations >= initialSteps + cSteps || s.candidates.every((cand) => cand.settled))
        ? (divergedIfNotFinite(s.candidates[s.best]?.scale ?? Number.NaN) ?? 'converged')
        : undefined,
    reason: (s, _t, status) => {
      if (status !== 'converged') return undefined
      return s.candidates.every((cand) => cand.settled)
        ? 'every candidate kept is settled: a concentration step no longer lowers its scale'
        : `the ${cSteps} concentration steps are done`
    },
    observe: (s): ObservationOf<SChannels> => {
      const best = s.candidates[s.best] as SCandidate
      const w = biweightWeights(residualsOf(design, best.coef, best.intercept), best.scale, c)
      return {
        metrics: { scale: best.scale, active: s.candidates.filter((cand) => !cand.settled).length },
        tensors: {
          coefficients: { role: 'param', value: best.coef, shape: [d] },
          weights: { role: 'output', value: Array.from(w), shape: [n] },
        },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SState,
  }
}

/** The hyperparameters of {@link sEstimator}. */
export interface SHyper {
  readonly breakdown: number
  readonly starts: number
  readonly initialSteps: number
  readonly keep: number
  readonly cSteps: number
  readonly tol: number
  readonly fitIntercept: boolean
}

/** The fitted parameters of {@link sEstimator}. */
export type SParams = {
  readonly coef: number[]
  readonly intercept: number
  /** The M-scale of the residuals: a robust estimate of the standard deviation of the errors. */
  readonly scale: number
  /** The biweight weight of each training row (0 for the rows the fit rejects). */
  readonly weights: number[]
  /** The cut-off of the biweight loss that makes the scale consistent at normal errors. */
  readonly constant: number
  readonly iterations: number
}

const S_DEFAULTS: SHyper = {
  breakdown: 0.5,
  starts: 500,
  initialSteps: 2,
  keep: 10,
  cSteps: 50,
  tol: 1e-8,
  fitIntercept: true,
}

/**
 * The S estimator of regression: the line whose residuals have the smallest M-scale, with the breakdown point of your
 * choosing up to 0.5 (a share of wild rows that cannot move it). Smoother than least median of squares and more
 * efficient than least trimmed squares (about 28% at the maximal breakdown, which is why `mmEstimator` follows it with an
 * M-step); the scale it returns is the robust standard deviation of the errors. The search takes a `key`; a session adds a
 * reweighted-least-squares step per iteration (`solver/scale`, `solver/active`, `solver/coefficients`, `solver/weights`).
 *
 * @param hyper - `breakdown`, `starts`, `initialSteps`, `keep`, `cSteps`, `tol` and `fitIntercept`.
 * @returns The estimator.
 * @index estimator S estimator of regression: minimum M-scale, breakdown up to 0.5, fast-S search.
 * @example
 * ```ts
 * import { sEstimator } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const f = sEstimator({ starts: 30 }).fit({ x, y: [0, 2, 4, 6, 8, 10, 70, 80] }, { key: key(0) })
 * f.params.coef.map(Math.round) // => [2]
 * ```
 */
export function sEstimator(
  hyper: Partial<SHyper> = {},
): LinearEstimator<SHyper, SState, SParams, AffineVerbs, SFitChannels> {
  return observable<SHyper, SState, SParams, AffineVerbs, never, RegressorAnswers, SFitChannels, LinearPredictChannels>(
    {
      name: 's-estimator',
      kind: 'regressor',
      defaults: S_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          breakdown: real(0.05, 0.5, { default: h.breakdown }),
          starts: int(1, Math.max(5000, h.starts), { default: h.starts, label: 'random starts' }),
        }),
      algorithm: (data, h, key) => sAlgorithm(designOf(data, 'sEstimator'), h, key),
      maxSteps: (h) => h.initialSteps + h.cSteps + 1,
      params: (s, data, h) => {
        const design = designOf(data, 'sEstimator')
        const best = s.candidates[s.best] as SCandidate
        const constant = biweightConstant(h.breakdown)
        return {
          coef: best.coef,
          intercept: best.intercept,
          scale: best.scale,
          weights: Array.from(biweightWeights(residualsOf(design, best.coef, best.intercept), best.scale, constant)),
          constant,
          iterations: s.iterations,
        }
      },
      channels: { fit: S_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'sEstimator'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...S_DEFAULTS, ...hyper },
  )
}

/** Options of {@link mmAlgorithm}: those of {@link sAlgorithm} and the efficiency of the M-step. */
export interface MmOptions extends SOptions {
  /** The efficiency of the M-step at normal errors (default 0.95, a biweight constant of 4.685). */
  readonly efficiency?: number
  /** The biweight constant of the M-step, overriding `efficiency`. */
  readonly c?: number
  /** The M-step stops when no coefficient moves by more than this, relative to 1 + the largest (default 1e-8). */
  readonly mTol?: number
}

/** The state of {@link mmAlgorithm}: the S search, and once it is done the M-step from its best fit. */
export type MmState = {
  readonly s: SState
  readonly m?: RobustLinearState
}

/** What {@link mmAlgorithm} writes. */
export interface MmChannels {
  readonly scale: RealSteps
  readonly objective: RealSteps
  readonly active: RealSteps
  readonly change: RealSteps
  readonly rejected: CountSteps
  readonly coefficients: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of {@link mmAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { mmChannels } from 'omai-engine/linear'
 * Object.keys(mmChannels).length // => 7
 * ```
 */
export const mmChannels: ChannelTable<MmChannels> = {
  scale: stepChannels.real('the S scale of the residuals, held fixed in the M-step', 'lower'),
  objective: stepChannels.real(
    'the mean biweight loss of the residuals at the S scale, which the M-step lowers',
    'lower',
  ),
  active: stepChannels.real('S candidates still improving'),
  change: stepChannels.real('the largest coefficient change of the last M-step', 'lower'),
  rejected: stepChannels.integer('rows with weight zero in the M-step'),
  coefficients: stepChannels.float64('the slopes of the current fit', 'coefficients'),
  weights: stepChannels.float64('the weight of each row at the current fit', 'weights'),
}

/**
 * The MM estimator as a traced algorithm: the S search runs first (its steps are this algorithm's first steps), and when it
 * finishes the best S fit becomes the start of a reweighted-least-squares M-estimate with the biweight, its scale held at
 * the S scale (so the M-step cannot make the scale breakdown worse, and a redescending loss started at a robust fit
 * keeps the robust solution). It logs the S `scale`, the S candidates still `active`, the M-step's `change` and the
 * number of rows `rejected` with weight 0, and the tensors `coefficients` and `weights` of the current fit.
 *
 * @param design - Features and targets.
 * @param options - Those of {@link sAlgorithm}, the `efficiency` (or the constant `c`) and the M-step's tolerance `mTol`.
 * @param key - Randomness for the elemental starts.
 * @returns The algorithm.
 * @throws OmaiError `value` for an efficiency outside (0.5, 0.999) and for those of {@link sAlgorithm}.
 * @reference V. Yohai, High breakdown-point and high efficiency robust estimates for regression, Annals of Statistics 15
 * (1987); M. Salibian-Barrera and V. Yohai (2006).
 * @index algorithm MM robust regression.
 * @example
 * ```ts
 * import { designOf, mmAlgorithm } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
 * const y = [0.1, 2.2, 3.9, 6.1, 8, 9.8, 12.1, 14, 70, 80]
 * const design = designOf({ x, y }, 'demo')
 * const s = runAlgorithm(mmAlgorithm(design, { starts: 30 }, key(0)), { maxSteps: 200 }).state
 * s.m?.coef.map(Math.round) // => [2]
 * ```
 */
export function mmAlgorithm(
  design: Design,
  options: MmOptions = {},
  key: Key = makeKey(0),
): Algorithm<MmState, keyof MmChannels> {
  const fitIntercept = options.fitIntercept ?? true
  const c = options.c ?? biweightEfficiencyConstant(options.efficiency ?? 0.95)
  const mTol = options.mTol ?? 1e-8
  const sAlg = sAlgorithm(design, options, key)
  const { n, d } = design.x
  const bestOf = (s: SState): SCandidate => s.candidates[s.best] as SCandidate
  /** What the M-step lowers: the weighted mean of the biweight loss of the residuals at the S scale. */
  const meanLoss = (m: RobustLinearState, scale: number): number => {
    const r = residualsOf(design, m.coef, m.intercept)
    let total = 0
    let weight = 0
    for (let i = 0; i < n; i++) {
      total += (design.w[i] ?? 0) * biweightRho((r[i] ?? 0) / scale, c)
      weight += design.w[i] ?? 0
    }
    return total / weight
  }
  /** The M-step from the best S fit: biweight IRLS with the scale fixed at the S scale; undefined for an exact fit. */
  const mOf = (s: SState): Algorithm<RobustLinearState> | undefined => {
    const best = bestOf(s)
    return best.scale > 0
      ? robustLinearAlgorithm(design, {
          norm: 'tukey',
          c,
          scale: 'fixed',
          scaleValue: best.scale,
          start: { coef: best.coef, intercept: best.intercept },
          fitIntercept,
          tol: mTol,
        })
      : undefined
  }
  const finite = (m: RobustLinearState): RobustLinearState => ({
    ...m,
    change: Number.isFinite(m.change) ? m.change : -1,
  })
  return {
    name: 'mm-estimator',
    config: { breakdown: options.breakdown ?? 0.5, starts: options.starts ?? 500, c, mTol, fitIntercept },
    schema: channels({
      metrics: {
        scale: { description: mmChannels.scale.description, direction: 'lower' },
        objective: {
          description: mmChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        active: { description: mmChannels.active.description },
        change: {
          description: mmChannels.change.description,
          direction: 'lower',
          quantity: 'change',
        },
        rejected: { description: mmChannels.rejected.description },
      },
      tensors: {
        coefficients: { role: 'param', description: mmChannels.coefficients.description, shape: [d] },
        weights: { role: 'output', description: mmChannels.weights.description, shape: [n] },
      },
    }),
    init: (k) => ({ s: sAlg.init(k) }),
    step: (state, ctx) => {
      if (state.m !== undefined)
        return { s: state.s, m: (mOf(state.s) as Algorithm<RobustLinearState>).step(state.m, ctx) }
      const s = sAlg.step(state.s, ctx)
      if (sAlg.done?.(s, ctx.t) === undefined) return { s }
      const m = mOf(s)
      return m === undefined ? { s } : { s, m: m.init(ctx.key) }
    },
    done: (state, t) => {
      if (state.m === undefined)
        return sAlg.done?.(state.s, t) !== undefined && bestOf(state.s).scale === 0 ? 'converged' : undefined
      return (mOf(state.s) as Algorithm<RobustLinearState>).done?.(state.m, t)
    },
    reason: (state, t, status) => {
      if (state.m === undefined)
        return status === 'converged' ? 'the S estimate has zero scale: it fits its rows exactly' : undefined
      return (mOf(state.s) as Algorithm<RobustLinearState>).reason?.(state.m, t, status)
    },
    observe: (state, t): ObservationOf<MmChannels> => {
      const best = bestOf(state.s)
      const sObserved = sAlg.observe?.(state.s, t)
      if (state.m === undefined)
        return {
          metrics: { scale: best.scale, active: sObserved?.metrics?.['active'] ?? 0, change: 0, rejected: 0 },
          tensors: sObserved?.tensors ?? {},
        }
      return {
        metrics: {
          scale: best.scale,
          objective: meanLoss(state.m, best.scale),
          active: 0,
          change: Number.isFinite(state.m.change) ? state.m.change : 0,
          rejected: state.m.weights.reduce((a, w) => a + (w === 0 ? 1 : 0), 0),
        },
        tensors: {
          coefficients: { role: 'param', value: state.m.coef, shape: [d] },
          weights: { role: 'output', value: Array.from(state.m.weights), shape: [n] },
        },
      }
    },
    serialise: (state) => stateToJson({ s: state.s, ...(state.m === undefined ? {} : { m: finite(state.m) }) }),
    deserialise: (j) => {
      const state = stateFromJson(j) as MmState
      return state.m === undefined || state.m.change >= 0
        ? state
        : { s: state.s, m: { ...state.m, change: Number.POSITIVE_INFINITY } }
    },
  }
}

/** The hyperparameters of {@link mmEstimator}. */
export interface MmHyper extends SHyper {
  /** The efficiency of the M-step at normal errors (default 0.95). */
  readonly efficiency: number
  /** The biweight constant of the M-step, overriding `efficiency`. */
  readonly c?: number
  readonly mTol: number
  /** The most M-steps (default 200). */
  readonly maxIter: number
}

/** The fitted parameters of {@link mmEstimator}. */
export type MmParams = {
  readonly coef: number[]
  readonly intercept: number
  /** The S scale of the start, which the M-step holds fixed: a robust estimate of the standard deviation of the errors. */
  readonly scale: number
  /** The biweight weight of each training row at the MM fit (0 for the rows it rejects). */
  readonly weights: number[]
  /** The S estimate the M-step started from. */
  readonly start: { readonly coef: number[]; readonly intercept: number; readonly scale: number }
  /** The biweight constant of the M-step. */
  readonly constant: number
  /** The S search's steps and the M-step's. */
  readonly iterations: number
  readonly converged: boolean
}

const MM_DEFAULTS: MmHyper = { ...S_DEFAULTS, efficiency: 0.95, mTol: 1e-8, maxIter: 200 }

/**
 * The MM estimator of regression: an S estimate for the scale and a start, then a redescending M-estimate (Tukey's
 * biweight at a constant chosen for the efficiency you ask for, 95% of least squares' at normal errors by default) with
 * that scale held fixed. It keeps the S estimate's breakdown point (up to nearly half the rows wild, in the targets and the
 * features alike) and is almost as efficient as least squares when there are no outliers, which is why it is the default
 * high-breakdown regression of R's `robustbase::lmrob` and statsmodels-style robust fits. The search takes a `key`; a session
 * runs the S steps and then the M-steps (`solver/scale`, `solver/active`, `solver/change`, `solver/rejected`,
 * `solver/coefficients`, `solver/weights`).
 *
 * @param hyper - The hyperparameters of {@link sEstimator} and `efficiency` (or `c`), `mTol` and `maxIter`.
 * @returns The estimator.
 * @index estimator MM estimator of regression: S start, 95% efficient biweight M-step, breakdown 0.5.
 * @example
 * ```ts
 * import { mmEstimator } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
 * const y = [0.1, 2.2, 3.9, 6.1, 8, 9.8, 12.1, 14, 70, 80]
 * const f = mmEstimator({ starts: 30 }).fit({ x, y }, { key: key(0) })
 * [Math.round(f.params.coef[0] ?? 0), f.params.weights.slice(8)] // => [2, [0, 0]]
 * ```
 */
export function mmEstimator(
  hyper: Partial<MmHyper> = {},
): LinearEstimator<MmHyper, MmState, MmParams, AffineVerbs, MmFitChannels> {
  return observable<
    MmHyper,
    MmState,
    MmParams,
    AffineVerbs,
    never,
    RegressorAnswers,
    MmFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'mm-estimator',
      kind: 'regressor',
      defaults: MM_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          efficiency: real(0.6, 0.99, { default: h.efficiency }),
          starts: int(1, Math.max(5000, h.starts), { default: h.starts, label: 'random starts' }),
        }),
      algorithm: (data, h, key) =>
        mmAlgorithm(designOf(data, 'mmEstimator'), { ...h, ...(h.c === undefined ? {} : { c: h.c }) }, key),
      maxSteps: (h) => h.initialSteps + h.cSteps + 1 + h.maxIter,
      params: (state, data, h) => {
        const design = designOf(data, 'mmEstimator')
        const best = state.s.candidates[state.s.best] as SCandidate
        const start = { coef: best.coef, intercept: best.intercept, scale: best.scale }
        const constant = h.c ?? biweightEfficiencyConstant(h.efficiency)
        const m = state.m
        return {
          coef: m?.coef ?? best.coef,
          intercept: m?.intercept ?? best.intercept,
          scale: best.scale,
          weights:
            m === undefined
              ? Array.from(biweightWeights(residualsOf(design, best.coef, best.intercept), best.scale, constant))
              : Array.from(m.weights),
          start,
          constant,
          iterations: state.s.iterations + (m?.iterations ?? 0),
          converged:
            m === undefined
              ? best.scale === 0
              : m.change <= h.mTol * (1 + m.coef.reduce((a, v) => Math.max(a, Math.abs(v)), 0)),
        }
      },
      channels: { fit: MM_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'mmEstimator'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...MM_DEFAULTS, ...hyper },
  )
}
