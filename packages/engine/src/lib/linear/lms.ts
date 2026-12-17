/**
 * Least median of squares (Rousseeuw 1984): the regression line that minimises the median of the squared residuals (the
 * h-th smallest, h = floor((n + p + 1) / 2) by default), so that nearly half the rows can be wild in the targets and in
 * the features alike. The search is Rousseeuw's: fit many random elemental subsets (as many rows as coefficients, fitted
 * exactly), move each fit's intercept to the centre of the shortest half of its residuals (the exact least-median
 * intercept for that slope), and keep the best. `shortestHalf` is that one-dimensional problem on its own, the location
 * estimator known as the shorth midpoint. The scale follows from the median residual, and an optional reweighting
 * refits least squares on the rows that lie within a cut-off of it.
 */

import { argsortOf, OmaiError } from '../base/index.ts'
import { observable, type RegressorAnswers } from '../learn/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import { asTensor, item, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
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
import { elementalRows, fitOnRows, residualsOf, reweightedFit } from './_high-breakdown.ts'
import { type AffineVerbs, affineVerbs } from './_verbs.ts'
import {
  LINEAR_PREDICT,
  type LinearEstimator,
  type LinearPredictChannels,
  LMS_FIT,
  type LmsFitChannels,
} from './channels.ts'
import { type Design, designOf } from './design.ts'

/** The shortest window of `h` values: where it lies, its midpoint and half its length. */
export interface ShortestHalf {
  /** The midpoint of the window: the location that minimises the h-th smallest absolute deviation. */
  readonly centre: number
  /** Half the length of the window: that smallest h-th absolute deviation. */
  readonly halfWidth: number
  /** The window's smallest and largest value. */
  readonly lower: number
  readonly upper: number
}

/**
 * The shortest window that holds `h` of the values and its midpoint: the least-median-of-squares estimate of location
 * (the shorth midpoint), exact, by one sort and a sweep over the windows of `h` consecutive order statistics.
 *
 * @param values - The values.
 * @param h - How many the window must hold (default floor(n / 2) + 1, so that it holds more than half).
 * @returns The window.
 * @throws OmaiError with code `value` for no values or an `h` that is not an integer between 1 and n.
 * @index function Shortest window holding h of the values, and its midpoint.
 * @example
 * ```ts
 * import { shortestHalf } from 'omai-engine/linear'
 * const w = shortestHalf([1, 1.3, 0.9, 1.1, 40, -35, 1.05])
 * [w.centre, Number(w.halfWidth.toFixed(3))] // => [1, 0.1]
 * ```
 */
export function shortestHalf(values: TensorLike, h?: number): ShortestHalf {
  const v = Float64Array.from(toFlat(asTensor(values)))
  const n = v.length
  const hh = h ?? Math.floor(n / 2) + 1
  if (n === 0 || !Number.isInteger(hh) || hh < 1 || hh > n)
    throw new OmaiError(
      'value',
      `shortestHalf: h must be an integer between 1 and the number of values, got ${hh} of ${n}`,
    )
  const sorted = Float64Array.from(v).sort()
  let start = 0
  let width = Number.POSITIVE_INFINITY
  for (let i = 0; i + hh <= n; i++) {
    const span = (sorted[i + hh - 1] ?? 0) - (sorted[i] ?? 0)
    if (span < width) {
      width = span
      start = i
    }
  }
  const lower = sorted[start] ?? 0
  const upper = sorted[start + hh - 1] ?? 0
  return { centre: (lower + upper) / 2, halfWidth: width / 2, lower, upper }
}

/** Options of {@link lmsAlgorithm}. */
export interface LmsOptions {
  /** The number of rows the fit must explain (default floor((n + p + 1) / 2), p the number of coefficients). */
  readonly h?: number
  /** Random elemental starts in all (default 500). */
  readonly starts?: number
  /** Starts tried per step (default 50). */
  readonly batch?: number
  readonly fitIntercept?: boolean
}

/** One line of the search: its fit and the h-th smallest squared residual. */
export type LmsCandidate = {
  readonly coef: number[]
  readonly intercept: number
  /** The h-th smallest squared residual (the squared half-width of the shortest half when there is an intercept). */
  readonly objective: number
}

/** The state of {@link lmsAlgorithm}: the best line so far and how many starts have been tried. */
export type LmsState = {
  readonly best: LmsCandidate
  readonly tried: number
}

function defaultH(n: number, p: number): number {
  return Math.floor((n + p + 1) / 2)
}

/** The fit of a candidate with its intercept moved to the exact least-median value, and its objective. */
function candidateOf(
  design: Design,
  fit: { readonly coef: number[]; readonly intercept: number },
  fitIntercept: boolean,
  h: number,
): LmsCandidate | undefined {
  const r = residualsOf(design, fit.coef, fit.intercept)
  if (!r.every(Number.isFinite)) return undefined
  if (fitIntercept) {
    const w = shortestHalf(r, h)
    return { coef: fit.coef, intercept: fit.intercept + w.centre, objective: w.halfWidth ** 2 }
  }
  const sq = Float64Array.from(r, (v) => v * v)
  const order = argsortOf(sq)
  return { ...fit, objective: sq[order[h - 1] as number] ?? Number.POSITIVE_INFINITY }
}

/** What {@link lmsAlgorithm} writes. */
export interface LmsChannels {
  readonly objective: RealSteps
  readonly tried: RealSteps
  readonly coefficients: TensorSteps<'float64'>
  readonly subset: TensorSteps<'int32'>
}

/**
 * The channels of {@link lmsAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lmsChannels } from 'omai-engine/linear'
 * Object.keys(lmsChannels) // => ['objective', 'tried', 'coefficients', 'subset']
 * ```
 */
export const lmsChannels: ChannelTable<LmsChannels> = {
  objective: stepChannels.real('the h-th smallest squared residual of the best fit', 'lower'),
  tried: stepChannels.real('elemental starts tried'),
  coefficients: stepChannels.float64('the slopes of the best fit', 'coefficients'),
  subset: stepChannels.int32('1 for the h rows closest to the best fit', 'rows'),
}

/**
 * Least median of squares as a traced algorithm: the state starts at the least-squares line (so the answer is never
 * worse than it), and every step tries a batch of random elemental fits, each with its intercept moved to the centre of
 * the shortest half of its residuals, keeping the best. It logs the best `objective` and the number of starts `tried`,
 * and the tensors `coefficients` and `subset` (a 0/1 indicator of the rows in the shortest half). Sample weights are
 * ignored.
 *
 * @param design - Features and targets.
 * @param options - The coverage `h`, the number of starts, the batch per step and the intercept.
 * @param key - Randomness for the elemental subsets.
 * @returns The algorithm.
 * @throws OmaiError `value` when `h` is below the number of coefficients or above the number of rows.
 * @reference P. Rousseeuw, Least median of squares regression, JASA 79 (1984); P. Rousseeuw and A. Leroy, Robust
 * Regression and Outlier Detection (1987), the PROGRESS program.
 * @index algorithm Least median of squares.
 * @example
 * ```ts
 * import { designOf, lmsAlgorithm } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const design = designOf({ x, y: [0, 2, 4, 6, 8, 10, 70, 80] }, 'demo')
 * const s = runAlgorithm(lmsAlgorithm(design, { starts: 40 }, key(0)), { maxSteps: 10 }).state
 * s.best.coef.map(Math.round) // => [2]
 * ```
 */
export function lmsAlgorithm(
  design: Design,
  options: LmsOptions = {},
  key: Key = makeKey(0),
): Algorithm<LmsState, keyof LmsChannels> {
  const fitIntercept = options.fitIntercept ?? true
  const { n, d } = design.x
  const p = d + (fitIntercept ? 1 : 0)
  const h = options.h ?? defaultH(n, p)
  const starts = options.starts ?? 500
  const batch = options.batch ?? 50
  if (!Number.isInteger(h) || h < p || h > n)
    throw new OmaiError('value', `lmsAlgorithm: h must be an integer between ${p} and ${n}, got ${h}`)
  if (!(starts >= 1) || !(batch >= 1)) throw new OmaiError('value', 'lmsAlgorithm: starts and batch must be at least 1')
  const better = (a: LmsCandidate | undefined, b: LmsCandidate): LmsCandidate =>
    a === undefined || b.objective < a.objective ? b : a
  const allRows = Array.from({ length: n }, (_, i) => i)
  const advance = (s: LmsState): LmsState => {
    const stop = Math.min(starts, s.tried + batch)
    let best = s.best
    for (let i = s.tried; i < stop; i++) {
      const c = candidateOf(
        design,
        fitOnRows(design, elementalRows(key, i, n, p), fitIntercept, 'svd'),
        fitIntercept,
        h,
      )
      best = better(best, c ?? best)
    }
    return { best, tried: stop }
  }
  return {
    name: 'lms',
    config: { h, starts, batch, fitIntercept },
    schema: channels({
      metrics: {
        objective: {
          description: lmsChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        tried: { description: lmsChannels.tried.description },
      },
      tensors: {
        coefficients: { role: 'param', description: lmsChannels.coefficients.description, shape: [d] },
        subset: { role: 'output', description: lmsChannels.subset.description, shape: [n] },
      },
    }),
    init: () => {
      const ols = fitOnRows(design, allRows, fitIntercept)
      const start = candidateOf(design, ols, fitIntercept, h) as LmsCandidate
      return { best: start, tried: 0 }
    },
    step: advance,
    done: (s) => divergedIfNotFinite(s.best.objective) ?? (s.tried >= starts ? 'converged' : undefined),
    reason: (_s, _t, status) => (status === 'converged' ? `every elemental start is tried (${starts})` : undefined),
    observe: (s): ObservationOf<LmsChannels> => {
      const r = residualsOf(design, s.best.coef, s.best.intercept)
      const reach = Math.sqrt(s.best.objective) * (1 + 1e-9)
      return {
        metrics: { objective: s.best.objective, tried: s.tried },
        tensors: {
          coefficients: { role: 'param', value: s.best.coef, shape: [d] },
          subset: { role: 'output', value: Array.from(r, (v) => (Math.abs(v) <= reach ? 1 : 0)), shape: [n] },
        },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as LmsState,
  }
}

/**
 * The scale of normal errors that a least-median fit implies: the root of the h-th smallest squared residual divided by
 * the normal quantile at (1 + h / n) / 2, times Rousseeuw and Leroy's small-sample factor 1 + 5 / (n - p). At h = n / 2
 * this is their 1.4826 (1 + 5 / (n - p)) times the median absolute residual.
 *
 * @param objective - The h-th smallest squared residual.
 * @param h - The rows the fit explains.
 * @param n - The rows.
 * @param p - The coefficients, intercept included.
 * @returns The scale.
 * @index function Error scale implied by a least-median-of-squares fit.
 * @example
 * ```ts
 * import { lmsScale } from 'omai-engine/linear'
 * lmsScale(1, 50, 100, 2).toFixed(4) // => '1.5582'
 * ```
 */
export function lmsScale(objective: number, h: number, n: number, p: number): number {
  const q = item(ndtri(0.5 + h / (2 * n)))
  return (Math.sqrt(objective) / q) * (n > p ? 1 + 5 / (n - p) : 1)
}

/** The hyperparameters of {@link leastMedianOfSquares}. */
export interface LmsHyper {
  /** Rows to explain (default floor((n + p + 1) / 2)). */
  readonly h?: number
  readonly starts: number
  readonly batch: number
  /** Refit least squares on the rows within `cutoff` scales of the least-median fit. */
  readonly reweight?: { readonly cutoff: number }
  readonly fitIntercept: boolean
}

/** The fitted parameters of {@link leastMedianOfSquares}. */
export type LmsParams = {
  /** The final slopes: the reweighted ones when `reweight` was asked for, else the least-median fit's. */
  readonly coef: number[]
  readonly intercept: number
  /** The final scale of the errors. */
  readonly scale: number
  /** The h rows closest to the least-median fit, sorted. */
  readonly subset: number[]
  /** The h-th smallest squared residual. */
  readonly objective: number
  /** The rows the final fit treats as inliers (the reweighted set, else the coverage set). */
  readonly inliers: boolean[]
  /** The least-median fit before reweighting. */
  readonly raw: { readonly coef: number[]; readonly intercept: number; readonly scale: number }
  /** Elemental starts tried. */
  readonly tried: number
}

const LMS_DEFAULTS: LmsHyper = { starts: 500, batch: 50, fitIntercept: true }

/**
 * Least median of squares regression: the line whose median squared residual is smallest, for data in which up to
 * nearly half the rows are wild in the targets and in the features alike. It is slower to converge than least trimmed
 * squares (the objective is not smooth, so there is no concentration step) and less efficient, so it serves best as a
 * start or a reference; the search takes a `key`. A session tries a batch of starts per step (`solver/objective`,
 * `solver/tried`, `solver/coefficients`, `solver/subset`).
 *
 * @param hyper - `h`, `starts`, `batch`, `reweight` ({ cutoff }, e.g. 2.5) and `fitIntercept`.
 * @returns The estimator.
 * @index estimator Least median of squares regression, high-breakdown, by elemental search.
 * @example
 * ```ts
 * import { leastMedianOfSquares } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const f = leastMedianOfSquares({ starts: 40 }).fit({ x, y: [0, 2, 4, 6, 8, 10, 70, 80] }, { key: key(0) })
 * f.params.coef.map(Math.round) // => [2]
 * ```
 */
export function leastMedianOfSquares(
  hyper: Partial<LmsHyper> = {},
): LinearEstimator<LmsHyper, LmsState, LmsParams, AffineVerbs, LmsFitChannels> {
  return observable<
    LmsHyper,
    LmsState,
    LmsParams,
    AffineVerbs,
    never,
    RegressorAnswers,
    LmsFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'least-median-of-squares',
      kind: 'regressor',
      defaults: LMS_DEFAULTS,
      hyperSpace: (h) =>
        dict({ starts: int(1, Math.max(5000, h.starts), { default: h.starts, label: 'random starts' }) }),
      algorithm: (data, h, key) =>
        lmsAlgorithm(
          designOf(data, 'leastMedianOfSquares'),
          { starts: h.starts, batch: h.batch, fitIntercept: h.fitIntercept, ...(h.h === undefined ? {} : { h: h.h }) },
          key,
        ),
      maxSteps: (h) => Math.ceil(h.starts / h.batch),
      params: (s, data, h) => {
        const design = designOf(data, 'leastMedianOfSquares')
        const { n, d } = design.x
        const p = d + (h.fitIntercept ? 1 : 0)
        const hh = h.h ?? defaultH(n, p)
        const scale = lmsScale(s.best.objective, hh, n, p)
        const raw = { coef: s.best.coef, intercept: s.best.intercept, scale }
        const r = residualsOf(design, s.best.coef, s.best.intercept)
        const reach = Math.sqrt(s.best.objective) * (1 + 1e-9)
        const subset = Array.from(r).flatMap((v, i) => (Math.abs(v) <= reach ? [i] : []))
        const members = new Set(subset)
        const base = { subset, objective: s.best.objective, tried: s.tried, raw }
        const cutoff = h.reweight?.cutoff
        if (cutoff === undefined)
          return {
            coef: raw.coef,
            intercept: raw.intercept,
            scale,
            inliers: Array.from({ length: n }, (_, i) => members.has(i)),
            ...base,
          }
        const refit = reweightedFit(design, raw, scale, cutoff, h.fitIntercept)
        return { coef: refit.coef, intercept: refit.intercept, scale: refit.scale, inliers: refit.inliers, ...base }
      },
      channels: { fit: LMS_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'leastMedianOfSquares'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...LMS_DEFAULTS, ...hyper },
  )
}
