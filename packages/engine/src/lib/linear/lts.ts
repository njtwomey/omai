/**
 * Least trimmed squares (Rousseeuw 1984) by the FAST-LTS algorithm of Rousseeuw and Van Driessen (2006): the regression
 * line that minimises the sum of the `h` smallest squared residuals, so that up to n - h wild rows cannot move it (a
 * breakdown point near 50% at the default `h`). It starts from many random elemental fits, improves each by
 * concentration steps (fit the `h` rows with the smallest residuals, then pick the `h` smallest again, which can only
 * lower the objective), keeps the best few and iterates them to convergence. The scale is the consistent estimate from
 * the trimmed residuals, and an optional reweighting step refits least squares on the rows that lie within a cut-off of
 * it, which recovers the efficiency the trimming gave up.
 */

import { argsortOf, OmaiError } from '../base/index.ts'
import { observable, type RegressorAnswers } from '../learn/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import { medianAbsoluteDeviation } from '../stats/index.ts'
import { item } from '../tensor/index.ts'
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
import { elementalRows, fitOnRows, residualsOf, reweightedFit } from './_high-breakdown.ts'
import { type AffineVerbs, affineVerbs } from './_verbs.ts'
import {
  LINEAR_PREDICT,
  type LinearEstimator,
  type LinearPredictChannels,
  LTS_FIT,
  type LtsFitChannels,
} from './channels.ts'
import { type Design, designOf } from './design.ts'

/** Options of {@link ltsAlgorithm}. */
export interface LtsOptions {
  /** The number of rows the fit must explain (default floor((n + p + 1) / 2), p the number of coefficients). */
  readonly h?: number
  /** Random elemental starts (default 500). */
  readonly starts?: number
  /** Concentration steps allowed after the two that every start gets (default 20). */
  readonly cSteps?: number
  /** Starts kept after the two first concentration steps (default 10). */
  readonly keep?: number
  readonly fitIntercept?: boolean
}

/** One line of the search: its fit, the rows it explains and the sum of their squared residuals. */
export type LtsCandidate = {
  readonly coef: number[]
  readonly intercept: number
  /** The `h` rows with the smallest residuals, sorted. */
  readonly subset: number[]
  readonly objective: number
  /** True once a concentration step no longer lowered the objective. */
  readonly settled: boolean
}

/** The state of {@link ltsAlgorithm}: the live candidates and the best of them. */
export type LtsState = {
  readonly candidates: LtsCandidate[]
  /** The index in `candidates` of the one with the smallest objective. */
  readonly best: number
  /** Concentration steps taken. */
  readonly iterations: number
}

/** The default coverage of the LTS fit: the largest breakdown point, floor((n + p + 1) / 2). */
function defaultH(n: number, p: number): number {
  return Math.floor((n + p + 1) / 2)
}

/** The sum of the squares of the `h` smallest values of `sq` and the sorted rows they come from. */
function trim(sq: Float64Array, h: number): { readonly subset: number[]; readonly objective: number } {
  const order = argsortOf(sq)
  const subset = Array.from(order.subarray(0, h)).sort((a, b) => a - b)
  let objective = 0
  for (const i of subset) objective += sq[i] ?? 0
  return { subset, objective }
}

/** The fit by least squares on the given rows, with the squared residuals of every row. */
function fitRows(
  design: Design,
  rows: readonly number[],
  fitIntercept: boolean,
  h: number,
): { readonly coef: number[]; readonly intercept: number; readonly subset: number[]; readonly objective: number } {
  const { coef, intercept } = fitOnRows(design, rows, fitIntercept)
  const sq = Float64Array.from(residualsOf(design, coef, intercept), (v) => v * v)
  return { coef, intercept, ...trim(sq, h) }
}

/** What {@link ltsAlgorithm} writes. */
export interface LtsChannels {
  readonly objective: RealSteps
  readonly active: CountSteps
  readonly coefficients: TensorSteps<'float64'>
  readonly subset: TensorSteps<'int32'>
}

/**
 * The channels of {@link ltsAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ltsChannels } from 'omai-engine/linear'
 * Object.keys(ltsChannels) // => ['objective', 'active', 'coefficients', 'subset']
 * ```
 */
export const ltsChannels: ChannelTable<LtsChannels> = {
  objective: stepChannels.real('the sum of the h smallest squared residuals of the best fit', 'lower'),
  active: stepChannels.integer('candidates still improving'),
  coefficients: stepChannels.float64('the slopes of the best fit', 'coefficients'),
  subset: stepChannels.int32('1 for the rows the best fit explains', 'rows'),
}

/**
 * FAST-LTS as a traced algorithm. The state starts with the elemental fits (a random subset of as many rows as there are
 * coefficients each, fitted exactly); the first two steps apply one concentration step to every candidate, the third
 * keeps the best `keep` and every later step applies one concentration step to those that are still improving. It logs
 * the best `objective`, how many candidates are still `active`, and the tensors `coefficients` and `subset` (a 0/1
 * indicator over the rows) of the best. Sample weights are ignored.
 *
 * @param design - Features and targets.
 * @param options - The coverage `h`, the number of starts, the extra concentration steps and the intercept.
 * @param key - Randomness for the elemental starts.
 * @returns The algorithm.
 * @throws OmaiError `value` when `h` is below the number of coefficients or above the number of rows.
 * @reference P. Rousseeuw and K. Van Driessen, Computing LTS regression for large data sets, Data Mining and
 * Knowledge Discovery 12 (2006); P. Rousseeuw, Least median of squares regression, JASA 79 (1984).
 * @index algorithm FAST-LTS least trimmed squares.
 * @example
 * ```ts
 * import { designOf, ltsAlgorithm } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const design = designOf({ x, y: [0, 2, 4, 6, 8, 10, 70, 80] }, 'demo')
 * const s = runAlgorithm(ltsAlgorithm(design, { starts: 20 }, key(0)), { maxSteps: 30 }).state
 * s.candidates[s.best]?.coef.map(Math.round) // => [2]
 * ```
 */
export function ltsAlgorithm(
  design: Design,
  options: LtsOptions = {},
  key: Key = makeKey(0),
): Algorithm<LtsState, keyof LtsChannels> {
  const fitIntercept = options.fitIntercept ?? true
  const { n, d } = design.x
  const p = d + (fitIntercept ? 1 : 0)
  const h = options.h ?? defaultH(n, p)
  const starts = options.starts ?? 500
  const cSteps = options.cSteps ?? 20
  const keep = options.keep ?? 10
  if (!Number.isInteger(h) || h < p || h > n)
    throw new OmaiError('value', `ltsAlgorithm: h must be an integer between ${p} and ${n}, got ${h}`)
  if (!(starts >= 1)) throw new OmaiError('value', 'ltsAlgorithm: starts must be at least 1')
  const bestOf = (cs: readonly LtsCandidate[]): number =>
    cs.reduce((b, c, i) => (c.objective < (cs[b]?.objective ?? Number.POSITIVE_INFINITY) ? i : b), 0)
  const concentrate = (c: LtsCandidate): LtsCandidate => {
    if (c.settled) return c
    const f = fitRows(design, c.subset, fitIntercept, h)
    const settled = f.objective >= c.objective * (1 - 1e-12)
    // A step never worsens the objective; keep the better of the two when rounding says otherwise.
    return settled && f.objective > c.objective ? { ...c, settled } : { ...f, settled }
  }
  return {
    name: 'lts',
    config: { h, starts, cSteps, keep, fitIntercept },
    schema: channels({
      metrics: {
        objective: {
          description: ltsChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        active: { description: ltsChannels.active.description },
      },
      tensors: {
        coefficients: { role: 'param', description: ltsChannels.coefficients.description, shape: [d] },
        subset: { role: 'output', description: ltsChannels.subset.description, shape: [n] },
      },
    }),
    init: () => {
      const candidates = Array.from({ length: starts }, (_, s): LtsCandidate => {
        const rows = elementalRows(key, s, n, p)
        const f = fitRows(design, rows, fitIntercept, h)
        return { ...f, settled: false }
      })
      return { candidates, best: bestOf(candidates), iterations: 0 }
    },
    step: (s) => {
      const base =
        s.iterations === 2 ? [...s.candidates].sort((a, b) => a.objective - b.objective).slice(0, keep) : s.candidates
      const candidates = base.map(concentrate)
      return { candidates, best: bestOf(candidates), iterations: s.iterations + 1 }
    },
    done: (s) =>
      s.iterations >= 2 && (s.iterations >= 2 + cSteps || s.candidates.every((c) => c.settled))
        ? (divergedIfNotFinite(s.candidates[s.best]?.objective ?? Number.NaN) ??
          // Settled candidates are a test that passed; the concentration steps running out is a count.
          (s.candidates.every((c) => c.settled) ? 'converged' : 'completed'))
        : undefined,
    reason: (_s, _t, status) => {
      if (status === 'converged')
        return 'every candidate kept is settled: a concentration step no longer lowers its objective'
      return status === 'completed' ? `the ${cSteps} concentration steps are done` : undefined
    },
    observe: (s): ObservationOf<LtsChannels> => {
      const best = s.candidates[s.best] as LtsCandidate
      const indicator = new Float64Array(n)
      for (const i of best.subset) indicator[i] = 1
      return {
        metrics: { objective: best.objective, active: s.candidates.filter((c) => !c.settled).length },
        tensors: {
          coefficients: { role: 'param', value: best.coef, shape: [d] },
          subset: { role: 'output', value: Array.from(indicator), shape: [n] },
        },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as LtsState,
  }
}

/**
 * The factor that makes the root of the mean of the `h` smallest squared residuals consistent for the standard deviation
 * of normal errors: 1 / sqrt(1 - 2 q phi(q) / alpha) with alpha = h / n and q the (1 + alpha) / 2 normal quantile.
 *
 * @param h - The rows kept.
 * @param n - The rows.
 * @returns The factor (1 when every row is kept).
 * @index function Consistency factor of the least-trimmed-squares scale.
 * @example
 * ```ts
 * import { ltsConsistencyFactor } from 'omai-engine/linear'
 * ltsConsistencyFactor(100, 100) // => 1
 * ltsConsistencyFactor(50, 100) > 1.4 // => true
 * ```
 */
export function ltsConsistencyFactor(h: number, n: number): number {
  const alpha = h / n
  if (alpha >= 1) return 1
  const q = item(ndtri((1 + alpha) / 2))
  const phi = Math.exp(-0.5 * q * q) / Math.sqrt(2 * Math.PI)
  return 1 / Math.sqrt(1 - (2 * q * phi) / alpha)
}

/** The hyperparameters of {@link leastTrimmedSquares}. */
export interface LtsHyper {
  /** Rows to explain (default floor((n + p + 1) / 2)). */
  readonly h?: number
  readonly starts: number
  readonly cSteps: number
  readonly keep: number
  /**
   * Refit least squares on the rows within `cutoff` scales of the trimmed fit. The scale is the consistency-corrected
   * scale of the trimmed residuals (`'consistency'`, default), or 1.4826 times the median absolute residual (`'mad'`).
   */
  readonly reweight?: { readonly cutoff: number; readonly scale?: 'consistency' | 'mad' }
  readonly fitIntercept: boolean
}

/** The fitted parameters of {@link leastTrimmedSquares}. */
export type LtsParams = {
  /** The final slopes: the reweighted ones when `reweight` was asked for, else the trimmed fit's. */
  readonly coef: number[]
  readonly intercept: number
  /** The final scale of the errors. */
  readonly scale: number
  /** The rows of the trimmed fit's coverage set, sorted. */
  readonly subset: number[]
  /** The sum of the `h` smallest squared residuals. */
  readonly objective: number
  /** The rows the final fit treats as inliers (the reweighted set, else the coverage set). */
  readonly inliers: boolean[]
  /** The trimmed fit before reweighting. */
  readonly trimmed: { readonly coef: number[]; readonly intercept: number; readonly scale: number }
  readonly iterations: number
}

const LTS_DEFAULTS: LtsHyper = { starts: 500, cSteps: 20, keep: 10, fitIntercept: true }

/**
 * Least trimmed squares regression (FAST-LTS): the line through the best `h` rows, for data in which a minority of rows
 * are wild in the targets and in the features alike. The fit is a search, so it takes a `key`; with enough starts it
 * finds the global minimum with near certainty. A session adds one concentration step per iteration (`solver/objective`,
 * `solver/active`, `solver/coefficients`, `solver/subset`).
 *
 * @param hyper - `h`, `starts`, `cSteps`, `keep`, `reweight` ({ cutoff, scale }, e.g. 2.5) and `fitIntercept`.
 * @returns The estimator.
 * @index estimator Least trimmed squares regression, high-breakdown, by FAST-LTS.
 * @example
 * ```ts
 * import { leastTrimmedSquares } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const f = leastTrimmedSquares({ starts: 20 }).fit({ x, y: [0, 2, 4, 6, 8, 10, 70, 80] }, { key: key(0) })
 * f.params.coef.map(Math.round) // => [2]
 * ```
 */
export function leastTrimmedSquares(
  hyper: Partial<LtsHyper> = {},
): LinearEstimator<LtsHyper, LtsState, LtsParams, AffineVerbs, LtsFitChannels> {
  return observable<
    LtsHyper,
    LtsState,
    LtsParams,
    AffineVerbs,
    never,
    RegressorAnswers,
    LtsFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'least-trimmed-squares',
      kind: 'regressor',
      defaults: LTS_DEFAULTS,
      hyperSpace: (h) =>
        dict({ starts: int(1, Math.max(2000, h.starts), { default: h.starts, label: 'random starts' }) }),
      algorithm: (data, h, key) =>
        ltsAlgorithm(
          designOf(data, 'leastTrimmedSquares'),
          {
            starts: h.starts,
            cSteps: h.cSteps,
            keep: h.keep,
            fitIntercept: h.fitIntercept,
            ...(h.h === undefined ? {} : { h: h.h }),
          },
          key,
        ),
      maxSteps: (h) => 2 + h.cSteps + 1,
      params: (s, data, h) => {
        const design = designOf(data, 'leastTrimmedSquares')
        const { n, d } = design.x
        const p = d + (h.fitIntercept ? 1 : 0)
        const hh = h.h ?? defaultH(n, p)
        const best = s.candidates[s.best] as LtsCandidate
        const rawScale = Math.sqrt(best.objective / hh) * ltsConsistencyFactor(hh, n)
        const trimmed = { coef: best.coef, intercept: best.intercept, scale: rawScale }
        const members = new Set(best.subset)
        const inSubset = Array.from({ length: n }, (_, i) => members.has(i))
        const cutoff = h.reweight?.cutoff
        if (cutoff === undefined)
          return {
            ...trimmed,
            subset: best.subset,
            objective: best.objective,
            inliers: inSubset,
            trimmed,
            iterations: s.iterations,
          }
        const scale =
          h.reweight?.scale === 'mad'
            ? medianAbsoluteDeviation(residualsOf(design, best.coef, best.intercept), { scale: 'normal', center: 0 })
            : rawScale
        const refit = reweightedFit(design, best, scale, cutoff, h.fitIntercept)
        return {
          coef: refit.coef,
          intercept: refit.intercept,
          scale: refit.scale,
          subset: best.subset,
          objective: best.objective,
          inliers: refit.inliers,
          trimmed,
          iterations: s.iterations,
        }
      },
      channels: { fit: LTS_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'leastTrimmedSquares'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...LTS_DEFAULTS, ...hyper },
  )
}
