/**
 * Discrete-time survival as binary regression (Singer and Willett 1993; Brown 1975). `personPeriod` expands subjects into
 * one row per interval of a grid they enter, with the target 1 in the interval of the event and 0 before; the discrete
 * hazard of an interval is then a binary regression on the rows with one effect per interval and the covariates, through
 * a logit link (the proportional-odds form) or a complementary log-log link (the grouped form of the proportional hazards
 * model). `discreteHazardProblem` is the penalised log-likelihood as a smooth problem, `discreteHazard` fits it with the
 * solver of the shared slot, and `hazardAndSurvival` turns a fit into the interval hazards and the survival curve.
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { declaredSolver, type SmoothProblem, smoothSolvers } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  exp,
  expm1,
  log,
  matmul,
  mul,
  neg,
  softplus,
  square,
  sub,
  sum,
  type TensorLike,
  take,
  tensor,
  toFlat,
  toVector,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type RunOptions, type RunStatus, runAlgorithm } from '../trace/index.ts'
import { survivalSample } from './data.ts'

/** One row of the person-period data. */
export interface PersonPeriodRow {
  /** The subject, as its index in the input. */
  readonly subject: number
  /** The interval `k`, for `[breaks[k], breaks[k + 1])`. */
  readonly interval: number
  /** The subject's covariates (time-fixed; empty when there are none). */
  readonly x: readonly number[]
  /** 1 when the subject's event falls in this interval, else 0. */
  readonly y: number
  /** The weight of the row: 1, or 1/2 for the row of a censored interval under `censoredRow: 'half'`. */
  readonly weight: number
}

/** What happens to the interval a subject is censored in. */
export type CensoredRow = 'keep' | 'drop' | 'half'

/**
 * Expand right-censored subjects into person-period rows over the intervals `[breaks[k], breaks[k + 1])`. A subject
 * contributes a row for every interval it enters, with `y = 1` in the interval of its event. A subject censored inside an
 * interval is at risk for part of it: `'keep'` counts the interval in full (censoring at its end), `'drop'` leaves the
 * row out (censoring at its start, the life-table convention when it is not known when), and `'half'` weights it by 1/2 (the
 * actuarial convention, censoring uniform over the interval). A subject past the last break has a row in every interval
 * with `y = 0`; a subject before the first break has none.
 *
 * @param time - Observed times.
 * @param event - Event indicators (omitted: all events).
 * @param x - Covariates `[n, p]` (a vector is one covariate); omitted: none.
 * @param breaks - The interval edges, at least two, increasing.
 * @param options - `censoredRow` (default `'keep'`).
 * @returns The rows, subject by subject.
 * @throws OmaiError with code `value` for edges that are not increasing, and `shape` when `x` does not have a row per subject.
 * @index function Person-period rows from right-censored survival data.
 * @example
 * ```ts
 * import { personPeriod } from 'omai-engine/survival'
 * const rows = personPeriod([2.5, 1.2], [1, 0], undefined, [0, 1, 2, 3])
 * rows.map((r) => [r.subject, r.interval, r.y]) // => [[0, 0, 0], [0, 1, 0], [0, 2, 1], [1, 0, 0], [1, 1, 0]]
 * ```
 */
export function personPeriod(
  time: TensorLike,
  event: TensorLike | undefined,
  x: TensorLike | undefined,
  breaks: TensorLike,
  options: { readonly censoredRow?: CensoredRow } = {},
): PersonPeriodRow[] {
  const breaksFlat = toVector(breaks, 'personPeriod')
  const sample = survivalSample(time, event, 'personPeriod')
  if (breaksFlat.length < 2) throw new OmaiError('value', 'personPeriod: needs at least two breaks')
  for (let k = 1; k < breaksFlat.length; k++)
    if (!((breaksFlat[k] ?? 0) > (breaksFlat[k - 1] ?? 0)))
      throw new OmaiError('value', 'personPeriod: breaks must increase')
  const censoredRow = options.censoredRow ?? 'keep'
  const features = x === undefined ? undefined : asTensor(x)
  const p = features === undefined ? 0 : features.shape.length === 1 ? 1 : (features.shape[1] ?? 0)
  const flat = features === undefined ? [] : toFlat(features)
  if (features !== undefined && (features.shape[0] ?? 0) !== sample.n)
    throw new OmaiError('shape', `personPeriod: ${features.shape[0] ?? 0} covariate rows for ${sample.n} times`)
  const rows: PersonPeriodRow[] = []
  for (let i = 0; i < sample.n; i++) {
    const t = sample.time[i] ?? 0
    const row = flat.slice(i * p, (i + 1) * p)
    for (let k = 0; k + 1 < breaksFlat.length; k++) {
      const lo = breaksFlat[k] ?? 0
      const hi = breaksFlat[k + 1] ?? Number.POSITIVE_INFINITY
      if (t < lo) break
      const inside = t < hi
      const failed = inside && sample.event[i] === 1
      const censoredHere = inside && !failed
      if (!censoredHere || censoredRow !== 'drop') {
        const weight = censoredHere && censoredRow === 'half' ? 0.5 : 1
        rows.push({ subject: i, interval: k, x: row, y: failed ? 1 : 0, weight })
      }
      if (inside) break
    }
  }
  return rows
}

/** The link of the discrete hazard: `'logit'` (logistic hazard) or `'cloglog'` (grouped proportional hazards). */
export type HazardLink = 'logit' | 'cloglog'

/** The discrete hazard as a smooth problem, with the views the fit needs. */
export interface DiscreteHazardProblem extends SmoothProblem {
  /** The number of intervals. */
  readonly intervals: number
  /** The number of covariates. */
  readonly p: number
  /** The weighted log-likelihood of the rows at `[alpha, beta]`. */
  logLikelihood(theta: ArrayLike<number>): number
}

/** Options of {@link discreteHazardProblem}. */
export interface DiscreteHazardProblemOptions {
  /** The link (default `'logit'`). */
  readonly link?: HazardLink
  /** The number of intervals (default: one more than the largest interval of a row). */
  readonly intervals?: number
  /** A ridge penalty `ridge / 2 |beta|^2` on the covariate coefficients (default 0). */
  readonly ridge?: number
  /** A ridge penalty on the interval effects, which keeps an interval without events finite (default 1e-8). */
  readonly intervalRidge?: number
}

/**
 * The penalised log-likelihood of person-period rows as a {@link SmoothProblem} of `[alpha, beta]`: the linear predictor
 * of a row is `alpha[interval] + x beta`, the hazard its inverse link, and the objective the negative weighted mean
 * Bernoulli log-likelihood plus the ridge terms, in differentiable tensor operations so any smooth solver can minimise it.
 *
 * @param rows - The rows from {@link personPeriod}.
 * @param options - `link`, `intervals`, `ridge` and `intervalRidge`.
 * @returns The problem, starting at zero.
 * @throws OmaiError with code `value` when there are no rows or a penalty is negative.
 * @index function Discrete-time hazard likelihood as a smooth problem.
 * @example
 * ```ts
 * import { discreteHazardProblem, personPeriod } from 'omai-engine/survival'
 * const rows = personPeriod([1.5, 0.5], [1, 1], undefined, [0, 1, 2])
 * Number(discreteHazardProblem(rows).logLikelihood([0, 0]).toFixed(4)) // => -2.0794
 * ```
 */
export function discreteHazardProblem(
  rows: readonly PersonPeriodRow[],
  options: DiscreteHazardProblemOptions = {},
): DiscreteHazardProblem {
  if (rows.length === 0) throw new OmaiError('value', 'discreteHazardProblem: needs at least one row')
  const link = options.link ?? 'logit'
  const ridge = options.ridge ?? 0
  const intervalRidge = options.intervalRidge ?? 1e-8
  if (!(ridge >= 0 && intervalRidge >= 0)) throw new OmaiError('value', 'discreteHazardProblem: penalties must be >= 0')
  const intervals = options.intervals ?? rows.reduce((m, r) => Math.max(m, r.interval + 1), 0)
  const p = rows[0]?.x.length ?? 0
  const interval = rows.map((r) => r.interval)
  const y = tensor(rows.map((r) => r.y))
  const w = tensor(rows.map((r) => r.weight))
  const X = p === 0 ? undefined : tensor(rows.map((r) => [...r.x]))
  const totalWeight = rows.reduce((s, r) => s + r.weight, 0)
  const alphaIndex = arange(0, intervals)
  const betaIndex = arange(intervals, intervals + p)
  const one = tensor([1])
  const eta = (theta: Value): Value => {
    const a = take(take(theta, alphaIndex), interval)
    return X === undefined ? a : add(a, matmul(X, take(theta, betaIndex)))
  }
  const logLik = (theta: Value): Value => {
    const e = eta(theta)
    // log h and log (1 - h) of the hazard h = inverse link of e.
    const logH = link === 'logit' ? neg(softplus(neg(e))) : log(neg(expm1(neg(exp(e)))))
    const log1mH = link === 'logit' ? neg(softplus(e)) : neg(exp(e))
    return sum(mul(w, add(mul(y, logH), mul(sub(one, y), log1mH))))
  }
  const objective = (theta: Value): Value => {
    let value = mul(neg(logLik(theta)), 1 / totalWeight)
    if (intervalRidge > 0) value = add(value, mul(sum(square(take(theta, alphaIndex))), intervalRidge / 2))
    if (ridge > 0 && p > 0) value = add(value, mul(sum(square(take(theta, betaIndex))), ridge / 2))
    return value
  }
  return {
    objective,
    x0: toFlat(zeros([intervals + p])),
    intervals,
    p,
    logLikelihood: (theta) => toFlat(logLik(tensor(Array.from(theta))))[0] ?? Number.NaN,
  }
}

/** The hyperparameters of {@link discreteHazard}. */
export interface DiscreteHazardHyper extends DiscreteHazardProblemOptions {
  /** The solver, a value of `smoothSolvers.space` (default Newton to a gradient tolerance of 1e-8, the objective being a mean of order one whose rounding noise is
   * about 1e-10 in the gradient). */
  readonly solver: SpaceValue
  /** The step budget of the solver (default 100). */
  readonly maxIterations: number
}

/** A fitted discrete-time hazard model: interval effects `alpha` and covariate coefficients `beta` on the link scale. */
export interface DiscreteHazardFit {
  readonly link: HazardLink
  readonly alpha: readonly number[]
  readonly beta: readonly number[]
  /** The weighted log-likelihood at the fit (without the penalties). */
  readonly logLikelihood: number
  readonly rows: number
  readonly iterations: number
  readonly converged: boolean
  /** How the solver's run ended: `diverged` when the likelihood was lost. */
  readonly status: RunStatus
}

/**
 * Fit a discrete-time hazard model to person-period rows: `g(h_k(x)) = alpha_k + x beta` with `g` the logit or the
 * complementary log-log, by the solver of the slot (Newton by default) on {@link discreteHazardProblem}. With no
 * covariates and a logit link, `alpha_k` is the logit of the life-table hazard `d_k / n_k`.
 *
 * @param rows - The rows from {@link personPeriod}.
 * @param hyper - `link`, `intervals`, `ridge`, `intervalRidge`, `solver` and `maxIterations`.
 * @param run - Run options (`key`, `tracer`, `policy`, `parent`) to record the solver's steps.
 * @returns The fit.
 * @index function Discrete-time hazard regression on person-period rows, logit or cloglog.
 * @example
 * ```ts
 * import { discreteHazard, hazardAndSurvival, personPeriod } from 'omai-engine/survival'
 * const rows = personPeriod([1.5, 0.5, 2.5, 1.5], [1, 1, 0, 1], undefined, [0, 1, 2, 3])
 * const fit = discreteHazard(rows)
 * hazardAndSurvival(fit, []).hazard.map((h) => Number(h.toFixed(3))) // => [0.25, 0.667, 0]
 * ```
 */
export function discreteHazard(
  rows: readonly PersonPeriodRow[],
  hyper: Partial<DiscreteHazardHyper> = {},
  run: Partial<Pick<RunOptions, 'key' | 'tracer' | 'policy' | 'parent'>> = {},
): DiscreteHazardFit {
  const solver = hyper.solver ?? { kind: 'newton', gradTol: 1e-8 }
  const problem = discreteHazardProblem(rows, hyper)
  const key: Key = resolveKey(run, 'discreteHazard')
  const result = runAlgorithm(declaredSolver(problem, solver, key), {
    ...run,
    key,
    maxSteps: hyper.maxIterations ?? 100,
  })
  const theta = smoothSolvers.params(solver, result.state).x
  return {
    link: hyper.link ?? 'logit',
    alpha: theta.slice(0, problem.intervals),
    beta: theta.slice(problem.intervals),
    logLikelihood: problem.logLikelihood(theta),
    rows: rows.length,
    iterations: (result as { steps?: number }).steps ?? 0,
    converged: result.status === 'converged',
    status: result.status,
  }
}

/**
 * The interval hazards and the survival at the end of each interval for a subject with covariates `x`:
 * `h_k = g^-1(alpha_k + x beta)` and `S_k = prod_{j <= k} (1 - h_j)`.
 *
 * @param fit - The fit.
 * @param x - The covariates (empty when the model has none).
 * @returns The hazards and the survival, one entry per interval.
 * @index function Interval hazards and survival of a discrete-time fit.
 * @example
 * ```ts
 * import { hazardAndSurvival } from 'omai-engine/survival'
 * const fit = { link: 'logit', alpha: [0, 0], beta: [], logLikelihood: 0, rows: 0, iterations: 0, converged: true } as const
 * hazardAndSurvival(fit, []).survival // => [0.5, 0.25]
 * ```
 */
export function hazardAndSurvival(
  fit: Pick<DiscreteHazardFit, 'link' | 'alpha' | 'beta'>,
  x: TensorLike,
): { hazard: number[]; survival: number[] } {
  const xFlat = toVector(x, 'hazardAndSurvival')
  const linear = fit.beta.reduce((s, b, j) => s + b * (xFlat[j] ?? 0), 0)
  const hazard = fit.alpha.map((a) => {
    const e = a + linear
    return fit.link === 'logit' ? 1 / (1 + Math.exp(-e)) : -Math.expm1(-Math.exp(e))
  })
  let s = 1
  const survival = hazard.map((h) => {
    s *= 1 - h
    return s
  })
  return { hazard, survival }
}
