/**
 * Cox's proportional hazards regression: the hazard of a subject is a baseline hazard times `exp(x beta)`, and `beta`
 * is fitted by maximising the partial likelihood, which ignores the baseline. The partial likelihood is built as a
 * smooth objective of `beta` (`coxProblem`: Breslow's or Efron's treatment of tied event times, optional strata and a
 * ridge penalty) and handed to the solver slot, so the fit is Newton by default and any other smooth solver
 * (L-BFGS, BFGS, conjugate gradient, the stochastic gradient mode) reaches the same optimum. `coxPh` adds the
 * covariance from the observed information, the Wald, likelihood-ratio and score tests, Breslow's baseline cumulative
 * hazard and predictions of survival.
 *
 * A row may be at risk over `(entry, time]` only, which covers late entry (left truncation) and covariates that change
 * over time, one row per interval in which they are constant (`startStopRows` builds such rows).
 */

import { hessian, valueAndGrad } from '../autodiff/index.ts'
import { OmaiError, type TestResult } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { declaredSolver, type SmoothProblem, smoothSolvers } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { key as makeKey } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  add,
  argsort,
  asTensor,
  fromStorage,
  matmul,
  mul,
  neg,
  square,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  toVector,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type RunOptions, type RunStatus, runAlgorithm } from '../trace/index.ts'
import { type BaselineHazard, type CoxTies, coxLogLikelihoodKernel, planOf, riskSetMeans } from './_cox-plan.ts'
import { summariseCox } from './_cox-summary.ts'
import { entryTimes, type SurvivalSample, survivalSample } from './data.ts'

export type { BaselineHazard, CoxTies } from './_cox-plan.ts'

/** Covariates with survival times: what the Cox model is fitted to. */
export interface CoxData {
  readonly sample: SurvivalSample
  /** The covariates, row-major `n x p`. */
  readonly x: Float64Array
  readonly p: number
  /** The stratum of every subject (all 0 when there are none). */
  readonly strata: Float64Array
  readonly names: readonly string[]
  /** When each row enters the risk set, at risk over `(entry, time]`; absent: every row from the start. */
  readonly entry?: Float64Array
  /** The subject of each row, when a subject has several (absent: one row each). */
  readonly id?: Float64Array
}

/** Options of {@link coxData}. */
export interface CoxDataOptions {
  /** A baseline hazard for each value. */
  readonly strata?: TensorLike
  /** The covariate names. */
  readonly names?: readonly string[]
  /** When each row starts to be at risk (late entry, or the start of an interval): at risk over `(entry, time]`. */
  readonly entry?: TensorLike
  /** The subject of each row, for records split into intervals; a subject's intervals must not overlap. */
  readonly id?: TensorLike
}

/** Throw when two rows of one subject cover the same time. */
function checkIntervals(id: Float64Array, entry: Float64Array | undefined, time: Float64Array): void {
  const start = (i: number): number => entry?.[i] ?? 0
  const n = id.length
  // The rows by subject and then by start: a stable sort by start, then a stable sort of that by subject.
  const byStart = argsort(entry === undefined ? zeros([n]) : fromStorage(entry, [n], 'float64'))
  const order = toFlat(take(byStart, argsort(take(fromStorage(id, [n], 'float64'), byStart))))
  for (let k = 1; k < order.length; k++) {
    const previous = order[k - 1] as number
    const next = order[k] as number
    if (id[previous] === id[next] && start(next) < (time[previous] as number))
      throw new OmaiError(
        'value',
        `coxData: subject ${id[next]} is in two rows at once: (${start(previous)}, ${time[previous]}] and (${start(next)}, ${time[next]}]`,
      )
  }
}

/**
 * Read the data of a Cox model. A row is one subject followed from time 0 to `time`; with `entry` it is at risk over
 * `(entry, time]` only, which is late entry (left truncation) with one row per subject, and covariates that change over
 * time with one row per interval (`id` says whose, and `event` is 1 in the interval the event ends).
 *
 * @param time - Observed times (the end of each row's interval).
 * @param event - Event indicators (omitted: all events).
 * @param x - Covariates `[n, p]` (a vector is one covariate).
 * @param options - `strata`, the covariate `names`, `entry` times and the subject `id` of each row.
 * @returns The data.
 * @throws OmaiError with code `shape` when the lengths disagree, and `value` for an entry that is not before its time or
 *   two intervals of one subject that overlap.
 * @example
 * ```ts
 * import { coxData } from 'omai-engine/survival'
 * coxData([1, 2, 3], [1, 0, 1], [[0.5], [1], [2]]).p // => 1
 * // Subject 0 is exposed from time 2 on; subject 1 enters late, at time 1.
 * const d = coxData([2, 5, 4], [0, 1, 1], [0, 1, 0], { entry: [0, 2, 1], id: [0, 0, 1] })
 * Array.from(d.entry ?? []) // => [0, 2, 1]
 * ```
 */
export function coxData(
  time: TensorLike,
  event: TensorLike | undefined,
  x: TensorLike,
  options: CoxDataOptions = {},
): CoxData {
  const sample = survivalSample(time, event, 'coxData')
  const t = asTensor(x)
  const n = t.shape[0] ?? 0
  const p = t.shape.length === 1 ? 1 : (t.shape[1] ?? 0)
  if (n !== sample.n || p < 1) throw new OmaiError('shape', `coxData: ${n} covariate rows for ${sample.n} times`)
  const strata =
    options.strata === undefined ? new Float64Array(n) : Float64Array.from(toFlat(asTensor(options.strata)))
  if (strata.length !== n) throw new OmaiError('shape', `coxData: ${strata.length} strata for ${n} subjects`)
  const names = options.names ?? Array.from({ length: p }, (_, j) => `x${j}`)
  if (names.length !== p) throw new OmaiError('shape', `coxData: ${names.length} names for ${p} covariates`)
  const entry = options.entry === undefined ? undefined : entryTimes(options.entry, sample, 'coxData')
  const id = options.id === undefined ? undefined : Float64Array.from(toFlat(asTensor(options.id)))
  if (id !== undefined) {
    if (id.length !== n) throw new OmaiError('shape', `coxData: ${id.length} ids for ${n} rows`)
    checkIntervals(id, entry, sample.time)
  }
  return {
    sample,
    x: Float64Array.from(toFlat(t)),
    p,
    strata,
    names,
    ...(entry === undefined ? {} : { entry }),
    ...(id === undefined ? {} : { id }),
  }
}

/** The Cox partial likelihood as a smooth problem, with the views the fit and its inference need. */
export interface CoxProblem extends SmoothProblem {
  /** The number of coefficients. */
  readonly p: number
  /** The partial log-likelihood (without the ridge penalty) at `beta`. */
  logLikelihood(beta: ArrayLike<number>): number
  /** The score: the gradient of the partial log-likelihood at `beta`. */
  score(beta: ArrayLike<number>): number[]
  /** The observed information (minus the Hessian of the penalised partial log-likelihood), row-major `p x p`. */
  information(beta: ArrayLike<number>): Float64Array
}

/** Options of {@link coxProblem}. */
export interface CoxProblemOptions {
  /** Tied event times: `'efron'` (default) or `'breslow'`. */
  readonly ties?: CoxTies
  /** A ridge penalty: `ridge / 2 |beta|^2` is added to the objective, which is the mean negative partial log-likelihood. */
  readonly ridge?: number
}

/**
 * The Cox partial likelihood as a {@link SmoothProblem}: the objective is the negative partial log-likelihood per
 * subject plus `ridge / 2 |beta|^2`, written in differentiable tensor operations (a reverse cumulative sum gives every
 * risk set's total in one pass), so its gradient and Hessian come from autodiff and any smooth solver can minimise it.
 * With the log-likelihood `sum_i delta_i x_i beta - sum_slots log(R_t - (k / d_t) D_t)`, where `R_t` is the sum of
 * `exp(x beta)` over the risk set at `t`, `D_t` the sum over the `d_t` events tied at `t` and `k = 0 .. d_t - 1`
 * (Efron; Breslow takes `k = 0` throughout).
 *
 * @param data - The data.
 * @param options - `ties` and `ridge`.
 * @returns The problem, starting at `beta = 0`.
 * @example
 * ```ts
 * import { coxData, coxProblem } from 'omai-engine/survival'
 * const prob = coxProblem(coxData([1, 2, 3, 4], [1, 1, 1, 0], [0, 1, 2, 3]), { ties: 'breslow' })
 * Number(prob.logLikelihood([0]).toFixed(4)) // => -3.1781
 * ```
 */
export function coxProblem(data: CoxData, options: CoxProblemOptions = {}): CoxProblem {
  const ties = options.ties ?? 'efron'
  const ridge = options.ridge ?? 0
  if (!(ridge >= 0)) throw new OmaiError('value', `coxProblem: ridge must be >= 0, got ${ridge}`)
  const plan = planOf(data)
  const { n, p } = plan
  if (plan.slotGroup.length === 0) throw new OmaiError('value', 'coxProblem: needs at least one event')
  const X = fromStorage(plan.x, [n, p], 'float64')
  const kernel = coxLogLikelihoodKernel(plan, ties)
  const logLik = (b: Value): Value => kernel(matmul(X, b))
  const objective = (b: Value): Value => {
    const nll = mul(neg(logLik(b)), 1 / n)
    return ridge === 0 ? nll : add(nll, mul(sum(square(b)), ridge / 2))
  }
  const asVector = (beta: ArrayLike<number>): Tensor => tensor(Array.from(beta))
  return {
    objective,
    x0: new Array<number>(p).fill(0),
    p,
    logLikelihood: (beta) => toFlat(logLik(asVector(beta)))[0] ?? Number.NaN,
    score: (beta) => {
      const g = valueAndGrad((b: Value) => logLik(b))(asVector(beta)).grad as Value
      return toFlat(g)
    },
    information: (beta) => {
      const h = toFlat(hessian(objective)(asVector(beta)))
      return Float64Array.from(h, (v) => v * n)
    },
  }
}

/** The hyperparameters of {@link coxPh}. */
export interface CoxHyper {
  /** Tied event times: `'efron'` (default) or `'breslow'`. */
  readonly ties: CoxTies
  /** A ridge penalty on the coefficients (default 0). */
  readonly ridge: number
  /**
   * The solver, a value of `smoothSolvers.space` (default Newton to a gradient tolerance of 1e-10, which reproduces
   * the reference fits; any other smooth solver reaches the same optimum).
   */
  readonly solver: SpaceValue
  /** The step budget of the solver (default 100). */
  readonly maxIterations: number
  /** The confidence level of the intervals (default 0.95). */
  readonly level: number
}

/** The default hyperparameters of {@link coxPh}. */
export const coxDefaults: CoxHyper = {
  ties: 'efron',
  ridge: 0,
  solver: { kind: 'newton', gradTol: 1e-10 },
  maxIterations: 100,
  level: 0.95,
}

/**
 * The traced solver run that fits a Cox model: the solver of the slot minimising {@link coxProblem}, logging
 * `solver/objective`, `solver/gradNorm` and `solver/step` per step.
 *
 * @param data - The data.
 * @param hyper - The hyperparameters (defaults filled in).
 * @param key - The run's key.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { coxAlgorithm, coxData } from 'omai-engine/survival'
 * import { key } from 'omai-engine/random'
 * coxAlgorithm(coxData([1, 2, 3, 4], [1, 1, 1, 0], [0, 1, 2, 3]), {}, key(0)).name // => 'newton'
 * ```
 */
export function coxAlgorithm(
  data: CoxData,
  hyper: Partial<CoxHyper> = {},
  key: Key = makeKey(0),
): ReturnType<typeof declaredSolver> {
  const h = { ...coxDefaults, ...hyper }
  return declaredSolver(coxProblem(data, { ties: h.ties, ridge: h.ridge }), h.solver, key)
}

/** One coefficient of a fitted Cox model. */
export interface CoxCoefficient {
  readonly name: string
  readonly coefficient: number
  readonly standardError: number
  readonly z: number
  readonly pValue: number
  /** `exp(coefficient)`, the hazard ratio of a unit increase. */
  readonly hazardRatio: number
  /** The interval of the coefficient at the fit's level. */
  readonly lower: number
  readonly upper: number
  /** The interval of the hazard ratio. */
  readonly hazardRatioLower: number
  readonly hazardRatioUpper: number
}

/** A fitted Cox model. */
export interface CoxFit {
  readonly coefficients: readonly CoxCoefficient[]
  readonly beta: readonly number[]
  /** The covariance of the coefficients: the inverse observed information. */
  readonly covariance: readonly (readonly number[])[]
  readonly logLikelihood: number
  readonly nullLogLikelihood: number
  /** Likelihood-ratio, Wald and score tests of all coefficients being zero. */
  readonly likelihoodRatio: TestResult
  readonly wald: TestResult
  readonly score: TestResult
  /** Harrell's C of the linear predictor. */
  readonly concordance: number
  readonly baseline: readonly BaselineHazard[]
  readonly ties: CoxTies
  /** Rows of the data. */
  readonly n: number
  /** Distinct subjects: the rows, unless the data give an `id` to each. */
  readonly nSubjects: number
  readonly nEvents: number
  readonly iterations: number
  readonly converged: boolean
  /** How the solver's run ended: `diverged` when the likelihood was lost. */
  readonly status: RunStatus
  readonly names: readonly string[]
}

/**
 * Fit a Cox proportional hazards model (R's `coxph`, lifelines' `CoxPHFitter`, statsmodels' `PHReg`): the partial
 * likelihood is minimised by the solver of the slot (Newton by default), and the covariance, tests, concordance and
 * Breslow's baseline hazard are computed at the optimum.
 *
 * @param data - The data from {@link coxData}.
 * @param hyper - `ties`, `ridge`, `solver`, `maxIterations` and `level`.
 * @param run - Run options (`key`, `tracer`, `policy`, `parent`) to record the solver's steps.
 * @returns The fit.
 * @throws OmaiError with code `value` when there is no event.
 * @index function Cox proportional hazards fit with Breslow or Efron ties.
 * @example
 * ```ts
 * import { coxData, coxPh } from 'omai-engine/survival'
 * const fit = coxPh(coxData([1, 2, 3, 4, 5, 6], [1, 1, 0, 1, 1, 1], [0.1, 0.8, 0.3, 1.5, 1.1, 2.0]))
 * fit.converged // => true
 * fit.coefficients[0]?.hazardRatio !== undefined // => true
 * ```
 */
export function coxPh(
  data: CoxData,
  hyper: Partial<CoxHyper> = {},
  run: Partial<Pick<RunOptions, 'key' | 'tracer' | 'policy' | 'parent'>> = {},
): CoxFit {
  const h = { ...coxDefaults, ...hyper }
  const problem = coxProblem(data, { ties: h.ties, ridge: h.ridge })
  const key = resolveKey(run, 'coxPh')
  const algorithm = declaredSolver(problem, h.solver, key)
  const result = runAlgorithm(algorithm, { ...run, key, maxSteps: h.maxIterations })
  const beta = smoothSolvers.params(h.solver, result.state).x
  return {
    ...summariseCox(data, problem, beta, h.level),
    ties: h.ties,
    iterations: (result as { steps?: number }).steps ?? 0,
    converged: result.status === 'converged',
    status: result.status,
  }
}

/**
 * The baseline cumulative hazard of a stratum at a time (a step function, 0 before the first event).
 *
 * @param fit - The fit.
 * @param t - The time.
 * @param stratum - The stratum (default 0).
 * @returns `H0(t)`.
 * @index function The baseline cumulative hazard of a stratum at a time.
 * @example
 * ```ts
 * import { baselineHazardAt, coxData, coxPh } from 'omai-engine/survival'
 * const fit = coxPh(coxData([1, 2, 3, 4], [1, 1, 1, 0], [0.2, 0.9, 0.4, 1.3]))
 * baselineHazardAt(fit, 0.5) // => 0
 * ```
 */
export function baselineHazardAt(fit: Pick<CoxFit, 'baseline'>, t: number, stratum = 0): number {
  const b = fit.baseline.find((s) => s.stratum === stratum)
  if (b === undefined) return Number.NaN
  let value = 0
  for (let k = 0; k < b.time.length && (b.time[k] ?? Number.POSITIVE_INFINITY) <= t; k++)
    value = b.cumulativeHazard[k] ?? value
  return value
}

/**
 * The survival function of a subject with covariates `x` at the given times, `exp(-H0(t) exp(x beta))`.
 *
 * @param fit - The fit.
 * @param x - The subject's covariates (length `p`).
 * @param times - The times.
 * @param stratum - The stratum (default 0).
 * @returns `S(t | x)` for each time.
 * @index function Survival curve of a subject under a Cox model.
 * @example
 * ```ts
 * import { coxData, coxPh, coxPredictSurvival } from 'omai-engine/survival'
 * const fit = coxPh(coxData([1, 2, 3, 4], [1, 1, 1, 0], [0.2, 0.9, 0.4, 1.3]))
 * coxPredictSurvival(fit, [0.5], [0, 10])[0] // => 1
 * ```
 */
export function coxPredictSurvival(
  fit: Pick<CoxFit, 'baseline' | 'beta'>,
  x: TensorLike,
  times: TensorLike,
  stratum = 0,
): number[] {
  const timesFlat = toVector(times, 'coxPredictSurvival')
  const xFlat = toVector(x, 'coxPredictSurvival')
  let eta = 0
  for (let j = 0; j < fit.beta.length; j++) eta += (xFlat[j] ?? 0) * (fit.beta[j] ?? 0)
  const risk = Math.exp(eta)
  return Array.from(timesFlat, (t) => Math.exp(-baselineHazardAt(fit, t, stratum) * risk))
}

/**
 * Schoenfeld residuals of a fitted Cox model: at each event, the covariates of the subject who failed minus their
 * average over the risk set weighted by `exp(x beta)` (Breslow's form, also what statsmodels' `PHReg` reports). They
 * average to zero under proportional hazards, and a trend of a covariate's residuals against time is evidence that its
 * effect changes with time.
 *
 * @param data - The data the model was fitted to.
 * @param beta - The coefficients.
 * @returns An `n x p` tensor in the order of the data, with `NaN` rows for censored subjects.
 * @index function Schoenfeld residuals of a fitted Cox model.
 * @example
 * ```ts
 * import { coxData, coxPh, schoenfeldResiduals } from 'omai-engine/survival'
 * const data = coxData([1, 2, 3, 4], [1, 1, 1, 0], [0.2, 0.9, 0.4, 1.3])
 * const r = schoenfeldResiduals(data, coxPh(data).beta)
 * r.shape // => [4, 1]
 * ```
 */
export function schoenfeldResiduals(data: CoxData, beta: TensorLike): Tensor {
  const betaFlat = toVector(beta, 'schoenfeldResiduals')
  const plan = planOf(data)
  const { n, p } = plan
  const e = new Float64Array(n)
  for (let k = 0; k < n; k++) {
    let eta = 0
    for (let j = 0; j < p; j++) eta += (plan.x[k * p + j] ?? 0) * (betaFlat[j] ?? 0)
    e[k] = Math.exp(eta)
  }
  const means = riskSetMeans(plan, e)
  const out = new Float64Array(n * p).fill(Number.NaN)
  for (let g = 0; g < plan.groupStart.length; g++) {
    for (let k = plan.groupStart[g] ?? 0; k < (plan.groupEnd[g] ?? 0); k++) {
      if (plan.event[k] !== 1) continue
      const i = plan.order[k] ?? 0
      for (let j = 0; j < p; j++) out[i * p + j] = (plan.x[k * p + j] ?? 0) - (means[g * p + j] ?? 0)
    }
  }
  return fromStorage(out, [n, p], 'float64')
}

/**
 * Martingale residuals of a fitted Cox model, `delta_i - (H0(t_i) - H0(entry_i)) exp(x_i beta)`: the observed minus the
 * expected number of events of each row (they sum to zero and lie in `(-Infinity, 1]`), the residuals to plot against
 * a covariate to see its functional form. With several rows to a subject, a subject's residual is the sum of its rows'.
 *
 * @param data - The data the model was fitted to.
 * @param fit - The fit.
 * @returns One residual per row, in the order of the data.
 * @example
 * ```ts
 * import { coxData, coxPh, martingaleResiduals } from 'omai-engine/survival'
 * const data = coxData([1, 2, 3, 4], [1, 1, 1, 0], [0.2, 0.9, 0.4, 1.3])
 * martingaleResiduals(data, coxPh(data, { ties: 'breslow' })).length // => 4
 * ```
 */
export function martingaleResiduals(data: CoxData, fit: Pick<CoxFit, 'beta' | 'baseline'>): number[] {
  const { sample, strata, p } = data
  return Array.from({ length: sample.n }, (_, i) => {
    let eta = 0
    for (let j = 0; j < p; j++) eta += (data.x[i * p + j] ?? 0) * (fit.beta[j] ?? 0)
    const stratum = strata[i] ?? 0
    const before = data.entry === undefined ? 0 : baselineHazardAt(fit, data.entry[i] ?? 0, stratum)
    return (sample.event[i] ?? 0) - (baselineHazardAt(fit, sample.time[i] ?? 0, stratum) - before) * Math.exp(eta)
  })
}
