/**
 * Fine and Gray's regression for the subdistribution hazard of competing risks: the covariates act on the hazard of
 * failing from one cause of interest while subjects that failed from another cause stay in the risk set, down-weighted
 * by the chance they would have been censored since (inverse probability of censoring weights from the Kaplan-Meier
 * curve of the censoring times). The weighted partial likelihood is a smooth objective of the coefficients
 * (`fineGrayProblem`, in differentiable tensor operations, so the solver slot takes any solver); `fineGray` adds the
 * robust sandwich covariance, Breslow's baseline cumulative subdistribution hazard and `fineGrayPredictIncidence`, the
 * predicted cumulative incidence of the cause. A positive coefficient raises the cumulative incidence of the cause.
 */

import { hessian } from '../autodiff/index.ts'
import { OmaiError, type TestResult } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { declaredSolver, type SmoothProblem, smoothSolvers } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  add,
  asTensor,
  cumsum,
  div,
  equal,
  exp,
  expandDims,
  fromStorage,
  greaterEqual,
  less,
  log,
  logicalAnd,
  matmul,
  max,
  mul,
  neg,
  square,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  toVector,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { type RunOptions, type RunStatus, runAlgorithm } from '../trace/index.ts'
import { chiSquareTest, inverseSpd, normPpf, normSf, quadraticForm, rowsOfMatrix } from './_util.ts'
import { survivalSample } from './data.ts'
import { kaplanMeier, survivalAt } from './kaplan-meier.ts'

/** Competing-risks data with covariates: what the Fine-Gray model is fitted to. */
export interface FineGrayData {
  readonly n: number
  readonly time: Float64Array
  /** The cause that ended each subject's follow-up: 1, 2, ... or 0 for censoring. */
  readonly cause: Int32Array
  /** The cause the model is for. */
  readonly of: number
  /** The covariates, row-major `n x p`. */
  readonly x: Float64Array
  readonly p: number
  readonly names: readonly string[]
}

/**
 * Read the data of a Fine-Gray model.
 *
 * @param time - Observed times.
 * @param cause - The cause that ended each subject's follow-up: 1, 2, ... or 0 for censoring.
 * @param x - Covariates `[n, p]` (a vector is one covariate).
 * @param options - `cause`, the cause of interest (default 1), and the covariate `names`.
 * @returns The data.
 * @throws OmaiError with code `shape` when the lengths disagree and `value` for a cause that is not a non-negative integer or a cause of interest never seen.
 * @index function Read the data of a Fine-Gray model.
 * @example
 * ```ts
 * import { fineGrayData } from 'omai-engine/survival'
 * fineGrayData([1, 2, 3], [1, 2, 0], [[0.5], [1], [2]]).p // => 1
 * ```
 */
export function fineGrayData(
  time: TensorLike,
  cause: TensorLike,
  x: TensorLike,
  options: { readonly cause?: number; readonly names?: readonly string[] } = {},
): FineGrayData {
  const sample = survivalSample(time, undefined, 'fineGrayData')
  const c = Int32Array.from(toFlat(asTensor(cause)))
  if (c.length !== sample.n) throw new OmaiError('shape', `fineGrayData: ${c.length} causes for ${sample.n} times`)
  c.forEach((v, i) => {
    if (!Number.isInteger(v) || v < 0)
      throw new OmaiError('value', `fineGrayData: cause ${i} must be a non-negative integer, got ${v}`)
  })
  const t = asTensor(x)
  const n = t.shape[0] ?? 0
  const p = t.shape.length === 1 ? 1 : (t.shape[1] ?? 0)
  if (n !== sample.n || p < 1) throw new OmaiError('shape', `fineGrayData: ${n} covariate rows for ${sample.n} times`)
  const of = options.cause ?? 1
  if (!c.includes(of)) throw new OmaiError('value', `fineGrayData: the cause of interest ${of} is never seen`)
  const names = options.names ?? Array.from({ length: p }, (_, j) => `x${j}`)
  if (names.length !== p) throw new OmaiError('shape', `fineGrayData: ${names.length} names for ${p} covariates`)
  return { n, time: sample.time, cause: c, of, x: Float64Array.from(toFlat(t)), p, names }
}

/** What the likelihood and its inference read of the data, built once: the weighted risk sets as a matrix. */
interface FineGrayPlan {
  readonly n: number
  readonly p: number
  readonly x: Tensor
  /** The distinct times of failures from the cause, ascending. */
  readonly times: Float64Array
  /** Failures from the cause at each time `[K]`. */
  readonly d: Tensor
  /** The weight of subject j in the risk set at time k `[K, n]`: 1 at risk, the censoring ratio for a competing failure before, else 0. */
  readonly weights: Tensor
  /** 1 where subject j fails from the cause at time k `[K, n]`. */
  readonly failures: Tensor
  /** 1 for each subject that failed from the cause `[n]`. */
  readonly event: Tensor
}

function planOf(data: FineGrayData): FineGrayPlan {
  const { n, p, time, cause, of } = data
  const times = Float64Array.from(new Set(time.filter((_, i) => cause[i] === of))).sort()
  const K = times.length
  // The censoring distribution: Kaplan-Meier with the censorings as the events.
  const censoring = kaplanMeier(
    time,
    Uint8Array.from(cause, (v) => (v === 0 ? 1 : 0)),
  )
  const atTimes = Float64Array.from(times, (t) => survivalAt(censoring, t))
  const atSubjects = Float64Array.from(time, (t) => survivalAt(censoring, t))
  const T = fromStorage(time, [1, n], 'float64')
  const Tk = fromStorage(times, [K, 1], 'float64')
  const competing = fromStorage(
    Float64Array.from(cause, (v) => (v !== 0 && v !== of ? 1 : 0)),
    [1, n],
    'float64',
  )
  const alive = greaterEqual(T, Tk)
  const ratio = where(
    greaterEqual(fromStorage(atSubjects, [1, n], 'float64'), 1e-300),
    div(fromStorage(atTimes, [K, 1], 'float64'), fromStorage(atSubjects, [1, n], 'float64')),
    0,
  )
  const weights = where(alive, 1, where(logicalAnd(less(T, Tk), competing), ratio, 0)) as Tensor
  const event = fromStorage(
    Float64Array.from(cause, (v) => (v === of ? 1 : 0)),
    [n],
    'float64',
  )
  const failures = mul(where(equal(T, Tk), 1, 0), expandDims(event, 0)) as Tensor
  return {
    n,
    p,
    x: fromStorage(data.x, [n, p], 'float64'),
    times,
    d: sum(failures, 1) as Tensor,
    weights,
    failures,
    event,
  }
}

/** The log of the weighted risk-set sums at every failure time, with the largest linear predictor taken out for stability. */
function logRiskSums(plan: FineGrayPlan, eta: Value): Value {
  const top = max(eta)
  return add(log(matmul(plan.weights, exp(sub(eta, top)))), top)
}

/** The Fine-Gray weighted partial likelihood as a smooth problem, with the views the fit and its inference need. */
export interface FineGrayProblem extends SmoothProblem {
  /** The number of coefficients. */
  readonly p: number
  /** The weighted partial log-likelihood (without the ridge penalty) at `beta`. */
  logLikelihood(beta: ArrayLike<number>): number
  /** The observed information (minus the Hessian of the penalised log-likelihood), row-major `p x p`. */
  information(beta: ArrayLike<number>): Float64Array
  /** The score of each subject `[n, p]`: its failure's covariate minus the risk-set average, less its share of the compensator; they sum to the score. */
  scores(beta: ArrayLike<number>): Tensor
  /** The baseline cumulative subdistribution hazard (Breslow) at each failure time. */
  baseline(beta: ArrayLike<number>): { readonly time: number[]; readonly cumulativeHazard: number[] }
}

/**
 * The Fine-Gray weighted partial likelihood as a {@link SmoothProblem}: the objective is the negative weighted partial
 * log-likelihood per subject plus `ridge / 2 |beta|^2`, `sum over failures of x beta - log(sum over the weighted risk
 * set of exp(x beta))` with Breslow's treatment of ties, in differentiable tensor operations so the gradient and Hessian
 * come from autodiff and any smooth solver can minimise it.
 *
 * @param data - The data from {@link fineGrayData}.
 * @param options - `ridge`, a penalty `ridge / 2 |beta|^2` added to the per-subject objective (default 0).
 * @returns The problem, starting at `beta = 0`.
 * @throws OmaiError with code `value` for a negative ridge.
 * @index function Fine-Gray weighted partial likelihood as a smooth problem.
 * @example
 * ```ts
 * import { fineGrayData, fineGrayProblem } from 'omai-engine/survival'
 * const data = fineGrayData([1, 2, 3, 4], [1, 2, 1, 0], [0, 1, 2, 3])
 * Number(fineGrayProblem(data).logLikelihood([0]).toFixed(4)) // => -2.4849
 * ```
 */
export function fineGrayProblem(data: FineGrayData, options: { readonly ridge?: number } = {}): FineGrayProblem {
  const ridge = options.ridge ?? 0
  if (!(ridge >= 0)) throw new OmaiError('value', `fineGrayProblem: ridge must be >= 0, got ${ridge}`)
  const plan = planOf(data)
  const { n, p } = plan
  const logLik = (b: Value): Value => {
    const eta = matmul(plan.x, b)
    return sub(sum(mul(plan.event, eta)), sum(mul(plan.d, logRiskSums(plan, eta))))
  }
  const objective = (b: Value): Value => {
    const nll = mul(neg(logLik(b)), 1 / n)
    return ridge === 0 ? nll : add(nll, mul(sum(square(b)), ridge / 2))
  }
  const asVector = (beta: ArrayLike<number>): Tensor => tensor(Array.from(beta))
  // The risk-set sums, averages and compensator increments at beta, as tensors: S0 [K], mean covariate [K, p].
  const risk = (beta: ArrayLike<number>): { eta: Value; e: Value; s0: Value; mean: Value; increment: Value } => {
    const eta = matmul(plan.x, asVector(beta))
    const e = exp(sub(eta, max(eta)))
    const s0 = matmul(plan.weights, e)
    const mean = div(matmul(plan.weights, mul(plan.x, expandDims(e, 1))), expandDims(s0, 1))
    return { eta, e, s0, mean, increment: div(plan.d, s0) }
  }
  return {
    objective,
    x0: zeros([p]),
    p,
    logLikelihood: (beta) => toFlat(logLik(asVector(beta)))[0] ?? Number.NaN,
    information: (beta) => Float64Array.from(toFlat(hessian(objective)(asVector(beta))), (v) => v * n),
    scores: (beta) => {
      const { e, mean, increment } = risk(beta)
      // M[k, i] = failure of i at k minus i's share of the compensator; the score of subject i is sum_k (x_i - mean_k) M[k, i].
      const m = sub(plan.failures, mul(mul(plan.weights, expandDims(e, 0)), expandDims(increment, 1)))
      const own = mul(plan.x, expandDims(sum(m, 0), 1))
      return sub(own, matmul(swapaxes(m, 0, 1), mean)) as Tensor
    },
    baseline: (beta) => {
      const { eta, s0 } = risk(beta)
      // The sums were shifted by the largest linear predictor to stay finite; the increments d_k / sum(W exp(eta)) undo it.
      const increments = mul(div(plan.d, s0), exp(neg(max(eta))))
      return { time: Array.from(plan.times), cumulativeHazard: Array.from(toFlat(cumsum(increments))) }
    },
  }
}

/** The hyperparameters of {@link fineGray}. */
export interface FineGrayHyper {
  /** A ridge penalty on the coefficients (default 0). */
  readonly ridge: number
  /** The solver, a value of `smoothSolvers.space` (default Newton to a gradient tolerance of 1e-10). */
  readonly solver: SpaceValue
  /** The step budget of the solver (default 100). */
  readonly maxIterations: number
  /** The confidence level of the intervals (default 0.95). */
  readonly level: number
}

/** The default hyperparameters of {@link fineGray}. */
export const fineGrayDefaults: FineGrayHyper = {
  ridge: 0,
  solver: { kind: 'newton', gradTol: 1e-10 },
  maxIterations: 100,
  level: 0.95,
}

/** One coefficient of a fitted Fine-Gray model. */
export interface FineGrayCoefficient {
  readonly name: string
  readonly coefficient: number
  /** From the robust covariance. */
  readonly standardError: number
  readonly z: number
  readonly pValue: number
  /** `exp(coefficient)`, the subdistribution hazard ratio of a unit increase. */
  readonly subdistributionHazardRatio: number
  readonly lower: number
  readonly upper: number
  readonly ratioLower: number
  readonly ratioUpper: number
}

/** A fitted Fine-Gray model. */
export interface FineGrayFit {
  readonly coefficients: readonly FineGrayCoefficient[]
  readonly beta: readonly number[]
  /** The robust sandwich covariance of the coefficients, which treats the censoring weights as known. */
  readonly covariance: readonly (readonly number[])[]
  /** The inverse observed information, for comparison with the sandwich. */
  readonly modelCovariance: readonly (readonly number[])[]
  /** The weighted partial log-likelihood at the fit and at zero (informative, not a true likelihood). */
  readonly logLikelihood: number
  readonly nullLogLikelihood: number
  /** A Wald test of all coefficients being zero, from the robust covariance. */
  readonly wald: TestResult
  /** The baseline cumulative subdistribution hazard (Breslow): a step function over the failure times of the cause. */
  readonly baseline: { readonly time: readonly number[]; readonly cumulativeHazard: readonly number[] }
  readonly cause: number
  readonly n: number
  /** Subjects that failed from the cause, from a competing cause, and were censored. */
  readonly nEvents: number
  readonly nCompeting: number
  readonly nCensored: number
  readonly iterations: number
  readonly converged: boolean
  /** How the solver's run ended: `diverged` when the likelihood was lost. */
  readonly status: RunStatus
  readonly names: readonly string[]
}

/**
 * Fit a Fine-Gray subdistribution hazard model (R's `cmprsk::crr`): the weighted partial likelihood is minimised by the
 * solver of the slot (Newton by default), and the robust covariance, the Wald test and Breslow's baseline cumulative
 * subdistribution hazard follow at the optimum. The covariance is the sandwich of the subjects' scores with the
 * censoring weights taken as known, which is conservative: Fine and Gray's own variance subtracts the part of it that the
 * estimation of those weights explains (the two agree without censoring).
 *
 * @param data - The data from {@link fineGrayData}.
 * @param hyper - `ridge`, `solver`, `maxIterations` and `level`.
 * @param run - Run options (`key`, `tracer`, `policy`, `parent`) to record the solver's steps.
 * @returns The fit.
 * @throws OmaiError with code `value` for a negative ridge.
 * @reference J. P. Fine and R. J. Gray, A proportional hazards model for the subdistribution of a competing risk, JASA 94 (1999).
 * @index function Fine-Gray regression for the subdistribution hazard of a competing risk.
 * @example
 * ```ts
 * import { fineGray, fineGrayData } from 'omai-engine/survival'
 * const time = [1, 2, 3, 4, 5, 6, 7, 8]
 * const cause = [1, 2, 1, 1, 2, 1, 0, 1]
 * const fit = fineGray(fineGrayData(time, cause, [0.2, 0.9, 0.4, 1.3, 0.1, 1.1, 0.7, 1.6]))
 * [fit.converged, fit.nEvents, fit.nCompeting] // => [true, 5, 2]
 * ```
 */
export function fineGray(
  data: FineGrayData,
  hyper: Partial<FineGrayHyper> = {},
  run: Partial<Pick<RunOptions, 'key' | 'tracer' | 'policy' | 'parent'>> = {},
): FineGrayFit {
  const h = { ...fineGrayDefaults, ...hyper }
  const problem = fineGrayProblem(data, { ridge: h.ridge })
  const key: Key = resolveKey(run, 'fineGray')
  const result = runAlgorithm(declaredSolver(problem, h.solver, key), { ...run, key, maxSteps: h.maxIterations })
  const beta = smoothSolvers.params(h.solver, result.state).x
  const p = problem.p
  const info = problem.information(beta)
  const bread = inverseSpd(info, p)
  const nan = new Float64Array(p * p).fill(Number.NaN)
  const modelCovariance = bread ?? nan
  // The sandwich: the bread (inverse information) around the outer product of the subjects' scores.
  const scores = problem.scores(beta)
  const meat = toFlat(matmul(swapaxes(scores, 0, 1), scores))
  const covariance =
    bread === undefined
      ? nan
      : Float64Array.from(
          toFlat(
            matmul(
              matmul(asTensor(rowsOfMatrix(bread, p)), fromStorage(Float64Array.from(meat), [p, p], 'float64')),
              asTensor(rowsOfMatrix(bread, p)),
            ),
          ),
        )
  const z = normPpf(0.5 + h.level / 2)
  const coefficients = beta.map((b, j): FineGrayCoefficient => {
    const se = Math.sqrt(covariance[j * p + j] ?? Number.NaN)
    return {
      name: data.names[j] ?? `x${j}`,
      coefficient: b,
      standardError: se,
      z: b / se,
      pValue: 2 * normSf(Math.abs(b / se)),
      subdistributionHazardRatio: Math.exp(b),
      lower: b - z * se,
      upper: b + z * se,
      ratioLower: Math.exp(b - z * se),
      ratioUpper: Math.exp(b + z * se),
    }
  })
  const covarianceRows = rowsOfMatrix(covariance, p)
  const wald = chiSquareTest(
    'Wald test',
    Number.isNaN(covariance[0] ?? Number.NaN) ? Number.NaN : quadraticForm(beta, inverseSpd(covariance, p) ?? nan, p),
    p,
    'robust covariance',
  )
  const count = (pick: (c: number) => boolean): number => data.cause.reduce((a, c) => a + (pick(c) ? 1 : 0), 0)
  return {
    coefficients,
    beta,
    covariance: covarianceRows,
    modelCovariance: rowsOfMatrix(modelCovariance, p),
    logLikelihood: problem.logLikelihood(beta),
    nullLogLikelihood: problem.logLikelihood(new Array<number>(p).fill(0)),
    wald,
    baseline: problem.baseline(beta),
    cause: data.of,
    n: data.n,
    nEvents: count((c) => c === data.of),
    nCompeting: count((c) => c !== 0 && c !== data.of),
    nCensored: count((c) => c === 0),
    iterations: (result as { steps?: number }).steps ?? 0,
    converged: result.status === 'converged',
    status: result.status,
    names: data.names,
  }
}

/**
 * The predicted cumulative incidence of the cause for a subject with covariates `x`: `1 - exp(-Lambda0(t) exp(x beta))`
 * with `Lambda0` the baseline cumulative subdistribution hazard (a step function, 0 before the first failure).
 *
 * @param fit - The fit.
 * @param x - The subject's covariates (length `p`).
 * @param times - The times.
 * @returns The cumulative incidence at each time.
 * @index function Predicted cumulative incidence from a Fine-Gray fit.
 * @example
 * ```ts
 * import { fineGray, fineGrayData, fineGrayPredictIncidence } from 'omai-engine/survival'
 * const fit = fineGray(fineGrayData([1, 2, 3, 4, 5, 6], [1, 2, 1, 1, 2, 1], [0.2, 0.9, 0.4, 1.3, 0.1, 1.1]))
 * fineGrayPredictIncidence(fit, [0.5], [0, 100])[0] // => 0
 * ```
 */
export function fineGrayPredictIncidence(
  fit: Pick<FineGrayFit, 'baseline' | 'beta'>,
  x: TensorLike,
  times: TensorLike,
): number[] {
  const timesFlat = toVector(times, 'fineGrayPredictIncidence')
  const xFlat = toVector(x, 'fineGrayPredictIncidence')
  const risk = Math.exp(fit.beta.reduce((a, b, j) => a + b * (xFlat[j] ?? 0), 0))
  return Array.from(timesFlat, (t) => {
    const k = fit.baseline.time.findLastIndex((s) => s <= t)
    return 1 - Math.exp(-(k < 0 ? 0 : (fit.baseline.cumulativeHazard[k] as number)) * risk)
  })
}
