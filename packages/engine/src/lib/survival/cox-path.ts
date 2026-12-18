/**
 * Elastic-net Cox regression along a path of penalties (Simon, Friedman, Hastie and Tibshirani 2011, glmnet's coxnet):
 * the objective is the negative partial log-likelihood per subject (Breslow ties, strata as in `coxProblem`) plus
 * `lambda sum_j f_j (alpha |beta_j| + (1 - alpha) beta_j^2 / 2)` with a penalty factor `f_j` per covariate. Each
 * penalty is solved by proximal Newton rounds: the partial likelihood is replaced by its quadratic approximation in the
 * risk scores with a diagonal Hessian (working weights and responses in closed form), and the penalised weighted least
 * squares problem is solved by coordinate descent over an active set, warm-started from the previous penalty.
 * `cvCoxPath` chooses the penalty by cross-validation, scoring either by the cross-validated partial likelihood of
 * Verweij and van Houwelingen (1993) or by Harrell's concordance of the held-out folds.
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { kFold, splitIndices } from '../learn/model-selection/index.ts'
import { daxpy, ddot } from '../numerics/linalg/index.ts'
import type { Key } from '../random/index.ts'
import { exp, fromStorage, linspace, take, toFlat } from '../tensor/index.ts'
import { type TraceTarget, traceGrid } from '../trace/index.ts'
import { type CoxPlan, type CoxWorking, coxWorking, planOf } from './_cox-plan.ts'
import { concordanceIndex } from './concordance.ts'
import { type CoxData, coxData } from './cox.ts'

/** Options of {@link coxPath}. */
export interface CoxPathOptions extends TraceTarget {
  /** The elastic-net mixing: 1 is the lasso (default), 0 the ridge. */
  readonly alpha?: number
  /** The penalties, decreasing (default a log-spaced grid from the smallest penalty with all coefficients zero). */
  readonly lambdas?: readonly number[]
  /** The size of the default grid (default 50). */
  readonly nLambda?: number
  /** The end of the default grid relative to its start (default 0.01). */
  readonly ratio?: number
  /** Scale every covariate to unit variance before fitting (default true); the coefficients are returned unscaled. */
  readonly standardise?: boolean
  /** A penalty factor for each covariate (default 1; 0 leaves a covariate unpenalised). */
  readonly penaltyFactor?: readonly number[]
  /** The most proximal Newton rounds per penalty (default 25). */
  readonly maxRounds?: number
  /** Stop a penalty when no coefficient changes by more than this, relative to the largest (default 1e-7). */
  readonly tol?: number
}

/** The coefficients along a penalty path. */
export interface CoxPath {
  readonly lambdas: readonly number[]
  /** `coefs[k][j]`: covariate `j` at `lambdas[k]`, on the scale of the covariates as given. */
  readonly coefs: readonly (readonly number[])[]
  /** The number of non-zero coefficients at each penalty. */
  readonly df: readonly number[]
  /** The partial log-likelihood (Breslow ties) at each penalty. */
  readonly logLikelihood: readonly number[]
  /** The smallest penalty at which every penalised coefficient is zero. */
  readonly lambdaMax: number
  /** Whether the rounds settled at each penalty; false where `maxRounds` ran out first. */
  readonly converged: readonly boolean[]
}

/** The data of a path fit in the order the plan sorts it: scaled columns, times and strata. */
interface Sorted {
  readonly plan: CoxPlan
  readonly columns: readonly Float64Array[]
  readonly scale: Float64Array
}

function sortedData(data: CoxData, standardise: boolean): Sorted {
  const { sample, p } = data
  const n = sample.n
  const scale = new Float64Array(p).fill(1)
  const x = Float64Array.from(data.x)
  if (standardise)
    for (let j = 0; j < p; j++) {
      let mean = 0
      for (let i = 0; i < n; i++) mean += (x[i * p + j] ?? 0) / n
      let variance = 0
      for (let i = 0; i < n; i++) variance += ((x[i * p + j] ?? 0) - mean) ** 2 / n
      const sd = Math.sqrt(variance)
      scale[j] = sd > 0 ? sd : 1
      for (let i = 0; i < n; i++) x[i * p + j] = ((x[i * p + j] ?? 0) - mean) / (scale[j] ?? 1)
    }
  const plan = planOf({ sample, x, p, strata: data.strata, entry: data.entry })
  const columns = Array.from({ length: p }, (_, j) =>
    Float64Array.from({ length: n }, (_, k) => plan.x[k * p + j] ?? 0),
  )
  return { plan, columns, scale }
}

const soft = (z: number, t: number): number => (z > t ? z - t : z < -t ? z + t : 0)

/** The scores `X beta` of the sorted columns. */
function scores(columns: readonly Float64Array[], beta: Float64Array, n: number): Float64Array {
  const eta = new Float64Array(n)
  for (let j = 0; j < columns.length; j++) if (beta[j] !== 0) daxpy(beta[j] ?? 0, columns[j] ?? [], eta, eta)
  return eta
}

/**
 * Coordinate descent on `(1 / 2n) sum_k w_k (z_k - x_k beta)^2 + lambda sum_j f_j (alpha |beta_j| + (1 - alpha)
 * beta_j^2 / 2)`, a full sweep first and then sweeps over the non-zero coordinates until they settle, repeating the
 * full sweep to confirm; `beta` is updated in place.
 */
function weightedElasticNet(
  columns: readonly Float64Array[],
  w: Float64Array,
  z: Float64Array,
  beta: Float64Array,
  lambda: number,
  alpha: number,
  factor: readonly number[],
  tol: number,
): void {
  const n = z.length
  const p = columns.length
  const weighted = columns.map((c) => Float64Array.from(c, (v, k) => v * (w[k] ?? 0)))
  const curvature = weighted.map((wc, j) => ddot(wc, columns[j] ?? []) / n)
  const residual = Float64Array.from(z)
  for (let j = 0; j < p; j++) if (beta[j] !== 0) daxpy(-(beta[j] ?? 0), columns[j] ?? [], residual, residual)
  const sweep = (only: (j: number) => boolean): number => {
    let largest = 0
    for (let j = 0; j < p; j++) {
      if (!only(j)) continue
      const f = factor[j] ?? 1
      const old = beta[j] ?? 0
      const rho = ddot(weighted[j] ?? [], residual) / n + (curvature[j] ?? 0) * old
      const denominator = (curvature[j] ?? 0) + lambda * (1 - alpha) * f
      const next = denominator > 0 ? soft(rho, lambda * alpha * f) / denominator : 0
      if (next !== old) {
        daxpy(old - next, columns[j] ?? [], residual, residual)
        beta[j] = next
        largest = Math.max(largest, Math.abs(next - old) * Math.sqrt(curvature[j] ?? 0))
      }
    }
    return largest
  }
  const threshold = tol * 1e-2
  for (let outer = 0; outer < 100; outer++) {
    const change = sweep(() => true)
    for (let inner = 0; inner < 200 && sweep((j) => beta[j] !== 0) > threshold; inner++);
    if (change <= threshold) break
  }
}

/** The penalty term of the objective at `beta`. */
function penalty(beta: Float64Array, lambda: number, alpha: number, factor: readonly number[]): number {
  let total = 0
  for (let j = 0; j < beta.length; j++) {
    const b = beta[j] ?? 0
    total += (factor[j] ?? 1) * (alpha * Math.abs(b) + ((1 - alpha) * b * b) / 2)
  }
  return lambda * total
}

/** Solve one penalty by proximal Newton rounds from `start` (updated in place); says whether the rounds settled. */
function solvePenalty(
  s: Sorted,
  beta: Float64Array,
  lambda: number,
  alpha: number,
  factor: readonly number[],
  maxRounds: number,
  tol: number,
): { readonly logLikelihood: number; readonly converged: boolean } {
  const n = s.plan.n
  let eta = scores(s.columns, beta, n)
  let state: CoxWorking = coxWorking(s.plan, eta)
  let objective = -state.logLikelihood / n + penalty(beta, lambda, alpha, factor)
  for (let round = 0; round < maxRounds; round++) {
    const w = Float64Array.from(state.weight, (v) => Math.max(v, 1e-10))
    const z = Float64Array.from(eta, (v, k) => v + (state.gradient[k] ?? 0) / (w[k] ?? 1))
    const old = Float64Array.from(beta)
    const target = Float64Array.from(beta)
    weightedElasticNet(s.columns, w, z, target, lambda, alpha, factor, tol)
    // Halve the step until the penalised objective does not rise (the diagonal Hessian can overshoot).
    let step = 1
    let next = target
    let nextEta = eta
    let nextState = state
    let nextObjective = Number.POSITIVE_INFINITY
    for (let half = 0; half < 12; half++) {
      next = Float64Array.from(old, (v, j) => v + step * ((target[j] ?? 0) - v))
      nextEta = scores(s.columns, next, n)
      nextState = coxWorking(s.plan, nextEta)
      nextObjective = -nextState.logLikelihood / n + penalty(next, lambda, alpha, factor)
      if (nextObjective <= objective + 1e-12) break
      step /= 2
    }
    let change = 0
    let size = 0
    for (let j = 0; j < beta.length; j++) {
      change = Math.max(change, Math.abs((next[j] ?? 0) - (old[j] ?? 0)))
      size = Math.max(size, Math.abs(next[j] ?? 0))
      beta[j] = next[j] ?? 0
    }
    eta = nextEta
    state = nextState
    objective = nextObjective
    if (change <= tol * Math.max(size, 1e-3)) return { logLikelihood: state.logLikelihood, converged: true }
  }
  return { logLikelihood: state.logLikelihood, converged: false }
}

/**
 * The elastic-net Cox path: coefficients at a decreasing grid of penalties, each solved by proximal Newton rounds with
 * coordinate descent warm-started from the one before. The objective at `lambda` is the negative partial log-likelihood
 * per subject (Breslow ties, with the strata of the data) plus `lambda sum_j f_j (alpha |beta_j| + (1 - alpha) beta_j^2
 * / 2)` on the standardised covariates, so with `alpha = 0` and the covariates left as given it is `coxProblem`'s ridge
 * objective with `ridge = lambda`. The first penalty of the default grid is the smallest one with all penalised
 * coefficients zero.
 *
 * @param data - The data from `coxData`.
 * @param options - `alpha`, `lambdas` or `nLambda` and `ratio`, `standardise`, `penaltyFactor`, `maxRounds` and `tol`;
 * `tracer`, `policy` and `parent` record a step per penalty.
 * @returns The penalties, the coefficients, the number of non-zero ones, the partial log-likelihood and whether the
 * rounds settled at each.
 * @throws OmaiError with code `value` for an `alpha` outside [0, 1], a penalty factor of the wrong length or negative, or no event.
 * @index function Elastic-net Cox regression path over a decreasing grid of penalties.
 * @example
 * ```ts
 * import { coxData, coxPath } from 'omai-engine/survival'
 * const data = coxData([1, 2, 3, 4, 5, 6, 7, 8], [1, 1, 0, 1, 1, 0, 1, 1], [[0.1, 1], [0.9, 0], [0.3, 1], [1.5, 0], [1.1, 1], [2.0, 0], [0.2, 1], [1.7, 0]])
 * const path = coxPath(data, { nLambda: 5 })
 * path.df[0] // => 0
 * path.lambdas.length // => 5
 * ```
 */
export function coxPath(data: CoxData, options: CoxPathOptions = {}): CoxPath {
  return traceGrid(
    'coxPath',
    options,
    {
      lambda: { description: 'the penalty at this point of the path' },
      logLikelihood: { description: 'the partial log-likelihood at this penalty', direction: 'higher' },
      df: { description: 'number of non-zero coefficients at this penalty' },
      converged: { description: '1 when the rounds at this penalty settled, 0 when they ran out' },
    },
    () => fitCoxPath(data, options),
    (path) => ({
      lambda: path.lambdas,
      logLikelihood: path.logLikelihood,
      df: path.df,
      converged: path.converged.map(Number),
    }),
  )
}

/** The path itself, without the tape. */
function fitCoxPath(data: CoxData, options: CoxPathOptions): CoxPath {
  const alpha = options.alpha ?? 1
  if (!(alpha >= 0 && alpha <= 1)) throw new OmaiError('value', `coxPath: alpha must be in [0, 1], got ${alpha}`)
  const p = data.p
  const factor = options.penaltyFactor ?? Array.from({ length: p }, () => 1)
  if (factor.length !== p || factor.some((f) => !(f >= 0)))
    throw new OmaiError('value', `coxPath: penaltyFactor needs ${p} non-negative entries`)
  const s = sortedData(data, options.standardise ?? true)
  const n = s.plan.n
  if (s.plan.groupStart.length === 0) throw new OmaiError('value', 'coxPath: needs at least one event')
  const zero = new Float64Array(n)
  const start = coxWorking(s.plan, zero)
  let lambdaMax = 0
  for (let j = 0; j < p; j++) {
    if ((factor[j] ?? 1) === 0) continue
    lambdaMax = Math.max(
      lambdaMax,
      Math.abs(ddot(s.columns[j] ?? [], start.gradient)) / (n * Math.max(alpha, 1e-3) * (factor[j] ?? 1)),
    )
  }
  const nLambda = options.nLambda ?? 50
  const lambdas =
    options.lambdas ??
    (lambdaMax > 0
      ? toFlat(exp(linspace(Math.log(lambdaMax), Math.log(lambdaMax * (options.ratio ?? 0.01)), nLambda)))
      : toFlat(exp(linspace(0, 0, 1))))
  const beta = new Float64Array(p)
  const coefs: number[][] = []
  const df: number[] = []
  const logLikelihood: number[] = []
  const converged: boolean[] = []
  for (const lambda of lambdas) {
    const solved = solvePenalty(s, beta, lambda, alpha, factor, options.maxRounds ?? 25, options.tol ?? 1e-7)
    logLikelihood.push(solved.logLikelihood)
    converged.push(solved.converged)
    coefs.push(Array.from(beta, (b, j) => b / (s.scale[j] ?? 1)))
    df.push(beta.reduce((c, b) => c + (b !== 0 ? 1 : 0), 0))
  }
  return { lambdas, coefs, df, logLikelihood, lambdaMax, converged }
}

/** Options of {@link cvCoxPath}. */
export interface CvCoxPathOptions extends CoxPathOptions {
  /** The number of folds (default 5). */
  readonly folds?: number
  /**
   * How a penalty is scored on the held-out folds: `'verweij'` (default), the cross-validated partial likelihood
   * per held-out event, or `'concordance'`, Harrell's C of the held-out scores. Higher is better in both.
   */
  readonly criterion?: 'verweij' | 'concordance'
  /** The key of the shuffle that makes the folds. */
  readonly key?: Key
}

/** The cross-validated path. */
export interface CvCoxPath {
  readonly lambdas: readonly number[]
  /** The mean score of each penalty over the folds (higher is better). */
  readonly mean: readonly number[]
  /** The standard error of the mean over the folds. */
  readonly se: readonly number[]
  /** The penalty with the best mean score, and its index. */
  readonly best: number
  readonly bestIndex: number
  /** The largest penalty whose mean is within one standard error of the best, and its index. */
  readonly oneSe: number
  readonly oneSeIndex: number
  /** The path on the whole sample over the same penalties. */
  readonly path: CoxPath
}

function partialLogLikelihood(data: CoxData, beta: readonly number[]): number {
  const s = sortedData(data, false)
  const eta = scores(s.columns, Float64Array.from(beta), s.plan.n)
  return coxWorking(s.plan, eta).logLikelihood
}

function subset(data: CoxData, rows: Int32Array): CoxData {
  const n = data.sample.n
  const indices = Array.from(rows)
  const column = (values: ArrayLike<number>, width: number) =>
    take(fromStorage(Float64Array.from(values), width === 1 ? [n] : [n, width], 'float64'), indices, 0)
  return coxData(column(data.sample.time, 1), column(data.sample.event, 1), column(data.x, data.p), {
    strata: column(data.strata, 1),
    names: data.names,
    ...(data.entry === undefined ? {} : { entry: column(data.entry, 1) }),
    ...(data.id === undefined ? {} : { id: column(data.id, 1) }),
  })
}

/** The rows of the chosen subjects: with an `id`, a subject's rows stay together. */
function rowsOfSubjects(data: CoxData, subjects: readonly number[] | undefined, chosen: Int32Array): Int32Array {
  if (subjects === undefined) return chosen
  const wanted = new Set(Array.from(chosen, (i) => subjects[i] as number))
  return Int32Array.from(Array.from(data.id ?? [], (id, row) => (wanted.has(id) ? row : -1)).filter((row) => row >= 0))
}

/**
 * Choose the penalty of {@link coxPath} by K-fold cross-validation: the path is fitted on the whole sample to fix the
 * grid, then refitted on each training fold, and every penalty is scored on the held-out fold. With `'verweij'` the score
 * is `(l(beta_-f) - l_-f(beta_-f)) / d_f`, the partial log-likelihood of the whole sample minus that of the training
 * fold at the fold's coefficients, per event `d_f` of the fold, which gives every fold's risk sets their full size; with
 * `'concordance'` it is Harrell's C of the held-out scores. The best penalty maximises the mean, and `oneSe` is the
 * largest penalty within one standard error of it.
 *
 * @param data - The data from `coxData`.
 * @param options - The path options, `folds`, `criterion` and `key`; `tracer`, `policy` and `parent` record a step per
 * penalty.
 * @returns The penalties, the mean and standard error of the scores, the best and one-standard-error penalties and the whole-sample path.
 * @throws OmaiError with code `value` when there are fewer events than folds.
 * @index function Cross-validated penalty choice for the Cox path.
 * @example
 * ```ts
 * import { coxData, cvCoxPath } from 'omai-engine/survival'
 * const time = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
 * const x = [[0.1], [0.9], [0.3], [1.5], [1.1], [2.0], [0.2], [1.7], [0.6], [1.3]]
 * const cv = cvCoxPath(coxData(time, undefined, x), { nLambda: 4, folds: 2 })
 * cv.mean.length // => 4
 * ```
 */
export function cvCoxPath(data: CoxData, options: CvCoxPathOptions = {}): CvCoxPath {
  return traceGrid(
    'cvCoxPath',
    options,
    {
      lambda: { description: 'the penalty at this point of the path' },
      cvMean: { description: 'mean held-out score at this penalty', direction: 'higher', quantity: 'objective' },
      cvSe: { description: 'standard error of the held-out score over the folds', direction: 'lower' },
    },
    () => crossValidateCoxPath(data, options),
    (cv) => ({ lambda: cv.lambdas, cvMean: cv.mean, cvSe: cv.se }),
  )
}

/** The cross-validation itself, without the tape. */
function crossValidateCoxPath(data: CoxData, options: CvCoxPathOptions): CvCoxPath {
  const folds = options.folds ?? 5
  const criterion = options.criterion ?? 'verweij'
  const path = fitCoxPath(data, options)
  const lambdas = path.lambdas
  const n = data.sample.n
  let events = 0
  for (let i = 0; i < n; i++) events += data.sample.event[i] ?? 0
  if (events < folds) throw new OmaiError('value', `cvCoxPath: ${events} events for ${folds} folds`)
  // Folds are of subjects: rows of one subject (intervals of its follow-up) are not split between train and test.
  const subjects = data.id === undefined ? undefined : Array.from(new Set(data.id))
  const units = subjects?.length ?? n
  const splits = splitIndices(
    kFold(folds, { shuffle: true }),
    { n: units },
    resolveKey(options, 'crossValidateCoxPath'),
  )
  const scoresByFold = splits.map((split) => {
    const train = subset(data, rowsOfSubjects(data, subjects, split.train))
    const test = subset(data, rowsOfSubjects(data, subjects, split.test))
    let testEvents = 0
    for (let i = 0; i < test.sample.n; i++) testEvents += test.sample.event[i] ?? 0
    const fold = fitCoxPath(train, { ...options, lambdas })
    return fold.coefs.map((beta) => {
      if (criterion === 'verweij') {
        if (testEvents === 0) return Number.NaN
        return (partialLogLikelihood(data, beta) - partialLogLikelihood(train, beta)) / testEvents
      }
      const risk = Array.from({ length: test.sample.n }, (_, i) =>
        beta.reduce((sum, b, j) => sum + b * (test.x[i * test.p + j] ?? 0), 0),
      )
      try {
        const entry = test.entry === undefined ? {} : { entry: test.entry }
        return concordanceIndex(test.sample.time, test.sample.event, risk, entry).concordance
      } catch {
        return Number.NaN
      }
    })
  })
  const mean: number[] = []
  const se: number[] = []
  for (let k = 0; k < lambdas.length; k++) {
    const v = scoresByFold.map((row) => row[k] ?? Number.NaN).filter((x) => !Number.isNaN(x))
    const m = v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)
    mean.push(m)
    se.push(v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length) : Number.NaN)
  }
  let bestIndex = 0
  for (let k = 1; k < mean.length; k++)
    if ((mean[k] ?? Number.NEGATIVE_INFINITY) > (mean[bestIndex] ?? 0)) bestIndex = k
  const floor = (mean[bestIndex] ?? 0) - (se[bestIndex] ?? 0)
  const oneSeIndex = Math.max(
    0,
    mean.findIndex((m) => m >= floor),
  )
  return {
    lambdas,
    mean,
    se,
    best: lambdas[bestIndex] ?? Number.NaN,
    bestIndex,
    oneSe: lambdas[oneSeIndex] ?? Number.NaN,
    oneSeIndex,
    path,
  }
}
