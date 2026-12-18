/**
 * The solvers of the penalised GLM core: direct least squares (Cholesky, QR or SVD, including ridge for many penalties
 * from one SVD), elastic-net coordinate descent with duality gaps, iteratively reweighted least squares (Fisher
 * scoring) and quasi-Newton (L-BFGS, or OWL-QN for an L1 penalty), each traced. `chooseSolver` picks one for a problem
 * and says why.
 *
 * @index function Solvers of the penalised GLM core: Cholesky, QR, SVD, coordinate descent.
 */

import { type Json, OmaiError, toRows } from '../base/index.ts'
import type { DispersionFamily, Link } from '../dists/families/index.ts'
import { collecting, type MatrixView } from '../learn/index.ts'
import { cholesky, choSolve, ddot, dgemv, dnrm2, lstsq, pinv, svd, weightedGram } from '../numerics/linalg/index.ts'
import {
  type GlmProblem as FactoryProblem,
  fitGlm,
  type GlmState,
  type GlmStep,
  glmGradient,
  glmSmoothProblem,
  glmSolvers,
  lassoCoordinateDescentAlgorithm,
  lbfgs,
  owlqn,
  type SolverReached,
  type SolverRecord,
  smoothSolvers,
  solverRecordOf,
} from '../optim/index.ts'
import { key } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  add,
  fromStorage,
  matmul,
  mul,
  primalOf,
  square,
  sum,
  type Tensor,
  toFlat,
  toVector,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'
import { centre, type Design, interceptFor, matrixTensor, vectorTensor } from './design.ts'
import { penaltyFactorsOf, projectOutUnpenalised } from './penalty-factor.ts'

/** The solvers of the penalised GLM core. */
export type LinearSolver = 'auto' | 'cholesky' | 'qr' | 'svd' | 'irls' | 'coordinate-descent' | 'lbfgs' | 'owlqn'

const NAMED: readonly string[] = ['auto', 'cholesky', 'qr', 'svd', 'irls', 'coordinate-descent', 'lbfgs', 'owlqn']

/** The mode a solver configuration names. */
const kindOf = (config: SpaceValue): string => String((config as Readonly<Record<string, unknown>>)['kind'])

/**
 * Refuse a solver that is none of those there are: the table of `glmSolvers` reads a kind it does not know as its
 * default, so IRLS would run in its place without a word.
 */
function checkSolver(solver: LinearSolver | SpaceValue): void {
  const name = typeof solver === 'string' ? solver : kindOf(solver)
  if (typeof solver === 'string' && NAMED.includes(name)) return
  const kinds = glmSolvers.names
  if (!kinds.includes(name))
    throw new OmaiError(
      'value',
      `solveGlm: unknown solver '${name}': one of the names ${NAMED.join(', ')}, or of the kinds ${kinds.join(', ')}`,
    )
}

/**
 * A penalised GLM problem: minimise sum_i w_i d(y_i, mu_i) / (2 sum_i w_i) + alpha l1Ratio |beta|_1 +
 * alpha (1 - l1Ratio) / 2 |beta|^2 with mu = g^{-1}(x beta + b) and the intercept b unpenalised (scikit-learn's
 * scaling of the elastic net and of its GLMs).
 */
export interface GlmDesignProblem {
  readonly design: Design
  readonly family: DispersionFamily
  readonly link: Link
  readonly alpha: number
  readonly l1Ratio: number
  readonly fitIntercept: boolean
  /**
   * A non-negative weight per coefficient on both penalty terms (glmnet's `penalty.factor`): the penalty is
   * alpha sum_j f_j (l1Ratio |beta_j| + (1 - l1Ratio) beta_j^2 / 2). Default all 1; 0 leaves a coefficient unpenalised.
   */
  readonly penaltyFactor?: Float64Array
}

/** A solved GLM problem. */
export interface GlmSolution {
  readonly coef: Float64Array
  readonly intercept: number
  /** The solver that ran: a `LinearSolver` name, or the mode of `glmSolvers` a configuration named. */
  readonly solver: string
  readonly iterations: number
  readonly converged: boolean
  /** The penalised objective at the solution. */
  readonly objective: number
  /** The penalised objective after each iteration (one entry for direct solvers). */
  readonly history: readonly number[]
  /** The duality gap at the end (coordinate descent). */
  readonly gap?: number
  /** The iterates, the start first, with their objective (IRLS): for recording the model through training. */
  readonly path?: readonly GlmIterate[]
}

/** One iterate of an iterative GLM solve. */
export interface GlmIterate {
  readonly coef: readonly number[]
  readonly intercept: number
  readonly objective: number
}

/** Options of {@link solveGlm}. */
export interface SolveOptions extends Partial<Pick<RunOptions, 'key' | 'tracer' | 'policy' | 'parent'>> {
  /**
   * A named solver, or a configuration of `glmSolvers.space` (`{ kind: 'bfgs', gradTol: 1e-9 }`, a stochastic
   * `{ kind: 'gradient', optimiser: { kind: 'adam' } }`, and so on) for a smooth (unpenalised or ridge) problem. A
   * penalty with an L1 part is solved by `'lbfgs'` (which is OWL-QN then), `'owlqn'` or coordinate descent; any other mode
   * of `glmSolvers` (`newton`, `bfgs`, `conjugateGradient`, `gradientDescent`, ...), by name or as a configuration, is
   * refused for it.
   */
  readonly solver?: LinearSolver | SpaceValue
  readonly maxIter?: number
  readonly tol?: number
  /** A warm start: coefficients (and intercept). */
  readonly start?: { readonly coef: ArrayLike<number>; readonly intercept: number }
  /** Per-coefficient penalty factors of the coordinate descent (see {@link GlmDesignProblem.penaltyFactor}). */
  readonly penaltyFactor?: Float64Array
  /**
   * Called after every step with what the solver reached: how a caller records the fit. A direct solve and OWL-QN
   * call it once, with the solution; the last call is always at the solution.
   */
  readonly onStep?: (t: number, step: GlmStepRecord) => void
}

/** One step of a solve, as {@link SolveOptions.onStep} is given it. */
export interface GlmStepRecord {
  /** The coefficients after the step, the intercept apart. The solver's own array: copy it to keep it. */
  readonly coef: ArrayLike<number>
  readonly intercept: number
  /** The length of the step, where the solver takes steps. */
  readonly length?: number
  /** The learning rate of the step (the `gradient` mode only). */
  readonly lr?: number
  /** The Euclidean norm of the gradient, where the objective is smooth; computed when asked for. */
  gradNorm?(): number
  /** The solver's own records of the step, read when asked for. */
  record?(): SolverRecord
}

/** The length of the step between two sets of coefficients and intercepts. */
function stepLength(
  from: { readonly coef: ArrayLike<number>; readonly intercept: number },
  to: { readonly coef: ArrayLike<number>; readonly intercept: number },
): number {
  const moved = Float64Array.from(to.coef, (v, j) => v - (from.coef[j] ?? 0))
  return Math.hypot(dnrm2(moved), to.intercept - from.intercept)
}

const sumOf = (v: ArrayLike<number>): number => {
  let s = 0
  for (let i = 0; i < v.length; i++) s += v[i] ?? 0
  return s
}

const isLeastSquares = (p: GlmDesignProblem): boolean => p.family.name === 'gaussian' && p.link.name === 'identity'

/**
 * The solver the core picks for a problem, and why: least squares without an L1 penalty is a direct solve (Cholesky
 * of the normal equations when there are more rows than columns, else the SVD); least squares with an L1 penalty is
 * coordinate descent; any other family is IRLS (with coordinate descent inside it for an L1 penalty, as glmnet).
 *
 * @param problem - The problem.
 * @returns The solver and the reason.
 */
export function chooseSolver(problem: GlmDesignProblem): {
  readonly solver: Exclude<LinearSolver, 'auto'>
  readonly reason: string
} {
  const l1 = problem.alpha * problem.l1Ratio > 0
  if (isLeastSquares(problem)) {
    if (l1) return { solver: 'coordinate-descent', reason: 'least squares with an L1 penalty: coordinate descent' }
    return problem.design.x.n > problem.design.x.d
      ? { solver: 'cholesky', reason: 'least squares, more rows than columns: Cholesky of the normal equations' }
      : { solver: 'svd', reason: 'least squares, at least as many columns as rows: minimum-norm SVD solve' }
  }
  return l1
    ? { solver: 'irls', reason: `${problem.family.name} with an L1 penalty: IRLS with coordinate descent inside` }
    : { solver: 'irls', reason: `${problem.family.name} family: iteratively reweighted least squares` }
}

/** The penalised objective of a problem at given coefficients. */
export function glmObjective(problem: GlmDesignProblem, coef: ArrayLike<number>, intercept: number): number {
  const { x, y, w, offset } = problem.design
  const eta = new Float64Array(x.n)
  for (let i = 0; i < x.n; i++)
    eta[i] = intercept + (offset?.[i] ?? 0) + ddot(x.data.subarray(i * x.d, (i + 1) * x.d), coef)
  const mu = problem.link.inverse(vectorTensor(eta))
  const deviance = toFlat(primalOf(problem.family.deviance(vectorTensor(y), mu, vectorTensor(w))))[0] ?? 0
  let l1 = 0
  let l2 = 0
  for (let j = 0; j < coef.length; j++) {
    const f = problem.penaltyFactor?.[j] ?? 1
    l1 += f * Math.abs(coef[j] ?? 0)
    l2 += f * (coef[j] ?? 0) ** 2
  }
  return (
    deviance / (2 * sumOf(w)) + problem.alpha * problem.l1Ratio * l1 + (problem.alpha * (1 - problem.l1Ratio) * l2) / 2
  )
}

const isConfig = (solver: SolveOptions['solver']): solver is Exclude<SolveOptions['solver'], string | undefined> =>
  typeof solver === 'object' && solver !== null

/**
 * The problem as the GLM factory's problem of `optim`: the design, family, link and weights with the ridge part of the
 * penalty (a smooth problem; the lasso part has no mode of `glmSolvers`).
 *
 * @param problem - The problem.
 * @param start - Coefficients and intercept to start from.
 * @returns The factory problem, to be solved by any mode of `glmSolvers`.
 * @throws OmaiError `value` when the penalty has an L1 part: the message names the solvers that handle one, `'lbfgs'`
 *   (OWL-QN) and `'coordinateDescent'`.
 */
export function factoryProblem(problem: GlmDesignProblem, start?: SolveOptions['start']): FactoryProblem {
  if (problem.alpha * problem.l1Ratio > 0)
    throw new OmaiError(
      'value',
      "a penalty with an L1 part is non-smooth, and no mode of glmSolvers (newton, bfgs, conjugateGradient, gradientDescent, ...) minimises it: use solver 'lbfgs' (OWL-QN) or 'coordinateDescent'",
    )
  const { x, y, w } = problem.design
  return {
    x: fromStorage(x.data, [x.n, x.d], 'float64'),
    y,
    weights: w,
    ...(problem.design.offset === undefined ? {} : { offset: problem.design.offset }),
    family: problem.family,
    link: problem.link,
    fitIntercept: problem.fitIntercept,
    penalty: problem.penaltyFactor === undefined ? { l2: problem.alpha } : { matrix: ridgeMatrix(problem) },
    normalise: true,
    ...(start === undefined
      ? {}
      : { start: [...Array.from(start.coef), ...(problem.fitIntercept ? [start.intercept] : [])] }),
  }
}

/** The ridge penalty with per-coefficient factors as a diagonal matrix over every coordinate (the intercept's is 0). */
function ridgeMatrix(problem: GlmDesignProblem): Tensor {
  const d = problem.design.x.d
  const p = d + (problem.fitIntercept ? 1 : 0)
  const m = new Float64Array(p * p)
  for (let j = 0; j < d; j++) m[j * p + j] = problem.alpha * (problem.penaltyFactor?.[j] ?? 1)
  return matrixTensor(m, p, p)
}

/**
 * Solve a smooth penalised GLM with a mode of `glmSolvers`: the solver is the configuration, the model is the problem.
 *
 * @param problem - The problem (no L1 part).
 * @param config - A value of `glmSolvers.space`.
 * @param options - Iterations (default per mode), warm start and run options.
 * @returns The solution, with the objective after each step and the iterates (the start first).
 */
export function solveGlmWith(problem: GlmDesignProblem, config: SpaceValue, options: SolveOptions = {}): GlmSolution {
  // Coordinate descent is a mode of the table, but `solveGlm` runs it (the elastic net has an L1 part the table has not);
  // a kind that is none of the modes is refused there.
  if (kindOf(config) === 'coordinateDescent' || !glmSolvers.names.includes(kindOf(config)))
    return solveGlm(problem, { ...options, solver: config })
  const factory = factoryProblem(problem, options.start)
  const d = problem.design.x.d
  const { onStep } = options
  const stepped = (t: number, s: GlmStep): void =>
    onStep?.(t, {
      coef: s.x.subarray(0, d),
      intercept: problem.fitIntercept ? (s.x[d] ?? 0) : 0,
      length: s.length,
      ...(s.lr === undefined ? {} : { lr: s.lr }),
      gradNorm: () => s.gradNorm(),
      record: () => s.record(),
    })
  const fit = fitGlm(factory, config, {
    ...(options.maxIter === undefined ? {} : { maxSteps: options.maxIter }),
    key: options.key ?? key(0),
    ...runOf(options),
    ...(onStep === undefined ? {} : { onStep: stepped }),
  })
  const at = (x: ArrayLike<number>, objective: number): GlmIterate => ({
    coef: Array.from({ length: d }, (_, j) => x[j] ?? 0),
    intercept: problem.fitIntercept ? (x[d] ?? 0) : 0,
    objective,
  })
  const start =
    factory.start === undefined
      ? new Float64Array(d + (problem.fitIntercept ? 1 : 0))
      : toVector(factory.start, 'solveGlmWith')
  const history = toFlat(fit.history)
  const steps = toRows(toFlat(fit.path), history.length, fit.x.shape[0] ?? 0)
  return {
    coef: Float64Array.from(toFlat(fit.coef)),
    intercept: fit.intercept,
    solver: fit.solver,
    iterations: fit.steps,
    converged: fit.converged,
    objective: fit.objective,
    history,
    path: [at(start, Number.POSITIVE_INFINITY), ...steps.map((x, i) => at(x, history[i] ?? Number.NaN))],
  }
}

/**
 * Penalised least squares by a direct method: min |sqrt(w) (y - x beta - b)|^2 / 2 + lambda |beta|^2 / 2, on the
 * weighted, centred design, by Cholesky of the normal equations, QR (of the design augmented with sqrt(lambda) I) or
 * the SVD (minimum norm when rank deficient).
 *
 * @param design - Features, targets and weights.
 * @param lambda - The ridge weight on the unscaled sum of squares.
 * @param fitIntercept - Whether to fit an intercept.
 * @param solver - The direct method.
 * @returns Coefficients and intercept.
 */
export function leastSquaresSolve(
  design: Design,
  lambda: number,
  fitIntercept: boolean,
  solver: 'cholesky' | 'qr' | 'svd',
  penaltyFactor?: Float64Array,
): { readonly coef: Float64Array; readonly intercept: number } {
  const c = centre(design, fitIntercept)
  const { n, d } = design.x
  let coef: Float64Array
  if (penaltyFactor !== undefined) {
    // Per-coefficient ridge weights: the normal equations with lambda f_j on the diagonal (any solver name reads this).
    const g = weightedGram(c.x, n, d)
    for (let a = 0; a < d; a++) g[a * d + a] = (g[a * d + a] ?? 0) + lambda * (penaltyFactor[a] ?? 1)
    const r = dgemv(c.x, n, d, c.y, true)
    coef = Float64Array.from(toFlat(primalOf(matmul(pinv(matrixTensor(g, d, d)), vectorTensor(r)))))
  } else if (solver === 'svd') coef = svdRidge(c.x, n, d, c.y, [lambda])[0] ?? new Float64Array(d)
  else if (solver === 'qr') {
    const rows = lambda > 0 ? n + d : n
    const a = new Float64Array(rows * d)
    a.set(c.x)
    const b = new Float64Array(rows)
    b.set(c.y)
    if (lambda > 0) for (let j = 0; j < d; j++) a[(n + j) * d + j] = Math.sqrt(lambda)
    coef = Float64Array.from(toFlat(primalOf(lstsq(matrixTensor(a, rows, d), vectorTensor(b)))))
  } else {
    const g = weightedGram(c.x, n, d)
    const r = dgemv(c.x, n, d, c.y, true)
    for (let a = 0; a < d; a++) g[a * d + a] = (g[a * d + a] ?? 0) + lambda
    try {
      coef = Float64Array.from(toFlat(primalOf(choSolve(cholesky(matrixTensor(g, d, d)), vectorTensor(r)))))
      if (coef.some((v) => !Number.isFinite(v))) throw new OmaiError('value', 'singular')
    } catch {
      // A singular Gram matrix (collinear features): fall back to the minimum-norm SVD solution.
      coef = svdRidge(c.x, n, d, c.y, [lambda])[0] ?? new Float64Array(d)
    }
  }
  return { coef, intercept: fitIntercept ? interceptFor(c, coef) : 0 }
}

/** The reduced SVD of a row-major matrix as flat arrays: u `[n, k]`, s `[k]`, vh `[k, d]`. */
export function svdOf(
  x: Float64Array,
  n: number,
  d: number,
): { readonly u: number[]; readonly s: number[]; readonly vh: number[] } {
  const { u, s, vh } = svd(matrixTensor(x, n, d))
  return { u: toFlat(primalOf(u)), s: toFlat(primalOf(s)), vh: toFlat(primalOf(vh)) }
}

/**
 * Ridge coefficients for several penalties from one SVD of the (centred, weighted) design: beta(lambda) =
 * V diag(s / (s^2 + lambda)) U^T y, singular values below rcond s_max dropped (the minimum-norm solution at 0).
 *
 * @param x - The design, row-major `[n, d]`.
 * @param n - Rows.
 * @param d - Columns.
 * @param y - Targets.
 * @param lambdas - Penalties.
 * @returns One coefficient vector per penalty.
 */
export function svdRidge(
  x: Float64Array,
  n: number,
  d: number,
  y: Float64Array,
  lambdas: readonly number[],
): Float64Array[] {
  const { u: uu, s: ss, vh: vv } = svdOf(x, n, d)
  const k = ss.length
  const uty = new Float64Array(k)
  for (let a = 0; a < k; a++) {
    let t = 0
    for (let i = 0; i < n; i++) t += (uu[i * k + a] ?? 0) * (y[i] ?? 0)
    uty[a] = t
  }
  const smax = ss[0] ?? 0
  const rcond = Math.max(n, d) * 2.220446049250313e-16 * smax
  return lambdas.map((lambda) => {
    const coef = new Float64Array(d)
    for (let a = 0; a < k; a++) {
      const sa = ss[a] ?? 0
      if (lambda === 0 && sa <= rcond) continue
      const f = (sa / (sa * sa + lambda)) * (uty[a] ?? 0)
      for (let j = 0; j < d; j++) coef[j] = (coef[j] ?? 0) + f * (vv[a * d + j] ?? 0)
    }
    return coef
  })
}

/**
 * The elastic net by coordinate descent (scikit-learn's `enet_coordinate_descent`, from the core's
 * `lassoCoordinateDescentAlgorithm`) on the weighted, centred design, traced: objective, duality gap and the largest
 * update per sweep.
 *
 * @param design - Features, targets and weights.
 * @param alpha - The penalty (scikit-learn's per-sample scaling).
 * @param l1Ratio - The L1 share.
 * @param fitIntercept - Whether to fit an intercept.
 * @param options - Iterations (default 1000), tolerance (default 1e-4, scaled by |y|^2 as scikit-learn), warm start and
 * run options.
 * @returns The solution with the final duality gap.
 */
export function coordinateDescentSolve(
  design: Design,
  alpha: number,
  l1Ratio: number,
  fitIntercept: boolean,
  options: SolveOptions = {},
): GlmSolution {
  const factor = penaltyFactorsOf(options.penaltyFactor, design.x.d, 'coordinateDescentSolve')
  if (factor?.some((f) => f === 0)) {
    // Unpenalised coefficients are projected out, the penalised problem solved on what is left, and they are recovered.
    const reduction = projectOutUnpenalised(design, factor, fitIntercept)
    const start = options.start === undefined ? undefined : reduction.penalised.map((j) => options.start?.coef[j] ?? 0)
    const { onStep } = options
    const recovered = (t: number, s: GlmStepRecord): void => {
      const full = reduction.recover(Float64Array.from(s.coef))
      onStep?.(t, { ...s, coef: full.coef, intercept: full.intercept })
    }
    const inner = coordinateDescentSolve(reduction.design, alpha, l1Ratio, false, {
      ...options,
      penaltyFactor: reduction.factor,
      ...(start === undefined ? {} : { start: { coef: start, intercept: 0 } }),
      ...(onStep === undefined ? {} : { onStep: recovered }),
    })
    const full = reduction.recover(inner.coef)
    return { ...inner, coef: full.coef, intercept: full.intercept }
  }
  const c = centre(design, fitIntercept)
  const { n, d } = design.x
  const s = sumOf(design.w)
  const algorithm = lassoCoordinateDescentAlgorithm(matrixTensor(c.x, n, d), vectorTensor(c.y), alpha * l1Ratio * s, {
    tol: options.tol ?? 1e-4,
    l2: alpha * (1 - l1Ratio) * s,
    ...(options.start === undefined ? {} : { x0: Float64Array.from(options.start.coef) }),
    ...(factor === undefined ? {} : { penaltyFactor: factor }),
  })
  const { onStep } = options
  let previous: { readonly coef: Float64Array; readonly intercept: number } | undefined
  const tracked = collecting(algorithm, (state, t) => {
    if (onStep !== undefined) {
      const coef = Float64Array.from(state.x)
      const at = { coef, intercept: fitIntercept ? interceptFor(c, coef) : 0 }
      if (t > 0 && previous !== undefined) onStep(t - 1, { ...at, length: stepLength(previous, at) })
      previous = at
    }
    return state.objective / s
  })
  const r = runAlgorithm(tracked.algorithm, { ...runOf(options), maxSteps: options.maxIter ?? 1000 })
  const coef = Float64Array.from(r.state.x)
  return {
    coef,
    intercept: fitIntercept ? interceptFor(c, coef) : 0,
    solver: 'coordinate-descent',
    iterations: r.steps,
    converged: r.status === 'converged',
    objective: r.state.objective / s,
    history: tracked.history.slice(1),
    gap: r.state.gap / s,
  }
}

const runOf = (options: SolveOptions): Pick<RunOptions, 'key' | 'tracer' | 'policy' | 'parent'> => ({
  ...(options.key === undefined ? {} : { key: options.key }),
  ...(options.tracer === undefined ? {} : { tracer: options.tracer }),
  ...(options.policy === undefined ? {} : { policy: options.policy }),
  ...(options.parent === undefined ? {} : { parent: options.parent }),
})

/** The state of {@link irlsAlgorithm}. */
export interface IrlsState {
  readonly coef: Float64Array
  readonly intercept: number
  readonly objective: number
  readonly change: number
  readonly halvings: number
}

/** What {@link irlsAlgorithm} writes. */
export interface IrlsChannels {
  readonly objective: RealSteps
  readonly change: RealSteps
  readonly halvings: CountSteps
  readonly coef: TensorSteps<'float64'>
}

/**
 * The channels of {@link irlsAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { irlsChannels } from 'omai-engine/linear'
 * Object.keys(irlsChannels) // => ['objective', 'change', 'halvings', 'coef']
 * ```
 */
export const irlsChannels: ChannelTable<IrlsChannels> = {
  objective: stepChannels.real('penalised deviance / (2 sum w)', 'lower'),
  change: stepChannels.real('largest coefficient change, relative'),
  halvings: stepChannels.integer('step halvings'),
  coef: stepChannels.float64('coefficients', 'coefficients'),
}

/**
 * Iteratively reweighted least squares (Fisher scoring) for a penalised GLM, as a traced algorithm: each step forms
 * the working weights w / (g'(mu)^2 V(mu)) and working response eta + (y - mu) g'(mu) from the family, solves the
 * penalised weighted least-squares problem (directly for a ridge penalty, by coordinate descent for an L1 penalty, as
 * glmnet's proximal Newton step), and halves the step while the penalised objective increases. Records the objective,
 * its change, the step halvings and the coefficients.
 *
 * Without an L1 weight this is the `irls` mode of `glmSolvers` (the same algorithm, with this folder's state); with one it
 * is the elastic-net IRLS of this folder, a particular algorithm outside the slot.
 *
 * @param problem - The problem.
 * @param options - Tolerance on the largest relative coefficient change (default 1e-10) and a warm start.
 * @returns The algorithm.
 * @index algorithm Iteratively reweighted least squares for GLMs.
 */
export function irlsAlgorithm(
  problem: GlmDesignProblem,
  options: SolveOptions = {},
): Algorithm<IrlsState, keyof IrlsChannels> {
  if (problem.alpha * problem.l1Ratio > 0) return elasticNetIrlsAlgorithm(problem, options)
  const inner = glmSolvers
    .modeOf({ kind: 'irls' })
    .make(factoryProblem(problem, options.start), { tol: options.tol ?? 1e-10 }, key(0)) as Algorithm<GlmState>
  const d = problem.design.x.d
  const toState = (s: GlmState): IrlsState => ({
    coef: s.x.slice(0, d),
    intercept: problem.fitIntercept ? (s.x[d] ?? 0) : 0,
    objective: s.value,
    change: s.change,
    halvings: s.halvings,
  })
  const fromState = (s: IrlsState): GlmState => ({
    x: Float64Array.from([...s.coef, ...(problem.fitIntercept ? [s.intercept] : [])]),
    value: s.objective,
    grad: new Float64Array(d + (problem.fitIntercept ? 1 : 0)),
    step: 0,
    change: s.change,
    halvings: s.halvings,
    iteration: 0,
  })
  return {
    name: 'irls',
    config: inner.config,
    schema: channels({
      metrics: {
        objective: { description: irlsChannels.objective.description, direction: 'lower', quantity: 'objective' },
        change: { description: irlsChannels.change.description, quantity: 'change' },
        halvings: { description: irlsChannels.halvings.description },
      },
      tensors: { coef: { role: 'param', description: irlsChannels.coef.description, shape: [d] } },
    }),
    init: (k) => toState(inner.init(k)),
    step: (s, ctx) => toState(inner.step(fromState(s), ctx)),
    done: (s, t) =>
      t > 0 && !Number.isFinite(s.objective)
        ? 'diverged'
        : s.change <= (options.tol ?? 1e-10)
          ? 'converged'
          : undefined,
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('relative change of the coefficients below tolerance', s.change, options.tol ?? 1e-10)
        : undefined,
    observe: (state): ObservationOf<IrlsChannels> => ({
      metrics: { objective: state.objective, change: state.change, halvings: state.halvings },
      tensors: { coef: { role: 'param', value: state.coef } },
    }),
    serialise: (state) => stateToJson(state),
    deserialise: (json) => stateFromJson(json) as IrlsState,
  }
}

/** The elastic-net IRLS: Fisher scoring with coordinate descent inside for the L1 part (glmnet's proximal Newton step). */
function elasticNetIrlsAlgorithm(problem: GlmDesignProblem, options: SolveOptions = {}): Algorithm<IrlsState> {
  const { x, y, w, offset } = problem.design
  const s = sumOf(w)
  const tol = options.tol ?? 1e-10
  const l1 = problem.alpha * problem.l1Ratio
  const yT = vectorTensor(y)
  const etaOf = (coef: ArrayLike<number>, b: number): Float64Array => {
    const eta = new Float64Array(x.n)
    for (let i = 0; i < x.n; i++) eta[i] = b + (offset?.[i] ?? 0) + ddot(x.data.subarray(i * x.d, (i + 1) * x.d), coef)
    return eta
  }
  return {
    name: 'irls',
    config: {
      family: problem.family.name,
      link: problem.link.name,
      alpha: problem.alpha,
      l1Ratio: problem.l1Ratio,
    } as Json,
    schema: channels({
      metrics: {
        objective: { description: irlsChannels.objective.description, direction: 'lower', quantity: 'objective' },
        change: { description: irlsChannels.change.description, quantity: 'change' },
        halvings: { description: irlsChannels.halvings.description },
      },
      tensors: { coef: { role: 'param', description: irlsChannels.coef.description, shape: [x.d] } },
    }),
    init: () => {
      if (options.start !== undefined) {
        const coef = Float64Array.from(options.start.coef)
        return {
          coef,
          intercept: options.start.intercept,
          objective: glmObjective(problem, coef, options.start.intercept),
          change: Infinity,
          halvings: 0,
        }
      }
      return { coef: new Float64Array(x.d), intercept: 0, objective: Infinity, change: Infinity, halvings: 0 }
    },
    step: (state) => {
      const first = !Number.isFinite(state.objective)
      const eta = first
        ? Float64Array.from(toFlat(primalOf(problem.link.link(problem.family.startingMu(yT)))))
        : etaOf(state.coef, state.intercept)
      const etaT = vectorTensor(eta)
      const mu = problem.link.inverse(etaT)
      const muFlat = toFlat(primalOf(mu))
      const ww = Float64Array.from(toFlat(primalOf(problem.family.irlsWeights(mu, problem.link, vectorTensor(w)))))
      const gp = toFlat(primalOf(problem.link.derivative(mu)))
      // The working response without the offset: the weighted regression on x then estimates the slopes and intercept.
      const z = Float64Array.from(
        eta,
        (e, i) => e - (offset?.[i] ?? 0) + ((y[i] ?? 0) - (muFlat[i] ?? 0)) * (gp[i] ?? 0),
      )
      const working: Design = { x, y: z, w: ww }
      const solved =
        l1 > 0
          ? coordinateDescentSolve(working, (problem.alpha * s) / sumOf(ww), problem.l1Ratio, problem.fitIntercept, {
              tol: 1e-10,
              maxIter: 1000,
              start: { coef: state.coef, intercept: state.intercept },
              ...(problem.penaltyFactor === undefined ? {} : { penaltyFactor: problem.penaltyFactor }),
            })
          : leastSquaresSolve(
              working,
              problem.alpha * (1 - problem.l1Ratio) * s,
              problem.fitIntercept,
              'cholesky',
              problem.penaltyFactor,
            )
      let coef = solved.coef
      let intercept = solved.intercept
      let objective = glmObjective(problem, coef, intercept)
      let halvings = 0
      while (!first && !(objective <= state.objective + 1e-12 * Math.abs(state.objective)) && halvings < 30) {
        halvings++
        coef = Float64Array.from(coef, (v, j) => 0.5 * (v + (state.coef[j] ?? 0)))
        intercept = 0.5 * (intercept + state.intercept)
        objective = glmObjective(problem, coef, intercept)
      }
      // The largest coefficient change relative to the coefficients' size (intercept included).
      let delta = Math.abs(intercept - state.intercept)
      let size = Math.abs(intercept)
      for (let j = 0; j < coef.length; j++) {
        delta = Math.max(delta, Math.abs((coef[j] ?? 0) - (state.coef[j] ?? 0)))
        size = Math.max(size, Math.abs(coef[j] ?? 0))
      }
      const change = first ? Infinity : delta / (1 + size)
      return { coef, intercept, objective, change, halvings }
    },
    done: (state, t) =>
      t > 0 && !Number.isFinite(state.objective) ? 'diverged' : state.change <= tol ? 'converged' : undefined,
    reason: (state, _t, status) =>
      status === 'converged'
        ? toleranceStop('relative change of the coefficients below tolerance', state.change, tol)
        : undefined,
    observe: (state): ObservationOf<IrlsChannels> => ({
      metrics: { objective: state.objective, change: state.change, halvings: state.halvings },
      tensors: { coef: { role: 'param', value: state.coef } },
    }),
    serialise: (state) => stateToJson(state),
    deserialise: (json) => stateFromJson(json) as IrlsState,
  }
}

/**
 * A penalised GLM by L-BFGS (smooth penalties) or OWL-QN (an L1 penalty), from the core optimisers with gradients by
 * automatic differentiation of the family's deviance: the gradient-based alternative to IRLS, traced by the optimiser.
 *
 * @param problem - The problem.
 * @param options - Iterations, gradient tolerance and run options.
 * @returns The solution.
 */
export function quasiNewtonSolve(problem: GlmDesignProblem, options: SolveOptions = {}): GlmSolution {
  const { x, y, w, offset } = problem.design
  const s = sumOf(w)
  const d = x.d
  const cols = d + (problem.fitIntercept ? 1 : 0)
  const aug = new Float64Array(x.n * cols)
  for (let i = 0; i < x.n; i++) {
    for (let j = 0; j < d; j++) aug[i * cols + j] = x.data[i * d + j] ?? 0
    if (problem.fitIntercept) aug[i * cols + d] = 1
  }
  const a = matrixTensor(aug, x.n, cols)
  const mask = vectorTensor(
    Array.from({ length: cols }, (_, j) => (j < d ? Math.sqrt(problem.penaltyFactor?.[j] ?? 1) : 0)),
  )
  const yT = vectorTensor(y)
  const wT = vectorTensor(w)
  const l2 = problem.alpha * (1 - problem.l1Ratio)
  const l1 = problem.alpha * problem.l1Ratio
  const offsetT = offset === undefined ? undefined : vectorTensor(offset)
  const f = (p: Value): Value => {
    const linear = matmul(a, p)
    const mu = problem.link.inverse(offsetT === undefined ? linear : add(linear, offsetT))
    const dev = mul(problem.family.deviance(yT, mu, wT), 1 / (2 * s))
    return l2 > 0 ? add(dev, mul(sum(square(mul(p, mask))), l2 / 2)) : dev
  }
  const x0 = new Float64Array(cols)
  if (options.start !== undefined) {
    x0.set(Array.from(options.start.coef).slice(0, d))
    if (problem.fitIntercept) x0[d] = options.start.intercept
  }
  const history: number[] = []
  const run = { ...runOf(options), maxIterations: options.maxIter ?? 1000, gradTol: options.tol ?? 1e-10 }
  const r =
    l1 > 0
      ? owlqn(f, x0, {
          ...run,
          l1: Array.from({ length: cols }, (_, j) => (j < d ? l1 * (problem.penaltyFactor?.[j] ?? 1) : 0)),
          ftol: 1e-14,
        })
      : lbfgs(f, x0, { ...run, ftol: 1e-15 })
  const p = toFlat(r.x as Tensor)
  const coef = Float64Array.from(p.slice(0, d))
  const intercept = problem.fitIntercept ? (p[d] ?? 0) : 0
  history.push(r.fun)
  options.onStep?.(0, { coef, intercept })
  return {
    coef,
    intercept,
    solver: l1 > 0 ? 'owlqn' : 'lbfgs',
    iterations: r.steps,
    converged: r.converged,
    objective: glmObjective(problem, coef, intercept),
    history,
  }
}

/**
 * Solve a penalised GLM with the chosen (or automatically chosen) solver: a name, or a configuration of `glmSolvers`
 * (any of its modes, with its knobs) for a problem without an L1 weight.
 *
 * Coordinate descent goes by either of its names, `'coordinate-descent'` or `{ kind: 'coordinateDescent' }`. A penalty
 * with an L1 part is solved by the elastic-net descent of this folder (inside IRLS for families other than least
 * squares, as glmnet). Without one the objective is smooth and is minimised by the `coordinateDescent` mode of
 * `smoothSolvers`, whose knobs (`order`, `update`, `gradTol`) the configuration may set; `tol` is its gradient
 * tolerance (default 1e-8).
 *
 * A mode's name alone is that mode (`'newton'` is `{ kind: 'newton' }`), and a solver that is neither a name nor a kind
 * is refused.
 *
 * A penalty with an L1 part is not smooth, so a mode of `glmSolvers` (`newton`, `bfgs`, `conjugateGradient`,
 * `gradientDescent`, ... by name or as `{ kind }`) cannot minimise it and is refused, with a message that names the
 * solvers that can: `'lbfgs'`, which is OWL-QN for an L1 penalty, and `'coordinateDescent'`.
 *
 * @param problem - The problem.
 * @param options - Solver, iterations, tolerance, warm start and run options.
 * @returns The solution.
 * @throws OmaiError `value` for an unknown solver, when a direct least-squares solver is asked for a problem it cannot
 *   solve, when coordinate descent is given knobs with an L1 penalty, or when a mode of `glmSolvers` other than
 *   `lbfgs` is asked for a penalty with an L1 part.
 */
export function solveGlm(problem: GlmDesignProblem, options: SolveOptions = {}): GlmSolution {
  const l1 = problem.alpha * problem.l1Ratio > 0
  if (options.solver !== undefined) checkSolver(options.solver)
  // A mode named by a string alone is that mode: `'newton'` is `{ kind: 'newton' }`.
  if (typeof options.solver === 'string' && !NAMED.includes(options.solver)) {
    const knobs = options.solver === 'coordinateDescent' ? {} : { gradTol: options.tol ?? 1e-10 }
    return solveGlm(problem, { ...options, solver: { kind: options.solver, ...knobs } })
  }
  if (isConfig(options.solver)) {
    if (kindOf(options.solver) !== 'coordinateDescent') return solveGlmWith(problem, options.solver, options)
    if (!l1) return smoothDescentSolve(problem, options.solver, options)
    const knobs = Object.keys(options.solver).filter((k) => k !== 'kind')
    if (knobs.length > 0)
      throw new OmaiError(
        'value',
        `solveGlm: coordinate descent takes no knobs with an L1 penalty (${knobs.join(', ')})`,
      )
    return solveGlm(problem, { ...options, solver: 'coordinate-descent' })
  }
  const solver =
    options.solver === undefined || options.solver === 'auto' ? chooseSolver(problem).solver : options.solver
  const s = sumOf(problem.design.w)
  if (solver === 'cholesky' || solver === 'qr' || solver === 'svd') {
    if (!isLeastSquares(problem) || l1)
      throw new OmaiError('value', `solveGlm: ${solver} solves least squares without an L1 penalty only`)
    const r = leastSquaresSolve(problem.design, problem.alpha * s, problem.fitIntercept, solver, problem.penaltyFactor)
    options.onStep?.(0, r)
    const objective = glmObjective(problem, r.coef, r.intercept)
    return { ...r, solver, iterations: 1, converged: true, objective, history: [objective] }
  }
  if (solver === 'coordinate-descent') {
    // Without an L1 part the objective is smooth, and the duality gap the elastic-net descent stops on never closes.
    if (!l1) return smoothDescentSolve(problem, { kind: 'coordinateDescent' }, options)
    if (!isLeastSquares(problem)) return irls(problem, options)
    return coordinateDescentSolve(problem.design, problem.alpha, problem.l1Ratio, problem.fitIntercept, {
      ...options,
      ...(problem.penaltyFactor === undefined ? {} : { penaltyFactor: problem.penaltyFactor }),
    })
  }
  if (solver === 'lbfgs' || solver === 'owlqn')
    return l1
      ? quasiNewtonSolve(problem, options)
      : solveGlmWith(problem, { kind: 'lbfgs', gradTol: options.tol ?? 1e-10, ftol: 1e-15 }, options)
  return irls(problem, options)
}

/** A penalised GLM without an L1 part by `smoothSolvers`' coordinate descent, which the GLM table does not list. */
function smoothDescentSolve(problem: GlmDesignProblem, config: SpaceValue, options: SolveOptions): GlmSolution {
  const d = problem.design.x.d
  const runKey = options.key ?? key(0)
  const inner = smoothSolvers.make(
    glmSmoothProblem(factoryProblem(problem, options.start)),
    { gradTol: options.tol ?? 1e-8, ...(config as Record<string, SpaceValue>) },
    runKey,
  ) as Algorithm<SolverReached>
  const coefOf = (state: SolverReached): Float64Array => state.x.slice(0, d)
  const interceptOf = (state: SolverReached): number => (problem.fitIntercept ? (state.x[d] ?? 0) : 0)
  const { onStep } = options
  const tracked = collecting(inner, (state, t): GlmIterate => {
    if (onStep !== undefined && t > 0)
      onStep(t - 1, {
        coef: coefOf(state),
        intercept: interceptOf(state),
        length: state.step,
        gradNorm: () => dnrm2(state.grad),
        record: () => solverRecordOf(inner.name, inner.observe?.(state, t)),
      })
    return { coef: Array.from(coefOf(state)), intercept: interceptOf(state), objective: state.value }
  })
  const r = runAlgorithm(tracked.algorithm, { ...runOf(options), key: runKey, maxSteps: options.maxIter ?? 1000 })
  return {
    coef: coefOf(r.state),
    intercept: interceptOf(r.state),
    solver: 'coordinateDescent',
    iterations: r.steps,
    converged: r.status === 'converged',
    objective: r.state.value,
    history: tracked.history.slice(1).map((h) => h.objective),
    path: [...tracked.history],
  }
}

function irls(problem: GlmDesignProblem, options: SolveOptions): GlmSolution {
  const { onStep } = options
  // The elastic net's penalty is not smooth, so it has no gradient to report.
  const smooth = onStep === undefined || problem.alpha * problem.l1Ratio > 0 ? undefined : factoryProblem(problem)
  const stepOf = (before: IrlsState, state: IrlsState): GlmStepRecord => {
    const { coef, intercept, halvings, change } = state
    const at = problem.fitIntercept ? [...coef, intercept] : coef
    return {
      coef,
      intercept,
      length: stepLength(before, state),
      ...(smooth === undefined ? {} : { gradNorm: () => dnrm2(toFlat(glmGradient(smooth, at))) }),
      record: () => ({ halvings, ...(Number.isFinite(change) ? { relativeChange: change } : {}) }),
    }
  }
  let previous: IrlsState | undefined
  const tracked = collecting(irlsAlgorithm(problem, options), (state, t): GlmIterate => {
    if (onStep !== undefined && t > 0 && previous !== undefined) onStep(t - 1, stepOf(previous, state))
    previous = state
    return { coef: Array.from(state.coef), intercept: state.intercept, objective: state.objective }
  })
  const r = runAlgorithm(tracked.algorithm, { ...runOf(options), maxSteps: options.maxIter ?? 100 })
  return {
    coef: r.state.coef,
    intercept: r.state.intercept,
    solver: 'irls',
    iterations: r.steps,
    converged: r.status === 'converged',
    objective: r.state.objective,
    history: tracked.history.slice(1).map((h) => h.objective),
    path: [...tracked.history],
  }
}

/** The augmented design [x, 1] as a tensor (for covariance and inference). */
export function augmented(x: MatrixView, fitIntercept: boolean): Tensor {
  const cols = x.d + (fitIntercept ? 1 : 0)
  const out = new Float64Array(x.n * cols)
  for (let i = 0; i < x.n; i++) {
    for (let j = 0; j < x.d; j++) out[i * cols + j] = x.data[i * x.d + j] ?? 0
    if (fitIntercept) out[i * cols + x.d] = 1
  }
  return fromStorage(out, [x.n, cols], 'float64')
}
