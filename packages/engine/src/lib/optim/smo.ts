/**
 * Sequential minimal optimisation (SMO, Platt; libsvm's solver): the dual quadratic program of a support vector machine
 * solved by repeatedly optimising a pair of variables that violate the optimality conditions, as a traced algorithm.
 * Includes the C-SVC and epsilon-SVR duals, the one-class and support vector data description duals, which return the
 * solution as a kernel expansion.
 */

import { OmaiError } from '../base/index.ts'
import type { Tensor, TensorLike } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  type RealSteps,
  type RunOptions,
  type RunStatus,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { matrixFrom, vectorFrom, vectorTensor } from './_programming.ts'
import { type SmoSource, smoCore, smoSourceOf } from './_smo-core.ts'
import { oneClassSource, svcSource, svddSource, svrSource } from './_smo-problems.ts'
import { smoRho } from './smo-rho.ts'

/**
 * The quadratic program SMO solves (libsvm's general form): minimise 1/2 alpha^T Q alpha + p^T alpha subject to
 * y^T alpha = delta and 0 <= alpha_i <= C_i, with labels y_i = +1 or -1. The equality's value delta is that of the
 * starting point.
 */
export interface SmoProblem {
  /** Symmetric positive semidefinite n x n matrix (Q_ij = y_i y_j K_ij for the SVM dual). */
  readonly Q: TensorLike
  readonly p: TensorLike
  /** Labels, +1 or -1. */
  readonly y: TensorLike
  /** Upper bounds: one for all, or one per variable. */
  readonly C: number | TensorLike
  /** A feasible start (default 0). */
  readonly alpha0?: TensorLike
}

/** Options of {@link smoAlgorithm} and {@link smo}. */
export interface SmoOptions extends Partial<Omit<RunOptions, 'maxSteps' | 'start'>> {
  /** Stop when the maximal violation m(alpha) - M(alpha) falls below this (libsvm's eps, default 1e-3). */
  readonly tol?: number
  /** Working-set selection: second order (Fan, Chen and Lin's WSS3, default) or the maximal violating pair. */
  readonly selection?: 'second-order' | 'first-order'
  /** Temporarily remove bounded variables unlikely to change (default true). */
  readonly shrinking?: boolean
  /**
   * Which variable is chosen when several violate the optimality conditions equally: the one with the highest index
   * (default, libsvm's, and what the solvers of `svm` use) or the lowest (Platt's convention, the one a table worked by
   * hand follows).
   */
  readonly tieBreak?: 'highest-index' | 'lowest-index'
  /**
   * Put the bias in every state and on the tape: libsvm's `rho` and Platt's `plattBias` (default false, which leaves
   * the states and the tape as they were).
   */
  readonly recordBias?: boolean
  readonly maxIterations?: number
}

/** The state of {@link smoAlgorithm}. */
export interface SmoState {
  readonly alpha: Float64Array
  /** The gradient Q alpha + p (current on the active set; complete after a reconstruction). */
  readonly grad: Float64Array
  /** Variables currently considered (all unless shrunk). */
  readonly active: readonly number[]
  /** m(alpha) - M(alpha), the maximal KKT violation (at the last selection). */
  readonly violation: number
  readonly iterations: number
  /** Iterations until the next shrinking pass. */
  readonly counter: number
  readonly unshrunk: boolean
  /** The last working pair. */
  readonly pair?: readonly [number, number]
  readonly finished: boolean
  /**
   * libsvm's rho at this state, over the variables not shrunk (every variable when shrinking is off, and in a finished
   * state): the decision function is the kernel expansion minus rho. Only when `recordBias` is set.
   */
  readonly rho?: number
  /**
   * Platt's threshold b after the last step: from the updated pair, `-y_i G_i` if alpha_i is free, else `-y_j G_j` if
   * alpha_j is free, else their mean (G the gradient after the step); the decision function is the kernel expansion plus b.
   * It is `-rho` at the start. Only when `recordBias` is set.
   */
  readonly plattBias?: number
}

function squareFrom(x: TensorLike, name: string): { readonly data: Float64Array; readonly n: number } {
  const t = vectorFrom(x)
  const n = Math.round(Math.sqrt(t.length))
  if (n * n !== t.length) throw new OmaiError('shape', `${name} must be square`)
  return { data: t, n }
}

/** Result of {@link smo}. */
export interface SmoResult {
  readonly alpha: Tensor
  /** libsvm's rho: the decision function is sum_i alpha_i y_i K(x_i, x) - rho. */
  readonly rho: number
  /** -rho, the intercept. */
  readonly bias: number
  readonly objective: number
  readonly iterations: number
  readonly converged: boolean
  /** How the run ended in the one vocabulary: `converged`, or `completed` when the iteration cap was reached. */
  readonly status: RunStatus
  /** Indices with alpha > 0. */
  readonly support: readonly number[]
}

/** What {@link smoAlgorithm} writes. */
export interface SmoChannels {
  readonly objective: RealSteps
  readonly violation: RealSteps
  readonly activeSize: CountSteps
  readonly support: CountSteps
  readonly alpha: TensorSteps<'float64'>
  readonly workingSet: Stepped<readonly (readonly number[])[]>
}

/**
 * The channels of {@link smoAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { smoChannels } from 'omai-engine/optim'
 * Object.keys(smoChannels) // => ['objective', 'violation', 'activeSize', 'support', 'alpha', 'workingSet']
 * ```
 */
export const smoChannels: ChannelTable<SmoChannels> = {
  objective: stepChannels.real('dual objective 1/2 a^T Q a + p^T a', 'lower'),
  violation: stepChannels.real('maximal KKT violation m(a) - M(a)', 'lower'),
  activeSize: stepChannels.integer('variables not shrunk'),
  support: stepChannels.integer('variables with alpha > 0'),
  alpha: stepChannels.float64('the dual variables', 'n'),
  workingSet: stepChannel('the working pair (i, j) of a step', valueTypes.list(valueTypes.integer())),
}

/**
 * Sequential minimal optimisation (Platt; libsvm's solver) as a traced algorithm: each step picks a working pair (i, j)
 * that violates the KKT conditions, by maximal violation for i and, for j, the largest second-order decrease of the
 * objective (Fan, Chen and Lin 2005, WSS3) or the maximal violating pair; solves the two-variable subproblem in closed
 * form, clipped to the box and the equality; and updates the gradient. Shrinking periodically drops bounded variables
 * whose gradients make them unlikely to move, and the gradient is reconstructed before declaring optimality. Records
 * the objective, the violation, the active-set size and the support size, and each working pair. Equal violators go to
 * the highest index as libsvm does, or with `tieBreak: 'lowest-index'` to the lowest, as Platt's pseudo-code and a table
 * worked by hand do; with the first-order selection, no shrinking and the lowest index the steps are those of that table.
 * With `recordBias` every state and the tape carry the threshold: `rho` of libsvm and `plattBias`, Platt's b after the
 * step (`-y_i G_i` of the updated pair if its first multiplier is free, else of the second, else their mean).
 *
 * @param problem - Q, p, labels, bounds and start.
 * @param options - Tolerance, selection rule, shrinking, tie-breaking and whether to record the bias.
 * @returns The algorithm.
 * @throws OmaiError with code `value` when p or Q is NaN or infinite (bounds may be infinite, not NaN).
 * @concept support-vector-machines
 * @reference R.-E. Fan, P.-H. Chen and C.-J. Lin, Working set selection using second order information for training
 * support vector machines (2005).
 * @index algorithm Sequential minimal optimisation for SVMs.
 * @example
 * ```ts
 * import { smoAlgorithm } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const alg = smoAlgorithm({ Q: [[1, 0], [0, 1]], p: [-1, -1], y: [1, -1], C: 10 })
 * Array.from(runAlgorithm(alg, { maxSteps: 10 }).state.alpha) // => [1, 1]
 * const traced = smoAlgorithm({ Q: [[1, 0], [0, 1]], p: [-1, -1], y: [1, -1], C: 10 }, { tieBreak: 'lowest-index', recordBias: true })
 * runAlgorithm(traced, { maxSteps: 10 }).state.plattBias // => 0
 * ```
 */
export function smoAlgorithm(problem: SmoProblem, options: SmoOptions = {}): Algorithm<SmoState, keyof SmoChannels> {
  return smoCore(smoSourceOf(problem), options)
}

/**
 * Solve a box- and equality-constrained QP of the SVM dual family by sequential minimal optimisation.
 *
 * @param problem - Q, p, labels, bounds and start.
 * @param options - Tolerance, selection rule, shrinking, iteration cap (default 10^7 as libsvm, capped by 100 n^2) and
 * run options.
 * @returns alpha, rho and the bias, the objective, iterations and the support.
 * @concept support-vector-machines
 * @example
 * ```ts
 * import { smo } from 'omai-engine/optim'
 * const r = smo({ Q: [[1, 0], [0, 1]], p: [-1, -1], y: [1, -1], C: 10 })
 * [r.objective, r.rho] // => [-1, 0]
 * ```
 */
export function smo(problem: SmoProblem, options: SmoOptions = {}): SmoResult {
  return solve(smoSourceOf(problem), options)
}

/** A source run to its end: the dual variables, the gradient rebuilt from them, rho and the objective. */
function solve(source: SmoSource, options: SmoOptions): SmoResult {
  const { tol: _t, selection: _s, shrinking: _k, tieBreak: _b, recordBias: _r, maxIterations, ...run } = options
  const { Q, p, y, C } = source
  const n = p.length
  const r = runAlgorithm(smoCore(source, options), {
    ...run,
    maxSteps: maxIterations ?? Math.min(10_000_000, Math.max(10_000, 100 * n * n)),
  })
  const s = r.state
  const grad = p.slice()
  const scratch = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const row = Q.rowOf(i, scratch, null)
    for (let j = 0; j < n; j++) grad[i] = (grad[i] ?? 0) + (row[j] ?? 0) * (s.alpha[j] ?? 0)
  }
  let objective = 0
  for (let i = 0; i < n; i++) objective += 0.5 * (s.alpha[i] ?? 0) * ((grad[i] ?? 0) + (p[i] ?? 0))
  const rho = smoRho(s.alpha, grad, y, C)
  return {
    alpha: vectorTensor(s.alpha),
    rho,
    bias: -rho,
    objective,
    iterations: s.iterations,
    converged: r.status === 'converged',
    status: r.status,
    support: Array.from(s.alpha).flatMap((v, i) => (v > 0 ? [i] : [])),
  }
}

/** Result of the duals of this file: the dual solution as a kernel expansion. */
export interface SvmDualResult extends SmoResult {
  /** The expansion coefficients (y_i alpha_i for classification, alpha_i - alpha*_i for regression), one per sample. */
  readonly coef: Tensor
}

/**
 * The C-support-vector-classification dual (libsvm's C-SVC): minimise 1/2 a^T (y y^T * K) a - 1^T a subject to
 * y^T a = 0, 0 <= a_i <= C_i, by {@link smo}. The decision function is sum_i coef_i K(x_i, x) + bias.
 *
 * @param kernel - The n x n kernel (Gram) matrix of the training samples.
 * @param labels - +1 or -1.
 * @param C - The penalty: one, or one per sample (class weights scale it).
 * @param options - SMO options.
 * @returns alpha, coef = y alpha, rho, bias and the support.
 * @concept support-vector-machines
 * @example
 * ```ts
 * import { svcDual } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * const K = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
 * toArray(svcDual(K, [1, -1, -1], 10, { tol: 1e-12 }).coef).map((v) => Math.round(v * 1e6) / 1e6) // => [1.333333, -0.666667, -0.666667]
 * ```
 */
export function svcDual(
  kernel: TensorLike,
  labels: TensorLike,
  C: number | TensorLike,
  options: SmoOptions = {},
): SvmDualResult {
  const y = vectorFrom(labels)
  const n = y.length
  const K = matrixFrom(kernel, n, 'kernel').data
  const r = solve(svcSource(K, y, C), options)
  return { ...r, coef: vectorTensor(Float64Array.from(r.alpha.data, (a, i) => a * (y[i] ?? 1))) }
}

/**
 * The epsilon-support-vector-regression dual (libsvm's epsilon-SVR) over 2n variables (alpha, alpha*): Q is
 * [K, -K; -K, K], p = [epsilon - t; epsilon + t], labels [+1; -1], solved by {@link smo}. The prediction is
 * sum_i coef_i K(x_i, x) + bias with coef = alpha - alpha*.
 *
 * @param kernel - The n x n kernel matrix.
 * @param targets - Regression targets.
 * @param C - The penalty.
 * @param epsilon - Half-width of the insensitive tube.
 * @param options - SMO options.
 * @returns The 2n alphas, coef, rho, bias and the support (in the 2n variables).
 * @concept support-vector-machines
 * @example
 * ```ts
 * import { svrDual } from 'omai-engine/optim'
 * const r = svrDual([[1, 0], [0, 1]], [1, -1], 10, 0.1)
 * Math.round(r.bias * 1e9) / 1e9 // => 0
 * ```
 */
export function svrDual(
  kernel: TensorLike,
  targets: TensorLike,
  C: number,
  epsilon: number,
  options: SmoOptions = {},
): SvmDualResult {
  const t = vectorFrom(targets)
  const n = t.length
  const K = matrixFrom(kernel, n, 'kernel').data
  const r = solve(svrSource(K, t, C, epsilon), options)
  const a = r.alpha.data
  return { ...r, coef: vectorTensor(Float64Array.from({ length: n }, (_, i) => (a[i] ?? 0) - (a[i + n] ?? 0))) }
}

/**
 * The one-class support vector machine dual (Schoelkopf et al., libsvm's ONE_CLASS): minimise 1/2 a^T K a subject to
 * sum a = nu n and 0 <= a_i <= 1, by {@link smo}. The score of a point is sum_i a_i K(x_i, x) - rho, positive for
 * points the learnt region contains; at most a fraction nu of the training points lie outside it and at least nu are
 * support vectors.
 *
 * @param kernel - The n x n kernel matrix.
 * @param nu - In (0, 1].
 * @param options - SMO options.
 * @returns alpha, coef = alpha, rho, bias and the support.
 * @throws OmaiError `domain` for nu outside (0, 1].
 * @concept support-vector-machines
 * @reference B. Schoelkopf, J. Platt, J. Shawe-Taylor, A. Smola and R. Williamson, Estimating the support of a
 * high-dimensional distribution (2001).
 * @example
 * ```ts
 * import { oneClassDual } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * const r = oneClassDual([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0.5, { tol: 1e-12 })
 * toArray(r.coef).map((v) => Math.round(v * 1e6) / 1e6) // => [0.5, 0.5, 0.5]
 * ```
 */
export function oneClassDual(kernel: TensorLike, nu: number, options: SmoOptions = {}): SvmDualResult {
  const K = squareFrom(kernel, 'kernel')
  if (!(nu > 0 && nu <= 1)) throw new OmaiError('domain', `oneClassDual: nu must be in (0, 1], got ${nu}`)
  const r = solve(oneClassSource(K.data, nu), options)
  return { ...r, coef: r.alpha }
}

/** Result of {@link svddDual}. */
export interface SvddResult extends SvmDualResult {
  /** The squared radius R^2 of the enclosing ball in feature space. */
  readonly radiusSquared: number
}

/**
 * The support vector data description dual (Tax and Duin): the smallest ball in feature space enclosing the data up
 * to slack, max sum a_i K_ii - a^T K a subject to sum a = 1 and 0 <= a_i <= C, by {@link smo} on Q = 2K,
 * p = -diag(K). The centre is sum a_i phi(x_i); the score of a point is R^2 - |phi(x) - centre|^2 =
 * 2 sum a_i K(x_i, x) - K(x, x) - rho, positive inside the ball.
 *
 * @param kernel - The n x n kernel matrix.
 * @param C - The penalty on points outside the ball, at least 1/n (1 is the hard ball).
 * @param options - SMO options.
 * @returns alpha, coef = alpha, rho, the squared radius and the support.
 * @throws OmaiError `domain` for C < 1/n.
 * @concept support-vector-machines
 * @reference D. Tax and R. Duin, Support vector data description (2004).
 * @example
 * ```ts
 * import { svddDual } from 'omai-engine/optim'
 * const r = svddDual([[1, 0], [0, 1]], 1, { tol: 1e-12 })
 * [r.alpha.data[0], r.alpha.data[1], r.radiusSquared] // => [0.5, 0.5, 0.5]
 * ```
 */
export function svddDual(kernel: TensorLike, C: number, options: SmoOptions = {}): SvddResult {
  const K = squareFrom(kernel, 'kernel')
  const n = K.n
  if (!(C * n >= 1 - 1e-12)) throw new OmaiError('domain', `svddDual: C must be at least 1/n = ${1 / n}, got ${C}`)
  const r = solve(svddSource(K.data, C), options)
  let quad = 0
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) quad += (r.alpha.data[i] ?? 0) * (K.data[i * n + j] ?? 0) * (r.alpha.data[j] ?? 0)
  return { ...r, coef: r.alpha, radiusSquared: quad - r.rho }
}
