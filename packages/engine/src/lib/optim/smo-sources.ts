/**
 * The statements of the six SVM duals as the quadratic programs the SMO solvers of `smo-core.ts` take: the signed Gram
 * matrix, the linear term, the labels, the bounds and the feasible start of each model. `optim`'s run-to-the-end
 * functions (`svcDual` and the others of `smo.ts` and `smo-nu.ts`) and `svm`'s steppable duals both build their
 * problem here, so a fix to a start or a bound reaches both. The signed matrix of a dual is a view of its Gram matrix,
 * never a copy: the C-SVC of a pair of classes reads the rows of its classes of the full Gram matrix, and the regression
 * duals read the one n x n matrix as the four blocks `[K, -K; -K, K]`.
 */
import { add, asTensor, concat, sub, type Tensor, type TensorLike } from '../tensor/index.ts'
import { finiteVectorFrom, vectorFrom } from './_programming.ts'
import { denseMatrix, gramView, type SmoMatrix } from './_smo-matrix.ts'
import { checkLabels, type SmoNuSource, type SmoSource } from './smo-core.ts'

/** The labels of the 2n variables (alpha, alpha*) of a regression dual: +1 for the first block, -1 for the second. */
function regressionLabels(n: number): Float64Array {
  return Float64Array.from({ length: 2 * n }, (_, i) => (i < n ? 1 : -1))
}

/** The Gram matrix `K` of the regression dual over (alpha, alpha*): `y_i y_j K` on the indices taken modulo n. */
function regressionGram(K: Float64Array, n: number, y: Float64Array): SmoMatrix {
  return gramView(
    K,
    n,
    Int32Array.from({ length: 2 * n }, (_, i) => i % n),
    y,
  )
}

/** The number of samples of a flat square Gram matrix. */
function sampleCount(K: Float64Array): number {
  return Math.round(Math.sqrt(K.length))
}

/** A feasible start filling the variables in order up to `bound` until `total` is placed (one-class and SVDD). */
function fillStart(n: number, total: number, bound: number): Float64Array {
  const alpha = new Float64Array(n)
  let remaining = total
  for (let i = 0; i < n && remaining > 0; i++) {
    alpha[i] = Math.min(bound, remaining)
    remaining -= alpha[i] ?? 0
  }
  return alpha
}

/** The bounds as one per variable. */
function boundsOf(C: number | TensorLike, n: number): Float64Array {
  return typeof C === 'number' ? new Float64Array(n).fill(C) : vectorFrom(C)
}

/**
 * The source of the solvers for a dual stated by its dense matrix, its vectors and bounds, checked as `smoAlgorithm`
 * checks a problem: the linear term, then the matrix, then the labels.
 * @example
 * ```ts
 * import { denseSource, smoCore } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const source = denseSource(Float64Array.from([1, 0, 0, 1]), Float64Array.from([-1, -1]), Float64Array.from([1, -1]), 1)
 * runAlgorithm(smoCore(source, {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function denseSource(
  Q: Float64Array,
  p: Float64Array,
  y: Float64Array,
  C: number | TensorLike,
  alpha0?: TensorLike,
): SmoSource {
  return sourceOf(denseMatrix(Q, p.length), p, y, boundsOf(C, p.length), alpha0)
}

function sourceOf(Q: SmoMatrix, p: Float64Array, y: Float64Array, C: Float64Array, alpha0?: TensorLike): SmoSource {
  const finite = finiteVectorFrom(p, 'p')
  Q.check('Q')
  checkLabels(y, finite.length, 'smo')
  return { Q, p: finite, y, C, ...(alpha0 === undefined ? {} : { alpha0 }) }
}

function nuSourceOf(Q: SmoMatrix, p: Float64Array, y: Float64Array, C: number, alpha0: TensorLike): SmoNuSource {
  const finite = finiteVectorFrom(p, 'p')
  Q.check('Q')
  checkLabels(y, finite.length, 'smoNu')
  return { Q, p: finite, y, C, alpha0 }
}

/**
 * The C-SVC dual: minimise 1/2 a^T (y y^T * K) a - 1^T a subject to y^T a = 0 and 0 <= a_i <= C_i.
 *
 * @param K - The flat Gram matrix, n x n for `rows` left out, else of all the samples the rows pick from.
 * @param y - Labels, +1 or -1, one per variable.
 * @param C - The penalty: one, or one per variable.
 * @param rows - The rows of `K` the variables are (default the first `y.length` rows in order).
 * @returns The source for {@link smoCore}.
 * @example
 * ```ts
 * import { svcSource, smoCore } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * runAlgorithm(smoCore(svcSource(K, Float64Array.from([1, -1]), 1), {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function svcSource(
  K: Float64Array,
  y: Float64Array,
  C: number | TensorLike,
  rows?: readonly number[],
): SmoSource {
  const n = y.length
  const index = rows === undefined ? Int32Array.from({ length: n }, (_, i) => i) : Int32Array.from(rows)
  const stride = rows === undefined ? n : sampleCount(K)
  return sourceOf(gramView(K, stride, index, y), new Float64Array(n).fill(-1), y, boundsOf(C, n))
}

/**
 * The epsilon-SVR dual over the 2n variables (alpha, alpha*): Q = [K, -K; -K, K], p = [epsilon - t; epsilon + t].
 *
 * @param K - The flat n x n Gram matrix.
 * @param t - The regression targets.
 * @param C - The penalty: one, or one per sample.
 * @param epsilon - Half-width of the insensitive tube: one, or one per sample.
 * @returns The source for {@link smoCore}.
 * @example
 * ```ts
 * import { svrSource, smoCore } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * runAlgorithm(smoCore(svrSource(K, Float64Array.from([1, -1]), 1, 0.1), {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function svrSource(
  K: Float64Array,
  t: Float64Array,
  C: number | Float64Array,
  epsilon: number | Float64Array,
): SmoSource {
  const n = t.length
  const y = regressionLabels(n)
  const targets = asTensor(t)
  const tube = asTensor(epsilon)
  // The linear term: eps - t for alpha, eps + t for alpha*.
  const linear = concat([sub(tube, targets), add(tube, targets)], 0) as Tensor
  return sourceOf(
    regressionGram(K, n, y),
    linear.data as Float64Array,
    y,
    Float64Array.from({ length: 2 * n }, (_, i) => (typeof C === 'number' ? C : (C[i % n] ?? 0))),
  )
}

/**
 * The one-class dual: minimise 1/2 a^T K a subject to sum a = nu n and 0 <= a_i <= 1, from the start that fills the
 * variables in order. The matrix is the Gram matrix itself.
 *
 * @param K - The flat n x n Gram matrix.
 * @param nu - In (0, 1].
 * @returns The source for {@link smoCore}.
 * @example
 * ```ts
 * import { oneClassSource, smoCore } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * runAlgorithm(smoCore(oneClassSource(K, 0.5), {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function oneClassSource(K: Float64Array, nu: number): SmoSource {
  const n = sampleCount(K)
  return sourceOf(
    denseMatrix(K, n),
    new Float64Array(n),
    new Float64Array(n).fill(1),
    new Float64Array(n).fill(1),
    fillStart(n, nu * n, 1),
  )
}

/**
 * The SVDD dual: minimise a^T K a - sum a_i K_ii subject to sum a = 1 and 0 <= a_i <= C (Q = 2K, p = -diag K), from the
 * start that fills the variables in order.
 *
 * @param K - The flat n x n Gram matrix.
 * @param C - The penalty, at least 1/n.
 * @returns The source for {@link smoCore}.
 * @example
 * ```ts
 * import { svddSource, smoCore } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * runAlgorithm(smoCore(svddSource(K, 1), {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function svddSource(K: Float64Array, C: number): SmoSource {
  const n = sampleCount(K)
  const doubled = new Float64Array(K.length)
  for (let k = 0; k < doubled.length; k++) doubled[k] = 2 * (K[k] ?? 0)
  return sourceOf(
    denseMatrix(doubled, n),
    Float64Array.from({ length: n }, (_, i) => -(K[i * n + i] ?? 0)),
    new Float64Array(n).fill(1),
    new Float64Array(n).fill(C),
    fillStart(n, 1, C),
  )
}

/**
 * The nu-SVC dual of libsvm's Solver_NU: the C-SVC matrix with no linear term, bound 1 and the given start.
 *
 * @param K - The flat Gram matrix (see {@link svcSource}).
 * @param y - Labels, +1 or -1.
 * @param alpha0 - The feasible start (`nuSvcStart`).
 * @param rows - The rows of `K` the variables are (default the first `y.length` rows in order).
 * @returns The source for {@link nuSmoCore}.
 * @example
 * ```ts
 * import { nuSmoCore, nuSvcSource, nuSvcStart } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * const y = Float64Array.from([1, -1])
 * runAlgorithm(nuSmoCore(nuSvcSource(K, y, nuSvcStart(y, 0.5)), {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function nuSvcSource(
  K: Float64Array,
  y: Float64Array,
  alpha0: Float64Array,
  rows?: readonly number[],
): SmoNuSource {
  const n = y.length
  const index = rows === undefined ? Int32Array.from({ length: n }, (_, i) => i) : Int32Array.from(rows)
  const stride = rows === undefined ? n : sampleCount(K)
  return nuSourceOf(gramView(K, stride, index, y), new Float64Array(n), y, 1, alpha0)
}

/**
 * The nu-SVR dual over (alpha, alpha*): the regression matrix, p = [-t; t], the common bound C and the given start.
 *
 * @param K - The flat n x n Gram matrix.
 * @param t - The regression targets.
 * @param C - The penalty.
 * @param alpha0 - The feasible start (`nuSvrStart`).
 * @returns The source for {@link nuSmoCore}.
 * @example
 * ```ts
 * import { nuSmoCore, nuSvrSource, nuSvrStart } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * const source = nuSvrSource(K, Float64Array.from([1, -1]), 1, nuSvrStart(2, 1, 0.5))
 * runAlgorithm(nuSmoCore(source, {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function nuSvrSource(K: Float64Array, t: Float64Array, C: number, alpha0: Float64Array): SmoNuSource {
  const n = t.length
  const y = regressionLabels(n)
  return nuSourceOf(
    regressionGram(K, n, y),
    Float64Array.from({ length: 2 * n }, (_, i) => (i < n ? -(t[i] ?? 0) : (t[i - n] ?? 0))),
    y,
    C,
    alpha0,
  )
}
