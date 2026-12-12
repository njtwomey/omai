/**
 * The Cholesky factorisation of a symmetric positive-definite matrix, A = L L^T, as a differentiable primitive, with
 * the solves (`choSolve`, scipy's `cho_factor` form) and log-determinants built on it, a jitter ladder for nearly
 * singular matrices, rank-one updates and downdates, and the partial pivoted Cholesky factorisation that gives a low-rank
 * approximation (a preconditioner for conjugate gradients on kernel matrices) from the diagonal and a few columns.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arange,
  arg,
  argmax,
  batchLeading,
  bind1,
  concat,
  concreteOrThrow,
  definePrimitive,
  diagonal,
  div,
  equal,
  expandDims,
  type FloatDType,
  fromStorage,
  item,
  log,
  matmul,
  maximum,
  mul,
  neg,
  type Primitive,
  primalOf,
  promoteFloat,
  reshape,
  sliceAxis,
  squeeze,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tril,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { assertFinite } from '../_vector.ts'
import { choInverseKernel, choleskyKernel, scaleExponentOf } from './_kernels.ts'
import {
  asColumns,
  assemble,
  broadcastSolve,
  checkSymmetry,
  diagEmbed,
  diagPart,
  identity,
  matrixViews,
  mT,
  relativeAsymmetry,
  requireRows,
  requireSymmetric,
  squareSize,
  sym,
} from './_matrix.ts'
import { triangularSolve } from './triangular.ts'

interface CholeskyParams {
  readonly symmetrise: boolean
}

const lowerSolve = (l: Value, b: Value, transpose = false): Value =>
  triangularSolve(l, b, { lower: true, transpose, unitDiagonal: false })

// Phi(X): the lower triangle with the diagonal halved.
const phi = (x: Value): Value => sub(tril(x), mul(diagEmbed(diagPart(x)), 0.5))

const choleskyPrimitive: Primitive<CholeskyParams> = definePrimitive<CholeskyParams>({
  name: 'cholesky',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: ([a], { symmetrise }) => {
    const x = a as NonNullable<typeof a>
    const n = squareSize(x.shape, 'cholesky')
    // The kernel reads its input without writing to it, so float64 matrices are read in place rather than copied.
    let parts: Float64Array[]
    if (symmetrise) parts = matrixViews(x, 'cholesky').map((m) => choleskyKernel(m, n))
    else {
      // One pass over each matrix finds a non-finite entry, the asymmetry and the scale, which the kernel would otherwise
      // measure again. The errors come in the order of separate checks: a non-finite entry anywhere first (named by its
      // index in the whole input), then matrix by matrix the asymmetry and the factorisation.
      const ms = matrixViews(x)
      const scans = ms.map((m) => relativeAsymmetry(m, n))
      for (const r of scans) if (Number.isNaN(r.value)) assertFinite('cholesky', x.data)
      parts = ms.map((m, i) => {
        const r = scans[i] as (typeof scans)[number]
        checkSymmetry(r, 'cholesky')
        return choleskyKernel(m, n, scaleExponentOf(r.largest))
      })
    }
    if (parts.length === 1 && x.dtype === 'float64')
      return [x.backend.wrap('float64', [...x.shape], parts[0] as Float64Array)]
    return [assemble(x, x.dtype as FloatDType, x.shape.slice(0, -2), [n, n], parts)]
  },
  // dL = L Phi(L^{-1} sym(dA) L^{-T}) (Murray 2016), with the input tangent symmetrised.
  jvp: (_xs, [ta], _p, [l]) => {
    if (ta === null || ta === undefined) return [null]
    const lv = l as Value
    const m = lowerSolve(lv, mT(lowerSolve(lv, sym(ta))))
    return [matmul(lv, phi(m))]
  },
  // dA = sym(L^{-T} Phi(L^T dL) L^{-1}), the adjoint of the rule above.
  vjp: ([g], _xs, _p, [l]) => {
    if (g === null || g === undefined) return [null]
    const lv = l as Value
    const p = phi(matmul(mT(lv), g))
    const x1 = lowerSolve(lv, p, true)
    return [sym(mT(lowerSolve(lv, mT(x1), true)))]
  },
  // Factorisations and solves already map over leading batch axes.
  batch: (xs, ds, p, n) => batchLeading(choleskyPrimitive, xs, ds, p, n),
})

/** Options of {@link cholesky}. */
export interface CholeskyOptions {
  /** Factor the symmetric part `(A + A^T) / 2` of whatever is given, without the symmetry check (default false). */
  readonly symmetrise?: boolean
}

/**
 * The Cholesky factor L of a symmetric positive-definite matrix, A = L L^T (numpy.linalg.cholesky). A symmetric input is factored
 * as it is; one whose asymmetry exceeds 1e-2 of its largest entry is refused (it is not what the caller means: numpy reads the lower
 * triangle, and this reads the symmetric part), unless `symmetrise` asks for the symmetric part (A + A^T) / 2.
 *
 * @param a - Symmetric positive-definite matrix `[..., n, n]`.
 * @param options - `symmetrise`.
 * @returns Lower-triangular L, differentiable (the derivative treats A as symmetric).
 * @throws OmaiError with code `value` when the input has a NaN or infinite entry.
 * @throws OmaiError with code `value` when A is not positive definite, or not symmetric to 1e-2 of its largest entry (without `symmetrise`).
 * @concept linear-algebra
 * @index function Cholesky factor of a symmetric positive-definite matrix.
 * @example
 * ```ts
 * import { cholesky } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(cholesky([[4, 2], [2, 2]])) // => [[2, 0], [1, 1]]
 * ```
 */
export function cholesky(a: TensorLike, options: CholeskyOptions = {}): Value {
  const [av] = promoteFloat(a) as [Value]
  return bind1(choleskyPrimitive, [av], { symmetrise: options.symmetrise ?? false })
}

/**
 * Solve A x = b given the Cholesky factor L of A (scipy.linalg.cho_solve), by two triangular solves. Batches broadcast, and
 * a factor without a batch of its own serves a whole batch of right-hand sides in one pass; a 1-D right-hand side is a vector.
 *
 * @param l - Lower Cholesky factor `[..., n, n]`.
 * @param b - Right-hand side `[..., n, k]` or `[n]`.
 * @returns The solution, differentiable in both arguments.
 * @throws OmaiError with code `shape` when `b` has not n rows (n entries for a vector): a batch of vectors is `[..., n, 1]`.
 * @example
 * ```ts
 * import { cholesky, choSolve } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(choSolve(cholesky([[4, 2], [2, 2]]), [6, 4])) // => [1, 1]
 * ```
 */
export function choSolve(l: TensorLike, b: TensorLike): Value {
  const [lv, bv] = promoteFloat(l, b) as [Value, Value]
  requireRows('choSolve', lv.shape, bv.shape)
  const cols = asColumns(lv, bv)
  const [lb, bb] = broadcastSolve(lv, cols.b)
  const x = lowerSolve(lb, lowerSolve(lb, bb), true)
  return cols.vector ? squeeze(x, -1) : x
}

const choInversePrimitive: Primitive<null> = definePrimitive<null>({
  name: 'choInverse',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: ([l]) => {
    const factor = l as NonNullable<typeof l>
    const n = squareSize(factor.shape, 'choInverse')
    // The kernel only reads the factor, so float64 data is read in place.
    const parts = matrixViews(factor).map((m) => choInverseKernel(m, n))
    return [assemble(factor, factor.dtype as FloatDType, factor.shape.slice(0, -2), [n, n], parts)]
  },
  // X = (L L^T)^{-1}: dX = -(M + M^T) with M = X dL L^{-1}, dL confined to the lower triangle that is read.
  jvp: ([l], [tl], _p, [x]) => {
    if (tl === null || tl === undefined) return [null]
    const lv = l as Value
    const m = matmul(x as Value, mT(lowerSolve(lv, mT(tril(tl)), true)))
    return [neg(add(m, mT(m)))]
  },
  // dL = -tril(X S L^{-T}) with S = G + G^T, the adjoint of the rule above: (L^{-1} S X)^T, by one triangular solve.
  vjp: ([g], [l], _p, [x]) => {
    if (g === null || g === undefined) return [null]
    const lv = l as Value
    const s = add(g, mT(g))
    return [neg(tril(mT(lowerSolve(lv, matmul(s, x as Value)))))]
  },
  // Factorisations already map over leading batch axes.
  batch: (xs, ds, p, n) => batchLeading(choInversePrimitive, xs, ds, p, n),
})

/**
 * The inverse A^{-1} = (L L^T)^{-1} of a symmetric positive-definite matrix from its Cholesky factor L, as LAPACK's `potri`:
 * L^{-1} by substitution, then L^{-T} L^{-1}, without solving against the zeros of the identity (4 to 5 times faster than
 * `choSolve(l, eye(n))` or `inv` of the matrix, and exactly symmetric). scipy has no single call for it
 * (`scipy.linalg.cho_solve((l, True), eye(n))`). Only the lower triangle of `l` is read. For the inverse of a matrix whose
 * factor is not at hand, `inv(a, { assume: 'spd' })` factors it once and differentiates in the matrix.
 *
 * @param l - Lower Cholesky factor `[..., n, n]`.
 * @returns A^{-1} `[..., n, n]`, differentiable in `l`.
 * @throws OmaiError with code `value` when `l` has a zero on its diagonal, or when the inverse leaves the double range.
 * @concept linear-algebra
 * @index function Inverse of an SPD matrix from its Cholesky factor (LAPACK potri).
 * @example
 * ```ts
 * import { cholesky, choInverse } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(choInverse(cholesky([[4, 2], [2, 2]]))) // => [[0.5, -0.5], [-0.5, 1]]
 * ```
 */
export function choInverse(l: TensorLike): Value {
  const [lv] = promoteFloat(l) as [Value]
  return bind1(choInversePrimitive, [lv], null)
}

/**
 * log det A from its Cholesky factor: 2 sum log diag(L).
 *
 * @param l - Lower Cholesky factor `[..., n, n]`.
 * @returns log det A, differentiable.
 * @example
 * ```ts
 * import { choleskyLogdet } from 'omai-engine/numerics/linalg'
 * import { item } from 'omai-engine/tensor'
 * item(choleskyLogdet([[2, 0], [1, 1]])) === 2 * Math.log(2) // => true
 * ```
 */
export function choleskyLogdet(l: TensorLike): Value {
  const [lv] = promoteFloat(l) as [Value]
  return mul(sum(log(diagPart(lv)), -1), 2)
}

/** Result of {@link choleskyJitter}. */
export interface JitteredCholesky {
  readonly l: Value
  /** The multiple of the identity that was added (0 when none was needed). */
  readonly jitter: number
}

/**
 * Cholesky with a jitter ladder: when A is not numerically positive definite, retry with A + j I for j = 1e-10, 1e-9,
 * ... (relative to the mean diagonal) up to `maxJitter`, and report the jitter used (as GP libraries do).
 *
 * @param a - Symmetric matrix `[n, n]`.
 * @param maxJitter - The largest relative jitter to try (default 1e-4).
 * @returns The factor and the jitter added.
 * @throws OmaiError with code `value` when even the largest jitter fails, or when `a` has a NaN or infinite entry (a
 *   jitter does not repair that, so the ladder is not walked).
 * @example
 * ```ts
 * import { choleskyJitter } from 'omai-engine/numerics/linalg'
 * choleskyJitter([[1, 1], [1, 1]]).jitter > 0 // => true
 * ```
 */
export function choleskyJitter(a: TensorLike, maxJitter = 1e-4): JitteredCholesky {
  const [av] = promoteFloat(a) as [Value]
  const n = squareSize(av.shape, 'choleskyJitter')
  // The checks read the primal's numbers where they are, without copying them.
  const data = primalOf(av).data
  assertFinite('choleskyJitter', data)
  // A jitter does not repair asymmetry either, so the ladder is not walked for it. A matrix that passed this check (and
  // the same plus a multiple of the identity) is factored without the primitive checking it again.
  const single = av.shape.length === 2
  if (single) requireSymmetric(data, n, 'choleskyJitter')
  const options = { symmetrise: single }
  try {
    const l = cholesky(av, options)
    // A pivot below eps^2 of the largest diagonal entry is a matrix that is singular to working precision whatever its
    // factorisation says (a solve with it divides by that pivot twice and overflows): it takes the ladder as well.
    if (pivotsAdequate(l, av, n)) return { l, jitter: 0 }
  } catch {
    // Not positive definite as given: walk up the ladder.
  }
  const scale = Math.abs(sumDiagonal(av)) / Math.max(1, n) || 1
  for (let rel = 1e-10; rel <= maxJitter * (1 + 1e-12); rel *= 10) {
    const jitter = rel * scale
    try {
      return { l: cholesky(add(av, mul(identity(n, av), jitter)), options), jitter }
    } catch {
      // Try the next rung.
    }
  }
  throw new OmaiError('value', `choleskyJitter: not positive definite even with relative jitter ${maxJitter}`)
}

/** Whether every pivot of the factor satisfies l_jj^2 >= eps^2 max_j a_jj (about 5e-32 of the largest diagonal entry). */
function pivotsAdequate(l: Value, a: Value, n: number): boolean {
  if (a.shape.length !== 2) return true
  const factor = primalOf(l).data
  const input = primalOf(a).data
  let largest = 0
  for (let j = 0; j < n; j++) largest = Math.max(largest, input[j * n + j] ?? 0)
  const floor = Number.EPSILON * Number.EPSILON * largest
  for (let j = 0; j < n; j++) {
    const p = factor[j * n + j] ?? 0
    if (p * p < floor || !(p > 0)) return false
  }
  return true
}

function sumDiagonal(a: Value): number {
  return item(sum(diagPart(a)))
}

/**
 * The Cholesky factor in scipy's cho_factor form (`{ c, lower }`), for {@link choSolve}.
 *
 * @param a - Symmetric positive-definite matrix.
 * @returns The lower factor and `lower: true`.
 * @example
 * ```ts
 * import { choFactor } from 'omai-engine/numerics/linalg'
 * choFactor([[4, 2], [2, 2]]).lower // => true
 * ```
 */
export function choFactor(a: TensorLike): { readonly c: Value; readonly lower: true } {
  return { c: cholesky(a), lower: true }
}

function rankOne(l: TensorLike, x: TensorLike, sign: 1 | -1, name: string): Tensor {
  const factor = concreteOrThrow(promoteFloat(l)[0] as Tensor, name)
  if (factor.shape.length !== 2)
    throw new OmaiError('shape', `${name}: expected a matrix, got ${factor.shape.length} axes`)
  const n = squareSize(factor.shape, name)
  const update = concreteOrThrow(promoteFloat(x)[0] as Tensor, name)
  if (update.data.length !== n)
    throw new OmaiError(
      'shape',
      `${name}: the vector must have ${n} entries (the size of the factor), got ${update.data.length}`,
    )
  const lv = Float64Array.from(factor.data)
  const v = Float64Array.from(update.data)
  // A diagonal entry or vector entry beyond about 1e150 (or below 1e-150) has a square outside the double range: such an
  // entry takes the form without squares. At ordinary scale the plain formula runs, and its bits are unchanged.
  const wide = (a: number, b: number): boolean => {
    const m = Math.max(Math.abs(a), Math.abs(b))
    return m > 1e150 || (m < 1e-150 && m > 0)
  }
  for (let k = 0; k < n; k++) {
    const lkk = lv[k * n + k] ?? 0
    const xk = v[k] ?? 0
    let r: number
    if (!wide(lkk, xk)) {
      const r2 = lkk * lkk + sign * xk * xk
      if (!(r2 > 0)) throw new OmaiError('value', `${name}: the result is not positive definite`)
      r = Math.sqrt(r2)
    } else if (sign === 1) r = Math.hypot(lkk, xk)
    else {
      // sqrt(lkk^2 - xk^2) = sqrt(lkk - |xk|) sqrt(lkk + |xk|), positive only when |xk| < lkk.
      if (!(Math.abs(xk) < lkk)) throw new OmaiError('value', `${name}: the result is not positive definite`)
      r = Math.sqrt(lkk - Math.abs(xk)) * Math.sqrt(lkk + Math.abs(xk))
    }
    const c = r / lkk
    const s = xk / lkk
    lv[k * n + k] = r
    for (let i = k + 1; i < n; i++) {
      lv[i * n + k] = ((lv[i * n + k] ?? 0) + sign * s * (v[i] ?? 0)) / c
      v[i] = c * (v[i] ?? 0) - s * (lv[i * n + k] ?? 0)
    }
  }
  return fromStorage(lv, [n, n], 'float64')
}

/**
 * The Cholesky factor of A + x x^T from that of A, in O(n^2) (the classic rank-one update).
 *
 * @param l - Lower Cholesky factor of A.
 * @param x - Update vector.
 * @returns The updated factor.
 * @example
 * ```ts
 * import { choleskyUpdate } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(choleskyUpdate([[1]], [Math.sqrt(3)])) // => [[2]]
 * ```
 */
export function choleskyUpdate(l: TensorLike, x: TensorLike): Tensor {
  return rankOne(l, x, 1, 'choleskyUpdate')
}

/**
 * The Cholesky factor of A - x x^T from that of A (the rank-one downdate).
 *
 * @param l - Lower Cholesky factor of A.
 * @param x - Downdate vector.
 * @returns The downdated factor.
 * @throws OmaiError with code `value` when A - x x^T is not positive definite.
 * @example
 * ```ts
 * import { choleskyDowndate } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(choleskyDowndate([[2]], [Math.sqrt(3)])) // => [[1]]
 * ```
 */
export function choleskyDowndate(l: TensorLike, x: TensorLike): Tensor {
  return rankOne(l, x, -1, 'choleskyDowndate')
}

/** A symmetric positive semi-definite matrix given by its size, its diagonal and a way to read one column, so that it never has to be formed. */
export interface ColumnAccess {
  readonly n: number
  /** The diagonal, `[n]`. */
  readonly diagonal: TensorLike
  /** Column `j` of the matrix, `[n]`. */
  readonly column: (j: number) => TensorLike
}

/** Options of {@link pivotedCholesky}. */
export interface PivotedCholeskyOptions {
  /** The most columns of the factor (default the size of the matrix). */
  readonly rank?: number
  /** Stop when the largest remaining diagonal entry is at or below this (default 0: only at the rank). */
  readonly tol?: number
}

/** The result of {@link pivotedCholesky}. */
export interface PivotedCholesky {
  /** The factor `L`, `[n, r]`, so that `L L'` approximates the matrix. */
  readonly factor: Tensor
  /** The pivot row chosen at each step, in order. */
  readonly pivots: number[]
  /** The diagonal of the matrix minus `L L'`, `[n]`: what the approximation misses, never negative. */
  readonly residual: Tensor
}

/**
 * The partial pivoted Cholesky factorisation (Harbrecht, Peters and Schneider 2012): at each step the row with the
 * largest remaining diagonal entry becomes the pivot and one column of the factor is added, so `L L'` is the best greedy
 * rank-`r` approximation, exact once the rank reaches the rank of the matrix. Only the diagonal and the pivot
 * columns are read, which is why it preconditions conjugate gradients on kernel matrices that are not stored.
 *
 * @param a - A symmetric positive semi-definite matrix, or its size, diagonal and a column reader.
 * @param options - The rank and a tolerance on the remaining diagonal.
 * @returns The factor, the pivots and the residual diagonal.
 * @throws OmaiError with code `shape` for a matrix that is not square.
 * @index function Partial pivoted Cholesky factorisation, a low-rank preconditioner.
 * @example
 * ```ts
 * import { pivotedCholesky } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * const { factor, pivots } = pivotedCholesky([[4, 2], [2, 3]])
 * pivots // => [0, 1]
 * toArray(factor) // => [[2, 0], [1, 1.4142135623730951]]
 * ```
 */
export function pivotedCholesky(a: TensorLike | ColumnAccess, options: PivotedCholeskyOptions = {}): PivotedCholesky {
  let access: ColumnAccess
  if (typeof a === 'object' && a !== null && 'column' in a && 'diagonal' in a) access = a as ColumnAccess
  else {
    const [m] = promoteFloat(a as TensorLike) as [Value]
    if (m.shape.length !== 2 || m.shape[0] !== m.shape[1])
      throw new OmaiError('shape', `pivotedCholesky: expected a square matrix, got [${m.shape.join(', ')}]`)
    access = {
      n: m.shape[0] ?? 0,
      diagonal: diagonalOf(m),
      column: (j) => reshape(sliceAxis(m, 1, j, j + 1), [-1]),
    }
  }
  const { n } = access
  const rank = Math.min(options.rank ?? n, n)
  const tol = options.tol ?? 0
  const rows = arange(n)
  let d = reshape(promoteFloat(access.diagonal)[0] as Value, [-1]) as Value
  let factor: Value = zeros([n, 0])
  const pivots: number[] = []
  for (let m = 0; m < rank; m++) {
    const pivot = item(argmax(d)) as number
    const top = item(sliceAxis(d, 0, pivot, pivot + 1)) as number
    if (!(top > tol)) break
    let col = reshape(promoteFloat(access.column(pivot))[0] as Value, [-1]) as Value
    if (m > 0) col = sub(col, reshape(matmul(factor, reshape(sliceAxis(factor, 0, pivot, pivot + 1), [m, 1])), [-1]))
    const next = div(col, Math.sqrt(top))
    d = where(equal(rows, pivot), 0, maximum(sub(d, mul(next, next)), 0))
    factor = concat([factor, expandDims(next, 1)], 1)
    pivots.push(pivot)
  }
  return { factor: factor as Tensor, pivots, residual: d as Tensor }
}

function diagonalOf(m: Value): Value {
  return diagonal(m)
}
