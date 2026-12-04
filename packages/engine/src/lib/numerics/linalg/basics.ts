/**
 * Basic matrix quantities, numpy.linalg style: determinants and their logarithms (`slogdet`), vector and matrix norms,
 * condition numbers, numerical rank, integer matrix powers, and tests and projections for symmetry and positive
 * definiteness.
 */

import { maxOf, OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  arg,
  bind,
  bind1,
  concat,
  definePrimitive,
  div,
  equal,
  type FloatDType,
  full,
  greater,
  isTraced,
  log,
  matmul,
  max,
  min,
  moveaxis,
  mul,
  type Primitive,
  pow,
  primalOf,
  prod,
  promoteFloat,
  reshape,
  sign,
  sliceAxis,
  sqrt,
  square,
  stopGradient,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import { luDetFactored, luFactorsOf, luSlogdetFactored, spdLogdetFactored } from './_factored.ts'
import { detKernel, scaleExponent, slogdetKernel } from './_kernels.ts'
import {
  assemble,
  diagPart,
  identity,
  matrixShape,
  matrixViews,
  namingNonFinite,
  relativeAsymmetry,
  squareSize,
  sym,
} from './_matrix.ts'
import { cholesky } from './cholesky.ts'
import { inv, type SolveAssumption } from './lu.ts'
import { svdvals } from './svd.ts'

// The fused log-determinant of concrete matrices: one primitive, one LU. Inside a transformation `slogdet` takes the factored
// route (`_factored.ts`), whose derivative rules reuse the LU, so this primitive has no rules of its own.
const slogdetPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'slogdet',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    const out = { shape: a.shape.slice(0, -2), dtype: a.dtype }
    return [out, out]
  },
  impl: ([a]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'slogdet')
    const batch = av.shape.slice(0, -2)
    // The determinant of a 0 x 0 matrix is 1 (numpy), and `matrices` yields no matrices for it.
    const results =
      n === 0
        ? Array.from({ length: batch.reduce((p, d) => p * d, 1) }, () => ({ sign: 1, logabsdet: 0 }))
        : matrixViews(av).map((m) => slogdetKernel(m, n))
    const dtype = av.dtype as FloatDType
    return [
      assemble(
        av,
        dtype,
        batch,
        [],
        results.map((r) => [r.sign]),
      ),
      assemble(
        av,
        dtype,
        batch,
        [],
        results.map((r) => [r.logabsdet]),
      ),
    ]
  },
})

/** Result of {@link slogdet}. */
export interface SlogdetResult {
  /** +1, -1, or 0 for a singular matrix. */
  readonly sign: Value
  /** log |det A| (-inf for a singular matrix). */
  readonly logabsdet: Value
}

/** Options of {@link slogdet}. */
export interface SlogdetOptions {
  /**
   * The structure of `a`, trusted without a scan, as for {@link solve}: `'spd'` (log det from the Cholesky factor, sign 1; only
   * the symmetric part is read, and a matrix that is not positive definite is an error), `'lower'`, `'upper'` or `'diagonal'`
   * (the product of the diagonal; only the diagonal is read) or `'general'` (LU, the default).
   */
  readonly assume?: SolveAssumption
}

/**
 * The sign and log of the absolute determinant (numpy.linalg.slogdet), without the overflow of {@link det}. With `assume` the
 * structure is taken as known: `'spd'` reads the log-determinant from the Cholesky factor, and its derivative A^{-1} is the inverse
 * from that factor (no LU, no solve against the identity).
 *
 * @param a - Square matrix `[..., n, n]`.
 * @param options - `assume`: the structure of `a`.
 * @returns `{ sign, logabsdet }`; logabsdet is differentiable (derivative A^{-T}; for `'spd'` the symmetric A^{-1}, for a triangle
 *   or a diagonal the reciprocals of the diagonal).
 * @throws OmaiError with code `value` when `assume: 'spd'` meets a matrix that is not positive definite, or not symmetric.
 * @concept linear-algebra
 * @example
 * ```ts
 * import { slogdet } from 'omai-engine/numerics/linalg'
 * import { item } from 'omai-engine/tensor'
 * item(slogdet([[0, 2], [3, 0]]).sign) // => -1
 * item(slogdet([[4, 2], [2, 2]], { assume: 'spd' }).logabsdet) === 2 * Math.log(2) // => true
 * ```
 */
export function slogdet(a: TensorLike, options: SlogdetOptions = {}): SlogdetResult {
  const [av] = promoteFloat(a) as [Value]
  const assume = options.assume ?? 'general'
  if (assume === 'spd') {
    squareSize(av.shape, 'slogdet')
    const logabsdet = spdLogdetFactored(av, cholesky(stopGradient(av)))
    return { sign: full(logabsdet.shape, 1, { dtype: av.dtype }), logabsdet }
  }
  if (assume !== 'general') {
    // A triangle or a diagonal: the determinant is the product of the diagonal.
    squareSize(av.shape, 'slogdet')
    const d = diagPart(av)
    return { sign: prod(sign(d), -1), logabsdet: sum(log(abs(d)), -1) }
  }
  if (isTraced(av)) {
    // Inside a transformation: the LU of the value, kept for the derivative rule.
    const [factor, piv] = luFactorsOf(av, null)
    const [s, logabsdet] = luSlogdetFactored(av, factor, piv)
    return { sign: s, logabsdet }
  }
  const [s, logabsdet] = bind(slogdetPrimitive, [av], null) as [Value, Value]
  return { sign: s, logabsdet }
}

// The fused determinant of concrete matrices; inside a transformation `det` takes the factored route (`_factored.ts`).
const detPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'det',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    return [{ shape: a.shape.slice(0, -2), dtype: a.dtype }]
  },
  impl: ([a]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'det')
    const batch = av.shape.slice(0, -2)
    // The determinant of a 0 x 0 matrix is 1 (numpy), and `matrices` yields no matrices for it.
    const results =
      n === 0
        ? Array.from({ length: batch.reduce((p, d) => p * d, 1) }, () => 1)
        : matrixViews(av).map((m) => detKernel(m, n))
    return [
      assemble(
        av,
        av.dtype as FloatDType,
        batch,
        [],
        results.map((r) => [r]),
      ),
    ]
  },
})

/**
 * The determinant (numpy.linalg.det), as the product of the LU pivots carried with a running power-of-two scale: it is
 * exact in the sense that the rounding error does not grow with the size of the determinant (`det(2 I_50)` is 2^50, where
 * `sign * exp(log |det|)` is off by 3e-14), and the product does not overflow on the way. Use {@link slogdet} for a
 * determinant outside the double range.
 *
 * @param a - Square matrix `[..., n, n]`.
 * @returns det A, differentiable everywhere: at a non-singular matrix the gradient is `det A A^{-T}`, at a singular one
 *   (any batch member, for orders up to 6) the cofactor matrix.
 * @example
 * ```ts
 * import { det } from 'omai-engine/numerics/linalg'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(det([[1, 2], [3, 4]])) + 2) < 1e-14 // => true
 * item(det([[2, 0], [0, 2]])) // => 4
 * ```
 */
export function det(a: TensorLike): Value {
  const [av] = promoteFloat(a) as [Value]
  if (!isTraced(av)) return bind1(detPrimitive, [av], null)
  // Inside a transformation: the LU of the value, kept for the derivative rule.
  const n = av.shape[av.shape.length - 1] ?? 0
  const [factor, piv] = luFactorsOf(av, null)
  if (n >= 1 && n <= MAX_COFACTOR_ORDER) {
    // The value without its derivative first (the product of the pivots, O(n) from the factor), to look for a zero.
    const value = luDetFactored(stopGradient(av), factor, piv)
    if (hasZero(value)) {
      // A singular matrix in the input (any member of a batch): `inv` has no value there, but the gradient of det is the
      // cofactor matrix, which exists. The value is the usual one, without its derivative; the derivative is that of the
      // cofactor expansion, added as a term that is exactly zero in value.
      const expansion = cofactorDet(av, n)
      return add(value, sub(expansion, stopGradient(expansion)))
    }
  }
  return luDetFactored(av, factor, piv)
}

// Orders up to which the gradient of det at a singular matrix is available (the cofactor expansion has n! terms).
const MAX_COFACTOR_ORDER = 6

// Whether a concrete look at the determinants finds a zero (false where the value cannot be read, inside `vmap`).
function hasZero(d: Value): boolean {
  try {
    return (primalOf(d).data as Float64Array).some((e) => e === 0)
  } catch {
    return false
  }
}

// The determinant by Laplace expansion along the first row, written with operations: exact and differentiable to every
// order at any matrix, singular or not. `a` is `[..., n, n]`.
function cofactorDet(a: Value, n: number): Value {
  const batch = a.shape.slice(0, -2)
  if (n === 1) return reshape(a, batch)
  const rest = sliceAxis(a, -2, 1, n)
  let total: Value | null = null
  for (let j = 0; j < n; j++) {
    const entry = reshape(sliceAxis(sliceAxis(a, -2, 0, 1), -1, j, j + 1), batch)
    const left = j > 0 ? sliceAxis(rest, -1, 0, j) : null
    const right = j < n - 1 ? sliceAxis(rest, -1, j + 1, n) : null
    const minor = left !== null && right !== null ? concat([left, right], -1) : (left ?? (right as Value))
    const term = mul(entry, cofactorDet(minor, n - 1))
    total = total === null ? term : j % 2 === 0 ? add(total, term) : sub(total, term)
  }
  return total as Value
}

/** Matrix and vector norm orders (numpy.linalg.norm `ord`). */
export type NormOrder = 'fro' | 'nuc' | number

/**
 * Vector or matrix norm (numpy.linalg.norm). With no `axis`: no `ord` is the 2-norm of all the entries (any rank); a
 * 1-D input is a vector (`ord`: any p, Infinity, -Infinity, 0 for the count of non-zeros; default 2) and a 2-D one a
 * matrix (`ord`: 'fro' (default), 'nuc', 1, -1, 2, -2, Infinity, -Infinity); an `ord` on more than two dimensions
 * needs an `axis`, as in numpy. An integer `axis` gives vector norms along it; a pair of axes gives matrix norms over
 * them, batched over the rest (`axis: [-2, -1]` for a stack of matrices). The Euclidean and Frobenius norms neither
 * overflow nor underflow (entries of 1e200 or 1e-200 give 5e200 for [3, 4] times that scale, where numpy gives
 * Infinity or 0).
 *
 * @param x - A tensor.
 * @param ord - The norm.
 * @param axis - The axis of vector norms, or the two axes of matrix norms.
 * @returns The norm, differentiable where the norm is.
 * @throws OmaiError with code `shape` for an `ord` without an `axis` on more than two dimensions, or a bad axis.
 * @concept linear-algebra
 * @index function Vector and matrix norms, like numpy.linalg.norm.
 * @example
 * ```ts
 * import { norm } from 'omai-engine/numerics/linalg'
 * import { arange, item, reshape, toArray } from 'omai-engine/tensor'
 * item(norm([3, 4])) // => 5
 * item(norm([[1, 2], [3, 4]], 1)) // => 6
 * const stackOfMatrices = reshape(arange(8), [2, 2, 2])
 * Math.round(item(norm(stackOfMatrices)) * 1e6) / 1e6 // => 11.83216
 * toArray(norm(stackOfMatrices, 'fro', [-2, -1])).map((v) => Math.round(v * 1e6) / 1e6) // => [3.741657, 11.224972]
 * toArray(norm([[3, 4], [6, 8]], 2, 1)) // => [5, 10]
 * ```
 */
export function norm(x: TensorLike, ord?: NormOrder, axis?: number | readonly [number, number]): Value {
  const [v] = promoteFloat(x) as [Value]
  const rank = v.shape.length
  if (axis !== undefined) return normAlong(v, ord, axis)
  if (rank === 1) return vectorNorm(v, ord === undefined ? 2 : ord)
  if (rank === 2) return matrixNorm(v, ord)
  if (ord === undefined) return euclidean(reshape(v, [-1]), 1)
  throw new OmaiError('shape', 'norm: an ord on more than two dimensions needs an axis')
}

/** The norm along an axis (vector norms) or over two axes (matrix norms, batched over the rest). */
function normAlong(v: Value, ord: NormOrder | undefined, axis: number | readonly [number, number]): Value {
  const rank = v.shape.length
  const at = (a: number): number => {
    const k = a < 0 ? a + rank : a
    if (!(Number.isInteger(k) && k >= 0 && k < rank)) throw new OmaiError('shape', `norm: axis ${a} is out of range`)
    return k
  }
  if (typeof axis === 'number') return vectorNorm(moveaxis(v, at(axis), -1), ord === undefined ? 2 : ord)
  const [row, col] = [at(axis[0]), at(axis[1])]
  if (row === col) throw new OmaiError('shape', 'norm: the two axes of a matrix norm must differ')
  return matrixNorm(moveaxis(moveaxis(v, row, -1), col > row ? col - 1 : col, -1), ord, true)
}

/** A matrix norm over the last two axes; `moved` when they were moved there with the column axis last. */
function matrixNorm(v: Value, ord: NormOrder | undefined, moved = false): Value {
  if (!moved) matrixShape(v.shape, 'norm')
  const o = ord ?? 'fro'
  if (o === 'fro') return euclidean(v, 2)
  if (o === 'nuc') return sum(svdvals(v), -1)
  // The largest singular value needs the absolute accuracy of Golub-Kahan, eps max(s), which the Jacobi sweeps' relative accuracy of
  // every singular value exceeds; the smallest (ord -2) does need Jacobi.
  if (o === 2) return max(svdvals(v, { method: 'golub-kahan' }), -1)
  if (o === -2) return min(svdvals(v), -1)
  if (o === 1) return max(sum(abs(v), -2), -1)
  if (o === -1) return min(sum(abs(v), -2), -1)
  if (o === Number.POSITIVE_INFINITY) return max(sum(abs(v), -1), -1)
  if (o === Number.NEGATIVE_INFINITY) return min(sum(abs(v), -1), -1)
  throw new OmaiError('value', `norm: unsupported matrix norm ${String(o)}`)
}

/**
 * sqrt of the sum of squares over the last `axes` axes. The squares of entries beyond about 1e154 or below 1e-154 leave the
 * double range, so such a tensor is scaled by an exact power of two first (the largest entry into [1, 2)) and the result
 * scaled back; at ordinary scale nothing is scaled and the bits are those of the plain sum.
 */
function euclidean(v: Value, axes: 1 | 2): Value {
  // The root of an exact zero is taken as 0 with derivative 0 (the subgradient of the norm at the origin, as PyTorch and JAX
  // return), where the derivative of sqrt at 0 is infinite and times the zero of the squares gives NaN.
  const rootSumSquares = (x: Value): Value => {
    const total = axes === 1 ? sum(square(x), -1) : sum(sum(square(x), -1), -1)
    const isZero = equal(total, 0)
    return where(isZero, 0, sqrt(where(isZero, 1, total)))
  }
  // The scan reads the primal's storage where it is, without copying it.
  const e = scaleExponent(primalOf(v).data)
  if (e === 0) return rootSumSquares(v)
  // Two factors, so that neither 2^-e nor 2^e overflows when the exponent reaches +-1074.
  const half = Math.trunc(e / 2)
  return mul(mul(rootSumSquares(mul(mul(v, 2 ** -half), 2 ** (half - e))), 2 ** half), 2 ** (e - half))
}

function vectorNorm(v: Value, ord: NormOrder): Value {
  if (ord === 'fro' || ord === 2) return euclidean(v, 1)
  if (ord === Number.POSITIVE_INFINITY) return max(abs(v), -1)
  if (ord === Number.NEGATIVE_INFINITY) return min(abs(v), -1)
  if (ord === 0) return sum(greater(abs(v), 0), -1)
  if (ord === 1) return sum(abs(v), -1)
  if (typeof ord === 'number') return powNorm(abs(v), ord)
  throw new OmaiError('value', `norm: unsupported vector norm ${String(ord)}`)
}

function powNorm(a: Value, p: number): Value {
  // |x|^p leaves the double range when p log10 |x| is beyond about +-290 (1e200 cubed, 1e-200 cubed): then the vector is scaled by
  // an exact power of two to a largest entry in [1, 2), and the root scaled back. Inside the range nothing is scaled (the bits are
  // those of the plain formula).
  // `a` holds absolute values already: the largest is read from its storage without copying it.
  const largest = Math.max(0, maxOf(primalOf(a).data))
  const e =
    largest > 0 && Number.isFinite(largest) && Math.abs(p * Math.log10(largest)) > 290
      ? Math.floor(Math.log2(largest))
      : 0
  if (e === 0) return pow(sum(pow(a, p), -1), 1 / p)
  const half = Math.trunc(e / 2)
  const scaled = mul(mul(a, 2 ** -half), 2 ** (half - e))
  return mul(mul(pow(sum(pow(scaled, p), -1), 1 / p), 2 ** half), 2 ** (e - half))
}

/**
 * The condition number (numpy.linalg.cond): the ratio of extreme singular values for `p` = 2 (default) or -2,
 * otherwise norm(A, p) norm(A^{-1}, p).
 *
 * @param a - Matrix `[..., m, n]` (square unless p is 2 or -2).
 * @param p - The norm.
 * @returns The condition number, differentiable.
 * @throws OmaiError with code `value` when the input has a NaN or infinite entry.
 * @example
 * ```ts
 * import { cond } from 'omai-engine/numerics/linalg'
 * import { item } from 'omai-engine/tensor'
 * item(cond([[2, 0], [0, 0.5]])) // => 4
 * ```
 */
export function cond(a: TensorLike, p: NormOrder = 2): Value {
  const [v] = promoteFloat(a) as [Value]
  return namingNonFinite('cond', () => {
    if (p === 2 || p === -2) {
      const s = svdvals(v)
      return p === 2 ? div(max(s, -1), min(s, -1)) : div(min(s, -1), max(s, -1))
    }
    // A singular matrix has an infinite condition number in every norm (numpy returns inf), not the error of the inverse.
    try {
      return mul(norm(v, p, [-2, -1]), norm(inv(v), p, [-2, -1]))
    } catch (error) {
      if (
        error instanceof OmaiError &&
        error.code === 'value' &&
        error.message.includes('singular') &&
        v.shape.length === 2
      )
        return full([], Number.POSITIVE_INFINITY, { dtype: v.dtype })
      throw error
    }
  })
}

/**
 * The numerical rank (numpy.linalg.matrix_rank): the number of singular values above `tol` (default
 * max(s) max(m, n) eps).
 *
 * @param a - Matrix `[m, n]`.
 * @param tol - Threshold.
 * @returns The rank.
 * @throws OmaiError with code `value` when the input has a NaN or infinite entry.
 * @example
 * ```ts
 * import { matrixRank } from 'omai-engine/numerics/linalg'
 * matrixRank([[1, 2], [2, 4]]) // => 1
 * ```
 */
export function matrixRank(a: TensorLike, tol?: number): number {
  const [v] = promoteFloat(a) as [Value]
  const { m, n } = matrixShape(v.shape, 'matrixRank')
  const s = toFlat(namingNonFinite('matrixRank', () => svdvals(v)))
  const largest = s.length === 0 ? 0 : Math.max(0, maxOf(s))
  const threshold = tol ?? largest * Math.max(m, n) * 2.220446049250313e-16
  return s.filter((x) => x > threshold).length
}

/**
 * Integer power of a square matrix (numpy.linalg.matrix_power) by repeated squaring; negative powers invert first.
 *
 * @param a - Square matrix `[..., n, n]`.
 * @param k - The power (an integer).
 * @returns A^k, differentiable.
 * @example
 * ```ts
 * import { matrixPower } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(matrixPower([[1, 1], [0, 1]], 3)) // => [[1, 3], [0, 1]]
 * ```
 */
export function matrixPower(a: TensorLike, k: number): Value {
  if (!Number.isInteger(k)) throw new OmaiError('value', 'matrixPower: the power must be an integer')
  const [v] = promoteFloat(a) as [Value]
  const n = squareSize(v.shape, 'matrixPower')
  let base = k < 0 ? inv(v) : v
  let e = Math.abs(k)
  let result: Value | undefined
  while (e > 0) {
    if (e % 2 === 1) result = result === undefined ? base : matmul(result, base)
    e = Math.floor(e / 2)
    if (e > 0) base = matmul(base, base)
  }
  return result ?? mul(identity(n, v), 1)
}

/**
 * Whether a matrix equals its transpose within a relative tolerance: every pair satisfies
 * `|a_ij - a_ji| <= tol * max |a|`, with the largest entry of the matrix as the scale, so the answer does not depend on
 * the units of the matrix (`1e8 [[2, 0.3], [0.1 + 0.2, 2]]` is symmetric and `1e-12 [[1, 2], [3, 1]]` is not). A matrix
 * with a NaN or infinite entry is not symmetric. A batch is symmetric when every matrix is.
 *
 * @param a - Matrix `[..., n, n]`.
 * @param tol - Relative tolerance (default 1e-10).
 * @returns `true` when symmetric.
 * @example
 * ```ts
 * import { isSymmetric } from 'omai-engine/numerics/linalg'
 * isSymmetric([[1, 2], [2, 1]]) // => true
 * isSymmetric([[1e-12, 2e-12], [3e-12, 1e-12]]) // => false
 * ```
 */
export function isSymmetric(a: TensorLike, tol = 1e-10): boolean {
  const [v] = promoteFloat(a) as [Value]
  const { m, n } = matrixShape(v.shape, 'isSymmetric')
  if (m !== n) return false
  return matrixViews(primalOf(v) as Tensor).every((x) => relativeAsymmetry(x, n).value <= tol)
}

/**
 * The symmetric part `(A + A^T) / 2` of a square matrix (or a batch of them, over the last two axes): the projection
 * onto symmetric matrices, used to keep Riccati and Hessian recursions symmetric under rounding. Differentiable.
 *
 * @param a - Matrix `[..., n, n]`.
 * @returns The symmetric part, same shape.
 * @throws OmaiError with code `shape` when the matrices are not square.
 * @example
 * ```ts
 * import { symmetricPart } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(symmetricPart([[1, 2], [4, 3]])) // => [[1, 3], [3, 3]]
 * ```
 */
export function symmetricPart(a: TensorLike): Value {
  const [v] = promoteFloat(a) as [Value]
  squareSize(v.shape, 'symmetricPart')
  return sym(v)
}

/**
 * Whether a symmetric matrix is positive definite (its Cholesky factorisation succeeds).
 *
 * @param a - Symmetric matrix `[n, n]`.
 * @returns `true` when positive definite; a matrix with a NaN or infinite entry is not (`false`, the one place a
 *   non-finite matrix is answered rather than rejected: a predicate has no other honest value).
 * @example
 * ```ts
 * import { isPositiveDefinite } from 'omai-engine/numerics/linalg'
 * isPositiveDefinite([[2, 1], [1, 2]]) // => true
 * isPositiveDefinite([[1, 2], [2, 1]]) // => false
 * ```
 */
export function isPositiveDefinite(a: TensorLike): boolean {
  if (!isSymmetric(a)) return false
  try {
    cholesky(a)
    return true
  } catch {
    return false
  }
}
