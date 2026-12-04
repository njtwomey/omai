/**
 * LU factorisation with partial pivoting and what is built on it: `solve` and `inv` (numpy.linalg), `lu` with explicit
 * permutation, and the packed `luFactor` and `luSolve` pair (scipy.linalg) for solving many right-hand sides with one
 * factorisation.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arg,
  batchLeading,
  bind,
  bind1,
  concreteOrThrow,
  definePrimitive,
  div,
  expandDims,
  type FloatDType,
  fromStorage,
  isTraced,
  type MaybeZero,
  matmul,
  type Primitive,
  primalOf,
  promoteFloat,
  squeeze,
  stopGradient,
  type Tensor,
  type TensorLike,
  toFlat,
  tril,
  triu,
  type Value,
} from '../../tensor/index.ts'
import { assertFinite } from '../_vector.ts'
import { luFactorsOf, luInverse, luSolveFactored, spdInverseFactored, spdSolveFactored } from './_factored.ts'
import { luInverseKernel, luKernel, luSolveKernel, solveKernel } from './_kernels.ts'
import {
  asColumns,
  assemble,
  broadcastSolve,
  diagPart,
  float64Of,
  identity,
  matrixShape,
  matrixViews,
  mT,
  namingNonFinite,
  pairMatrices,
  requireRows,
  solveColumns,
  squareSize,
} from './_matrix.ts'
import { cholesky } from './cholesky.ts'
import { solveTriangular, triangularSolve } from './triangular.ts'

// ---------------------------------------------------------------------------------------------------------------------
// solve

// The fused solve of concrete operands: one primitive, one LU. Inside a transformation `solve` takes the factored route
// (`_factored.ts`), whose derivative rules reuse the LU, so this primitive has no rules of its own.
const solvePrimitive: Primitive<null> = definePrimitive<null>({
  name: 'solve',
  abstractEval: (xs) => {
    requireRows('solve', arg(xs, 0).shape, arg(xs, 1).shape)
    return [arg(xs, 1)]
  },
  impl: ([a, b]) => {
    const av = a as NonNullable<typeof a>
    const bv = b as NonNullable<typeof b>
    const n = squareSize(av.shape, 'solve')
    const { batch, n: k } = matrixShape(bv.shape, 'solve')
    requireRows('solve', av.shape, bv.shape)
    // The kernel copies what it writes (the LU and the permuted right-hand side), so float64 operands are read in place.
    const bs = matrixViews(bv, 'solve')
    const as = matrixViews(av, 'solve')
    const dtype = bv.dtype as FloatDType
    if (pairMatrices('solve', as.length, bs.length) === 'shared') {
      // One matrix for a batch of right-hand sides: one LU, and the two triangular passes over all their columns.
      const out = solveColumns(bs, n, k, dtype, (columns, width) =>
        solveKernel(as[0] as Float64Array, columns, n, width),
      )
      return [bv.backend.wrap(dtype, [...bv.shape], out)]
    }
    const parts = as.map((m, i) => solveKernel(m, bs[i] as Float64Array, n, k))
    return [assemble(bv, dtype, batch, [n, k], parts)]
  },
})

// The fused inverse of concrete matrices: one primitive, one LU, and the inverse from its factors by `luInverseKernel` (LAPACK's
// getri: 2 n^3 / 3 multiply-adds where solving against the identity takes n^3). Inside a transformation `inv` takes the factored route
// (`luInverse`, whose derivative rules reuse the LU), so this primitive has no rules of its own.
const invPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'inv',
  abstractEval: (xs) => {
    squareSize(arg(xs, 0).shape, 'inv')
    return [arg(xs, 0)]
  },
  impl: ([a]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'inv')
    // The kernel copies the matrix it factors, so float64 operands are read in place.
    const parts = matrixViews(av, 'inv').map((m) => {
      const { lu, piv } = luKernel(m, n)
      return luInverseKernel(lu, piv, n)
    })
    return [assemble(av, av.dtype as FloatDType, av.shape.slice(0, -2), [n, n], parts)]
  },
})

/** What `solve` may assume about its matrix instead of finding out (scipy's `assume_a`, with the two triangles and the diagonal). */
export type SolveAssumption = 'general' | 'spd' | 'lower' | 'upper' | 'diagonal'

/** Options of {@link solve}. */
export interface SolveOptions {
  /**
   * The structure of `a`, trusted without a scan: `'spd'` (symmetric positive definite: Cholesky, only the symmetric part is read),
   * `'lower'` or `'upper'` (triangular: substitution, only that triangle is read), `'diagonal'` (a division by the diagonal, O(n);
   * only the diagonal is read) or `'general'` (LU with partial pivoting, the default). A violated assumption that the route can see
   * is an error: a matrix that is not positive definite for `'spd'`, a zero on the diagonal for the other three. The cotangent of `a`
   * is the one of the route: symmetric for `'spd'`, confined to the triangle or the diagonal for the others.
   */
  readonly assume?: SolveAssumption
}

/**
 * Solve a square linear system A x = b by LU with partial pivoting (numpy.linalg.solve). Batches broadcast, and a matrix
 * without a batch of its own is factored once for a whole batch of right-hand sides; a 1-D right-hand side is a vector. With `assume` the structure is taken as known and the matching route runs instead: Cholesky for
 * `'spd'` (1.6 times faster than LU at n = 200, 1.4 at n = 100), substitution for a triangle (40 times at n = 200) and a division
 * for a diagonal (O(n): 320 times at n = 200). The derivative reuses the factorisation of the value (the LU, or the Cholesky
 * factor for `'spd'`) instead of factoring again, and an input that needs no derivative gets none computed.
 *
 * @param a - Square matrix `[..., n, n]`.
 * @param b - Right-hand side `[..., n, k]` or `[n]`.
 * @param options - `assume`: the structure of `a`.
 * @returns The solution, differentiable in both arguments.
 * @throws OmaiError with code `value` when A is exactly singular (or, with `assume`, violates it: not positive definite, or a zero on the
 *   diagonal), or when `a` or `b` has a NaN or infinite entry.
 * @throws OmaiError with code `shape` when `b` has not n rows (n entries for a vector): a batch of vectors is `[..., n, 1]`.
 * @concept linear-algebra
 * @index function Solve a square linear system by LU, like numpy.linalg.solve.
 * @example
 * ```ts
 * import { solve } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solve([[3, 1], [1, 2]], [9, 8])) // => [2, 3]
 * toArray(solve([[4, 2], [2, 3]], [2, 1], { assume: 'spd' })) // => [0.5, 0]
 * toArray(solve([[2, 0], [0, 4]], [2, 8], { assume: 'diagonal' })) // => [1, 2]
 * ```
 */
export function solve(a: TensorLike, b: TensorLike, options: SolveOptions = {}): Value {
  const [av, bv] = promoteFloat(a, b) as [Value, Value]
  const assume = options.assume ?? 'general'
  requireRows('solve', av.shape, bv.shape)
  if (assume === 'lower' || assume === 'upper') return solveTriangular(av, bv, { lower: assume === 'lower' })
  const cols = asColumns(av, bv)
  if (assume === 'spd') {
    // The Cholesky factor of the (broadcast) matrix, computed once; the derivative goes through the matrix and reuses it.
    const [as, bs] = broadcastSolve(av, cols.b)
    const x = spdSolveFactored(as, cholesky(stopGradient(as)), bs)
    return cols.vector ? squeeze(x, -1) : x
  }
  if (assume === 'diagonal') {
    const n = squareSize(av.shape, 'solve')
    const d = diagPart(av)
    const flat = toFlat(primalOf(d))
    assertFinite('solve', flat, 'a')
    const zero = flat.findIndex((v) => v === 0)
    if (zero >= 0)
      throw new OmaiError(
        'value',
        `solve: matrix is singular (assume 'diagonal': a zero on the diagonal at row ${zero % n})`,
      )
    const x = div(cols.b, expandDims(d, -1))
    return cols.vector ? squeeze(x, -1) : x
  }
  const [ab, bb] = broadcastSolve(av, cols.b)
  let x: Value
  if (isTraced(ab) || isTraced(bb)) {
    // Inside a transformation: the LU of the value, kept for the derivative rules.
    const [factor, piv] = luFactorsOf(ab, 'solve')
    x = luSolveFactored(ab, factor, piv, bb)
  } else x = bind1(solvePrimitive, [ab, bb], null)
  return cols.vector ? squeeze(x, -1) : x
}

/** Options of {@link inv}. */
export interface InvOptions {
  /**
   * The structure of `a`, trusted without a scan, as for {@link solve}: `'spd'` (the inverse from the Cholesky factor, LAPACK's
   * `potri`: 4 to 5 times faster than LU, exactly symmetric; only the symmetric part is read), `'lower'` or `'upper'` (a
   * triangular inverse), `'diagonal'` (the reciprocals of the diagonal) or `'general'` (LU, the default).
   */
  readonly assume?: SolveAssumption
}

/**
 * The inverse of a square matrix (numpy.linalg.inv), as the solution of A X = I. With `assume` the structure is taken as known:
 * `'spd'` inverts from the Cholesky factor without solving against the identity (scipy's `cho_solve` against the identity, or
 * LAPACK's `potri`), and its derivative needs no factorisation at all. The general inverse is formed from the LU
 * factors as LAPACK's `getri` does (1.2 to 1.4 times faster than solving against the identity at n = 30 to 200).
 *
 * @param a - Square matrix `[..., n, n]`.
 * @param options - `assume`: the structure of `a`.
 * @returns A^{-1}, differentiable.
 * @throws OmaiError with code `value` when the input has a NaN or infinite entry, when it is singular, or when it violates `assume`.
 * @index function Matrix inverse, batched and differentiable.
 * @example
 * ```ts
 * import { inv } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(inv([[2, 0], [0, 4]])) // => [[0.5, 0], [0, 0.25]]
 * toArray(inv([[4, 2], [2, 2]], { assume: 'spd' })) // => [[0.5, -0.5], [-0.5, 1]]
 * ```
 */
export function inv(a: TensorLike, options: InvOptions = {}): Value {
  const [av] = promoteFloat(a) as [Value]
  const n = squareSize(av.shape, 'inv')
  const assume = options.assume ?? 'general'
  if (assume === 'spd') return namingNonFinite('inv', () => spdInverseFactored(av, cholesky(stopGradient(av))))
  if (assume === 'general') {
    return namingNonFinite('inv', () => {
      // Inside a transformation: the LU of the value, kept for the derivative rules; else the fused kernel.
      if (!isTraced(av)) return bind1(invPrimitive, [av], null)
      const [factor, piv] = luFactorsOf(av, 'inv')
      return luInverse(av, factor, piv)
    })
  }
  return namingNonFinite('inv', () => solve(av, identity(n, av), { assume }))
}

// ---------------------------------------------------------------------------------------------------------------------
// LU factorisation

function permutationMatrix(perm: Int32Array, n: number): Float64Array {
  // Rows of P A are rows perm[i] of A; scipy returns P with A = P L U, i.e. the transpose: P[perm[i], i] = 1.
  const p = new Float64Array(n * n)
  perm.forEach((src, i) => {
    p[src * n + i] = 1
  })
  return p
}

const luPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'lu',
  abstractEval: (xs) => [arg(xs, 0), arg(xs, 0), arg(xs, 0)],
  impl: ([a]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'lu')
    const batch = av.shape.slice(0, -2)
    const ps: Float64Array[] = []
    const ls: Float64Array[] = []
    const us: Float64Array[] = []
    // The kernel copies the matrix it factors, so float64 data is read in place.
    for (const m of matrixViews(av, 'lu')) {
      const { lu, perm } = luKernel(m, n)
      const l = new Float64Array(n * n)
      const u = new Float64Array(n * n)
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          if (j < i) l[i * n + j] = lu[i * n + j] ?? 0
          else u[i * n + j] = lu[i * n + j] ?? 0
        }
        l[i * n + i] = 1
      }
      ps.push(permutationMatrix(perm, n))
      ls.push(l)
      us.push(u)
    }
    const dtype = av.dtype as FloatDType
    return [ps, ls, us].map((parts) => assemble(av, dtype, batch, [n, n], parts))
  },
  // A = P L U: with X = L^{-1} P^T dA U^{-1}, dL = L tril(X, -1) and dU = triu(X) U (P is locally constant).
  jvp: (_xs, [ta], _p, [p, l, u]) => {
    if (ta === null || ta === undefined) return [null, null, null]
    const x = sandwich(l as Value, u as Value, matmul(mT(p as Value), ta))
    return [null, matmul(l as Value, tril(x, -1)), matmul(triu(x), u as Value)]
  },
  // The adjoint: dA = P L^{-T} (tril(L^T dL, -1) + triu(dU U^T)) U^{-T}.
  vjp: ([, gl, gu], _xs, _p, [p, l, u]) => {
    let xbar: MaybeZero = null
    if (gl !== null && gl !== undefined) xbar = tril(matmul(mT(l as Value), gl), -1)
    if (gu !== null && gu !== undefined) {
      const t = triu(matmul(gu, mT(u as Value)))
      xbar = xbar === null ? t : add(xbar, t)
    }
    if (xbar === null) return [null]
    return [matmul(p as Value, adjointSandwich(l as Value, u as Value, xbar))]
  },
  // Factorisations already map over leading batch axes.
  batch: (xs, ds, p, n) => batchLeading(luPrimitive, xs, ds, p, n),
})

// L^{-1} Y U^{-1}, with L unit lower and U upper.
function sandwich(l: Value, u: Value, y: Value): Value {
  const y1 = triangularSolve(l, y, { lower: true, transpose: false, unitDiagonal: true })
  return mT(triangularSolve(u, mT(y1), { lower: false, transpose: true, unitDiagonal: false }))
}

// L^{-T} Y U^{-T}.
function adjointSandwich(l: Value, u: Value, y: Value): Value {
  const y1 = triangularSolve(l, y, { lower: true, transpose: true, unitDiagonal: true })
  return mT(triangularSolve(u, mT(y1), { lower: false, transpose: false, unitDiagonal: false }))
}

/** Result of {@link lu}. */
export interface LuResult {
  /** Permutation matrix. */
  readonly p: Value
  /** Unit lower-triangular factor. */
  readonly l: Value
  /** Upper-triangular factor. */
  readonly u: Value
}

/**
 * LU factorisation with partial pivoting, A = P L U (scipy.linalg.lu), for square matrices.
 *
 * @param a - Square matrix `[..., n, n]`.
 * @returns `{ p, l, u }`; L and U are differentiable (P is piecewise constant).
 * @throws OmaiError with code `value` when the input has a NaN or infinite entry.
 * @concept linear-algebra
 * @example
 * ```ts
 * import { lu } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(lu([[1, 2], [3, 4]]).p) // => [[0, 1], [1, 0]]
 * ```
 */
export function lu(a: TensorLike): LuResult {
  const [av] = promoteFloat(a) as [Value]
  const [p, l, u] = bind(luPrimitive, [av], null) as [Value, Value, Value]
  return { p, l, u }
}

/** A packed LU factorisation with LAPACK pivot indices (scipy.linalg.lu_factor's output). */
export interface LuFactorisation {
  /** L (unit, below the diagonal) and U (on and above) in one matrix. */
  readonly lu: Tensor
  /** Row j was interchanged with row piv[j] at step j. */
  readonly piv: Tensor<'int32'>
}

/**
 * The packed LU factorisation with partial pivoting (scipy.linalg.lu_factor), to solve many right-hand sides with
 * {@link luSolve}.
 *
 * @param a - Square matrix `[n, n]`.
 * @returns The packed factors and pivot indices.
 * @throws OmaiError with code `value` when the input has a NaN or infinite entry.
 * @example
 * ```ts
 * import { luFactor } from 'omai-engine/numerics/linalg'
 * Array.from(luFactor([[1, 2], [3, 4]]).piv.data) // => [1, 1]
 * ```
 */
export function luFactor(a: TensorLike): LuFactorisation {
  const t = concreteOrThrow(promoteFloat(a)[0] as Tensor, 'luFactor')
  const n = squareSize(t.shape, 'luFactor')
  assertFinite('luFactor', t.data)
  // The kernel copies the matrix it factors.
  const { lu: packed, piv } = luKernel(float64Of(t.data), n)
  return { lu: fromStorage(packed, [n, n], 'float64'), piv: fromStorage(piv, [n], 'int32') }
}

/**
 * Solve A x = b from a packed LU factorisation (scipy.linalg.lu_solve).
 *
 * @param factorisation - From {@link luFactor}.
 * @param b - Right-hand side `[n]` or `[n, k]`.
 * @param options - `transpose` to solve A^T x = b.
 * @returns The solution.
 * @example
 * ```ts
 * import { luFactor, luSolve } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(luSolve(luFactor([[3, 1], [1, 2]]), [9, 8])) // => [2, 3]
 * ```
 */
export function luSolve(
  factorisation: LuFactorisation,
  b: TensorLike,
  options: { readonly transpose?: boolean } = {},
): Tensor {
  const packed = factorisation.lu
  const n = packed.shape[0] ?? 0
  const rhs = concreteOrThrow(promoteFloat(b)[0] as Tensor, 'luSolve')
  const k = rhs.shape.length === 1 ? 1 : (rhs.shape[1] ?? 1)
  // The kernel only reads the factors and the right-hand side; A^T = U^T L^T P for the transpose.
  const out = luSolveKernel(
    float64Of(packed.data),
    factorisation.piv.data,
    float64Of(rhs.data),
    n,
    k,
    options.transpose === true,
  )
  return fromStorage(out, rhs.shape, 'float64')
}
