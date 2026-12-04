/**
 * Triangular solves by substitution as a differentiable primitive (scipy.linalg `solve_triangular`, upper or lower,
 * transposed, unit diagonal), and inverses of triangular matrices. The Cholesky, LU and QR solves are built on it.
 */

import {
  arg,
  bind1,
  cast,
  definePrimitive,
  eye,
  type FloatDType,
  type MaybeZero,
  matmul,
  matmulPrimitive,
  neg,
  type Primitive,
  promoteFloat,
  squeeze,
  sub,
  sumToShape,
  type TensorLike,
  tril,
  triu,
  type Value,
} from '../../tensor/index.ts'
import { type TriangularOptions, triangularKernel } from './_kernels.ts'
import {
  asColumns,
  assemble,
  batchSolve,
  broadcastSolve,
  matrixShape,
  matrixViews,
  mT,
  pairMatrices,
  requireRows,
  solveColumns,
  squareSize,
} from './_matrix.ts'

/** The part of A a triangular solve reads: its triangle, without the diagonal when the diagonal is taken as ones. */
function usedTriangle(x: Value, o: TriangularOptions): Value {
  const k = o.unitDiagonal ? (o.lower ? -1 : 1) : 0
  return o.lower ? tril(x, k) : triu(x, k)
}

const triangularPrimitive: Primitive<TriangularOptions> = definePrimitive<TriangularOptions>({
  name: 'solveTriangular',
  abstractEval: (xs) => {
    requireRows('solveTriangular', arg(xs, 0).shape, arg(xs, 1).shape)
    return [arg(xs, 1)]
  },
  impl: ([a, b], o) => {
    const t = a as NonNullable<typeof a>
    const rhs = b as NonNullable<typeof b>
    const n = squareSize(t.shape, 'solveTriangular')
    const { batch, n: k } = matrixShape(rhs.shape, 'solveTriangular')
    requireRows('solveTriangular', t.shape, rhs.shape)
    // The kernel reads both operands without writing to them (it copies the right-hand side), so float64 data is read in place.
    const ts = matrixViews(t)
    const bs = matrixViews(rhs)
    const dtype = rhs.dtype as FloatDType
    if (pairMatrices('solveTriangular', ts.length, bs.length) === 'shared') {
      // One triangle for a batch of right-hand sides: one solve over all their columns, each member a system of its own.
      const out = solveColumns(bs, n, k, dtype, (columns, width) =>
        triangularKernel(ts[0] as Float64Array, columns, n, width, o, k),
      )
      return [rhs.backend.wrap(dtype, [...rhs.shape], out)]
    }
    const parts = ts.map((m, i) => triangularKernel(m, bs[i] as Float64Array, n, k, o))
    return [assemble(rhs, dtype, batch, [n, k], parts)]
  },
  // X = op(T)^{-1} B: dX = op(T)^{-1} (dB - op(dT) X).
  jvp: ([a, ,], [ta, tb], o, [x]) => {
    const out = x as Value
    let rhs: MaybeZero = tb ?? null
    if (ta !== null && ta !== undefined) {
      const dt = usedTriangle(ta, o)
      const term = matmul(o.transpose ? mT(dt) : dt, out)
      rhs = rhs === null ? neg(term) : sub(rhs, term)
    }
    return [rhs === null ? null : bind1(triangularPrimitive, [a as Value, rhs], o)]
  },
  // dB = op(T)^{-T} dX; dA = the used triangle of -(dB X^T) (or of its transpose when solving with A^T), summed over a batch
  // that one triangle serves. An input that needs no cotangent gets none: a constant triangle costs no outer product.
  vjp: ([g], [a], o, [x], needs) => {
    if (g === null || g === undefined) return [null, null]
    const av = a as Value
    const gb = bind1(triangularPrimitive, [av, g], { ...o, transpose: !o.transpose })
    if (needs?.[0] === false) return [null, gb]
    // G X^T, or X G^T for the transpose, read without a transposed copy (the same bits as transposing the product).
    const xv = x as Value
    const product = o.transpose
      ? bind1(matmulPrimitive, [xv, gb], { transA: false, transB: true })
      : bind1(matmulPrimitive, [gb, xv], { transA: false, transB: true })
    return [usedTriangle(neg(sumToShape(product, av.shape)), o), needs?.[1] === false ? null : gb]
  },
  // Solves map over leading batch axes; a shared triangle against a batched right-hand side is not copied along the batch.
  batch: (xs, ds, p, n) => batchSolve(triangularPrimitive, xs, ds, p, n),
  describe: (o) =>
    `${o.lower ? 'lower' : 'upper'}${o.transpose ? ', transposed' : ''}${o.unitDiagonal ? ', unit' : ''}`,
})

/** Options of {@link solveTriangular} (scipy's `solve_triangular` keywords). */
export interface SolveTriangularOptions {
  /** Use the lower triangle of `a` (default false: the upper triangle, as scipy). */
  readonly lower?: boolean
  /** Solve `a^T x = b` instead of `a x = b`. */
  readonly transpose?: boolean
  /** Take the diagonal of `a` to be ones (it is not read). */
  readonly unitDiagonal?: boolean
}

/**
 * Apply the triangular-solve primitive (no batch broadcasting or vector handling); {@link solveTriangular} is the
 * front with scipy's defaults.
 *
 * @param a - Triangular matrix `[n, n]`.
 * @param b - Right-hand side `[n, k]`.
 * @param options - Triangle, transpose and unit diagonal.
 * @returns The solution `[n, k]`.
 * @throws OmaiError with code `shape` when `b` has not n rows.
 * @example
 * ```ts
 * import { triangularSolve } from 'omai-engine/numerics/linalg'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(triangularSolve(tensor([[2, 0], [1, 1]]), tensor([[2], [3]]), { lower: true, transpose: false, unitDiagonal: false })) // => [[1], [2]]
 * ```
 */
export function triangularSolve(a: Value, b: Value, options: TriangularOptions): Value {
  return bind1(triangularPrimitive, [a, b], options)
}

/**
 * Solve a triangular system `a x = b` by substitution (scipy.linalg.solve_triangular). Only the chosen triangle of `a`
 * is read. Batches broadcast, and a triangle without a batch of its own serves a whole batch of right-hand sides in one
 * pass; a 1-D right-hand side is a vector.
 *
 * @param a - Triangular matrix `[..., n, n]`.
 * @param b - Right-hand side `[..., n, k]` or `[n]`.
 * @param options - Triangle, transpose and unit diagonal.
 * @returns The solution, with the shape of `b`; differentiable in both arguments.
 * @throws OmaiError with code `shape` when `b` has not n rows (n entries for a vector): a batch of vectors is `[..., n, 1]`.
 * @concept linear-algebra
 * @example
 * ```ts
 * import { solveTriangular } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solveTriangular([[2, 0], [1, 1]], [2, 3], { lower: true })) // => [1, 2]
 * ```
 */
export function solveTriangular(a: TensorLike, b: TensorLike, options: SolveTriangularOptions = {}): Value {
  const [av, bv] = promoteFloat(a, b) as [Value, Value]
  requireRows('solveTriangular', av.shape, bv.shape)
  const cols = asColumns(av, bv)
  const [ab, bb] = broadcastSolve(av, cols.b)
  const x = triangularSolve(ab, bb, {
    lower: options.lower ?? false,
    transpose: options.transpose ?? false,
    unitDiagonal: options.unitDiagonal ?? false,
  })
  return cols.vector ? squeeze(x, -1) : x
}

/**
 * Inverse of a triangular matrix (scipy.linalg.solve_triangular against the identity).
 *
 * @param a - Triangular matrix `[..., n, n]`.
 * @param options - Triangle and unit diagonal.
 * @returns The inverse (triangular of the same kind), differentiable.
 * @example
 * ```ts
 * import { invTriangular } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(invTriangular([[2, 0], [0, 4]], { lower: true })) // => [[0.5, 0], [0, 0.25]]
 * ```
 */
export function invTriangular(a: TensorLike, options: Omit<SolveTriangularOptions, 'transpose'> = {}): Value {
  const [av] = promoteFloat(a) as [Value]
  const n = squareSize(av.shape, 'invTriangular')
  return solveTriangular(av, cast(eye(n), av.dtype), options)
}
