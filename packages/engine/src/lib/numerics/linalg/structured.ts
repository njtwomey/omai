/**
 * Structured matrices and their solvers, scipy.linalg style: Toeplitz, circulant, Hankel and block-diagonal
 * constructors, tridiagonal, banded (LAPACK band storage) and Toeplitz solves, and Kronecker-product systems solved
 * without forming the product.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arg,
  bind1,
  concat,
  definePrimitive,
  expandDims,
  type FloatDType,
  flip,
  type MaybeZero,
  matmul,
  moveaxis,
  mul,
  neg,
  type Primitive,
  pad,
  promoteFloat,
  reshape,
  sizeOf,
  sliceAxis,
  squeeze,
  stack,
  sub,
  sum,
  sumToShape,
  swapaxes,
  type TensorLike,
  take,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { assertFinite } from '../_vector.ts'
import { bandedSolveKernel, toeplitzSolveKernel } from './_banded.ts'
import {
  asColumns,
  assemble,
  batchSolve,
  broadcastSolve,
  float64Of,
  matrixShape,
  matrixViews,
  mT,
  pairMatrices,
  solveColumns,
} from './_matrix.ts'
import { solve } from './lu.ts'

const indexMatrix = (rows: number, cols: number, f: (i: number, j: number) => number): number[] =>
  Array.from({ length: rows * cols }, (_, k) => f(Math.floor(k / cols), k % cols))

/**
 * A Toeplitz matrix with first column `c` and first row `r` (scipy.linalg.toeplitz; `r` defaults to `c`, and `r[0]`
 * is ignored).
 *
 * @param c - First column `[m]`.
 * @param r - First row `[n]`.
 * @returns The matrix `[m, n]`, differentiable in `c` and `r`.
 * @concept structured-matrices
 * @example
 * ```ts
 * import { toeplitz } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(toeplitz([1, 2, 3], [1, 4])) // => [[1, 4], [2, 1], [3, 2]]
 * ```
 */
export function toeplitz(c: TensorLike, r?: TensorLike): Value {
  const [col] = promoteFloat(c) as [Value]
  const row = r === undefined ? col : (promoteFloat(r)[0] as Value)
  const m = col.shape[0] ?? 0
  const n = row.shape[0] ?? 0
  // v = [r[n-1], ..., r[1], c[0], ..., c[m-1]]; T[i, j] = v[n - 1 + i - j].
  const v = concat([flip(sliceAxis(row, 0, 1, n)), col])
  return reshape(
    take(
      v,
      indexMatrix(m, n, (i, j) => n - 1 + i - j),
    ),
    [m, n],
  )
}

/**
 * A circulant matrix with first column `c` (scipy.linalg.circulant): C[i, j] = c[(i - j) mod n].
 *
 * @param c - First column `[n]`.
 * @returns The matrix `[n, n]`, differentiable.
 * @example
 * ```ts
 * import { circulant } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(circulant([1, 2, 3])) // => [[1, 3, 2], [2, 1, 3], [3, 2, 1]]
 * ```
 */
export function circulant(c: TensorLike): Value {
  const [col] = promoteFloat(c) as [Value]
  const n = col.shape[0] ?? 0
  return reshape(
    take(
      col,
      indexMatrix(n, n, (i, j) => (((i - j) % n) + n) % n),
    ),
    [n, n],
  )
}

/**
 * A Hankel matrix with first column `c` and last row `r` (scipy.linalg.hankel; `r` defaults to zeros, and `r[0]` is
 * ignored): H[i, j] = c[i + j] or r[i + j - m + 1].
 *
 * @param c - First column `[m]`.
 * @param r - Last row `[n]`.
 * @returns The matrix `[m, n]`, differentiable.
 * @example
 * ```ts
 * import { hankel } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(hankel([1, 2, 3])) // => [[1, 2, 3], [2, 3, 0], [3, 0, 0]]
 * ```
 */
export function hankel(c: TensorLike, r?: TensorLike): Value {
  const [col] = promoteFloat(c) as [Value]
  const m = col.shape[0] ?? 0
  const row = r === undefined ? zeros([m]) : (promoteFloat(r)[0] as Value)
  const n = row.shape[0] ?? 0
  const v = concat([col, sliceAxis(row, 0, 1, n)])
  return reshape(
    take(
      v,
      indexMatrix(m, n, (i, j) => i + j),
    ),
    [m, n],
  )
}

/**
 * A block-diagonal matrix (scipy.linalg.block_diag).
 *
 * @param blocks - The diagonal blocks (2-D).
 * @returns The block-diagonal matrix, differentiable in every block.
 * @example
 * ```ts
 * import { blockDiag } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blockDiag([[1]], [[2, 3]])) // => [[1, 0, 0], [0, 2, 3]]
 * ```
 */
export function blockDiag(...blocks: readonly TensorLike[]): Value {
  const bs = blocks.map((b) => promoteFloat(b)[0] as Value)
  const widths = bs.map((b) => b.shape[1] ?? 0)
  const total = widths.reduce((a, b) => a + b, 0)
  let before = 0
  const rows = bs.map((b, i) => {
    const w = widths[i] ?? 0
    const padded = pad(b, [
      [0, 0],
      [before, total - before - w],
    ])
    before += w
    return padded
  })
  return concat(rows, 0)
}

// ---------------------------------------------------------------------------------------------------------------------
// Banded solves: a primitive with its own derivative rules, in the band storage of the inputs.

/** `x` moved along `axis`: entry i of the result is entry i + shift of `x`, and 0 where that falls outside. */
function shifted(x: Value, shift: number, axis: number): Value {
  const rank = x.shape.length
  const a = axis < 0 ? rank + axis : axis
  const n = x.shape[a] ?? 0
  if (shift === 0) return x
  if (Math.abs(shift) >= n) return mul(x, 0)
  const widths = x.shape.map(() => [0, 0] as [number, number])
  if (shift > 0) {
    widths[a] = [0, shift]
    return pad(sliceAxis(x, a, shift, n), widths)
  }
  widths[a] = [-shift, 0]
  return pad(sliceAxis(x, a, 0, n + shift), widths)
}

/** Band row `r` of `ab` (`[..., l + u + 1, n]`) as `[..., n]`. */
function bandRow(ab: Value, r: number): Value {
  return squeeze(sliceAxis(ab, -2, r, r + 1), -2)
}

/** The product A X of the banded matrix in band storage with X `[..., n, k]`, from tensor operations (differentiable). */
function bandedProduct(ab: Value, x: Value, lower: number, upper: number): Value {
  let y: Value | undefined
  for (let r = 0; r <= lower + upper; r++) {
    // A[i, j] = ab[u + i - j, j]: row r holds the diagonal j - i = u - r, and contributes ab[r, j] x[j] to row i = j - (u - r).
    const term = shifted(mul(expandDims(bandRow(ab, r), -1), x), upper - r, -2)
    y = y === undefined ? term : add(y, term)
  }
  return y as Value
}

/** The band storage of A^T from that of A (bandwidths swapped): row r' is row l + u - r' of `ab` moved along the columns. */
function bandedTranspose(ab: Value, lower: number, upper: number): Value {
  const rows: Value[] = []
  for (let r = 0; r <= lower + upper; r++) rows.push(shifted(bandRow(ab, lower + upper - r), -(lower - r), -1))
  return stack(rows, -2)
}

/** The cotangent of the band storage, -(G X^T) restricted to the band: entry [r, c] is -sum_k G[c + r - u, k] X[c, k]. */
function bandedCotangent(g: Value, x: Value, lower: number, upper: number): Value {
  const rows: Value[] = []
  for (let r = 0; r <= lower + upper; r++) rows.push(neg(sum(mul(shifted(g, r - upper, -2), x), -1)))
  return stack(rows, -2)
}

interface BandParams {
  readonly lower: number
  readonly upper: number
}

const bandedPrimitive: Primitive<BandParams> = definePrimitive<BandParams>({
  name: 'solveBanded',
  abstractEval: (xs) => [arg(xs, 1)],
  impl: ([ab, b], { lower, upper }) => {
    const band = ab as NonNullable<typeof ab>
    const rhs = b as NonNullable<typeof b>
    const { m: rows, n } = matrixShape(band.shape, 'solveBanded')
    if (rows !== lower + upper + 1) throw new OmaiError('shape', `solveBanded: ab needs ${lower + upper + 1} rows`)
    const { batch, m: rhsRows, n: k } = matrixShape(rhs.shape, 'solveBanded')
    if (rhsRows !== n) throw new OmaiError('shape', `solveBanded: b has ${rhsRows} rows, the matrix has ${n}`)
    // The kernel reads the band and copies the right-hand side, so float64 operands are read in place.
    const bs = matrixViews(rhs, 'solveBanded')
    const bands = matrixViews(band, 'solveBanded')
    const dtype = rhs.dtype as FloatDType
    if (pairMatrices('solveBanded', bands.length, bs.length) === 'shared') {
      // One band for a batch of right-hand sides: one elimination over all their columns.
      const out = solveColumns(bs, n, k, dtype, (columns, width) =>
        bandedSolveKernel(bands[0] as Float64Array, lower, upper, n, columns, width),
      )
      return [rhs.backend.wrap(dtype, [...rhs.shape], out)]
    }
    const parts = bands.map((m, i) => bandedSolveKernel(m, lower, upper, n, bs[i] as Float64Array, k))
    return [assemble(rhs, dtype, batch, [n, k], parts)]
  },
  // X = A^{-1} B: dX = A^{-1} (dB - dA X), with dA in band storage.
  jvp: ([ab], [tab, tb], p, [x]) => {
    let rhs: MaybeZero = tb ?? null
    if (tab !== null && tab !== undefined) {
      const term = bandedProduct(tab, x as Value, p.lower, p.upper)
      rhs = rhs === null ? neg(term) : sub(rhs, term)
    }
    return [rhs === null ? null : bind1(bandedPrimitive, [ab as Value, rhs], p)]
  },
  // dB = A^{-T} dX (a banded solve with the transposed band), dA = -dB X^T on the band, summed over a batch that one band
  // serves. An input that needs no cotangent gets none.
  vjp: ([g], [ab], p, [x], needs) => {
    if (g === null || g === undefined) return [null, null]
    const band = ab as Value
    const gb = bind1(bandedPrimitive, [bandedTranspose(band, p.lower, p.upper), g], {
      lower: p.upper,
      upper: p.lower,
    })
    const gab = needs?.[0] === false ? null : sumToShape(bandedCotangent(gb, x as Value, p.lower, p.upper), band.shape)
    return [gab, needs?.[1] === false ? null : gb]
  },
  batch: (xs, ds, p, n) => batchSolve(bandedPrimitive, xs, ds, p, n),
  describe: (p) => `${p.lower} sub- and ${p.upper} super-diagonals`,
})

/**
 * Solve a tridiagonal system by the banded LU with partial pivoting, O(n) in time and memory (the dense matrix is never built;
 * the solver is {@link solveBanded} with one sub- and one super-diagonal, and so as stable as the dense LU, not the unpivoted
 * Thomas algorithm). A zero pivot throws as the dense `solve` does.
 *
 * @param lower - Sub-diagonal `[n - 1]`.
 * @param diagonal - Diagonal `[n]`.
 * @param upper - Super-diagonal `[n - 1]`.
 * @param b - Right-hand side `[n]` or `[n, k]`.
 * @returns The solution, differentiable in every argument (a banded solve, with cotangents in the three bands).
 * @throws OmaiError with code `value` when the matrix is exactly singular or an input is not finite.
 * @throws OmaiError with code `shape` when the bands do not fit the diagonal.
 * @example
 * ```ts
 * import { solveTridiagonal } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solveTridiagonal([1], [2, 2], [1], [3, 3])) // => [1, 1]
 * ```
 */
export function solveTridiagonal(lower: TensorLike, diagonal: TensorLike, upper: TensorLike, b: TensorLike): Value {
  const [l, d, u] = promoteFloat(lower, diagonal, upper) as [Value, Value, Value]
  const n = d.shape[0] ?? 0
  const bands = Math.max(n - 1, 0)
  if (
    d.shape.length !== 1 ||
    l.shape.length !== 1 ||
    u.shape.length !== 1 ||
    l.shape[0] !== bands ||
    u.shape[0] !== bands
  )
    throw new OmaiError(
      'shape',
      `solveTridiagonal: the sub- and super-diagonal need ${bands} entries for a diagonal of ${n}`,
    )
  // Band storage with l = u = 1: ab[0, j] = A[j - 1, j], ab[1, j] = A[j, j], ab[2, j] = A[j + 1, j].
  const ab = n === 0 ? zeros([3, 0]) : stack([pad(u, [[1, 0]]), d, pad(l, [[0, 1]])], 0)
  return solveBanded([1, 1], ab, b)
}

/**
 * Solve a banded system given in LAPACK's band storage (scipy.linalg.solve_banded): `ab[u + i - j, j] = A[i, j]`, by LU with
 * partial pivoting over the band (LAPACK's gbsv): O(n l (l + u)) time and O(n (l + u)) memory, where a dense solve is O(n^3) and
 * O(n^2). The pivots and the order of the operations are those of the dense LU, so the result is the same to the last bit.
 *
 * @param bandwidths - `[l, u]`, the numbers of sub- and super-diagonals.
 * @param ab - Band storage `[l + u + 1, n]` (a leading batch is allowed).
 * @param b - Right-hand side `[n]` or `[n, k]`.
 * @returns The solution, differentiable in `ab` and `b` (the cotangent of `ab` is a band).
 * @throws OmaiError with code `value` when the matrix is exactly singular or an input is not finite.
 * @throws OmaiError with code `shape` when `ab` has not `l + u + 1` rows.
 * @example
 * ```ts
 * import { solveBanded } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solveBanded([1, 1], [[0, 1], [2, 2], [1, 0]], [3, 3])) // => [1, 1]
 * ```
 */
export function solveBanded(bandwidths: readonly [number, number], ab: TensorLike, b: TensorLike): Value {
  const [l, u] = bandwidths
  if (!Number.isInteger(l) || !Number.isInteger(u) || l < 0 || u < 0)
    throw new OmaiError('value', 'solveBanded: the bandwidths must be non-negative integers')
  const [band, rhs] = promoteFloat(ab, b) as [Value, Value]
  if (band.shape.length < 2 || (band.shape[band.shape.length - 2] ?? 0) !== l + u + 1)
    throw new OmaiError('shape', `solveBanded: ab needs ${l + u + 1} rows`)
  const cols = asColumns(band, rhs)
  const [bandB, rhsB] = broadcastSolve(band, cols.b)
  const x = bind1(bandedPrimitive, [bandB, rhsB], { lower: l, upper: u })
  return cols.vector ? squeeze(x, -1) : x
}

// ---------------------------------------------------------------------------------------------------------------------
// Toeplitz solves: Levinson's recursion, with the derivative rules of a general solve on the two defining vectors.

/** The sums along the diagonals of a square matrix `[n, n]`: entry `(i - j) + n - 1` is the sum of the entries with that i - j. */
function diagonalSums(m: Value): Value {
  const n = m.shape[0] ?? 0
  // Each row flipped and padded to 2n, flattened and cut to rows of 2n - 1: entry (i, j) lands in column i + (n - 1 - j).
  const padded = pad(flip(m, 1), [
    [0, 0],
    [0, n],
  ])
  const cut = sliceAxis(reshape(padded, [2 * n * n]), 0, 0, n * (2 * n - 1))
  return sum(reshape(cut, [n, 2 * n - 1]), 0)
}

const toeplitzPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'solveToeplitz',
  abstractEval: (xs) => [arg(xs, 2)],
  impl: ([c, r, b]) => {
    const col = c as NonNullable<typeof c>
    const row = r as NonNullable<typeof r>
    const rhs = b as NonNullable<typeof b>
    const n = col.shape[0] ?? 0
    const k = rhs.shape[1] ?? 1
    assertFinite('solveToeplitz', col.data, 'c')
    assertFinite('solveToeplitz', row.data, 'r')
    assertFinite('solveToeplitz', rhs.data, 'b')
    // The kernel only reads its inputs.
    const x = toeplitzSolveKernel(float64Of(col.data), float64Of(row.data), n, float64Of(rhs.data), k)
    return [assemble(rhs, rhs.dtype as FloatDType, [], [n, k], [x])]
  },
  // X = T^{-1} B: dX = T^{-1} (dB - dT X), dT the Toeplitz matrix of the tangents of c and r.
  jvp: ([c, r], [tc, tr, tb], _p, [x]) => {
    const cv = c as Value
    const rv = r as Value
    let rhs: MaybeZero = tb ?? null
    if ((tc !== null && tc !== undefined) || (tr !== null && tr !== undefined)) {
      const dt = toeplitz(tc ?? mul(cv, 0), tr ?? mul(rv, 0))
      const term = matmul(dt, x as Value)
      rhs = rhs === null ? neg(term) : sub(rhs, term)
    }
    return [rhs === null ? null : bind1(toeplitzPrimitive, [cv, rv, rhs], null)]
  },
  // dB = T^{-T} dX, and dT = -dB X^T: the entry at i - j = k belongs to c[k] (i >= j) or r[-k] (j > i).
  // An input that needs no cotangent gets none: with constant c and r, only dB is formed.
  vjp: ([g], [c, r], _p, [x], needs) => {
    if (g === null || g === undefined) return [null, null, null]
    const cv = c as Value
    const rv = r as Value
    const n = cv.shape[0] ?? 0
    // T^T has the first column [c[0], r[1], ...] and the first row c.
    const transposedColumn = concat([sliceAxis(cv, 0, 0, 1), sliceAxis(rv, 0, 1, n)])
    const gb = bind1(toeplitzPrimitive, [transposedColumn, cv, g], null)
    if (needs?.[0] === false && needs?.[1] === false) return [null, null, gb]
    const sums = diagonalSums(neg(matmul(gb, mT(x as Value))))
    // sums[(i - j) + n - 1] is the sum of the cotangent along the diagonal i - j.
    const gc = sliceAxis(sums, 0, n - 1, 2 * n - 1)
    const gr = n > 1 ? concat([mul(sliceAxis(sums, 0, 0, 1), 0), flip(sliceAxis(sums, 0, 0, n - 1))]) : mul(gc, 0)
    return [needs?.[0] === false ? null : gc, needs?.[1] === false ? null : gr, needs?.[2] === false ? null : gb]
  },
})

/**
 * Solve a Toeplitz system T x = b (scipy.linalg.solve_toeplitz) by Levinson's recursion, O(n^2) time and O(n) memory per column (a
 * dense LU is O(n^3) and O(n^2)). The recursion needs every leading principal minor to be non-zero and is less accurate than
 * the LU when one is small: such a system (a zero or tiny leading element, a nearly singular minor) is solved by the dense LU with
 * partial pivoting instead, so the answer and the failure on a singular matrix are those of `solve(toeplitz(c, r), b)`.
 *
 * @param c - First column `[n]`.
 * @param r - First row `[n]` (defaults to `c`; `r[0]` is ignored).
 * @param b - Right-hand side `[n]`, `[n, k]`, or with leading batch axes.
 * @returns The solution, differentiable in `c`, `r` and `b`.
 * @throws OmaiError with code `value` when the matrix is exactly singular or an input is not finite.
 * @throws OmaiError with code `shape` when `c` and `r` are not vectors of one length, or `b` does not fit.
 * @example
 * ```ts
 * import { solveToeplitz } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solveToeplitz([2, 1], undefined, [3, 3])) // => [1, 1]
 * ```
 */
export function solveToeplitz(c: TensorLike, r: TensorLike | undefined, b: TensorLike): Value {
  const [col, row, rhs] = promoteFloat(c, r ?? c, b) as [Value, Value, Value]
  const n = col.shape[0] ?? 0
  if (col.shape.length !== 1 || row.shape.length !== 1 || row.shape[0] !== n)
    throw new OmaiError('shape', 'solveToeplitz: c and r must be vectors of the same length')
  const vector = rhs.shape.length === 1
  const cols = vector ? expandDims(rhs, -1) : rhs
  const rows = cols.shape[cols.shape.length - 2] ?? 0
  if (rows !== n) throw new OmaiError('shape', `solveToeplitz: b has ${rows} rows, the matrix has ${n}`)
  // The batch axes of b are folded into the columns: the rows go first, the rest is one axis of columns.
  const moved = moveaxis(cols, -2, 0)
  const folded = reshape(moved, [n, sizeOf(moved.shape.slice(1))])
  const x = bind1(toeplitzPrimitive, [col, row, folded], null)
  const unfolded = moveaxis(reshape(x, moved.shape), 0, -2)
  return vector ? squeeze(unfolded, -1) : unfolded
}

/**
 * Solve (A kron B) x = c without forming the Kronecker product: with row-major vectorisation, (A kron B) vec(X) =
 * vec(A X B^T), so X = A^{-1} C B^{-T}.
 *
 * @param a - Matrix `[m, m]`.
 * @param b - Matrix `[n, n]`.
 * @param c - Right-hand side `[m n]`.
 * @returns x `[m n]`, differentiable.
 * @example
 * ```ts
 * import { kroneckerSolve } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(kroneckerSolve([[2]], [[1, 0], [0, 4]], [2, 8])) // => [1, 1]
 * ```
 */
export function kroneckerSolve(a: TensorLike, b: TensorLike, c: TensorLike): Value {
  const [av, bv, cv] = promoteFloat(a, b, c) as [Value, Value, Value]
  const m = av.shape[0] ?? 0
  const n = bv.shape[0] ?? 0
  const cm = reshape(cv, [m, n])
  // X = A^{-1} (C B^{-T}) = A^{-1} (B^{-1} C^T)^T.
  return reshape(solve(av, swapaxes(solve(bv, swapaxes(cm, 0, 1)), 0, 1)), [m * n])
}
