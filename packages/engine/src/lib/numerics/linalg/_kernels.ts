// Dense kernels on single row-major matrices (Float64Array): the textbook algorithms, as in Golub and Van Loan.
// The primitives in this folder apply them matrix by matrix over batch axes.
import { OmaiError } from '../../base/index.ts'
import { dgemm, dnrm2 } from './blas.ts'

const EPS = Number.EPSILON

/**
 * The smallest normal double, 2^-1022. Below it a reciprocal overflows (1 / 5e-324 is Infinity), so a rotation built as `x * (1 / h)`
 * for a subnormal `h` is `x / h` instead; at or above it nothing changes.
 */
export const MIN_NORMAL: number = 2 ** -1022

/**
 * A Householder step of the Golub-Kahan reduction with vectors keeps its vector multiplied by `scale` (the sum of the magnitudes it
 * was normalised by) and divides by `scale * g` later. Below this scale the product leaves the normal range (the stored vector
 * loses its digits, the quotient overflows), so the step keeps the normalised vector and the bare `g`; above it nothing changes.
 */
const SAFE_SCALE = 2 ** -500

/**
 * (A + A^T) / 2 of an n x n matrix: the factorisations of symmetric matrices read A through this. Each entry is
 * `0.5 a_ij + 0.5 a_ji` (the sum of the halves is the half of the sum, exactly, in the normal range), so that two
 * entries near the largest double do not overflow in their sum.
 */
export function symmetrised(a: Float64Array, n: number): Float64Array {
  const s = new Float64Array(n * n)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) s[i * n + j] = 0.5 * (a[i * n + j] ?? 0) + 0.5 * (a[j * n + i] ?? 0)
  return s
}

/**
 * Cholesky factor L (lower, A = L L^T) of the symmetric part of an n x n matrix (identical to reading the lower triangle
 * when A is symmetric, and consistent with the derivative rule, which treats A as symmetric); throws when not positive
 * definite. The input is only read (a view into a tensor's storage is safe). `exponent` is {@link scaleExponent} of the
 * input, for a caller that has measured it already in its own pass over the matrix.
 */
export function choleskyKernel(input: Float64Array, n: number, exponent: number = scaleExponent(input)): Float64Array {
  // A matrix far from unit scale is scaled by an even power of two (so that the factor scales by its square root, exactly) and
  // the factor scaled back: the pivots of entries near 1e308 or in the subnormals then keep their digits. The scaled matrix
  // has its largest entry in [1, 4), so its own exponent is 0.
  const e = 2 * Math.floor(exponent / 2)
  if (e !== 0) {
    const l = choleskyKernel(
      input.map((x) => scaleByPow2(x, -e)),
      n,
      0,
    )
    return l.map((x) => scaleByPow2(x, e / 2))
  }
  // Each entry is read as the symmetric part's `0.5 a_ij + 0.5 a_ji` (the expression of `symmetrised`, so the same bits)
  // where it is needed, the diagonal and the lower triangle, instead of from a symmetrised copy of the whole matrix.
  const l = new Float64Array(n * n)
  for (let j = 0; j < n; j++) {
    const ajj = input[j * n + j] ?? 0
    let d = 0.5 * ajj + 0.5 * ajj
    for (let k = 0; k < j; k++) d -= (l[j * n + k] ?? 0) ** 2
    if (!(d > 0)) throw new OmaiError('value', 'cholesky: matrix is not positive definite')
    const ljj = Math.sqrt(d)
    l[j * n + j] = ljj
    for (let i = j + 1; i < n; i++) {
      let s = 0.5 * (input[i * n + j] ?? 0) + 0.5 * (input[j * n + i] ?? 0)
      for (let k = 0; k < j; k++) s -= (l[i * n + k] ?? 0) * (l[j * n + k] ?? 0)
      l[i * n + j] = s / ljj
    }
  }
  return l
}

/** Options of a triangular solve: which triangle of A is used, whether to solve with A^T, and a unit diagonal. */
export interface TriangularOptions {
  readonly lower: boolean
  readonly transpose: boolean
  readonly unitDiagonal: boolean
}

/**
 * Below this many right-hand sides a triangular solve runs column by column (one running sum per entry, in a register);
 * from it on, row by row, so that the inner loop reads the rows of X in order (measured on 100 to 300 right-hand sides:
 * 1.3 to 1.5x).
 */
const ROW_ORDER_FROM = 4

/**
 * X with op(T) X = B, T the given triangle of an n x n matrix, B n x k; throws when a diagonal entry (not taken as 1) is 0.
 * Neither input is written to (views into a tensor's storage are safe). `columns` is the width of the independent systems
 * that B holds side by side (the members of a batch solved with one matrix): a solution that overflows from finite inputs is
 * an error, and the inputs that count are T and the columns of that system only, as if each had been solved alone.
 */
export function triangularKernel(
  t: Float64Array,
  b: Float64Array,
  n: number,
  k: number,
  o: TriangularOptions,
  columns: number = k,
): Float64Array {
  const diagonal = n + 1
  if (!o.unitDiagonal)
    for (let i = 0; i < n; i++)
      if ((t[i * diagonal] ?? 0) === 0)
        throw new OmaiError(
          'value',
          `solveTriangular: the triangular factor is singular (zero on the diagonal at ${i})`,
        )
  if (k < ROW_ORDER_FROM) return triangularByColumns(t, b, n, k, o, columns)
  const x = b.slice()
  // Entry (i, j) of op(T) is t[i * rowStride + j * colStride]: the same element, read without a call per entry.
  const rowStride = o.transpose ? 1 : n
  const colStride = o.transpose ? n : 1
  // Solving with the transpose of a lower triangle is an upper-triangular solve, and vice versa.
  const forward = o.lower !== o.transpose
  let finite: ((c: number) => boolean) | undefined
  // Row i of X is its row of B less the rows already solved, each scaled by its entry of op(T), taken in the order of j
  // as the column loop takes them: every entry gets the same subtractions in the same order, so the same bits.
  for (let step = 0; step < n; step++) {
    const i = forward ? step : n - 1 - step
    const row = i * rowStride
    const xi = i * k
    const from = forward ? 0 : i + 1
    const to = forward ? i : n
    for (let j = from; j < to; j++) {
      const tij = t[row + j * colStride] ?? 0
      const xj = j * k
      for (let c = 0; c < k; c++) x[xi + c] = (x[xi + c] ?? 0) - tij * (x[xj + c] ?? 0)
    }
    if (!o.unitDiagonal) {
      const tii = t[i * diagonal] ?? 0
      for (let c = 0; c < k; c++) x[xi + c] = (x[xi + c] ?? 0) / tii
    }
    // A value out of the double range from finite inputs is an error, raised by the column loop with its own order of
    // checks and its message; from inputs that hold a NaN or an infinity it is the answer.
    for (let c = 0; c < k; c++) {
      if (Number.isFinite(x[xi + c] ?? 0)) continue
      finite ??= finiteSystems(t, b, n, k, columns)
      if (finite(c)) return triangularByColumns(t, b, n, k, o, columns)
    }
  }
  return x
}

/** The triangular solve one column of B at a time (see {@link triangularKernel}; the diagonal is already checked). */
function triangularByColumns(
  t: Float64Array,
  b: Float64Array,
  n: number,
  k: number,
  o: TriangularOptions,
  columns: number,
): Float64Array {
  const x = b.slice()
  const rowStride = o.transpose ? 1 : n
  const colStride = o.transpose ? n : 1
  const diagonal = rowStride + colStride
  const forward = o.lower !== o.transpose
  let finite: ((c: number) => boolean) | undefined
  for (let c = 0; c < k; c++) {
    for (let step = 0; step < n; step++) {
      const i = forward ? step : n - 1 - step
      const row = i * rowStride
      let s = x[i * k + c] ?? 0
      if (forward) for (let j = 0; j < i; j++) s -= (t[row + j * colStride] ?? 0) * (x[j * k + c] ?? 0)
      else for (let j = i + 1; j < n; j++) s -= (t[row + j * colStride] ?? 0) * (x[j * k + c] ?? 0)
      const value = o.unitDiagonal ? s : s / (t[i * diagonal] ?? 0)
      x[i * k + c] = value
      if (!Number.isFinite(value)) {
        finite ??= finiteSystems(t, b, n, k, columns)
        if (finite(c))
          throw new OmaiError(
            'value',
            `solveTriangular: the solution overflows the double range (a diagonal entry of the factor is too small for the right-hand side: the matrix is numerically singular, row ${i})`,
          )
      }
    }
  }
  return x
}

/** Whether any entry is NaN or infinite (read only on the rare path where a result is already non-finite). */
function hasNonFinite(a: ArrayLike<number>): boolean {
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i] ?? 0)) return true
  return false
}

/**
 * Whether the inputs of the system that holds column c are all finite: T, and the columns of B (n x k) that belong to the
 * same system of `columns` columns. Read only on the rare path where a result is already non-finite; each answer is kept.
 */
function finiteSystems(
  t: Float64Array,
  b: Float64Array,
  n: number,
  k: number,
  columns: number,
): (c: number) => boolean {
  const matrix = !hasNonFinite(t)
  // 0: not looked at yet, 1: finite, 2: holds a NaN or an infinity.
  const known = new Uint8Array(columns > 0 ? Math.ceil(k / columns) : 0)
  return (c) => {
    if (!matrix) return false
    const system = Math.floor(c / columns)
    if (known[system] === 0) {
      const from = system * columns
      const to = Math.min(k, from + columns)
      let finite = true
      for (let i = 0; i < n && finite; i++)
        for (let q = from; q < to && finite; q++) finite = Number.isFinite(b[i * k + q] ?? 0)
      known[system] = finite ? 1 : 2
    }
    return known[system] === 1
  }
}

/** LU with partial pivoting: P A = L U, returned packed (unit L below the diagonal, U on and above) with the row order. */
export function luKernel(
  a: Float64Array,
  n: number,
): { lu: Float64Array; perm: Int32Array; piv: Int32Array; sign: number } {
  const lu = a.slice()
  const perm = Int32Array.from({ length: n }, (_, i) => i)
  // LAPACK's pivot indices: row j was interchanged with row piv[j] at step j.
  const piv = Int32Array.from({ length: n }, (_, i) => i)
  let sign = 1
  for (let j = 0; j < n; j++) {
    let p = j
    let best = Math.abs(lu[j * n + j] ?? 0)
    for (let i = j + 1; i < n; i++) {
      const v = Math.abs(lu[i * n + j] ?? 0)
      if (v > best) {
        best = v
        p = i
      }
    }
    piv[j] = p
    if (p !== j) {
      for (let c = 0; c < n; c++) {
        const tmp = lu[j * n + c] ?? 0
        lu[j * n + c] = lu[p * n + c] ?? 0
        lu[p * n + c] = tmp
      }
      const tp = perm[j] ?? 0
      perm[j] = perm[p] ?? 0
      perm[p] = tp
      sign = -sign
    }
    const pivot = lu[j * n + j] ?? 0
    if (pivot === 0) continue
    for (let i = j + 1; i < n; i++) {
      const f = (lu[i * n + j] ?? 0) / pivot
      lu[i * n + j] = f
      for (let c = j + 1; c < n; c++) lu[i * n + c] = (lu[i * n + c] ?? 0) - f * (lu[j * n + c] ?? 0)
    }
  }
  return { lu, perm, piv, sign }
}

/**
 * X with A X = B (A n x n, B n x k), by LU with partial pivoting; throws for an exactly singular matrix. `columns` is as in
 * {@link triangularKernel}.
 */
export function solveKernel(a: Float64Array, b: Float64Array, n: number, k: number, columns: number = k): Float64Array {
  const { lu, piv } = luKernel(a, n)
  requireNonsingular(lu, n)
  return luSolveKernel(lu, piv, b, n, k, false, columns)
}

/** Throw `value` (`solve: matrix is singular`) when the packed LU factorisation has a zero pivot. */
export function requireNonsingular(lu: Float64Array, n: number): void {
  for (let i = 0; i < n; i++) {
    if ((lu[i * n + i] ?? 0) === 0) throw new OmaiError('value', 'solve: matrix is singular')
  }
}

/** Swap rows i and j of an n x k row-major array in place. */
function swapRows(x: Float64Array, i: number, j: number, k: number): void {
  for (let c = 0; c < k; c++) {
    const tmp = x[i * k + c] ?? 0
    x[i * k + c] = x[j * k + c] ?? 0
    x[j * k + c] = tmp
  }
}

/**
 * X with op(A) X = B (B n x k) from the packed LU factorisation P A = L U of {@link luKernel} and its LAPACK pivot indices: the
 * row interchanges and the two triangular passes, so the bits of solving from A itself. With `transpose`, A^T X = B: U^T, then
 * L^T, then the interchanges undone in reverse. The factor is not checked for a zero pivot ({@link requireNonsingular}); neither
 * input is written to. `columns` is as in {@link triangularKernel}.
 */
export function luSolveKernel(
  lu: Float64Array,
  piv: ArrayLike<number>,
  b: Float64Array,
  n: number,
  k: number,
  transpose: boolean,
  columns: number = k,
): Float64Array {
  if (!transpose) {
    const pb = b.slice()
    for (let j = 0; j < n; j++) {
      const p = piv[j] ?? j
      if (p !== j) swapRows(pb, j, p, k)
    }
    const y = triangularKernel(lu, pb, n, k, { lower: true, transpose: false, unitDiagonal: true }, columns)
    return triangularKernel(lu, y, n, k, { lower: false, transpose: false, unitDiagonal: false }, columns)
  }
  const y = triangularKernel(lu, b, n, k, { lower: false, transpose: true, unitDiagonal: false }, columns)
  const x = triangularKernel(lu, y, n, k, { lower: true, transpose: true, unitDiagonal: true }, columns)
  for (let j = n - 1; j >= 0; j--) {
    const p = piv[j] ?? j
    if (p !== j) swapRows(x, j, p, k)
  }
  return x
}

/** The sign of the permutation made by LAPACK pivot indices: -1 for each actual interchange. */
export function pivotSign(piv: ArrayLike<number>, n: number): number {
  let sign = 1
  for (let j = 0; j < n; j++) if ((piv[j] ?? j) !== j) sign = -sign
  return sign
}

/** Sign and log |det| from LU (sign 0 and -inf for a singular matrix). */
export function slogdetKernel(a: Float64Array, n: number): { sign: number; logabsdet: number } {
  const { lu, sign } = luKernel(a, n)
  return slogdetOfLu(lu, sign, n)
}

/** Sign and log |det| from a packed LU factorisation whose permutation has the sign `sign`. */
export function slogdetOfLu(lu: Float64Array, sign: number, n: number): { sign: number; logabsdet: number } {
  let s = sign
  let log = 0
  for (let i = 0; i < n; i++) {
    const d = lu[i * n + i] ?? 0
    if (d === 0) return { sign: 0, logabsdet: Number.NEGATIVE_INFINITY }
    if (d < 0) s = -s
    log += Math.log(Math.abs(d))
  }
  return { sign: s, logabsdet: log }
}

/**
 * The determinant from LU, as the product of the pivots carried as a mantissa in [1/4, 1) and a binary exponent, so that
 * the product neither overflows nor underflows on the way and is correctly scaled at the end (it is the exact product of the
 * pivots rounded once per step, where `sign * exp(log |det|)` carries an error of about `|log det| eps`). 0 for a singular
 * matrix, 1 for the empty one.
 */
export function detKernel(a: Float64Array, n: number): number {
  const { lu, sign } = luKernel(a, n)
  return detOfLu(lu, sign, n)
}

/** The determinant of {@link detKernel} from a packed LU factorisation whose permutation has the sign `sign`. */
export function detOfLu(lu: Float64Array, sign: number, n: number): number {
  let mantissa = sign
  let exponent = 0
  for (let i = 0; i < n; i++) {
    const d = lu[i * n + i] ?? 0
    if (d === 0) return 0
    if (!Number.isFinite(d)) return mantissa * d
    const [m, e] = frexp(d)
    mantissa *= m
    exponent += e
    const [m2, e2] = frexp(mantissa)
    mantissa = m2
    exponent += e2
  }
  return scaleByPow2(mantissa, exponent)
}

/**
 * The inverse (L L^T)^{-1} of the matrix whose lower Cholesky factor is L (n x n; only its lower triangle is read), as LAPACK's
 * potri: W = L^{-1} by substitution row by row, then the lower triangle of W^T W, mirrored, so the result is exactly symmetric.
 * The zeros of the identity are never solved against: n^3 / 3 multiply-adds, where two triangular solves on the identity take
 * n^3. W has the bits of a triangular solve of L against the identity. A factor far from unit scale is scaled by a power of two
 * first and the inverse scaled back. Throws `value` when L has a zero on its diagonal, or when the inverse of a finite factor
 * leaves the double range (the matrix is numerically singular); a NaN or an infinity in L is passed through. The input is only
 * read (a view into a tensor's storage is safe).
 */
export function choInverseKernel(input: Float64Array, n: number): Float64Array {
  const diagonal = n + 1
  for (let i = 0; i < n; i++)
    if ((input[i * diagonal] ?? 0) === 0)
      throw new OmaiError('value', `choInverse: the factor is singular (zero on the diagonal at ${i})`)
  let largest = 0
  let finite = true
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      const x = input[i * n + j] ?? 0
      if (!Number.isFinite(x)) finite = false
      else if (Math.abs(x) > largest) largest = Math.abs(x)
    }
  const e = finite ? scaleExponentOf(largest) : 0
  const l = e === 0 ? input : input.map((x) => scaleByPow2(x, -e))
  // Row i of W is (e_i - sum_{k < i} l_ik W[k, :]) / l_ii, and W[k, :] is zero beyond column k: the subtractions of a
  // substitution against the identity, in its order, without the zeros.
  const w = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    const row = i * n
    w[row + i] = 1
    for (let k = 0; k < i; k++) {
      const lik = l[row + k] ?? 0
      const from = k * n
      for (let j = 0; j <= k; j++) w[row + j] = (w[row + j] ?? 0) - lik * (w[from + j] ?? 0)
    }
    const lii = l[row + i] ?? 0
    for (let j = 0; j <= i; j++) w[row + j] = (w[row + j] ?? 0) / lii
  }
  // X = W^T W: x_ij = sum_{k >= max(i, j)} w_ki w_kj, accumulated over k as rank-one updates of the lower triangle.
  const x = new Float64Array(n * n)
  for (let k = 0; k < n; k++) {
    const from = k * n
    for (let i = 0; i <= k; i++) {
      const wki = w[from + i] ?? 0
      const to = i * n
      for (let j = 0; j <= i; j++) x[to + j] = (x[to + j] ?? 0) + wki * (w[from + j] ?? 0)
    }
  }
  let overflow = false
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      const v = e === 0 ? (x[i * n + j] ?? 0) : scaleByPow2(x[i * n + j] ?? 0, -2 * e)
      if (!Number.isFinite(v)) overflow = true
      x[i * n + j] = v
      x[j * n + i] = v
    }
  if (overflow && finite)
    throw new OmaiError(
      'value',
      'choInverse: the inverse overflows the double range (a diagonal entry of the factor is too small: the matrix is numerically singular)',
    )
  return x
}

/**
 * The inverse of the matrix with the packed LU factorisation P A = L U of {@link luKernel} and LAPACK pivot indices `piv`
 * (n x n), as LAPACK's getri: W = U^{-1} and V = L^{-1} by substitution row by row (the zeros of the identity never solved
 * against), X = W V from the nonzero parts of the two triangles, and the columns of X interchanged back in the reverse order of the
 * pivots: 2 n^3 / 3 multiply-adds, where solving against the identity takes n^3. Not the bits of the solve against the identity
 * (the same sums in another grouping). Throws `value` (`solve: matrix is singular`) when U has a zero on its diagonal; the
 * inputs are only read, so views into a tensor's storage are safe.
 */
export function luInverseKernel(lu: Float64Array, piv: ArrayLike<number>, n: number): Float64Array {
  requireNonsingular(lu, n)
  // W = U^{-1}, upper triangular: row i is (e_i - sum_{k > i} u_ik W[k, :]) / u_ii, and W[k, :] is zero before column k.
  const w = new Float64Array(n * n)
  for (let i = n - 1; i >= 0; i--) {
    const row = i * n
    w[row + i] = 1
    for (let k = i + 1; k < n; k++) {
      const uik = lu[row + k] ?? 0
      const from = k * n
      for (let j = k; j < n; j++) w[row + j] = (w[row + j] ?? 0) - uik * (w[from + j] ?? 0)
    }
    const uii = lu[row + i] ?? 0
    for (let j = i; j < n; j++) w[row + j] = (w[row + j] ?? 0) / uii
  }
  // V = L^{-1}, unit lower triangular: row i is e_i - sum_{k < i} l_ik V[k, :], and V[k, :] is zero after column k.
  const v = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    const row = i * n
    v[row + i] = 1
    for (let k = 0; k < i; k++) {
      const lik = lu[row + k] ?? 0
      const from = k * n
      for (let j = 0; j <= k; j++) v[row + j] = (v[row + j] ?? 0) - lik * (v[from + j] ?? 0)
    }
  }
  // X = W V: x_ij = sum_{k >= max(i, j)} w_ik v_kj, as rank-one updates of row i by the rows of V.
  const x = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    const row = i * n
    for (let k = i; k < n; k++) {
      const wik = w[row + k] ?? 0
      const from = k * n
      for (let j = 0; j <= k; j++) x[row + j] = (x[row + j] ?? 0) + wik * (v[from + j] ?? 0)
    }
  }
  // A^{-1} = X P_{n-1} ... P_0: the column interchanges of the factorisation undone from the last.
  for (let j = n - 1; j >= 0; j--) {
    const p = piv[j] ?? j
    if (p === j) continue
    for (let r = 0; r < n; r++) {
      const tmp = x[r * n + j] ?? 0
      x[r * n + j] = x[r * n + p] ?? 0
      x[r * n + p] = tmp
    }
  }
  return x
}

/** x = m 2^e with 1/2 <= |m| < 1 (m = x, e = 0 for 0, which does not reach here). */
function frexp(x: number): [number, number] {
  if (x === 0 || !Number.isFinite(x)) return [x, 0]
  // Math.log2 may be off by one at the edges of a binade: correct the exponent after scaling.
  let e = Math.floor(Math.log2(Math.abs(x))) + 1
  let m = scaleByPow2(x, -e)
  while (Math.abs(m) >= 1) {
    m /= 2
    e += 1
  }
  while (Math.abs(m) < 0.5) {
    m *= 2
    e -= 1
  }
  return [m, e]
}

/**
 * Reduced QR by Householder reflections: Q (m x k, orthonormal columns) and R (k x n, upper), k = min(m, n). With `withQ` false
 * Q is not formed (an empty array): the work of forming it is that of the factorisation again, and a caller that wants R only
 * (the singular values of a tall matrix are those of R) has no use for it. R has the same bits either way.
 */
export function qrKernel(
  a: Float64Array,
  m: number,
  n: number,
  withQ: boolean = true,
): { q: Float64Array; r: Float64Array } {
  const k = Math.min(m, n)
  const work = a.slice()
  const vs: Float64Array[] = []
  const dots = new Float64Array(Math.max(n, k))
  for (let j = 0; j < k; j++) {
    const v = new Float64Array(m - j)
    // Norms by the scaled dnrm2, so that tiny columns do not underflow when squared.
    const column = new Float64Array(m - j)
    for (let i = j; i < m; i++) column[i - j] = work[i * n + j] ?? 0
    const norm = dnrm2(column)
    const x0 = work[j * n + j] ?? 0
    // As LAPACK's dlarfg: no reflection when the entries below the diagonal are exactly zero (this keeps the sign of
    // R_jj); tiny nonzero entries are still eliminated.
    const below = dnrm2(column.subarray(1))
    if (norm === 0 || below === 0) {
      vs.push(v)
      continue
    }
    // alpha = -sign(x0) |x| (LAPACK's choice, which avoids cancellation in x0 - alpha). The reflector is formed from the
    // column scaled by a power of two to unit size (exact), so that subnormal columns keep their direction.
    const alpha = x0 >= 0 ? -norm : norm
    // Two power-of-two factors, as 2^k alone overflows for subnormal norms.
    const k = -Math.round(Math.log2(norm))
    const s1 = 2 ** Math.trunc(k / 2)
    const s2 = 2 ** (k - Math.trunc(k / 2))
    for (let i = j; i < m; i++) v[i - j] = (work[i * n + j] ?? 0) * s1 * s2
    v[0] = (v[0] ?? 0) - alpha * s1 * s2
    const vn = dnrm2(v)
    for (let i = 0; i < v.length; i++) v[i] = (v[i] ?? 0) / vn
    reflectRows(work, v, j, m, j, n, n, dots)
    vs.push(v)
  }
  const r = new Float64Array(k * n)
  for (let i = 0; i < k; i++) for (let c = i; c < n; c++) r[i * n + c] = work[i * n + c] ?? 0
  if (!withQ) return { q: new Float64Array(0), r }
  // Q = H_0 H_1 ... H_{k-1} applied to the first k columns of the identity.
  const q = new Float64Array(m * k)
  for (let i = 0; i < k; i++) q[i * k + i] = 1
  // Column c of the identity is untouched by the reflections j > c, so reflection j acts on the columns from j on: the columns
  // before it have zeros in the rows it reflects, which it leaves as they are.
  for (let j = k - 1; j >= 0; j--) reflectRows(q, vs[j] as Float64Array, j, m, j, k, k, dots)
  return { q, r }
}

/**
 * Apply the Householder reflection I - 2 v v^T (v of unit length, acting on rows `r0` to `m - 1`) to columns `c0` to
 * `c1 - 1` of a row-major matrix with `cols` columns, in place: first w = v^T A (in `dots`), then A -= 2 v w^T, both
 * by rows. Each entry of w sums its products in the order of the rows, from 0, as a column loop would, and each entry of
 * A gets the same `a - 2 v_i w_c`: the same bits as the reflection applied column by column.
 */
function reflectRows(
  a: Float64Array,
  v: Float64Array,
  r0: number,
  m: number,
  c0: number,
  c1: number,
  cols: number,
  dots: Float64Array,
): void {
  dots.fill(0, c0, c1)
  for (let i = r0; i < m; i++) {
    const vi = v[i - r0] ?? 0
    const ri = i * cols
    for (let c = c0; c < c1; c++) dots[c] = (dots[c] ?? 0) + vi * (a[ri + c] ?? 0)
  }
  for (let i = r0; i < m; i++) {
    const twoVi = 2 * (v[i - r0] ?? 0)
    const ri = i * cols
    for (let c = c0; c < c1; c++) a[ri + c] = (a[ri + c] ?? 0) - twoVi * (dots[c] ?? 0)
  }
}

/** Flip each column so that its entry of largest magnitude is positive (a fixed sign convention for vectors). */
function normaliseColumns(v: Float64Array, rows: number, cols: number, also?: Float64Array, alsoRows?: number): void {
  for (let c = 0; c < cols; c++) {
    let best = 0
    for (let i = 0; i < rows; i++) if (Math.abs(v[i * cols + c] ?? 0) > Math.abs(best)) best = v[i * cols + c] ?? 0
    if (best < 0) {
      for (let i = 0; i < rows; i++) v[i * cols + c] = -(v[i * cols + c] ?? 0)
      if (also !== undefined && alsoRows !== undefined) {
        for (let i = 0; i < alsoRows; i++) also[i * cols + c] = -(also[i * cols + c] ?? 0)
      }
    }
  }
}

/**
 * Symmetric eigendecomposition by the cyclic Jacobi method, of the symmetric part of A: eigenvalues ascending,
 * eigenvectors as columns, each with its largest-magnitude entry positive.
 */
export function eighKernel(
  a: Float64Array,
  n: number,
  onRotation?: (p: number, q: number, c: number, s: number) => void,
  onSweep?: (offDiagonalNorm: number) => void,
): { w: Float64Array; v: Float64Array } {
  // The convergence test sums squares, which leave the double range for entries beyond about 1e154 or below 1e-154: a matrix far
  // from unit scale is scaled by an exact power of two and the eigenvalues (and the reported norms) scaled back.
  const e = scaleExponent(a)
  if (e !== 0) {
    const scaled = eighKernel(
      a.map((x) => scaleByPow2(x, -e)),
      n,
      onRotation,
      onSweep === undefined ? undefined : (off) => onSweep(scaleByPow2(off, e)),
    )
    return { w: scaled.w.map((x) => scaleByPow2(x, e)), v: scaled.v }
  }
  const s = symmetrised(a, n)
  const v = new Float64Array(n * n)
  for (let i = 0; i < n; i++) v[i * n + i] = 1
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0
    let total = 0
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const e = (s[i * n + j] ?? 0) ** 2
        total += e
        if (i !== j) off += e
      }
    }
    onSweep?.(Math.sqrt(off))
    if (off <= EPS * EPS * total) break
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = s[p * n + q] ?? 0
        if (apq === 0) continue
        const app = s[p * n + p] ?? 0
        const aqq = s[q * n + q] ?? 0
        const theta = (aqq - app) / (2 * apq)
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1))
        const c = 1 / Math.sqrt(t * t + 1)
        const sn = t * c
        onRotation?.(p, q, c, sn)
        for (let r = 0; r < n; r++) {
          const arp = s[r * n + p] ?? 0
          const arq = s[r * n + q] ?? 0
          s[r * n + p] = c * arp - sn * arq
          s[r * n + q] = sn * arp + c * arq
        }
        for (let r = 0; r < n; r++) {
          const apr = s[p * n + r] ?? 0
          const aqr = s[q * n + r] ?? 0
          s[p * n + r] = c * apr - sn * aqr
          s[q * n + r] = sn * apr + c * aqr
        }
        for (let r = 0; r < n; r++) {
          const vrp = v[r * n + p] ?? 0
          const vrq = v[r * n + q] ?? 0
          v[r * n + p] = c * vrp - sn * vrq
          v[r * n + q] = sn * vrp + c * vrq
        }
      }
    }
  }
  return sortedEigen(
    Float64Array.from({ length: n }, (_, i) => s[i * n + i] ?? 0),
    v,
    n,
  )
}

/** Eigenpairs in ascending order with the sign convention (largest-magnitude entry of each vector positive). */
function sortedEigen(values: Float64Array, vectors: Float64Array, n: number): { w: Float64Array; v: Float64Array } {
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => (values[i] ?? 0) - (values[j] ?? 0))
  const w = Float64Array.from(order, (i) => values[i] ?? 0)
  const sorted = new Float64Array(n * n)
  order.forEach((src, dst) => {
    for (let r = 0; r < n; r++) sorted[r * n + dst] = vectors[r * n + src] ?? 0
  })
  normaliseColumns(sorted, n, n)
  return { w, v: sorted }
}

/**
 * Symmetric eigendecomposition by Householder reduction to tridiagonal form followed by the implicit-shift QL
 * algorithm (EISPACK tred2 and tql2; Numerical Recipes tred2 and tqli): O(n^3) with a small constant, the LAPACK-style
 * route.
 */
export function eighQlKernel(input: Float64Array, n: number): { w: Float64Array; v: Float64Array } {
  // The reduction sums absolute values and the shifts hypot: scaled by an exact power of two outside the ordinary band, as above.
  const shift = scaleExponent(input)
  if (shift !== 0) {
    const scaled = eighQlKernel(
      input.map((x) => scaleByPow2(x, -shift)),
      n,
    )
    return { w: scaled.w.map((x) => scaleByPow2(x, shift)), v: scaled.v }
  }
  const a = symmetrised(input, n)
  const d = new Float64Array(n)
  const e = new Float64Array(n)
  // tred2: A = Q T Q^T, Q accumulated in a. The loops that the textbook writes down a column are written along the rows,
  // with each sum still taken in its own order (the same bits): row-major storage is read in order.
  for (let i = n - 1; i >= 1; i--) {
    const l = i - 1
    const ri = i * n
    let h = 0
    if (l > 0) {
      let scale = 0
      for (let k = 0; k <= l; k++) scale += Math.abs(a[ri + k] ?? 0)
      if (scale === 0) e[i] = a[ri + l] ?? 0
      else {
        for (let k = 0; k <= l; k++) {
          const x = (a[ri + k] ?? 0) / scale
          a[ri + k] = x
          h += x ** 2
        }
        let f = a[ri + l] ?? 0
        const g = f >= 0 ? -Math.sqrt(h) : Math.sqrt(h)
        e[i] = scale * g
        h -= f * g
        a[ri + l] = f - g
        // e_j = (sum over k <= j of a_jk u_k + sum over j < k <= l of a_kj u_k) / h, u row i: the first sums by the rows j,
        // then the terms of the second added row k by row k, which keeps the order of k in every e_j.
        for (let j = 0; j <= l; j++) {
          a[j * n + i] = (a[ri + j] ?? 0) / h
          const rj = j * n
          let s = 0
          for (let k = 0; k <= j; k++) s += (a[rj + k] ?? 0) * (a[ri + k] ?? 0)
          e[j] = s
        }
        for (let k = 1; k <= l; k++) {
          const rk = k * n
          const uk = a[ri + k] ?? 0
          for (let j = 0; j < k; j++) e[j] = (e[j] ?? 0) + (a[rk + j] ?? 0) * uk
        }
        f = 0
        for (let j = 0; j <= l; j++) {
          const ej = (e[j] ?? 0) / h
          e[j] = ej
          f += ej * (a[ri + j] ?? 0)
        }
        const hh = f / (h + h)
        for (let j = 0; j <= l; j++) {
          const fj = a[ri + j] ?? 0
          const gj = (e[j] ?? 0) - hh * fj
          e[j] = gj
          const rj = j * n
          for (let k = 0; k <= j; k++) a[rj + k] = (a[rj + k] ?? 0) - (fj * (e[k] ?? 0) + gj * (a[ri + k] ?? 0))
        }
      }
    } else e[i] = a[ri + l] ?? 0
    d[i] = h
  }
  d[0] = 0
  e[0] = 0
  // The accumulation of Q: for each i, g_j = sum over k of a_ik a_kj (row k by row k, the order of k kept), then the
  // rank-one update a_kj -= g_j a_ki row by row (column j of the textbook loop is read before it is written, so the g are
  // the same when taken first).
  const gs = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const l = i - 1
    const ri = i * n
    if (d[i] !== 0) {
      gs.fill(0, 0, i)
      for (let k = 0; k <= l; k++) {
        const aik = a[ri + k] ?? 0
        const rk = k * n
        for (let j = 0; j <= l; j++) gs[j] = (gs[j] ?? 0) + aik * (a[rk + j] ?? 0)
      }
      for (let k = 0; k <= l; k++) {
        const rk = k * n
        const aki = a[rk + i] ?? 0
        for (let j = 0; j <= l; j++) a[rk + j] = (a[rk + j] ?? 0) - (gs[j] ?? 0) * aki
      }
    }
    d[i] = a[ri + i] ?? 0
    a[ri + i] = 1
    for (let j = 0; j <= l; j++) {
      a[j * n + i] = 0
      a[ri + j] = 0
    }
  }
  // tql2: implicit-shift QL on the tridiagonal (d, e), rotations applied to the columns of Q, which are the rows of its
  // transpose z (read in order), transposed back at the end.
  const z = transposed(a, n, n)
  for (let i = 1; i < n; i++) e[i - 1] = e[i] ?? 0
  if (n > 0) e[n - 1] = 0
  // Deflate when an off-diagonal is negligible relative to its neighbours (Numerical Recipes' tqli) or to the norm of
  // the tridiagonal (EISPACK's tql2, LAPACK): without the absolute test a cluster of eigenvalues at rounding level (a
  // numerically rank-deficient kernel matrix) never meets the relative one and the iteration fails to converge.
  let norm = 0
  for (let i = 0; i < n; i++) norm = Math.max(norm, Math.abs(d[i] ?? 0) + Math.abs(e[i] ?? 0))
  const floor = EPS * norm
  for (let l = 0; l < n; l++) {
    let iterations = 0
    let m: number
    do {
      for (m = l; m < n - 1; m++) {
        const dd = Math.abs(d[m] ?? 0) + Math.abs(d[m + 1] ?? 0)
        const off = Math.abs(e[m] ?? 0)
        if (off <= EPS * dd || off <= floor) break
      }
      if (m !== l) {
        if (iterations++ === 60) throw new OmaiError('convergence', 'eigh: QL iteration did not converge')
        let g = ((d[l + 1] ?? 0) - (d[l] ?? 0)) / (2 * (e[l] ?? 0))
        let r = Math.hypot(g, 1)
        g = (d[m] ?? 0) - (d[l] ?? 0) + (e[l] ?? 0) / (g + (g >= 0 ? Math.abs(r) : -Math.abs(r)))
        let s2 = 1
        let c = 1
        let p = 0
        let underflow = false
        let i: number
        for (i = m - 1; i >= l; i--) {
          const f = s2 * (e[i] ?? 0)
          const b = c * (e[i] ?? 0)
          r = Math.hypot(f, g)
          e[i + 1] = r
          if (r === 0) {
            d[i + 1] = (d[i + 1] ?? 0) - p
            e[m] = 0
            underflow = true
            break
          }
          s2 = f / r
          c = g / r
          g = (d[i + 1] ?? 0) - p
          r = ((d[i] ?? 0) - g) * s2 + 2 * c * b
          p = s2 * r
          d[i + 1] = g + p
          g = c * r - b
          const zi = i * n
          const zi1 = zi + n
          for (let k = 0; k < n; k++) {
            const zf = z[zi1 + k] ?? 0
            const zk = z[zi + k] ?? 0
            z[zi1 + k] = s2 * zk + c * zf
            z[zi + k] = c * zk - s2 * zf
          }
        }
        if (underflow && i >= l) continue
        d[l] = (d[l] ?? 0) - p
        e[l] = g
        e[m] = 0
      }
    } while (m !== l)
  }
  return sortedEigen(d, transposed(z, n, n), n)
}

/** The transpose of a row-major rows x cols matrix (a copy). */
export function transposed(a: Float64Array, rows: number, cols: number): Float64Array {
  const t = new Float64Array(rows * cols)
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) t[j * rows + i] = a[i * cols + j] ?? 0
  return t
}

/**
 * Re-orthogonalise the kept columns of an m x k matrix U (modified Gram-Schmidt, twice, in order of decreasing singular
 * value) when they are not orthogonal to 1e-14. A left vector is A v / s, and for a singular value near eps |A| it carries
 * the rounding error of A v relative to s, so a matrix of rank 11 in numerical terms (Hilbert 12) had U'U - I of 5e-9.
 * Orthogonal columns (every well-conditioned matrix) are left exactly as they were; a column that turns out to lie in the
 * span of the earlier ones is dropped from `filled`, to be completed with the null columns.
 */
function orthogonaliseKept(u: Float64Array, m: number, k: number, filled: boolean[]): void {
  const dot = (c: number, d: number): number => {
    let sum = 0
    for (let i = 0; i < m; i++) sum += (u[i * k + c] ?? 0) * (u[i * k + d] ?? 0)
    return sum
  }
  let worst = 0
  for (let c = 1; c < k; c++)
    for (let d = 0; d < c; d++) if (filled[c] && filled[d]) worst = Math.max(worst, Math.abs(dot(c, d)))
  if (worst <= 1e-14) return
  for (let c = 0; c < k; c++) {
    if (!filled[c]) continue
    for (let pass = 0; pass < 2; pass++) {
      for (let d = 0; d < c; d++) {
        if (!filled[d]) continue
        const proj = dot(c, d)
        for (let i = 0; i < m; i++) u[i * k + c] = (u[i * k + c] ?? 0) - proj * (u[i * k + d] ?? 0)
      }
    }
    const norm = Math.sqrt(dot(c, c))
    if (norm < 1e-8) {
      filled[c] = false
      for (let i = 0; i < m; i++) u[i * k + c] = 0
    } else for (let i = 0; i < m; i++) u[i * k + c] = (u[i * k + c] ?? 0) / norm
  }
}

/**
 * Complete the columns j >= rank of an m x k matrix with orthonormal columns to an orthonormal set: each missing column
 * is a coordinate vector with the span of the filled columns projected out (Gram-Schmidt, two passes). The first
 * coordinate vector that keeps a residual above 0.1 is taken, else the one with the largest residual: a residual near 1e-8
 * would carry the rounding error of the projection (eps / 1e-8) into the orthogonality of the whole set.
 */
function completeColumns(u: Float64Array, m: number, k: number, filled: readonly boolean[]): void {
  let candidate = 0
  for (let c = 0; c < k; c++) {
    if (filled[c]) continue
    let best: Float64Array | undefined
    let bestNorm = 0
    let next = candidate
    while (candidate < m) {
      const x = new Float64Array(m)
      x[candidate++] = 1
      for (let pass = 0; pass < 2; pass++) {
        for (let d = 0; d < k; d++) {
          if (!filled[d]) continue
          let dot = 0
          for (let i = 0; i < m; i++) dot += (u[i * k + d] ?? 0) * (x[i] ?? 0)
          for (let i = 0; i < m; i++) x[i] = (x[i] ?? 0) - dot * (u[i * k + d] ?? 0)
        }
      }
      let norm = 0
      for (const e of x) norm += e * e
      norm = Math.sqrt(norm)
      if (norm > bestNorm) {
        best = x
        bestNorm = norm
        next = candidate
      }
      if (norm > 0.1) break
    }
    candidate = next
    if (best !== undefined && bestNorm > 1e-8) {
      for (let i = 0; i < m; i++) u[i * k + c] = (best[i] ?? 0) / bestNorm
      ;(filled as boolean[])[c] = true
    }
  }
}

/**
 * One-sided Jacobi (Hestenes) on the columns of a matrix held transposed, as `cols` rows of length `len` (each column of the
 * matrix is a contiguous row here, which the column walks of a row-major matrix are not): the plane rotation of every pair of
 * columns that are not orthogonal to rounding, sweep after sweep, until none is, in place. The column norms are then the
 * singular values. With `vt` (`cols` rows of length `cols`, the transpose of V, to start as the identity) the rotations are
 * accumulated in it too. The sums run in the order of the entries, as the walks of the matrix did: the same bits.
 */
export function jacobiColumns(w: Float64Array, cols: number, len: number, vt?: Float64Array): void {
  for (let sweep = 0; sweep < 100; sweep++) {
    let rotated = false
    for (let p = 0; p < cols - 1; p++) {
      const op = p * len
      for (let q = p + 1; q < cols; q++) {
        const oq = q * len
        let alpha = 0
        let beta = 0
        let gamma = 0
        for (let i = 0; i < len; i++) {
          const up = w[op + i] ?? 0
          const uq = w[oq + i] ?? 0
          alpha += up * up
          beta += uq * uq
          gamma += up * uq
        }
        if (gamma === 0 || Math.abs(gamma) <= EPS * Math.sqrt(alpha * beta)) continue
        rotated = true
        const zeta = (beta - alpha) / (2 * gamma)
        const t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta))
        const c = 1 / Math.sqrt(1 + t * t)
        const sn = c * t
        for (let i = 0; i < len; i++) {
          const up = w[op + i] ?? 0
          const uq = w[oq + i] ?? 0
          w[op + i] = c * up - sn * uq
          w[oq + i] = sn * up + c * uq
        }
        if (vt !== undefined) {
          const vp = p * cols
          const vq = q * cols
          for (let i = 0; i < cols; i++) {
            const a = vt[vp + i] ?? 0
            const b = vt[vq + i] ?? 0
            vt[vp + i] = c * a - sn * b
            vt[vq + i] = sn * a + c * b
          }
        }
      }
    }
    if (!rotated) break
  }
}

/**
 * The ratio m / n from which a tall matrix is reduced to its triangle first: the QR factorisation and the Jacobi sweeps on the
 * n x n triangle then cost less than the sweeps on the whole matrix (a pair of columns of R costs n operations to rotate where a
 * pair of columns of A costs m, and the number of sweeps does not fall).
 */
export const TALL_RATIO = 2

/**
 * Reduced SVD of a matrix with m >= n by one-sided Jacobi on its columns: U (m x n), s (n, descending), V (n x n). `rankDim` is
 * the dimension in the rank threshold `s > max(s) eps rankDim` below which a singular value counts as zero (its left vector is
 * then completed, not divided out).
 */
function jacobiSvd(
  a: Float64Array,
  m: number,
  n: number,
  rankDim: number,
): { u: Float64Array; s: Float64Array; v: Float64Array } {
  const w = transposed(a, m, n)
  const vt = new Float64Array(n * n)
  for (let i = 0; i < n; i++) vt[i * n + i] = 1
  jacobiColumns(w, n, m, vt)
  const norms = Array.from({ length: n }, (_, c) => {
    let s = 0
    for (let i = 0; i < m; i++) s += (w[c * m + i] ?? 0) ** 2
    return Math.sqrt(s)
  })
  const order = norms.map((_, i) => i).sort((i, j) => (norms[j] ?? 0) - (norms[i] ?? 0))
  const s = Float64Array.from(order, (i) => norms[i] ?? 0)
  const largest = s[0] ?? 0
  const uo = new Float64Array(m * n)
  const vo = new Float64Array(n * n)
  const filled: boolean[] = []
  order.forEach((src, dst) => {
    const sv = norms[src] ?? 0
    const keep = sv > largest * EPS * rankDim && sv > 0
    filled.push(keep)
    for (let i = 0; i < m; i++) uo[i * n + dst] = keep ? (w[src * m + i] ?? 0) / sv : 0
    for (let i = 0; i < n; i++) vo[i * n + dst] = vt[src * n + i] ?? 0
  })
  orthogonaliseKept(uo, m, n, filled)
  completeColumns(uo, m, n, filled)
  normaliseColumns(uo, m, n, vo, n)
  return { u: uo, s, v: vo }
}

/**
 * Reduced SVD of a tall or square matrix (m >= n) by one-sided Jacobi: U (m x n), s (n, descending), V (n x n). A matrix at
 * least {@link TALL_RATIO} times as tall as wide is reduced to its triangle first, A = Q R, the Jacobi sweeps run on R (n x n)
 * and U = Q U_R (LAPACK's preconditioned Jacobi, gejsv).
 */
function svdTall(a: Float64Array, m: number, n: number): { u: Float64Array; s: Float64Array; v: Float64Array } {
  if (n < 2 || m < TALL_RATIO * n) return jacobiSvd(a, m, n, m)
  const { q, r } = qrKernel(a, m, n)
  const inner = jacobiSvd(r, n, n, m)
  const u = dgemm(q, inner.u, m, n, n)
  normaliseColumns(u, m, n, inner.v, n)
  return { u, s: inner.s, v: inner.v }
}

/**
 * Reduced SVD of a tall or square matrix (m >= n) by Golub-Kahan bidiagonalisation and the implicit-shift QR iteration
 * on the bidiagonal (Golub and Reinsch 1970; the Numerical Recipes svdcmp form). A reflector whose column or row sum is below
 * {@link SAFE_SCALE} keeps its normalised vector (the Numerical Recipes form multiplies it by that sum), so a subnormal entry
 * beside ordinary ones no longer turns the factors into NaN or into a wrong rotation; at ordinary scale the bits are unchanged.
 */
function svdGolubKahan(
  input: Float64Array,
  m: number,
  n: number,
): { u: Float64Array; s: Float64Array; v: Float64Array } {
  const a = input.slice()
  const v = new Float64Array(n * n)
  const w = new Float64Array(n)
  const rv1 = new Float64Array(n)
  // The factor g of each left and right reflector in the units its stored vector is kept in (see `SAFE_SCALE`).
  const gl = new Float64Array(n)
  const gr = new Float64Array(n)
  const A = (i: number, j: number): number => a[i * n + j] ?? 0
  const setA = (i: number, j: number, x: number): void => {
    a[i * n + j] = x
  }
  const V = (i: number, j: number): number => v[i * n + j] ?? 0
  const setV = (i: number, j: number, x: number): void => {
    v[i * n + j] = x
  }
  const sign = (x: number, y: number): number => (y >= 0 ? Math.abs(x) : -Math.abs(x))
  let g = 0
  let scale = 0
  let anorm = 0
  let l = 0
  // Householder bidiagonalisation.
  for (let i = 0; i < n; i++) {
    l = i + 1
    rv1[i] = scale * g
    g = 0
    let s = 0
    scale = 0
    if (i < m) {
      for (let k = i; k < m; k++) scale += Math.abs(A(k, i))
      if (scale !== 0) {
        for (let k = i; k < m; k++) {
          setA(k, i, A(k, i) / scale)
          s += A(k, i) ** 2
        }
        const f = A(i, i)
        g = -sign(Math.sqrt(s), f)
        const h = f * g - s
        setA(i, i, f - g)
        for (let j = l; j < n; j++) {
          let t = 0
          for (let k = i; k < m; k++) t += A(k, i) * A(k, j)
          const ff = t / h
          for (let k = i; k < m; k++) setA(k, j, A(k, j) + ff * A(k, i))
        }
        const keep = scale >= SAFE_SCALE
        gl[i] = keep ? scale * g : g
        if (keep) for (let k = i; k < m; k++) setA(k, i, A(k, i) * scale)
      }
    }
    w[i] = scale * g
    g = 0
    s = 0
    scale = 0
    if (i < m && i !== n - 1) {
      for (let k = l; k < n; k++) scale += Math.abs(A(i, k))
      if (scale !== 0) {
        for (let k = l; k < n; k++) {
          setA(i, k, A(i, k) / scale)
          s += A(i, k) ** 2
        }
        const f = A(i, l)
        g = -sign(Math.sqrt(s), f)
        const h = f * g - s
        setA(i, l, f - g)
        for (let k = l; k < n; k++) rv1[k] = A(i, k) / h
        for (let j = l; j < m; j++) {
          let t = 0
          for (let k = l; k < n; k++) t += A(j, k) * A(i, k)
          for (let k = l; k < n; k++) setA(j, k, A(j, k) + t * (rv1[k] ?? 0))
        }
        const keep = scale >= SAFE_SCALE
        gr[i] = keep ? scale * g : g
        if (keep) for (let k = l; k < n; k++) setA(i, k, A(i, k) * scale)
      }
    }
    anorm = Math.max(anorm, Math.abs(w[i] ?? 0) + Math.abs(rv1[i] ?? 0))
  }
  // Accumulate the right-hand transformations.
  for (let i = n - 1; i >= 0; i--) {
    if (i < n - 1) {
      if (g !== 0) {
        for (let j = l; j < n; j++) setV(j, i, A(i, j) / A(i, l) / g)
        for (let j = l; j < n; j++) {
          let t = 0
          for (let k = l; k < n; k++) t += A(i, k) * V(k, j)
          for (let k = l; k < n; k++) setV(k, j, V(k, j) + t * V(k, i))
        }
      }
      for (let j = l; j < n; j++) {
        setV(i, j, 0)
        setV(j, i, 0)
      }
    }
    setV(i, i, 1)
    g = i > 0 ? (gr[i - 1] ?? 0) : 0
    l = i
  }
  // Accumulate the left-hand transformations.
  for (let i = Math.min(m, n) - 1; i >= 0; i--) {
    l = i + 1
    g = gl[i] ?? 0
    for (let j = l; j < n; j++) setA(i, j, 0)
    if (g !== 0) {
      g = 1 / g
      for (let j = l; j < n; j++) {
        let t = 0
        for (let k = l; k < m; k++) t += A(k, i) * A(k, j)
        const f = (t / A(i, i)) * g
        for (let k = i; k < m; k++) setA(k, j, A(k, j) + f * A(k, i))
      }
      for (let j = i; j < m; j++) setA(j, i, A(j, i) * g)
    } else for (let j = i; j < m; j++) setA(j, i, 0)
    setA(i, i, A(i, i) + 1)
  }
  // Diagonalise the bidiagonal by implicit-shift QR.
  for (let k = n - 1; k >= 0; k--) {
    for (let its = 1; its <= 75; its++) {
      let flag = true
      let nm = 0
      for (l = k; l >= 0; l--) {
        nm = l - 1
        if (Math.abs(rv1[l] ?? 0) + anorm === anorm) {
          flag = false
          break
        }
        if (Math.abs(w[nm] ?? 0) + anorm === anorm) break
      }
      if (flag) {
        let c = 0
        let s = 1
        for (let i = l; i <= k; i++) {
          const f = s * (rv1[i] ?? 0)
          rv1[i] = c * (rv1[i] ?? 0)
          if (Math.abs(f) + anorm === anorm) break
          const gg = w[i] ?? 0
          let h = Math.hypot(f, gg)
          w[i] = h
          if (h >= MIN_NORMAL) {
            h = 1 / h
            c = gg * h
            s = -f * h
          } else {
            c = gg / h
            s = -f / h
          }
          for (let j = 0; j < m; j++) {
            const y = A(j, nm)
            const z = A(j, i)
            setA(j, nm, y * c + z * s)
            setA(j, i, z * c - y * s)
          }
        }
      }
      let z = w[k] ?? 0
      if (l === k) {
        if (z < 0) {
          w[k] = -z
          for (let j = 0; j < n; j++) setV(j, k, -V(j, k))
        }
        break
      }
      if (its === 75) throw new OmaiError('convergence', 'svd: Golub-Kahan iteration did not converge')
      let x = w[l] ?? 0
      nm = k - 1
      let y = w[nm] ?? 0
      g = rv1[nm] ?? 0
      let h = rv1[k] ?? 0
      let f = ((y - z) * (y + z) + (g - h) * (g + h)) / (2 * h * y)
      g = Math.hypot(f, 1)
      f = ((x - z) * (x + z) + h * (y / (f + sign(g, f)) - h)) / x
      let c = 1
      let s = 1
      for (let j = l; j <= nm; j++) {
        const i = j + 1
        g = rv1[i] ?? 0
        y = w[i] ?? 0
        h = s * g
        g = c * g
        z = Math.hypot(f, h)
        rv1[j] = z
        c = f / z
        s = h / z
        f = x * c + g * s
        g = g * c - x * s
        h = y * s
        y *= c
        for (let jj = 0; jj < n; jj++) {
          const xv = V(jj, j)
          const zv = V(jj, i)
          setV(jj, j, xv * c + zv * s)
          setV(jj, i, zv * c - xv * s)
        }
        z = Math.hypot(f, h)
        w[j] = z
        if (z >= MIN_NORMAL) {
          z = 1 / z
          c = f * z
          s = h * z
        } else if (z !== 0) {
          c = f / z
          s = h / z
        }
        f = c * g + s * y
        x = c * y - s * g
        for (let jj = 0; jj < m; jj++) {
          const ya = A(jj, j)
          const za = A(jj, i)
          setA(jj, j, ya * c + za * s)
          setA(jj, i, za * c - ya * s)
        }
      }
      rv1[l] = 0
      rv1[k] = f
      w[k] = x
    }
  }
  // Sort descending, with the sign convention and orthonormal completion of the null columns.
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => (w[j] ?? 0) - (w[i] ?? 0))
  const sv = Float64Array.from(order, (i) => w[i] ?? 0)
  const largest = sv[0] ?? 0
  const uo = new Float64Array(m * n)
  const vo = new Float64Array(n * n)
  const filled: boolean[] = []
  order.forEach((src, dst) => {
    const keep = (w[src] ?? 0) > largest * EPS * Math.max(m, n) && (w[src] ?? 0) > 0
    filled.push(keep)
    for (let i = 0; i < m; i++) uo[i * n + dst] = keep ? A(i, src) : 0
    for (let i = 0; i < n; i++) vo[i * n + dst] = V(i, src)
  })
  orthogonaliseKept(uo, m, n, filled)
  completeColumns(uo, m, n, filled)
  normaliseColumns(uo, m, n, vo, n)
  return { u: uo, s: sv, v: vo }
}

/** x * 2^k exactly, in two halves so that neither factor overflows (k reaches +-1074 for denormals). */
export function scaleByPow2(x: number, k: number): number {
  const half = Math.trunc(k / 2)
  return x * 2 ** half * 2 ** (k - half)
}

/**
 * The exponent e whose power 2^-e brings the largest finite magnitude of the matrix into [1, 2), or 0 when the matrix is
 * of ordinary scale (largest magnitude within [2^-100, 2^100]), is zero, or has a non-finite entry: the Jacobi test
 * multiplies two squared column norms (a fourth power of the entries), which leaves the double range outside that band.
 * The Euclidean norm of `norm` squares the entries and needs less, so it takes the same exponent.
 */
export function scaleExponent(a: ArrayLike<number>): number {
  // The largest and the smallest entry, and x - x summed (0 while every entry is finite, NaN after a NaN or an infinity),
  // in a loop without calls or early exits: max(hi, -lo) is the largest magnitude, the value a loop of Math.max(|x|) gives,
  // at about 1 ns an entry where that loop ran at 5 to 12 ns in most call patterns.
  let hi = 0
  let lo = 0
  let check = 0
  const size = a.length
  for (let i = 0; i < size; i++) {
    const x = a[i] ?? 0
    check += x - x
    if (x > hi) hi = x
    else if (x < lo) lo = x
  }
  if (check !== 0) return 0
  return scaleExponentOf(Math.max(hi, -lo))
}

/** {@link scaleExponent} of a matrix of finite entries whose largest magnitude is `largest`, for a caller that has scanned it already. */
export function scaleExponentOf(largest: number): number {
  if (largest === 0 || (largest >= 2 ** -100 && largest <= 2 ** 100)) return 0
  return Math.floor(Math.log2(largest))
}

/** Reduced SVD A = U diag(s) V^T: U (m x k), s (k, descending), V (n x k), k = min(m, n). */
export function svdKernel(
  input: Float64Array,
  m: number,
  n: number,
  method: 'jacobi' | 'golub-kahan' = 'jacobi',
): { u: Float64Array; s: Float64Array; v: Float64Array } {
  // A matrix far from unit scale is scaled by an exact power of two and the singular values scaled back: U and V do not move.
  const e = scaleExponent(input)
  const a = e === 0 ? input : input.map((x) => scaleByPow2(x, -e))
  const tall = method === 'jacobi' ? svdTall : svdGolubKahan
  let out: { u: Float64Array; s: Float64Array; v: Float64Array }
  if (m >= n) out = tall(a, m, n)
  else {
    // A^T = U' S V'^T, so A = V' S U'^T.
    const at = new Float64Array(n * m)
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) at[j * m + i] = a[i * n + j] ?? 0
    const t = tall(at, n, m)
    // The same sign convention as the tall case: each column of U has its largest entry positive.
    normaliseColumns(t.v, m, m, t.u, n)
    out = { u: t.v, s: t.s, v: t.u }
  }
  if (e !== 0) for (let i = 0; i < out.s.length; i++) out.s[i] = scaleByPow2(out.s[i] ?? 0, e)
  return out
}
