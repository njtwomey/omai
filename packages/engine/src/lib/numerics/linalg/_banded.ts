// Kernels of the structured solvers on single matrices (Float64Array): a banded LU with partial pivoting (LAPACK's gbsv, O(n l (l +
// u)) per matrix and O(n l) per right-hand side), the LDL^T factor of a symmetric positive definite banded matrix with its solve and
// the band of its inverse (Hutchinson and de Hoog), and Levinson's recursion for a general Toeplitz system (O(n^2)). The primitives in
// `structured.ts` apply the first and the last over batch axes and carry the derivative rules; the symmetric kernels are used
// directly (the Reinsch smoothing spline).
import { OmaiError } from '../../base/index.ts'
import { luKernel } from './_kernels.ts'

/** Whether any entry is NaN or infinite. */
function hasNonFinite(a: ArrayLike<number>): boolean {
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i] ?? 0)) return true
  return false
}

/**
 * X with A X = B for a banded A given in LAPACK band storage (`ab[u + i - j, j] = A[i, j]`, `l` sub- and `u` super-diagonals, `ab`
 * of shape `[l + u + 1, n]`), B of shape `[n, k]`: Gaussian elimination with partial pivoting over the rows that have an entry in the
 * pivot column (at most `l + 1`), which makes the upper factor `l + u` wide. The operations, and so the rounding, are those of the
 * dense `solveKernel` (the same pivots, the same order of subtraction) with the zero entries left out. Throws `value` for an
 * exactly singular matrix, as the dense solve does.
 */
export function bandedSolveKernel(
  ab: Float64Array,
  l: number,
  u: number,
  n: number,
  b: Float64Array,
  k: number,
): Float64Array {
  const x = b.slice()
  if (n === 0) return x
  // Row i holds the columns i - l .. i + u + l at offset j - i + l.
  const width = 2 * l + u + 1
  const w = new Float64Array(n * width)
  for (let i = 0; i < n; i++)
    for (let j = Math.max(0, i - l); j <= Math.min(n - 1, i + u); j++)
      w[i * width + (j - i + l)] = ab[(u + i - j) * n + j] ?? 0
  const at = (i: number, j: number): number => w[i * width + (j - i + l)] ?? 0
  for (let c = 0; c < n; c++) {
    const last = Math.min(n - 1, c + l)
    let p = c
    let best = Math.abs(at(c, c))
    for (let i = c + 1; i <= last; i++) {
      const v = Math.abs(at(i, c))
      if (v > best) {
        best = v
        p = i
      }
    }
    if (p !== c) {
      for (let j = c; j <= Math.min(n - 1, c + u + l); j++) {
        const tmp = at(c, j)
        w[c * width + (j - c + l)] = at(p, j)
        w[p * width + (j - p + l)] = tmp
      }
      for (let q = 0; q < k; q++) {
        const tmp = x[c * k + q] ?? 0
        x[c * k + q] = x[p * k + q] ?? 0
        x[p * k + q] = tmp
      }
    }
    const pivot = at(c, c)
    if (pivot === 0) throw new OmaiError('value', 'solve: matrix is singular')
    for (let i = c + 1; i <= last; i++) {
      const f = at(i, c) / pivot
      w[i * width + (c - i + l)] = f
      for (let j = c + 1; j <= Math.min(n - 1, c + u + l); j++) w[i * width + (j - i + l)] = at(i, j) - f * at(c, j)
      for (let q = 0; q < k; q++) x[i * k + q] = (x[i * k + q] ?? 0) - f * (x[c * k + q] ?? 0)
    }
  }
  let finiteInputs: boolean | undefined
  for (let q = 0; q < k; q++) {
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i * k + q] ?? 0
      for (let j = i + 1; j <= Math.min(n - 1, i + u + l); j++) s -= at(i, j) * (x[j * k + q] ?? 0)
      const value = s / at(i, i)
      x[i * k + q] = value
      if (!Number.isFinite(value)) {
        finiteInputs ??= !hasNonFinite(ab) && !hasNonFinite(b)
        if (finiteInputs)
          throw new OmaiError(
            'value',
            `solve: the solution overflows the double range (the matrix is numerically singular, row ${i})`,
          )
      }
    }
  }
  return x
}

/**
 * The LDL^T factorisation of a symmetric positive definite banded matrix with `q` sub-diagonals, given by its lower band
 * (`ab[k * n + j] = A[j + k, j]` for k = 0..q, `ab` of length `(q + 1) n`): the unit lower triangular factor's sub-diagonals
 * (`l[(k - 1) * n + j] = L[j + k, j]` for k = 1..q) and the pivots `d`. No pivoting (a positive definite matrix needs none), O(n q^2)
 * time and O(n q) memory. Throws `value` when a pivot is not positive (the matrix is not positive definite).
 */
export function bandedLdlKernel(
  ab: Float64Array,
  q: number,
  n: number,
): { readonly l: Float64Array; readonly d: Float64Array } {
  const l = new Float64Array(q * n)
  const d = new Float64Array(n)
  // t[m - first] = L[i, m] d[m], the row of the factor being made scaled by the pivots.
  const t = new Float64Array(q)
  for (let i = 0; i < n; i++) {
    const first = Math.max(0, i - q)
    let pivot = ab[i] ?? 0
    for (let j = first; j < i; j++) {
      let s = ab[(i - j) * n + j] ?? 0
      for (let m = first; m < j; m++) s -= (t[m - first] ?? 0) * (l[(j - m - 1) * n + m] ?? 0)
      t[j - first] = s
      const lij = s / (d[j] ?? 1)
      l[(i - j - 1) * n + j] = lij
      pivot -= lij * s
    }
    if (!(pivot > 0))
      throw new OmaiError('value', `bandedLdl: the matrix is not positive definite (pivot ${i} is ${pivot})`)
    d[i] = pivot
  }
  return { l, d }
}

/** x with A x = b for the factor of {@link bandedLdlKernel}: forward substitution, the pivots, back substitution; O(n q). */
export function bandedLdlSolveKernel(
  l: Float64Array,
  d: Float64Array,
  q: number,
  n: number,
  b: Float64Array,
): Float64Array {
  const x = b.slice()
  for (let i = 0; i < n; i++) {
    let s = x[i] ?? 0
    for (let k = 1; k <= q && k <= i; k++) s -= (l[(k - 1) * n + i - k] ?? 0) * (x[i - k] ?? 0)
    x[i] = s
  }
  for (let i = 0; i < n; i++) x[i] = (x[i] ?? 0) / (d[i] ?? 1)
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i] ?? 0
    for (let k = 1; k <= q && i + k < n; k++) s -= (l[(k - 1) * n + i] ?? 0) * (x[i + k] ?? 0)
    x[i] = s
  }
  return x
}

/**
 * The entries of A^{-1} inside the band of A (lower band storage, `inverse[k * n + j] = A^{-1}[j + k, j]`, k = 0..q) from the factor
 * of {@link bandedLdlKernel}, by the recursion of Hutchinson and de Hoog (1985): from M^{-1} = D^{-1} L^{-1} + (I - L^T) M^{-1} the
 * upper triangle follows from the entries below and to its right, last row first, without any entry outside the band. O(n q^2)
 * time, where the whole inverse is O(n^2) memory and O(n^2 q) time.
 */
export function bandedInverseKernel(l: Float64Array, d: Float64Array, q: number, n: number): Float64Array {
  const inverse = new Float64Array((q + 1) * n)
  // The entry (a, b) of the symmetric inverse, with |a - b| <= q.
  const at = (a: number, b: number): number => (a < b ? inverse[(b - a) * n + a] : inverse[(a - b) * n + b]) ?? 0
  for (let i = n - 1; i >= 0; i--) {
    for (let j = Math.min(i + q, n - 1); j >= i; j--) {
      let s = j === i ? 1 / (d[i] ?? 1) : 0
      for (let k = 1; k <= q && i + k < n; k++) s -= (l[(k - 1) * n + i] ?? 0) * at(i + k, j)
      inverse[(j - i) * n + i] = s
    }
  }
  return inverse
}

/**
 * X with T X = B for the Toeplitz matrix T with first column `c` and first row `r` (`r[0]` is ignored: the diagonal is `c[0]`), B of
 * shape `[n, k]`, by Levinson's recursion (Golub and Van Loan, 4.7; Numerical Recipes' `toeplz`), O(n^2) per column. The recursion
 * needs every leading principal minor of T to be non-zero and loses accuracy when one is small; a denominator below 1e-8 of the
 * largest entry sends the whole system to the dense LU with partial pivoting, which is stable and throws `value` for a singular matrix,
 * so the answers (and the failure) are those of `solve(toeplitz(c, r), b)`.
 */
export function toeplitzSolveKernel(
  c: Float64Array,
  r: Float64Array,
  n: number,
  b: Float64Array,
  k: number,
): Float64Array {
  if (n === 0) return b.slice()
  const out = new Float64Array(n * k)
  let scale = 0
  for (let i = 0; i < n; i++) scale = Math.max(scale, Math.abs(c[i] ?? 0), i === 0 ? 0 : Math.abs(r[i] ?? 0))
  const column = new Float64Array(n)
  for (let q = 0; q < k; q++) {
    for (let i = 0; i < n; i++) column[i] = b[i * k + q] ?? 0
    const solution = levinson(c, r, n, column, scale)
    if (solution === undefined) return denseToeplitzSolve(c, r, n, b, k)
    for (let i = 0; i < n; i++) out[i * k + q] = solution[i] ?? 0
  }
  return out
}

function denseToeplitzSolve(c: Float64Array, r: Float64Array, n: number, b: Float64Array, k: number): Float64Array {
  const a = new Float64Array(n * n)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) a[i * n + j] = i >= j ? (c[i - j] ?? 0) : (r[j - i] ?? 0)
  const { lu, perm } = luKernel(a, n)
  for (let i = 0; i < n; i++) if ((lu[i * n + i] ?? 0) === 0) throw new OmaiError('value', 'solve: matrix is singular')
  const x = new Float64Array(n * k)
  for (let q = 0; q < k; q++) {
    for (let i = 0; i < n; i++) {
      let s = b[(perm[i] ?? 0) * k + q] ?? 0
      for (let j = 0; j < i; j++) s -= (lu[i * n + j] ?? 0) * (x[j * k + q] ?? 0)
      x[i * k + q] = s
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i * k + q] ?? 0
      for (let j = i + 1; j < n; j++) s -= (lu[i * n + j] ?? 0) * (x[j * k + q] ?? 0)
      x[i * k + q] = s / (lu[i * n + i] ?? 1)
    }
  }
  return x
}

/**
 * One column of Levinson's recursion for T[i, j] = t(i - j), or `undefined` when a denominator is below 1e-8 of `scale`. At order m
 * `x` solves the leading m x m system, `g` and `h` are the solutions of the two auxiliary systems (the first column shifted down
 * and the first row shifted right) that extend it by one row.
 */
function levinson(
  c: Float64Array,
  r: Float64Array,
  n: number,
  y: Float64Array,
  scale: number,
): Float64Array | undefined {
  const t = (d: number): number => (d >= 0 ? (c[d] ?? 0) : (r[-d] ?? 0))
  const floor = 1e-8 * scale
  const d0 = t(0)
  if (!(Math.abs(d0) > floor)) return undefined
  const x = new Float64Array(n)
  const g = new Float64Array(n)
  const h = new Float64Array(n)
  x[0] = (y[0] ?? 0) / d0
  if (n === 1) return x
  g[0] = t(-1) / d0
  h[0] = t(1) / d0
  for (let m = 1; m < n; m++) {
    let sxn = -(y[m] ?? 0)
    let sd = -d0
    for (let j = 0; j < m; j++) {
      sxn += t(m - j) * (x[j] ?? 0)
      sd += t(m - j) * (g[m - 1 - j] ?? 0)
    }
    if (!(Math.abs(sd) > floor)) return undefined
    const xm = sxn / sd
    x[m] = xm
    for (let j = 0; j < m; j++) x[j] = (x[j] ?? 0) - xm * (g[m - 1 - j] ?? 0)
    if (m === n - 1) break
    let sgn = -t(-(m + 1))
    let shn = -t(m + 1)
    let sgd = -d0
    for (let j = 0; j < m; j++) {
      sgn += t(j - m) * (g[j] ?? 0)
      shn += t(m - j) * (h[j] ?? 0)
      sgd += t(j - m) * (h[m - 1 - j] ?? 0)
    }
    if (!(Math.abs(sgd) > floor)) return undefined
    const pp = sgn / sgd
    const qq = shn / sd
    g[m] = pp
    h[m] = qq
    for (let j = 0, k = m - 1; j < (m + 1) >> 1; j++, k--) {
      const pt1 = g[j] ?? 0
      const pt2 = g[k] ?? 0
      const qt1 = h[j] ?? 0
      const qt2 = h[k] ?? 0
      g[j] = pt1 - pp * qt2
      g[k] = pt2 - pp * qt1
      h[j] = qt1 - qq * pt2
      h[k] = qt2 - qq * pt1
    }
  }
  return x
}
