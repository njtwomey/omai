/**
 * Level-1 and level-2 BLAS kernels on plain number arrays (`ddot`, `dnrm2`, `daxpy`, `dscal`, `dgemv` and friends), for
 * algorithms that iterate on primal values such as Krylov solvers, Lanczos and regularising iterations. These are the
 * shared helpers every such algorithm uses instead of local copies; differentiable code uses the tensor operations
 * instead.
 *
 * @index function BLAS-style vector kernels on plain arrays: ddot, dnrm2, daxpy, dgemv.
 */

import { OmaiError } from '../../base/index.ts'

/**
 * The dot product sum_i x_i y_i (BLAS ddot).
 *
 * @param x - First vector.
 * @param y - Second vector (same length).
 * @returns The dot product.
 * @example
 * ```ts
 * import { ddot } from 'omai-engine/numerics/linalg'
 * ddot([1, 2, 3], [4, 5, 6]) // => 32
 * ```
 */
export function ddot(x: ArrayLike<number>, y: ArrayLike<number>): number {
  let s = 0
  for (let i = 0; i < x.length; i++) s += (x[i] ?? 0) * (y[i] ?? 0)
  return s
}

/**
 * The index of the entry of largest absolute value (BLAS idamax, 0-based; the first on ties, -1 for an empty vector).
 * `Math.abs(x[idamax(x)])` is the infinity norm.
 *
 * @param x - The vector.
 * @returns The index.
 * @example
 * ```ts
 * import { idamax } from 'omai-engine/numerics/linalg'
 * idamax([1, -3, 2]) // => 1
 * ```
 */
export function idamax(x: ArrayLike<number>): number {
  let best = -1
  let m = -1
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i] ?? 0)
    if (a > m || Number.isNaN(a)) {
      best = i
      m = a
      if (Number.isNaN(a)) break
    }
  }
  return best
}

/**
 * The sum of absolute values sum_i |x_i| (BLAS dasum), the L1 norm.
 *
 * @param x - The vector.
 * @returns The sum.
 * @example
 * ```ts
 * import { dasum } from 'omai-engine/numerics/linalg'
 * dasum([1, -3, 2]) // => 6
 * ```
 */
export function dasum(x: ArrayLike<number>): number {
  let s = 0
  for (let i = 0; i < x.length; i++) s += Math.abs(x[i] ?? 0)
  return s
}

/**
 * The Euclidean norm |x| (BLAS dnrm2), accumulated with scaling so that it neither overflows nor underflows. An infinite
 * entry gives Infinity and a NaN gives NaN (it propagates; the scaled sum used to turn two infinite entries into NaN).
 *
 * @param x - The vector.
 * @returns |x|.
 * @example
 * ```ts
 * import { dnrm2 } from 'omai-engine/numerics/linalg'
 * dnrm2([3e200, 4e200]) // => 5e200
 * dnrm2([Infinity, -Infinity]) // => Infinity
 * ```
 */
export function dnrm2(x: ArrayLike<number>): number {
  let scale = 0
  let ssq = 1
  let infinite = false
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i] ?? 0)
    if (a === 0) continue
    // An infinite entry would make the scaled sum Infinity / Infinity: the norm is Infinity (NaN if any entry is NaN).
    if (a === Number.POSITIVE_INFINITY) {
      infinite = true
      continue
    }
    if (scale < a) {
      ssq = 1 + ssq * (scale / a) ** 2
      scale = a
    } else ssq += (a / scale) ** 2
  }
  return infinite ? (Number.isNaN(ssq) ? Number.NaN : Number.POSITIVE_INFINITY) : scale * Math.sqrt(ssq)
}

/**
 * y + alpha x (BLAS daxpy) as a new array, or written into `out`, which may be `y` itself for the update in place.
 *
 * @param alpha - Scale of x.
 * @param x - Vector.
 * @param y - Vector (same length).
 * @param out - Where to write the result, of the length of y (default a new array, so y is not overwritten).
 * @returns y + alpha x (`out` when given).
 * @example
 * ```ts
 * import { daxpy } from 'omai-engine/numerics/linalg'
 * Array.from(daxpy(2, [1, 1], [1, 2])) // => [3, 4]
 * const y = daxpy(1, [0, 0], [1, 2])
 * daxpy(2, [1, 1], y, y) === y // => true
 * Array.from(y) // => [3, 4]
 * ```
 */
export function daxpy(
  alpha: number,
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  out: Float64Array = new Float64Array(y.length),
): Float64Array {
  for (let i = 0; i < y.length; i++) out[i] = (y[i] ?? 0) + alpha * (x[i] ?? 0)
  return out
}

/**
 * alpha x as a new array (BLAS dscal, without overwriting x).
 *
 * @param alpha - The scale.
 * @param x - The vector.
 * @returns alpha x.
 * @example
 * ```ts
 * import { dscal } from 'omai-engine/numerics/linalg'
 * Array.from(dscal(0.5, [2, 4])) // => [1, 2]
 * ```
 */
export function dscal(alpha: number, x: ArrayLike<number>): Float64Array {
  const out = new Float64Array(x.length)
  for (let i = 0; i < x.length; i++) out[i] = alpha * (x[i] ?? 0)
  return out
}

/**
 * The product D x of a diagonal matrix, given as its diagonal d, and a vector: d_i x_i as a new array (LAPACK dlascl2,
 * without overwriting x). The scaling by a vector beside {@link dscal}'s scaling by a number.
 *
 * @param d - The diagonal.
 * @param x - The vector (same length).
 * @param out - Where to write the product (default a new array); may be x itself.
 * @returns D x, `out` when given.
 * @example
 * ```ts
 * import { dlascl2 } from 'omai-engine/numerics/linalg'
 * Array.from(dlascl2([2, 0.5], [1, 2])) // => [2, 1]
 * ```
 */
export function dlascl2(
  d: ArrayLike<number>,
  x: ArrayLike<number>,
  out: Float64Array = new Float64Array(x.length),
): Float64Array {
  for (let i = 0; i < x.length; i++) out[i] = (d[i] ?? 0) * (x[i] ?? 0)
  return out
}

/**
 * The matrix-vector product A x, or A^T x, of a row-major m x n matrix (BLAS dgemv with alpha 1, beta 0).
 *
 * @param a - The matrix, row-major.
 * @param m - Rows.
 * @param n - Columns.
 * @param x - The vector (length n, or m when transposed).
 * @param transpose - Whether to multiply by A^T (default false).
 * @param out - Where to write the product (length m, or n when transposed; default a new array). Its old contents are
 *   ignored. It must not be `x`.
 * @returns The product, `out` when given.
 * @example
 * ```ts
 * import { dgemv } from 'omai-engine/numerics/linalg'
 * Array.from(dgemv([1, 2, 3, 4], 2, 2, [1, 1], true)) // => [4, 6]
 * const buffer = new Float64Array(2)
 * dgemv([1, 2, 3, 4], 2, 2, [1, 1], false, buffer) === buffer // => true
 * Array.from(buffer) // => [3, 7]
 * ```
 */
export function dgemv(
  a: ArrayLike<number>,
  m: number,
  n: number,
  x: ArrayLike<number>,
  transpose = false,
  out: Float64Array = new Float64Array(transpose ? n : m),
): Float64Array {
  if (transpose) {
    out.fill(0, 0, n)
    for (let i = 0; i < m; i++) {
      const xi = x[i] ?? 0
      for (let j = 0; j < n; j++) out[j] = (out[j] ?? 0) + (a[i * n + j] ?? 0) * xi
    }
    return out
  }
  for (let i = 0; i < m; i++) {
    let s = 0
    for (let j = 0; j < n; j++) s += (a[i * n + j] ?? 0) * (x[j] ?? 0)
    out[i] = s
  }
  return out
}

/**
 * The matrix product A B of row-major matrices, A m x k and B k x n, either optionally transposed (BLAS dgemm with
 * alpha 1, beta 0): the small dense products of geometry and calibration code.
 *
 * @param a - A, row-major (k x m when transposed).
 * @param b - B, row-major (n x k when transposed).
 * @param m - Rows of the product.
 * @param k - The inner dimension.
 * @param n - Columns of the product.
 * @param options - transposeA and transposeB (default false).
 * @returns The product, m x n row-major.
 * @example
 * ```ts
 * import { dgemm } from 'omai-engine/numerics/linalg'
 * Array.from(dgemm([1, 2, 3, 4], [5, 6, 7, 8], 2, 2, 2)) // => [19, 22, 43, 50]
 * Array.from(dgemm([1, 2, 3, 4], [1, 0, 0, 1], 2, 2, 2, { transposeA: true })) // => [1, 3, 2, 4]
 * ```
 */
export function dgemm(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  m: number,
  k: number,
  n: number,
  options: { readonly transposeA?: boolean; readonly transposeB?: boolean } = {},
): Float64Array {
  const ta = options.transposeA === true
  const tb = options.transposeB === true
  const out = new Float64Array(m * n)
  if (!ta && !tb) {
    // The plain product with its index arithmetic out of the inner loop (the same sums in the same order, twice as fast).
    for (let i = 0; i < m; i++) {
      const row = i * n
      for (let p = 0; p < k; p++) {
        const aip = a[i * k + p] ?? 0
        if (aip === 0) continue
        const from = p * n
        for (let j = 0; j < n; j++) out[row + j] = (out[row + j] ?? 0) + aip * (b[from + j] ?? 0)
      }
    }
    return out
  }
  for (let i = 0; i < m; i++)
    for (let p = 0; p < k; p++) {
      const aip = (ta ? a[p * m + i] : a[i * k + p]) ?? 0
      if (aip === 0) continue
      for (let j = 0; j < n; j++)
        out[i * n + j] = (out[i * n + j] ?? 0) + aip * ((tb ? b[j * k + p] : b[p * n + j]) ?? 0)
    }
  return out
}

/** Options of {@link weightedGram}. */
export interface WeightedGramOptions {
  /** Where to write the matrix (length p * p; default a new array). Its old contents are ignored. */
  readonly out?: Float64Array
  /**
   * Which entries are summed: `'lower'` (default) sums the entries on and below the diagonal and copies them to the
   * upper triangle, `'upper'` sums the ones on and above it and copies them down, `'both'` sums every entry on its
   * own. The entry (r, c) is `sum_i (w_i x_ir) x_ic`, the weight meeting the row's column r first, so the two
   * triangles of one weighted matrix can differ in the last bit and the choice picks the bits of the matrix that the
   * code written out by hand produced. Without weights (or with equal ones) all three give the same bits.
   */
  readonly triangle?: 'lower' | 'upper' | 'both'
  /** Leave out the rows whose weight is exactly 0, so that a non-finite entry in such a row is not carried (default false). */
  readonly skipZero?: boolean
}

/**
 * The weighted Gram matrix X' diag(w) X of a row-major n x p matrix, the symmetric rank-k update of BLAS dsyrk with a
 * weight per row. One triangle is summed row by row in the order of the rows and copied to the other, so the work is
 * half of the full product; the sums are in the same order and form as the loop `g[j][k] += (w_i x_ij) x_ik` written out
 * by hand, so a caller that had that loop keeps its bits (see `options.triangle` for the other layouts).
 *
 * @param x - The matrix, row-major n x p.
 * @param n - Rows.
 * @param p - Columns.
 * @param w - The row weights (length n; default all one, then the product is plain X'X).
 * @param options - `out`, `triangle` and `skipZero`.
 * @returns The p x p matrix, row-major, `options.out` when given.
 * @throws OmaiError with code `shape` when an array is shorter than the sizes say.
 * @example
 * ```ts
 * import { weightedGram } from 'omai-engine/numerics/linalg'
 * Array.from(weightedGram([1, 2, 3, 4], 2, 2)) // => [10, 14, 14, 20]
 * Array.from(weightedGram([1, 2, 3, 4], 2, 2, [1, 0.5])) // => [5.5, 8, 8, 12]
 * Array.from(weightedGram([1, 2, 3, 4], 2, 2, [1, 0], { skipZero: true })) // => [1, 2, 2, 4]
 * ```
 */
export function weightedGram(
  x: ArrayLike<number>,
  n: number,
  p: number,
  w?: ArrayLike<number>,
  options: WeightedGramOptions = {},
): Float64Array {
  if (x.length < n * p)
    throw new OmaiError('shape', `weightedGram: x has ${x.length} entries, an ${n} x ${p} matrix needs ${n * p}`)
  if (w !== undefined && w.length < n) throw new OmaiError('shape', `weightedGram: ${w.length} weights for ${n} rows`)
  const out = options.out ?? new Float64Array(p * p)
  if (out.length < p * p)
    throw new OmaiError('shape', `weightedGram: out has ${out.length} entries, ${p * p} are needed`)
  out.fill(0, 0, p * p)
  const triangle = options.triangle ?? 'lower'
  const lowerOnly = triangle === 'lower'
  const upperOnly = triangle === 'upper'
  const skipZero = options.skipZero === true
  const rows = new Uint32Array(n)
  let m = 0
  for (let i = 0; i < n; i++) {
    if (skipZero && w !== undefined && (w[i] ?? 0) === 0) continue
    rows[m++] = i
  }
  const weightOf = (i: number): number => (w === undefined ? 1 : (w[i] ?? 0))
  const scaled = new Float64Array(4 * p)
  let b = 0
  // Four rows per pass over the matrix: the entry is read and written once for four rows, and the four products are
  // added to it one after the other in the order of the rows, so every entry is the same sequence of additions as with
  // one row per pass.
  for (; b + 4 <= m; b += 4) {
    const i0 = rows[b] ?? 0
    const i1 = rows[b + 1] ?? 0
    const i2 = rows[b + 2] ?? 0
    const i3 = rows[b + 3] ?? 0
    const o0 = i0 * p
    const o1 = i1 * p
    const o2 = i2 * p
    const o3 = i3 * p
    const w0 = weightOf(i0)
    const w1 = weightOf(i1)
    const w2 = weightOf(i2)
    const w3 = weightOf(i3)
    for (let a = 0; a < p; a++) {
      scaled[a] = w0 * (x[o0 + a] ?? 0)
      scaled[p + a] = w1 * (x[o1 + a] ?? 0)
      scaled[2 * p + a] = w2 * (x[o2 + a] ?? 0)
      scaled[3 * p + a] = w3 * (x[o3 + a] ?? 0)
    }
    for (let r = 0; r < p; r++) {
      const s0 = scaled[r] ?? 0
      const s1 = scaled[p + r] ?? 0
      const s2 = scaled[2 * p + r] ?? 0
      const s3 = scaled[3 * p + r] ?? 0
      const base = r * p
      const from = upperOnly ? r : 0
      const to = lowerOnly ? r + 1 : p
      for (let c = from; c < to; c++) {
        let v = out[base + c] ?? 0
        v += s0 * (x[o0 + c] ?? 0)
        v += s1 * (x[o1 + c] ?? 0)
        v += s2 * (x[o2 + c] ?? 0)
        v += s3 * (x[o3 + c] ?? 0)
        out[base + c] = v
      }
    }
  }
  for (; b < m; b++) {
    const i = rows[b] ?? 0
    const o = i * p
    const wi = weightOf(i)
    for (let a = 0; a < p; a++) scaled[a] = wi * (x[o + a] ?? 0)
    for (let r = 0; r < p; r++) {
      const s = scaled[r] ?? 0
      const base = r * p
      const from = upperOnly ? r : 0
      const to = lowerOnly ? r + 1 : p
      for (let c = from; c < to; c++) out[base + c] = (out[base + c] ?? 0) + s * (x[o + c] ?? 0)
    }
  }
  if (lowerOnly) for (let r = 0; r < p; r++) for (let c = 0; c < r; c++) out[c * p + r] = out[r * p + c] ?? 0
  else if (upperOnly) for (let r = 0; r < p; r++) for (let c = 0; c < r; c++) out[r * p + c] = out[c * p + r] ?? 0
  return out
}
