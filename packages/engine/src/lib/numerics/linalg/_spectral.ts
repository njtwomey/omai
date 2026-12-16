// Values-only routes to the spectrum of one row-major matrix: the eigenvalues of a symmetric matrix, the eigenvalues of a general
// one and the singular values, without the vectors the full decompositions of `_kernels.ts` and `_schur.ts` accumulate and
// discard. The symmetric and the general eigenvalues come out with the bits the full routes give (the iteration on the values does
// not depend on the vectors); the Jacobi singular values likewise. Nothing here is differentiated: the public functions send a
// traced input to the full decompositions, whose rules differentiate it.
import { OmaiError } from '../../base/index.ts'
import {
  jacobiColumns,
  MIN_NORMAL,
  qrKernel,
  scaleByPow2,
  scaleExponent,
  symmetrised,
  TALL_RATIO,
  transposed,
} from './_kernels.ts'
import { activeStart, SQUARES_HIGH, SQUARES_LOW, schurEigenvalues, shiftColumn } from './_schur.ts'

const EPS = Number.EPSILON

/** The values in ascending order, ties in the order they came (what `sortedEigen` of the full route does). */
function ascending(values: Float64Array): Float64Array {
  const order = Array.from({ length: values.length }, (_, i) => i).sort((i, j) => (values[i] ?? 0) - (values[j] ?? 0))
  return Float64Array.from(order, (i) => values[i] ?? 0)
}

/**
 * The eigenvalues of the symmetric part of a symmetric n x n matrix, ascending: Householder reduction to tridiagonal form without
 * accumulating the transformations, then implicit-shift QL without rotating vectors (EISPACK tred1 and tql1). The bits of
 * `eighQlKernel(input, n).w`, in about a third of the time.
 */
export function eighValuesKernel(input: Float64Array, n: number): Float64Array {
  const shift = scaleExponent(input)
  if (shift !== 0) {
    const scaled = eighValuesKernel(
      input.map((x) => scaleByPow2(x, -shift)),
      n,
    )
    return scaled.map((x) => scaleByPow2(x, shift))
  }
  const a = symmetrised(input, n)
  const d = new Float64Array(n)
  const e = new Float64Array(n)
  // The reduction of `eighQlKernel` without the stores of the vector (column i of the rows above) it keeps for the accumulation.
  for (let i = n - 1; i >= 1; i--) {
    const l = i - 1
    const ri = i * n
    if (l > 0) {
      let scale = 0
      for (let k = 0; k <= l; k++) scale += Math.abs(a[ri + k] ?? 0)
      if (scale === 0) e[i] = a[ri + l] ?? 0
      else {
        let h = 0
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
        for (let j = 0; j <= l; j++) {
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
  }
  // The diagonal of the tridiagonal matrix is what the reduction left on the diagonal of a.
  for (let i = 0; i < n; i++) d[i] = a[i * n + i] ?? 0
  e[0] = 0
  for (let i = 1; i < n; i++) e[i - 1] = e[i] ?? 0
  if (n > 0) e[n - 1] = 0
  // tql1: the QL iteration of `eighQlKernel` on (d, e), the rotations of the vectors left out.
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
        }
        if (underflow && i >= l) continue
        d[l] = (d[l] ?? 0) - p
        e[l] = g
        e[m] = 0
      }
    } while (m !== l)
  }
  return ascending(d)
}

/**
 * The unit Householder vector v of x (length `len`, in the first entries of the array, replaced by it), with
 * (I - 2 v v^T) x = -sign(x0) |x| e1; false, x unchanged, when x needs no reflection (its trailing entries are exactly zero).
 * As `reflector` of `_schur.ts` does, a vector whose squares leave the double range is divided by an exact power of two first.
 */
function householder(x: Float64Array, len: number): boolean {
  let trailing = true
  for (let i = 1; i < len; i++)
    if ((x[i] ?? 0) !== 0) {
      trailing = false
      break
    }
  if (trailing) return false
  let sum = 0
  for (let i = 0; i < len; i++) sum += (x[i] ?? 0) * (x[i] ?? 0)
  const shift = sum > SQUARES_LOW && sum < SQUARES_HIGH ? 0 : scaleExponent(x.subarray(0, len))
  if (shift !== 0) {
    sum = 0
    for (let i = 0; i < len; i++) {
      const e = scaleByPow2(x[i] ?? 0, -shift)
      x[i] = e
      sum += e * e
    }
  }
  const norm = Math.sqrt(sum)
  const x0 = x[0] ?? 0
  if (norm === 0) return false
  x[0] = x0 + (x0 >= 0 ? norm : -norm)
  let vn = 0
  for (let i = 0; i < len; i++) vn += (x[i] ?? 0) * (x[i] ?? 0)
  vn = Math.sqrt(vn)
  for (let i = 0; i < len; i++) x[i] = (x[i] ?? 0) / vn
  return true
}

/**
 * Apply I - 2 v v^T from the left to rows r0 to r0 + len - 1 of columns c0 to c1 (inclusive) of an n x n matrix, row by row:
 * each column's sum runs over the rows in order, as a walk down the column would sum it. `dots` is scratch of length n.
 */
function reflectRows(
  a: Float64Array,
  n: number,
  v: Float64Array,
  len: number,
  r0: number,
  c0: number,
  c1: number,
  dots: Float64Array,
): void {
  dots.fill(0, c0, c1 + 1)
  for (let k = 0; k < len; k++) {
    const vk = v[k] ?? 0
    const row = (r0 + k) * n
    for (let c = c0; c <= c1; c++) dots[c] = (dots[c] ?? 0) + vk * (a[row + c] ?? 0)
  }
  for (let k = 0; k < len; k++) {
    const twoVk = 2 * (v[k] ?? 0)
    const row = (r0 + k) * n
    for (let c = c0; c <= c1; c++) a[row + c] = (a[row + c] ?? 0) - twoVk * (dots[c] ?? 0)
  }
}

/** Apply I - 2 v v^T from the right to columns c0 to c0 + len - 1 of rows r0 to r1 (inclusive) of an n x n matrix. */
function reflectCols(
  a: Float64Array,
  n: number,
  v: Float64Array,
  len: number,
  c0: number,
  r0: number,
  r1: number,
): void {
  for (let r = r0; r <= r1; r++) {
    const row = r * n + c0
    let d = 0
    for (let k = 0; k < len; k++) d += (v[k] ?? 0) * (a[row + k] ?? 0)
    for (let k = 0; k < len; k++) a[row + k] = (a[row + k] ?? 0) - 2 * (v[k] ?? 0) * d
  }
}

/**
 * The eigenvalues of a general real n x n matrix as real and imaginary parts, in the order of its real Schur form: Hessenberg
 * reduction without the orthogonal factor, then Francis double-shift QR on the active block only (the rest of the matrix and the
 * Schur vectors, which the eigenvalues do not read, are not updated). The bits of `schurEigenvalues` of `schurKernel`'s T,
 * which run on the matrix scaled by an exact power of two when it is far from unit size (`schurScaledKernel`), as this does.
 */
export function eigenvaluesKernel(input: Float64Array, n: number): { re: number[]; im: number[] } {
  const exponent = scaleExponent(input)
  const h = exponent === 0 ? input.slice() : input.map((x) => scaleByPow2(x, -exponent))
  const v = new Float64Array(Math.max(n, 3))
  const dots = new Float64Array(n)
  // Hessenberg form. The reflection of step k acts on rows k + 1 on; its columns before k hold nothing that is read again.
  for (let k = 0; k < n - 2; k++) {
    const len = n - k - 1
    for (let i = 0; i < len; i++) v[i] = h[(k + 1 + i) * n + k] ?? 0
    if (!householder(v, len)) continue
    reflectRows(h, n, v, len, k + 1, k, n - 1, dots)
    reflectCols(h, n, v, len, k + 1, 0, n - 1)
  }
  for (let i = 2; i < n; i++) for (let j = 0; j < i - 1; j++) h[i * n + j] = 0
  // Francis double-shift QR, as `schurScaledKernel` runs it, with each step confined to the active block lo..hi.
  let hi = n - 1
  let iterations = 0
  while (hi > 0) {
    const lo = activeStart(h, n, hi)
    if (lo === hi) {
      hi -= 1
      iterations = 0
      continue
    }
    if (lo === hi - 1) {
      hi -= 2
      iterations = 0
      continue
    }
    iterations += 1
    if (iterations > 60 * n) throw new OmaiError('convergence', 'schur: QR iteration did not converge')
    francisStep(h, n, lo, hi, iterations, v, dots)
  }
  const { re, im } = schurEigenvalues(h, n)
  if (exponent === 0) return { re, im }
  return { re: re.map((x) => scaleByPow2(x, exponent)), im: im.map((x) => scaleByPow2(x, exponent)) }
}

/** One Francis double-shift QR step on the active block lo..hi (see `francisStep` of `_schur.ts`, whose arithmetic this is). */
function francisStep(
  h: Float64Array,
  n: number,
  lo: number,
  hi: number,
  iterations: number,
  v: Float64Array,
  dots: Float64Array,
): void {
  const at = (i: number, j: number): number => h[i * n + j] ?? 0
  let [x, y, w] = shiftColumn(h, n, lo, hi, iterations)
  for (let k = lo; k <= hi - 2; k++) {
    v[0] = x
    v[1] = y
    v[2] = w
    if (householder(v, 3)) {
      reflectRows(h, n, v, 3, k, Math.max(lo, k - 1), hi, dots)
      reflectCols(h, n, v, 3, k, lo, Math.min(k + 3, hi))
    }
    x = at(k + 1, k)
    y = at(k + 2, k)
    if (k < hi - 2) w = at(k + 3, k)
  }
  v[0] = x
  v[1] = y
  if (householder(v, 2)) {
    reflectRows(h, n, v, 2, hi - 1, hi - 2, hi, dots)
    reflectCols(h, n, v, 2, hi - 1, lo, hi)
  }
  for (let i = lo + 2; i <= hi; i++) for (let j = lo; j < i - 1; j++) h[i * n + j] = 0
}

/**
 * The singular values of a tall or square matrix (rows >= cols), descending, by Golub-Kahan bidiagonalisation without the
 * accumulation of the Householder vectors and implicit-shift QR on the bidiagonal without rotating vectors (the Numerical Recipes
 * svdcmp of `_kernels.ts` with its vector work removed; the loops run along the rows). Absolute accuracy eps |A|, as LAPACK's
 * gesvd: a singular value far below the largest has no relative accuracy (the Jacobi route keeps it). A rotation whose length is
 * subnormal is divided by, not multiplied by its reciprocal (the reciprocal of a subnormal overflows, and zero times it is NaN).
 */
function golubKahanValues(input: Float64Array, m: number, n: number): Float64Array {
  const a = input.slice()
  const w = new Float64Array(n)
  const rv1 = new Float64Array(n)
  const t = new Float64Array(n)
  const sign = (x: number, y: number): number => (y >= 0 ? Math.abs(x) : -Math.abs(x))
  let g = 0
  let scale = 0
  let anorm = 0
  for (let i = 0; i < n; i++) {
    const l = i + 1
    rv1[i] = scale * g
    g = 0
    let s = 0
    scale = 0
    if (i < m) {
      for (let k = i; k < m; k++) scale += Math.abs(a[k * n + i] ?? 0)
      if (scale !== 0) {
        for (let k = i; k < m; k++) {
          const x = (a[k * n + i] ?? 0) / scale
          a[k * n + i] = x
          s += x ** 2
        }
        const f = a[i * n + i] ?? 0
        g = -sign(Math.sqrt(s), f)
        const h = f * g - s
        a[i * n + i] = f - g
        // t_j = sum over k of A(k, i) A(k, j) in the order of k, then A(k, j) += (t_j / h) A(k, i): row by row.
        t.fill(0, l, n)
        for (let k = i; k < m; k++) {
          const aki = a[k * n + i] ?? 0
          const row = k * n
          for (let j = l; j < n; j++) t[j] = (t[j] ?? 0) + aki * (a[row + j] ?? 0)
        }
        for (let j = l; j < n; j++) t[j] = (t[j] ?? 0) / h
        for (let k = i; k < m; k++) {
          const aki = a[k * n + i] ?? 0
          const row = k * n
          for (let j = l; j < n; j++) a[row + j] = (a[row + j] ?? 0) + (t[j] ?? 0) * aki
        }
      }
    }
    w[i] = scale * g
    g = 0
    s = 0
    scale = 0
    if (i < m && i !== n - 1) {
      const ri = i * n
      for (let k = l; k < n; k++) scale += Math.abs(a[ri + k] ?? 0)
      if (scale !== 0) {
        for (let k = l; k < n; k++) {
          const x = (a[ri + k] ?? 0) / scale
          a[ri + k] = x
          s += x ** 2
        }
        const f = a[ri + l] ?? 0
        g = -sign(Math.sqrt(s), f)
        const h = f * g - s
        a[ri + l] = f - g
        for (let k = l; k < n; k++) rv1[k] = (a[ri + k] ?? 0) / h
        for (let j = l; j < m; j++) {
          const rj = j * n
          let tj = 0
          for (let k = l; k < n; k++) tj += (a[rj + k] ?? 0) * (a[ri + k] ?? 0)
          for (let k = l; k < n; k++) a[rj + k] = (a[rj + k] ?? 0) + tj * (rv1[k] ?? 0)
        }
      }
    }
    anorm = Math.max(anorm, Math.abs(w[i] ?? 0) + Math.abs(rv1[i] ?? 0))
  }
  // Diagonalise the bidiagonal (w, rv1) by implicit-shift QR; the rotations of the vectors are not applied.
  for (let k = n - 1; k >= 0; k--) {
    for (let its = 1; its <= 75; its++) {
      let flag = true
      let l = k
      for (; l >= 0; l--) {
        if (Math.abs(rv1[l] ?? 0) + anorm === anorm) {
          flag = false
          break
        }
        if (Math.abs(w[l - 1] ?? 0) + anorm === anorm) break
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
        }
      }
      let z = w[k] ?? 0
      if (l === k) {
        if (z < 0) w[k] = -z
        break
      }
      if (its === 75) throw new OmaiError('convergence', 'svd: Golub-Kahan iteration did not converge')
      let x = w[l] ?? 0
      const nm = k - 1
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
        z = Math.hypot(f, h)
        w[j] = z
        // A subnormal z has an infinite reciprocal (0 * Infinity is NaN): divide, which is exact in the same sense.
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
      }
      rv1[l] = 0
      rv1[k] = f
      w[k] = x
    }
  }
  return w.sort().reverse()
}

/**
 * The singular values of an m x n matrix, descending (k = min(m, n) of them): by one-sided Jacobi, the bits of the `s` of
 * `svdKernel` (the same rotations of the same columns, without the accumulation of V and the work on U that follows), or by
 * Golub-Kahan without vectors. A matrix at least {@link TALL_RATIO} times as tall as wide (or the reverse) is reduced to the
 * triangle of its QR factorisation first, as the full route does; the factorisation here does not form Q.
 */
export function svdValuesKernel(
  input: Float64Array,
  m: number,
  n: number,
  method: 'jacobi' | 'golub-kahan' = 'jacobi',
): Float64Array {
  const k = Math.min(m, n)
  if (k === 0) return new Float64Array(0)
  const e = scaleExponent(input)
  const a = e === 0 ? input : input.map((x) => scaleByPow2(x, -e))
  // The singular values of A are those of A^T: the tall matrix, rows x k.
  const rows = Math.max(m, n)
  const tall = m >= n ? a : transposed(a, m, n)
  const reduce = k >= 2 && rows >= TALL_RATIO * k
  const s = method === 'jacobi' ? jacobiValues(tall, rows, k, reduce) : golubKahanOf(tall, rows, k, reduce)
  return e === 0 ? s : s.map((x) => scaleByPow2(x, e))
}

/** The singular values of the tall matrix (rows x cols) by Jacobi, from its triangle R when `reduce` is set. */
function jacobiValues(tall: Float64Array, rows: number, cols: number, reduce: boolean): Float64Array {
  const len = reduce ? cols : rows
  const w = transposed(reduce ? qrKernel(tall, rows, cols, false).r : tall, len, cols)
  jacobiColumns(w, cols, len)
  const norms = new Float64Array(cols)
  for (let c = 0; c < cols; c++) {
    let s = 0
    for (let i = 0; i < len; i++) s += (w[c * len + i] ?? 0) ** 2
    norms[c] = Math.sqrt(s)
  }
  return norms.sort().reverse()
}

/** The singular values of the tall matrix (rows x cols) by Golub-Kahan, from its triangle R when `reduce` is set. */
function golubKahanOf(tall: Float64Array, rows: number, cols: number, reduce: boolean): Float64Array {
  return reduce ? golubKahanValues(qrKernel(tall, rows, cols, false).r, cols, cols) : golubKahanValues(tall, rows, cols)
}
