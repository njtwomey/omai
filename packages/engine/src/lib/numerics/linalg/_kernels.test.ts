// The dense kernels: triangular solves (by columns below four right-hand sides, by rows from four), the LU solve, Householder QR and the
// tridiagonal-QL eigendecomposition read row-major storage along its rows, with every sum taken in the order the textbook column
// loops take it. Each is checked by what it must satisfy (the solution of a system leaves a small residual, Q is orthonormal and Q R
// is the matrix, the eigenpairs satisfy A v = w v), on both sides of the switch from columns to rows, and for the overflow errors.

import { describe, expect, it } from 'vitest'
import {
  choleskyKernel,
  eighQlKernel,
  luInverseKernel,
  luKernel,
  qrKernel,
  scaleExponent,
  solveKernel,
  type TriangularOptions,
  triangularKernel,
} from './_kernels.ts'

/** A rows x cols matrix of fixed entries in [-0.5, 0.5) from an integer hash (exact on every platform). */
function matrix(rows: number, cols: number, seed: number): Float64Array {
  const a = new Float64Array(rows * cols)
  for (let i = 0; i < a.length; i++) a[i] = (Math.imul(i + 7919 * seed, 2654435761) >>> 0) / 2 ** 32 - 0.5
  return a
}

/** The product of a (m x p) and b (p x q), row-major. */
function product(a: ArrayLike<number>, b: ArrayLike<number>, m: number, p: number, q: number): Float64Array {
  const out = new Float64Array(m * q)
  for (let i = 0; i < m; i++)
    for (let l = 0; l < p; l++)
      for (let j = 0; j < q; j++) out[i * q + j] = (out[i * q + j] ?? 0) + (a[i * p + l] ?? 0) * (b[l * q + j] ?? 0)
  return out
}

/** The transpose of a (m x n), row-major. */
function transposed(a: ArrayLike<number>, m: number, n: number): Float64Array {
  const out = new Float64Array(m * n)
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out[j * m + i] = a[i * n + j] ?? 0
  return out
}

/** The largest absolute entry of a - b. */
function gap(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let worst = 0
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs((a[i] ?? 0) - (b[i] ?? 0)))
  return worst
}

const identity = (n: number): Float64Array =>
  Float64Array.from({ length: n * n }, (_, i) => (i % (n + 1) === 0 ? 1 : 0))
const symmetric = (n: number, seed: number): Float64Array => {
  const m = matrix(n, n, seed)
  const t = transposed(m, n, n)
  return m.map((x, i) => 0.5 * (x + (t[i] ?? 0)))
}

const options: TriangularOptions[] = [true, false].flatMap((lower) =>
  [true, false].flatMap((transpose) => [true, false].map((unitDiagonal) => ({ lower, transpose, unitDiagonal }))),
)

/** The matrix op(T) a triangular solve works with: the chosen triangle, the diagonal taken as 1 if asked, transposed if asked. */
function effective(t: Float64Array, n: number, o: TriangularOptions): Float64Array {
  const m = new Float64Array(n * n)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      if (i === j) m[i * n + j] = o.unitDiagonal ? 1 : (t[i * n + j] ?? 0)
      else if (o.lower ? j < i : j > i) m[i * n + j] = t[i * n + j] ?? 0
    }
  return o.transpose ? transposed(m, n, n) : m
}

describe('dense kernels', () => {
  it.each([1, 3, 4, 9])(
    'triangular solves, every triangle, transpose and diagonal, against %i right-hand sides, leave no residual',
    (k) => {
      const n = 12
      const t = matrix(n, n, 1)
      for (let i = 0; i < n; i++) t[i * (n + 1)] = 1 + (t[i * (n + 1)] ?? 0)
      const b = matrix(n, k, 2)
      for (const o of options) {
        const x = triangularKernel(t, b, n, k, o)
        expect(gap(product(effective(t, n, o), x, n, n, k), b), JSON.stringify(o)).toBeLessThan(1e-12)
      }
    },
  )

  it('an overflow names the row the column loop meets first', () => {
    // Column 0 overflows at row 4 and column 1 at row 2: a solve by rows meets column 1 first, the error names row 4.
    const n = 6
    const k = 5
    const t = new Float64Array(n * n)
    for (let i = 0; i < n; i++) t[i * (n + 1)] = i === 2 || i === 4 ? 1e-300 : 1
    const b = new Float64Array(n * k)
    b[4 * k] = 1e10
    b[2 * k + 1] = 1e10
    const o = { lower: true, transpose: false, unitDiagonal: false }
    expect(() => triangularKernel(t, b, n, k, o)).toThrow(/row 4\)$/)
    // A non-finite right-hand side is no error: the infinities and NaNs are the answer.
    b[0] = Number.POSITIVE_INFINITY
    const x = triangularKernel(t, b, n, k, o)
    expect(x[0]).toBe(Number.POSITIVE_INFINITY)
  })

  it.each([1, 6])(
    'LU solves of a matrix that needs pivoting, against %i right-hand sides, leave a small residual',
    (k) => {
      // Entries in [-0.5, 0.5) plus 3 on a cyclic shift: the diagonal is small, so the pivots must move, and the matrix is well conditioned.
      const a = matrix(10, 10, 3)
      for (let i = 0; i < 10; i++) a[i * 10 + ((i + 1) % 10)] = (a[i * 10 + ((i + 1) % 10)] ?? 0) + 3
      const b = matrix(10, k, 4)
      const x = solveKernel(a, b, 10, k)
      expect(gap(product(a, x, 10, 10, k), b)).toBeLessThan(1e-12)
    },
  )

  it.each([
    [9, 6],
    [6, 9],
    [12, 12],
  ])('Householder QR of a %i x %i matrix: Q has orthonormal columns, R is upper and Q R is the matrix', (m, n) => {
    const a = matrix(m, n, m + n)
    const { q, r } = qrKernel(a, m, n)
    const k = Math.min(m, n)
    expect(gap(product(transposed(q, m, k), q, k, m, k), identity(k))).toBeLessThan(1e-13)
    expect(gap(product(q, r, m, k, n), a)).toBeLessThan(1e-13)
    for (let i = 1; i < k; i++) for (let j = 0; j < i; j++) expect(Math.abs(r[i * n + j] ?? 0)).toBeLessThan(1e-14)
  })

  it('QR of a matrix whose first column is already zero below the diagonal is still a factorisation', () => {
    const a = matrix(7, 4, 5)
    for (let i = 1; i < 7; i++) a[i * 4] = 0
    const { q, r } = qrKernel(a, 7, 4)
    expect(gap(product(q, r, 7, 4, 4), a)).toBeLessThan(1e-13)
    expect(gap(product(transposed(q, 7, 4), q, 4, 7, 4), identity(4))).toBeLessThan(1e-13)
  })

  it.each([1, 2, 3, 10, 24])(
    'the symmetric eigendecomposition of order %i has orthonormal eigenvectors and A v = w v, w rising',
    (n) => {
      const s = symmetric(n, n)
      const { w, v } = eighQlKernel(s, n)
      expect(gap(product(transposed(v, n, n), v, n, n, n), identity(n))).toBeLessThan(1e-12)
      expect(gap(product(s, v, n, n, n), product(v, diagonal(w, n), n, n, n))).toBeLessThan(1e-12)
      for (let i = 1; i < n; i++) expect(w[i] ?? 0).toBeGreaterThanOrEqual(w[i - 1] ?? 0)
    },
  )

  it('a repeated eigenvalue (2 I + 1 1^T: eight twos and one eleven) keeps its eigenvectors orthonormal', () => {
    const n = 9
    const repeated = new Float64Array(n * n).fill(1)
    for (let i = 0; i < n; i++) repeated[i * (n + 1)] = 3
    const { w, v } = eighQlKernel(repeated, n)
    expect(
      gap(
        w,
        Float64Array.from({ length: n }, (_, i) => (i < 8 ? 2 : 11)),
      ),
    ).toBeLessThan(1e-12)
    expect(gap(product(transposed(v, n, n), v, n, n, n), identity(n))).toBeLessThan(1e-12)
  })

  it('a matrix far from unit scale has the eigenvalues of the unit matrix times the scale', () => {
    const n = 9
    const unit = symmetric(n, 11)
    const huge = unit.map((x) => x * 1e200)
    const small = eighQlKernel(unit, n)
    const big = eighQlKernel(huge, n)
    for (let i = 0; i < n; i++) expect(Math.abs((big.w[i] ?? 0) / 1e200 - (small.w[i] ?? 0))).toBeLessThan(1e-12)
    expect(gap(product(transposed(big.v, n, n), big.v, n, n, n), identity(n))).toBeLessThan(1e-12)
  })
})

/** The diagonal matrix of w. */
function diagonal(w: ArrayLike<number>, n: number): Float64Array {
  const d = new Float64Array(n * n)
  for (let i = 0; i < n; i++) d[i * n + i] = w[i] ?? 0
  return d
}

describe('the Cholesky kernel reads the symmetric part entry by entry (numerics efficiency review, NE-11)', () => {
  /** M M^T + n I scaled, with a rounding-level asymmetry in entry (1, 2) that the symmetric part averages away. */
  function spd(n: number, seed: number, scale: number): Float64Array {
    const g = matrix(n, n, seed)
    const a = new Float64Array(n * n)
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        let s = i === j ? n : 0
        for (let k = 0; k < n; k++) s += (g[i * n + k] ?? 0) * (g[j * n + k] ?? 0)
        a[i * n + j] = s * scale
      }
    if (n > 2) a[n + 2] = (a[n + 2] ?? 0) * (1 + 2 ** -40)
    return a
  }

  // The factor L is lower with a positive diagonal, and L L^T is the symmetric part of the matrix, at every scale (the largest and the
  // smallest are far outside the ordinary band, where the kernel scales by an exact power of two); naming the exponent changes nothing.
  it.each([
    [3, 1, 1],
    [8, 2, 1],
    [20, 3, 1],
    [6, 4, 1e200],
    [6, 5, 1e-200],
    [5, 6, 2 ** -1060],
  ])(
    'n = %i (seed %i, scale %d): L L^T is the symmetric part, with or without the exponent given',
    (n, seed, scale) => {
      const a = spd(n, seed, scale)
      const l = choleskyKernel(a, n)
      expect(choleskyKernel(a, n, scaleExponent(a))).toEqual(l)
      for (let i = 0; i < n; i++) {
        expect(l[i * n + i] ?? 0).toBeGreaterThan(0)
        for (let j = i + 1; j < n; j++) expect(l[i * n + j] ?? 0).toBe(0)
      }
      if (scale > 1e-300) {
        const llt = product(l, transposed(l, n, n), n, n, n)
        const at = transposed(a, n, n)
        for (let i = 0; i < n * n; i++)
          expect(Math.abs((llt[i] ?? 0) - 0.5 * ((a[i] ?? 0) + (at[i] ?? 0))) / scale).toBeLessThan(1e-13)
      }
    },
  )

  it('scaleExponent gives the exponent of the largest magnitude, and 0 for ordinary scale or a non-finite entry', () => {
    const cases: [number[], number][] = [
      [[], 0],
      [[-0], 0],
      [[0, -0], 0],
      [[-5, 3], 0],
      [[-1e200, 1], 664],
      [[3e-320, -1e-310], -1030],
      [[Number.NaN, 1e200], 0],
      [[Number.NEGATIVE_INFINITY, 1e200], 0],
      [[1, -1e101], 335],
      [[1e-101, -1e-102], -336],
      [[2 ** 100, -(2 ** 100)], 0],
      [[2 ** 101], 101],
    ]
    for (const [entries, exponent] of cases) {
      expect(scaleExponent(entries)).toBe(exponent)
      expect(scaleExponent(Float64Array.from(entries))).toBe(exponent)
    }
  })
})

describe('triangularKernel with several systems side by side (numerics efficiency review, NE-4)', () => {
  // Two systems of one column each against diag(1, 1e-300, 1): the second overflows from finite inputs.
  const t = new Float64Array([1, 0, 0, 0, 1e-300, 0, 0, 0, 1])
  const o: TriangularOptions = { lower: true, transpose: false, unitDiagonal: false }
  const b = new Float64Array([Number.NaN, 0, 0, 1e10, 0, 0])

  it('judges an overflow by the inputs of its own system', () => {
    expect(() => triangularKernel(t, b, 3, 2, o, 1)).toThrow(/overflows the double range/)
    // As one system of two columns, the NaN is among the inputs, so the overflow is the answer.
    expect(Array.from(triangularKernel(t, b, 3, 2, o))[3]).toBe(Number.POSITIVE_INFINITY)
  })

  it('takes the row order from four columns and gives each column the bits it gets alone', () => {
    const rhs = matrix(5, 6, 9)
    const tri = matrix(5, 5, 10).map((v, i) => (i % 6 === 0 ? 2 + v : v))
    const all = triangularKernel(tri, rhs, 5, 6, o, 2)
    for (let s = 0; s < 3; s++) {
      const own = new Float64Array(10)
      for (let i = 0; i < 5; i++) own.set(rhs.subarray(i * 6 + 2 * s, i * 6 + 2 * s + 2), 2 * i)
      const alone = triangularKernel(tri, own, 5, 2, o)
      for (let i = 0; i < 5; i++)
        for (let q = 0; q < 2; q++) expect(Object.is(all[i * 6 + 2 * s + q], alone[2 * i + q])).toBe(true)
    }
  })
})

/** An n x n matrix of pseudo-random entries in [-0.5, 0.5) (mulberry32: the entries of `matrix` form arithmetic progressions, which are of low rank). */
function mixed(n: number, seed: number): Float64Array {
  const a = new Float64Array(n * n)
  let s = seed >>> 0
  for (let i = 0; i < a.length; i++) {
    s = (s + 0x6d2b79f5) >>> 0
    let t = Math.imul(s ^ (s >>> 15), s | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    a[i] = ((t ^ (t >>> 14)) >>> 0) / 2 ** 32 - 0.5
  }
  return a
}

describe('luInverseKernel: the inverse from the packed LU factors, as getri (numerics efficiency review, NE-5)', () => {
  const inverseOf = (a: Float64Array, n: number): Float64Array => {
    const { lu, piv } = luKernel(a, n)
    return luInverseKernel(lu, piv, n)
  }

  it('is numpy.linalg.inv of [[4, 7], [2, 6]] (rows that need the pivot swapped)', () => {
    // numpy.linalg.inv([[2, 6], [4, 7]]): the first column's larger entry is in the second row.
    const x = inverseOf(new Float64Array([2, 6, 4, 7]), 2)
    const expected = [-0.7, 0.6, 0.4, -0.2]
    for (const [i, v] of expected.entries()) expect(x[i]).toBeCloseTo(v, 15)
  })

  it('leaves A X = I to rounding for matrices that need pivoting, sizes 1 to 33', () => {
    for (const n of [1, 2, 3, 4, 5, 8, 17, 33]) {
      const a = mixed(n, 100 + n)
      const x = inverseOf(a, n)
      let worst = 0
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
          let s = 0
          for (let k = 0; k < n; k++) s += (a[i * n + k] ?? 0) * (x[k * n + j] ?? 0)
          worst = Math.max(worst, Math.abs(s - (i === j ? 1 : 0)))
        }
      // The residual of an inverse from a backward-stable factorisation is about cond(A) eps; these matrices are mild.
      expect(worst).toBeLessThan(1e-9)
    }
  })

  it('agrees with the solve against the identity to the conditioning of the matrix', () => {
    const n = 12
    const a = mixed(n, 5)
    for (let i = 0; i < n; i++) a[i * (n + 1)] = 3 + (a[i * (n + 1)] ?? 0)
    const eye = new Float64Array(n * n)
    for (let i = 0; i < n; i++) eye[i * (n + 1)] = 1
    const viaSolve = solveKernel(a, eye, n, n)
    const viaFactors = inverseOf(a, n)
    for (let i = 0; i < n * n; i++) expect(Math.abs((viaFactors[i] ?? 0) - (viaSolve[i] ?? 0))).toBeLessThan(1e-14)
  })

  it('reads the factors without writing them, and refuses a zero pivot like the solve', () => {
    const { lu, piv } = luKernel(new Float64Array([2, 6, 4, 7]), 2)
    const before = Array.from(lu)
    luInverseKernel(lu, piv, 2)
    expect(Array.from(lu)).toEqual(before)
    const singular = luKernel(new Float64Array([1, 2, 2, 4]), 2)
    expect(() => luInverseKernel(singular.lu, singular.piv, 2)).toThrow(/solve: matrix is singular/)
  })
})
