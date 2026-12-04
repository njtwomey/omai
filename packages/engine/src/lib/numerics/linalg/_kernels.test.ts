// The dense kernels pinned bit for bit: triangular solves (by columns below four right-hand sides, by rows from four), the
// LU solve, Householder QR and the tridiagonal-QL eigendecomposition read row-major storage along its rows, with every sum
// taken in the order the textbook column loops take it. The pins were taken from the kernels before that change, so a
// reordering that moves a single bit, or the row named in an overflow error, fails here.

import { describe, expect, it } from 'vitest'
import { hashOf } from '../../../testing/pins.ts'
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

/** The bits of some numbers as text (-0 and the non-finite numbers included), hashed. */
function bits(...parts: readonly ArrayLike<number>[]): string {
  return hashOf(parts.map((p) => Array.from(p, (x) => (Object.is(x, -0) ? '-0' : String(x))).join(',')).join(';'))
}

const options: TriangularOptions[] = [true, false].flatMap((lower) =>
  [true, false].flatMap((transpose) => [true, false].map((unitDiagonal) => ({ lower, transpose, unitDiagonal }))),
)

/** Every triangular solve of a 12 x 12 matrix (diagonal away from zero) against k right-hand sides, hashed together. */
function triangularPin(k: number): string {
  const n = 12
  const t = matrix(n, n, 1)
  for (let i = 0; i < n; i++) t[i * (n + 1)] = 1 + (t[i * (n + 1)] ?? 0)
  const b = matrix(n, k, 2)
  return bits(...options.map((o) => triangularKernel(t, b, n, k, o)))
}

describe('dense kernels are pinned bit for bit', () => {
  it('triangular solves by columns and by rows', () => {
    expect(triangularPin(1)).toBe('fcd72d62c07a2316')
    expect(triangularPin(3)).toBe('45c13a87445b1311')
    expect(triangularPin(4)).toBe('fa42135961463501')
    expect(triangularPin(9)).toBe('ccd35ab746e2c365')
  })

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
    expect(bits(triangularKernel(t, b, n, k, o))).toBe('f50a8abf8730d8bd')
  })

  it('LU solves', () => {
    expect(bits(solveKernel(matrix(10, 10, 3), matrix(10, 1, 4), 10, 1))).toBe('5411a3f7020083c9')
    expect(bits(solveKernel(matrix(10, 10, 3), matrix(10, 6, 4), 10, 6))).toBe('89bf68cfdff353f5')
  })

  it('Householder QR of tall, wide and square matrices', () => {
    for (const [m, n, pin] of [
      [9, 6, '93c357552bc7b4b9'],
      [6, 9, 'aa2b575ffe05b601'],
      [12, 12, '7fa93a8119df71b5'],
    ] as const) {
      const { q, r } = qrKernel(matrix(m, n, m + n), m, n)
      expect(bits(q, r)).toBe(pin)
    }
    // A column already zero below the diagonal is not reflected.
    const a = matrix(7, 4, 5)
    for (let i = 1; i < 7; i++) a[i * 4] = 0
    const { q, r } = qrKernel(a, 7, 4)
    expect(bits(q, r)).toBe('3ae8138ff90a81ab')
  })

  it('symmetric eigendecompositions by tridiagonal QL', () => {
    for (const [n, pin] of [
      [1, 'f6653c413ee4446f'],
      [2, 'cc334bfdc7a48865'],
      [3, '87e4e6129b75f350'],
      [10, 'aa53a6aca489299a'],
      [24, '7ae6ee9d48675619'],
    ] as const) {
      const { w, v } = eighQlKernel(matrix(n, n, n), n)
      expect(bits(w, v)).toBe(pin)
    }
    // A repeated eigenvalue (2 I + 1 1^T) and a matrix far from unit scale.
    const n = 9
    const repeated = new Float64Array(n * n).fill(1)
    for (let i = 0; i < n; i++) repeated[i * (n + 1)] = 3
    const r = eighQlKernel(repeated, n)
    expect(bits(r.w, r.v)).toBe('7d2fd91b78e70601')
    const huge = matrix(n, n, 11).map((x) => x * 1e200)
    const h = eighQlKernel(huge, n)
    expect(bits(h.w, h.v)).toBe('fcbc618fb7c3b9db')
  })
})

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

  // Pins taken from the kernel that factored a symmetrised copy of the whole matrix and measured its scale itself.
  it.each([
    [3, 1, 1, '391812635eb449af'],
    [8, 2, 1, '617cdd2edb3a4bdc'],
    [20, 3, 1, 'bec0daca418a4c16'],
    [6, 4, 1e200, '42d646c3ec8e48d1'],
    [6, 5, 1e-200, '64a835a518121d01'],
    [5, 6, 2 ** -1060, '740724d005e10210'],
  ])(
    'n = %i (seed %i, scale %d) has the bits of the symmetrised copy, with or without the exponent given',
    (n, seed, scale, pin) => {
      const a = spd(n, seed, scale)
      expect(bits(choleskyKernel(a, n))).toBe(pin)
      expect(bits(choleskyKernel(a, n, scaleExponent(a)))).toBe(pin)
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
