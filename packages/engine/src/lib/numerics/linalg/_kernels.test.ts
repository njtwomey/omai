// The dense kernels pinned bit for bit: triangular solves (by columns below four right-hand sides, by rows from four), the
// LU solve, Householder QR and the tridiagonal-QL eigendecomposition read row-major storage along its rows, with every sum
// taken in the order the textbook column loops take it. The pins were taken from the kernels before that change, so a
// reordering that moves a single bit, or the row named in an overflow error, fails here.

import { describe, expect, it } from 'vitest'
import { hashOf } from '../../../testing/pins.ts'
import { eighQlKernel, qrKernel, solveKernel, type TriangularOptions, triangularKernel } from './_kernels.ts'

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
