import { describe, expect, it } from 'vitest'
import { dasum, daxpy, ddot, dgemm, dgemv, dlascl2, idamax } from './blas.ts'
import { dgeqrf, dgesv, dgesvd, dpotrf, dpotrs, dsyev, dtrsv } from './lapack.ts'

const A = [4, 1, 0.5, 1, 3, -0.5, 0.5, -0.5, 2]

describe('number-array LAPACK routines', () => {
  it('dpotrf factors SPD matrices and reports the failing minor', () => {
    const { factor, info } = dpotrf(A, 3)
    expect(info).toBe(0)
    // U^T U = A
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        let s = 0
        for (let k = 0; k < 3; k++) s += (factor[k * 3 + i] ?? 0) * (factor[k * 3 + j] ?? 0)
        expect(s).toBeCloseTo(A[i * 3 + j] ?? 0, 13)
      }
    expect(dpotrf([1, 0, 0, 0, -1, 0, 0, 0, 1], 3).info).toBe(2)
    expect(dpotrf([0, 0, 0, 1], 2).info).toBe(1)
  })
  it('dpotrs, dgesv and dtrsv solve their systems', () => {
    const b = [1, -2, 0.5]
    const x1 = dpotrs(dpotrf(A, 3).factor, b, 3)
    const x2 = dgesv(A, b, 3)
    const back = dgemv(A, 3, 3, x1)
    for (let i = 0; i < 3; i++) {
      expect(back[i]).toBeCloseTo(b[i] ?? 0, 13)
      expect(x2[i]).toBeCloseTo(x1[i] ?? 0, 13)
    }
    expect(Array.from(dtrsv([2, 0, 1, 4], [2, 6], 2, { lower: true }))).toEqual([1, 1.25])
    expect(Array.from(dtrsv([2, 1, 0, 4], [2, 6], 2, { transpose: true }))).toEqual([1, 1.25])
    expect(() => dgesv([1, 2, 2, 4], [1, 1], 2)).toThrow()
  })
  it('dpotrs with several right-hand sides gives each column what a call with that column alone gives, bit for bit', () => {
    // A symmetric positive definite matrix of order 7 from a deterministic generator, and right-hand sides of every
    // width that takes the column loop (1 to 3) and the row loop (4 and up) of the triangular kernel.
    const n = 7
    let state = 7
    const next = (): number => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0
      return state / 4294967296 - 0.5
    }
    const m = Array.from({ length: n * n }, next)
    const spd = dgemm(m, m, n, n, n, { transposeA: true }).map((v, i) => v + (i % (n + 1) === 0 ? 1 : 0))
    const { factor, info } = dpotrf(spd, n)
    expect(info).toBe(0)
    for (const nrhs of [1, 2, 3, 4, 5, 9]) {
      const b = Array.from({ length: n * nrhs }, next)
      const x = dpotrs(factor, b, n, nrhs)
      expect(x.length).toBe(n * nrhs)
      for (let c = 0; c < nrhs; c++) {
        const column = Array.from({ length: n }, (_, i) => b[i * nrhs + c] ?? 0)
        const alone = dpotrs(factor, column, n)
        expect(Array.from({ length: n }, (_, i) => x[i * nrhs + c])).toEqual(Array.from(alone))
      }
      // And the system is solved: the same answer as the LU route to rounding.
      const lu = dgesv(spd, b, n, nrhs)
      for (let i = 0; i < n * nrhs; i++) expect(x[i]).toBeCloseTo(lu[i] ?? 0, 10)
    }
  })
  it('dpotrs treats the right-hand sides as independent systems: a NaN in one does not hide an overflow in another', () => {
    // U = diag(1, 1e-300): the second right-hand side [1, 1e10] overflows, whatever the first column holds.
    const factor = [1, 0, 0, 1e-300]
    expect(() => dpotrs(factor, [Number.NaN, 1, 0, 1e10], 2, 2)).toThrow(/overflows/)
    expect(() => dpotrs(factor, [1, 1, 0, 1e10], 2, 2)).toThrow(/overflows/)
    // A NaN input is the answer for its own column only.
    const x = dpotrs([2, 1, 0, 1], [Number.NaN, 4, 2, 2], 2, 2)
    expect(Number.isNaN(x[0] ?? 0)).toBe(true)
    expect(x[1]).toBe(Array.from(dpotrs([2, 1, 0, 1], [4, 2], 2))[0])
    expect(() => dpotrs([2, 1, 0, 0], [1, 1, 1, 1], 2, 2)).toThrow()
  })
  it('dsyev, dgeqrf and dgesvd decompose', () => {
    const { w, v } = dsyev(A, 3)
    expect((w[0] ?? 0) <= (w[1] ?? 0) && (w[1] ?? 0) <= (w[2] ?? 0)).toBe(true)
    for (let k = 0; k < 3; k++) {
      const col = [0, 1, 2].map((i) => v[i * 3 + k] ?? 0)
      const av = dgemv(A, 3, 3, col)
      for (let i = 0; i < 3; i++) expect(av[i]).toBeCloseTo((w[k] ?? 0) * (col[i] ?? 0), 12)
    }
    const { q, r } = dgeqrf([1, 2, 3, 4, 5, 6], 3, 2)
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 2; j++) {
        const qr = (q[i * 2] ?? 0) * (r[j] ?? 0) + (q[i * 2 + 1] ?? 0) * (r[2 + j] ?? 0)
        expect(qr).toBeCloseTo(i * 2 + j + 1, 12)
      }
    const { s } = dgesvd([3, 0, 0, 4], 2, 2)
    expect(Array.from(s)).toEqual([4, 3])
  })
  it('idamax and dasum', () => {
    expect(idamax([])).toBe(-1)
    expect(idamax([1, -5, 5])).toBe(1)
    expect(dasum([1, -2, 3])).toBe(6)
    expect(ddot([1, 2], [3, 4])).toBe(11)
  })
  it('daxpy into a new array or in place, and dlascl2 scales by a diagonal', () => {
    const y = [1, 2, 3]
    const fresh = daxpy(0.5, [2, 4, -6], y)
    expect(Array.from(fresh)).toEqual([2, 4, 0])
    expect(y).toEqual([1, 2, 3])
    expect(daxpy(2, [1, 1, 1], fresh, fresh)).toBe(fresh)
    expect(Array.from(fresh)).toEqual([4, 6, 2])
    expect(Array.from(dlascl2([2, 0.5, -1], [3, 4, 5]))).toEqual([6, 2, -5])
  })
  it('dgemv and dlascl2 write into a given array and ignore what it held', () => {
    const a = [1, 2, 3, 4, 5, 6] // 2 x 3
    const stale = new Float64Array(3).fill(7)
    const t = dgemv(a, 2, 3, [1, -1], true, stale)
    expect(t).toBe(stale)
    expect(Array.from(t)).toEqual([-3, -3, -3])
    expect(Array.from(dgemv(a, 2, 3, [1, -1], true))).toEqual(Array.from(t))
    const stale2 = new Float64Array(2).fill(7)
    const v = dgemv(a, 2, 3, [1, 0, 2], false, stale2)
    expect(v).toBe(stale2)
    expect(Array.from(v)).toEqual([7, 16])
    expect(Array.from(dgemv(a, 2, 3, [1, 0, 2]))).toEqual([7, 16])
    const x = Float64Array.of(3, 4, 5)
    expect(dlascl2([2, 0.5, -1], x, x)).toBe(x)
    expect(Array.from(x)).toEqual([6, 2, -5])
  })
  it('dgemm multiplies with either factor transposed', () => {
    const a = [1, 2, 3, 4, 5, 6] // 2 x 3
    const b = [1, 0, 2, 1, 0, 3] // 3 x 2
    expect(Array.from(dgemm(a, b, 2, 3, 2))).toEqual([5, 11, 14, 23])
    // A^T A (3 x 3) and A A^T (2 x 2).
    expect(Array.from(dgemm(a, a, 3, 2, 3, { transposeA: true }))).toEqual([17, 22, 27, 22, 29, 36, 27, 36, 45])
    expect(Array.from(dgemm(a, a, 2, 3, 2, { transposeB: true }))).toEqual([14, 32, 32, 77])
    for (let i = 0; i < 2; i++) expect(dgemm(a, b, 2, 3, 2)[i * 2]).toBe(dgemv(a, 2, 3, [1, 2, 0])[i])
  })
})
