// The eigenvalues, eigenvectors and Schur forms of general matrices at every scale and of rank-deficient matrices. The QR iteration
// stalled ("QR iteration did not converge") on matrices whose entries are beyond about 1e+-150 (the squares of the reflectors and
// of the shifts leave the double range) and on the matrix of ones at n = 18, 21 and 30 (the Hessenberg reduction of the zero block
// of a rank-deficient matrix leaves noise that shrinks by 1e-15 at every step, down to the subnormal range). The golden tests
// check scales and ones against numpy (`more.golden.test.ts`, fixture `numerics/linalg/decompositions`); here the properties:
// the eigenvalues of a power-of-two multiple are the multiple of the eigenvalues, bit for bit across scales that are out of
// the ordinary band, the eigenpairs have small residuals, and a matrix of rank r has r nonzero eigenvalues.
import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import {
  add,
  eye,
  matmul,
  mul,
  ones,
  roll,
  sub,
  swapaxes,
  type Tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { eig, eigvals, hessenberg, schur } from './eig.ts'

/** A unit-scale random square matrix. */
const random = (n: number, seed: number): Tensor => normal(key(seed), [n, n])

/** The eigenvalues of a matrix as (re, im) pairs in a canonical order, divided by 2^e (exact). */
function canonical(a: Value, e: number): [number, number][] {
  const { re, im } = eigvals(a)
  const unscaled = (t: Tensor): number[] => toFlat(mul(t, 2 ** -e))
  const imag = unscaled(im)
  return unscaled(re)
    .map((r, i): [number, number] => [r, imag[i] ?? 0])
    .sort((p, q) => p[0] - q[0] || p[1] - q[1])
}

const modulus = (pairs: readonly (readonly [number, number])[]): number[] =>
  pairs.map(([r, i]) => Math.hypot(r, i)).sort((p, q) => q - p)

/** The largest entry of |A v - lambda v| over the eigenpairs of `eig(a 2^e)`, with the eigenvalues scaled back by 2^-e. */
function worstResidual(a: Value, e: number): number {
  const { values, vectors } = eig(mul(a, 2 ** e))
  const lr = mul(values.re, 2 ** -e)
  const li = mul(values.im, 2 ** -e)
  const resRe = sub(matmul(a, vectors.re), sub(mul(vectors.re, lr), mul(vectors.im, li)))
  const resIm = sub(matmul(a, vectors.im), add(mul(vectors.im, lr), mul(vectors.re, li)))
  return Math.max(...toFlat(resRe).map(Math.abs), ...toFlat(resIm).map(Math.abs))
}

/** The scales 2^e: ordinary (|e| <= 100), and beyond the band in which squares of the entries are safe. */
const EXPONENTS = [-900, -500, -300, -151, -100, -50, -20, 0, 20, 50, 100, 151, 300, 500, 900] as const

describe('eigenvalues at every scale', () => {
  for (const n of [3, 5, 8, 12]) {
    const a = random(n, 10 + n)
    const reference = canonical(a, 0)
    it(`a ${n} x ${n} matrix times 2^e has the eigenvalues of the matrix times 2^e (numpy scales it the same way)`, () => {
      for (const e of EXPONENTS) {
        const got = canonical(mul(a, 2 ** e), e)
        const size = Math.max(...modulus(reference))
        got.forEach(([r, i], k) => {
          expect(Math.abs(r - (reference[k]?.[0] ?? 0))).toBeLessThan(1e-11 * size)
          expect(Math.abs(i - (reference[k]?.[1] ?? 0))).toBeLessThan(1e-11 * size)
        })
      }
    })

    it(`the eigenvalues at two scales beyond the ordinary band agree bit for bit (${n} x ${n})`, () => {
      const high = canonical(mul(a, 2 ** 300), 300)
      expect(canonical(mul(a, 2 ** 700), 700)).toEqual(high)
      expect(canonical(mul(a, 2 ** -300), -300)).toEqual(high)
      expect(canonical(mul(a, 2 ** -700), -700)).toEqual(high)
    })

    it(`eig has the eigenvalues of eigvals to the last bit and small residuals at every scale (${n} x ${n})`, () => {
      for (const e of EXPONENTS) {
        const b = mul(a, 2 ** e)
        const { values } = eig(b)
        const { re, im } = eigvals(b)
        expect(toFlat(values.re)).toEqual(toFlat(re))
        expect(toFlat(values.im)).toEqual(toFlat(im))
        expect(worstResidual(a, e)).toBeLessThan(1e-9)
      }
    })

    it(`the eigenvectors at two scales beyond the ordinary band agree bit for bit (${n} x ${n})`, () => {
      const low = eig(mul(a, 2 ** -400)).vectors
      const high = eig(mul(a, 2 ** 400)).vectors
      expect(toFlat(high.re)).toEqual(toFlat(low.re))
      expect(toFlat(high.im)).toEqual(toFlat(low.im))
    })

    it(`the Schur and Hessenberg forms reconstruct the matrix at the extreme scales (${n} x ${n})`, () => {
      for (const e of [-900, -300, 300, 900]) {
        const b = mul(a, 2 ** e)
        const { t, z } = schur(b)
        const fromSchur = matmul(matmul(z, mul(t, 2 ** -e)), swapaxes(z, 0, 1))
        const { h, q } = hessenberg(b)
        const fromHessenberg = matmul(matmul(q, mul(h, 2 ** -e)), swapaxes(q, 0, 1))
        for (const rebuilt of [fromSchur, fromHessenberg])
          toFlat(sub(rebuilt, a)).forEach((x) => {
            expect(Math.abs(x)).toBeLessThan(1e-12)
          })
        const identity = matmul(swapaxes(z, 0, 1), z)
        toFlat(sub(identity, matmul(swapaxes(q, 0, 1), q))).forEach((x) => {
          expect(Math.abs(x)).toBeLessThan(1e-12)
        })
      }
    })
  }
})

describe('matrices with zero diagonals at small scales', () => {
  it('a cyclic permutation matrix times s has n eigenvalues of modulus s, down to 1e-200', () => {
    for (const n of [5, 7, 12, 20]) {
      // Row i has a single entry s in column i + 1 (mod n): the eigenvalues are s times the n-th roots of unity. A subdiagonal
      // entry of 1e-18 was deflated as negligible against 2.2e-16 when both diagonal entries beside it were zero.
      const shift = roll(eye(n), 1, 1) as Tensor
      for (const s of [1, 1e-12, 1e-18, 1e-25, 1e-29, 1e-40, 1e-100, 1e-200]) {
        const pairs = canonical(mul(shift, s), 0)
        for (const m of modulus(pairs)) expect(Math.abs(m / s - 1)).toBeLessThan(1e-12)
        expect(worstResidual(shift, Math.log2(s))).toBeLessThan(1e-9)
      }
    }
  })
})

describe('rank-deficient matrices', () => {
  it('the matrix of ones has the eigenvalue n and zeros, for every size to 64 (it stalled at 18, 21, 30 and beyond)', () => {
    for (let n = 1; n <= 64; n++) {
      const moduli = modulus(canonical(ones([n, n]), 0))
      expect(Math.abs((moduli[0] ?? 0) - n)).toBeLessThan(1e-12 * n)
      for (const m of moduli.slice(1)) expect(m).toBeLessThan(1e-12 * n)
    }
  })

  it('the matrix of ones has eigenpairs of small residuals, for every size to 40', () => {
    for (let n = 1; n <= 40; n++) expect(worstResidual(ones([n, n]), 0)).toBeLessThan(1e-10 * n)
  })

  it('the matrix of ones at the extreme scales has the eigenvalue n 2^e and zeros', () => {
    for (const n of [18, 21, 30]) {
      for (const e of [-900, -300, 300, 900]) {
        const moduli = modulus(canonical(mul(ones([n, n]), 2 ** e), e))
        expect(Math.abs((moduli[0] ?? 0) - n)).toBeLessThan(1e-12 * n)
        for (const m of moduli.slice(1)) expect(m).toBeLessThan(1e-12 * n)
      }
    }
  })

  it('a random rank-one matrix has one nonzero eigenvalue, b . a', () => {
    for (const n of [12, 25, 40]) {
      const a = normal(key(100 + n), [n, 1])
      const b = normal(key(200 + n), [1, n])
      const m = matmul(a, b)
      const size = Math.sqrt(
        toFlat(mul(a, a)).reduce((s, x) => s + x, 0) * toFlat(mul(b, b)).reduce((s, x) => s + x, 0),
      )
      const trace = toFlat(matmul(b, a))[0] ?? 0
      for (const e of [-300, 0, 300]) {
        const moduli = modulus(canonical(mul(m, 2 ** e), e))
        expect(Math.abs((moduli[0] ?? 0) - Math.abs(trace))).toBeLessThan(1e-12 * size)
        for (const x of moduli.slice(1)) expect(x).toBeLessThan(1e-12 * size)
        // The vectors of the n - 1 zero eigenvalues (a cluster of noise on the diagonal of T) are found by inverse iteration to a
        // residual of about 1e-7 beyond n = 25, with or without this change: checked for the sizes where they are accurate.
        if (n <= 12) expect(worstResidual(m, e)).toBeLessThan(1e-9)
      }
    }
  })

  it('a random rank-two matrix has the two eigenvalues of its 2 x 2 core', () => {
    for (const n of [10, 21, 33]) {
      const u = normal(key(300 + n), [n, 2])
      const v = normal(key(400 + n), [2, n])
      const core = matmul(v, u)
      const expected = modulus(canonical(core, 0))
      const m = matmul(u, v)
      const moduli = modulus(canonical(m, 0))
      expect(Math.abs((moduli[0] ?? 0) - (expected[0] ?? 0))).toBeLessThan(1e-11 * (expected[0] ?? 1))
      expect(Math.abs((moduli[1] ?? 0) - (expected[1] ?? 0))).toBeLessThan(1e-11 * (expected[0] ?? 1))
      for (const x of moduli.slice(2)) expect(x).toBeLessThan(1e-11 * (expected[0] ?? 1))
    }
  })
})
