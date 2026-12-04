// The kernels of the symmetric positive definite banded matrices: the LDL^T factor, its solve and the band of the inverse (Hutchinson and
// de Hoog). The references are the dense routes: `solve` and `inv` of the matrix built from the band.
import { describe, expect, it } from 'vitest'
import { maxOf, OmaiError } from '../../base/index.ts'
import { tensor, toArray } from '../../tensor/index.ts'
import { bandedInverseKernel, bandedLdlKernel, bandedLdlSolveKernel } from './_banded.ts'
import { inv, solve } from './index.ts'

/** A deterministic pseudo-random sequence in [-0.5, 0.5). */
function sequence(seed: number): () => number {
  let state = seed
  return () => {
    state = (state * 1103515245 + 12345) % 2147483648
    return state / 2147483648 - 0.5
  }
}

/** A random symmetric positive definite banded matrix as its lower band `ab[k * n + j] = A[j + k, j]`. */
function randomBand(rnd: () => number, q: number, n: number): Float64Array {
  const ab = new Float64Array((q + 1) * n)
  for (let j = 0; j < n; j++) {
    // Diagonally dominant, so positive definite.
    for (let k = 0; k <= q && j + k < n; k++) ab[k * n + j] = k === 0 ? 2 * q + 1 + Math.abs(rnd()) : rnd()
  }
  return ab
}

/** The dense matrix of a lower band. */
function denseOf(ab: Float64Array, q: number, n: number): number[][] {
  const dense = Array.from({ length: n }, () => Array.from({ length: n }, () => 0))
  for (let j = 0; j < n; j++) {
    for (let k = 0; k <= q && j + k < n; k++) {
      ;(dense[j + k] as number[])[j] = ab[k * n + j] as number
      ;(dense[j] as number[])[j + k] = ab[k * n + j] as number
    }
  }
  return dense
}

describe('banded LDL^T of a symmetric positive definite matrix', () => {
  for (const q of [1, 2, 3]) {
    for (const n of [1, 2, 3, 5, 12]) {
      it(`solves and gives the band of the inverse (q = ${q}, n = ${n})`, () => {
        const rnd = sequence(31 * q + n)
        const ab = randomBand(rnd, q, n)
        const dense = denseOf(ab, q, n)
        const b = Float64Array.from({ length: n }, () => rnd())
        const { l, d } = bandedLdlKernel(ab, q, n)
        const x = bandedLdlSolveKernel(l, d, q, n, b)
        const expected = toArray(solve(tensor(dense), tensor(Array.from(b)))) as number[]
        expect(maxOf(Array.from(x).map((v, i) => Math.abs(v - (expected[i] as number))))).toBeLessThan(1e-12)
        const inverse = bandedInverseKernel(l, d, q, n)
        const full = toArray(inv(tensor(dense))) as number[][]
        for (let j = 0; j < n; j++)
          for (let k = 0; k <= q && j + k < n; k++)
            expect(inverse[k * n + j], `inverse[${j + k}, ${j}]`).toBeCloseTo(
              (full[j + k] as number[])[j] as number,
              12,
            )
      })
    }
  }

  it('does not change its input and works on a long band in O(n)', () => {
    const rnd = sequence(5)
    const n = 20000
    const ab = randomBand(rnd, 2, n)
    const before = ab.slice()
    const { l, d } = bandedLdlKernel(ab, 2, n)
    expect(ab).toEqual(before)
    const b = Float64Array.from({ length: n }, () => rnd())
    const x = bandedLdlSolveKernel(l, d, 2, n, b)
    // The residual of the band product, row by row.
    let worst = 0
    for (let i = 0; i < n; i++) {
      let s = (ab[i] as number) * (x[i] as number)
      for (let k = 1; k <= 2; k++) {
        if (i - k >= 0) s += (ab[k * n + i - k] as number) * (x[i - k] as number)
        if (i + k < n) s += (ab[k * n + i] as number) * (x[i + k] as number)
      }
      worst = Math.max(worst, Math.abs(s - (b[i] as number)))
    }
    expect(worst).toBeLessThan(1e-12)
  })

  it('rejects a matrix that is not positive definite', () => {
    // [[1, 2], [2, 1]] has the eigenvalue -1.
    const ab = Float64Array.from([1, 1, 2, 0])
    expect(() => bandedLdlKernel(ab, 1, 2)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => bandedLdlKernel(Float64Array.from([1, 0, 0, 0]), 1, 2)).toThrow(OmaiError)
  })
})
