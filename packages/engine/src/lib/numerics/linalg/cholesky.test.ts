// The Cholesky solves on nearly singular matrices, the case behind the interior-point NaN of the nucleolus on a game with a
// subnormal worth (numerics review, 2026-11-14): `choSolve(cholesky(diag(2.7e-310, 1)), [1, 1])` divided by the pivot
// 1.64e-155 twice and returned [Infinity, 1], and the Infinity times a 0 further on was NaN.
import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, cast, eye, matmul, mul, sum, toArray, transpose, type Value } from '../../tensor/index.ts'
import * as L from './index.ts'

const subnormal = [
  [2.7e-310, 0],
  [0, 1],
]

describe('a solve whose result leaves the double range', () => {
  it('choSolve of a factor with a pivot of 1.6e-155 throws a clear error instead of returning Infinity', () => {
    // True solution [1 / 2.7e-310 = 3.7e309 (not representable), 1].
    const l = L.cholesky(subnormal)
    expect((toArray(l) as number[][])[0]?.[0]).toBeCloseTo(1.6431676725154984e-155, 0)
    expect(() => L.choSolve(l, [1, 1])).toThrow(OmaiError)
    expect(() => L.choSolve(l, [1, 1])).toThrow(/numerically singular/)
  })
  it('a triangular solve that stays representable is unchanged', () => {
    // 1 / 2.7e-300 = 3.7e299.
    const l = L.cholesky([
      [2.7e-300, 0],
      [0, 1],
    ])
    const x = toArray(L.choSolve(l, [1, 1])) as number[]
    // 1 / 2.7e-300 = 3.7037037037037037e299.
    expect((x[0] ?? 0) / 1e299).toBeCloseTo(3.7037037037037037, 13)
    expect(x[1]).toBe(1)
  })
  it('solve and solveTriangular throw the same error for an overflowing result, and a NaN input is passed through', () => {
    expect(() =>
      L.solveTriangular(
        [
          [1e-300, 1],
          [0, 1e-300],
        ],
        [1e300, 1],
      ),
    ).toThrow(/numerically singular/)
    const nan = toArray(
      L.solveTriangular(
        [
          [1, 1],
          [0, 1],
        ],
        [Number.NaN, 1],
      ),
    ) as number[]
    expect(Number.isNaN(nan[0])).toBe(true)
  })
})

describe('choleskyJitter on a matrix that is singular to working precision', () => {
  it('walks the ladder for diag(2.7e-310, 1) and the factor solves to a finite answer', () => {
    const { l, jitter } = L.choleskyJitter(subnormal)
    expect(jitter).toBeGreaterThan(0)
    const x = toArray(L.choSolve(l, [1, 1])) as number[]
    expect(x.every(Number.isFinite)).toBe(true)
    // (2.7e-310 + jitter) x0 = 1 with jitter = 1e-10 / 2 (relative to the mean diagonal 0.5): x0 = 2e10, x1 = 1 / (1 + 5e-11).
    expect(x[0]).toBeCloseTo(2e10, -4)
    expect(x[1]).toBeCloseTo(1, 9)
  })
  it('does not jitter an ordinary matrix, graded or ill conditioned', () => {
    expect(
      L.choleskyJitter([
        [4, 2],
        [2, 3],
      ]).jitter,
    ).toBe(0)
    // A graded positive definite matrix (condition 1e18): its pivots are small against the largest entry but not near eps^2.
    expect(
      L.choleskyJitter([
        [1e6, 0],
        [0, 1e-12],
      ]).jitter,
    ).toBe(0)
    // The Hilbert matrix of order 8 (condition 1.5e10).
    const hilbert = Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => 1 / (i + j + 1)))
    expect(L.choleskyJitter(hilbert).jitter).toBe(0)
  })
})

describe('cholesky and eigh refuse a matrix that is not symmetric (numerics review, section 6)', () => {
  const upperOnly = [
    [4, 2],
    [0, 3],
  ]
  it('refuses an upper triangle given as a matrix, with the position and size of the gap', () => {
    // numpy reads the lower triangle ([[2, 0], [0, 1.732]]); the symmetric part is [[4, 1], [1, 3]]: neither is what a caller who
    // passed the upper triangle means, so it is an error.
    expect(() => L.cholesky(upperOnly)).toThrow(/not symmetric \(entries \[0, 1\] and \[1, 0\] differ by 5\.0e-1/)
    expect(() => L.eigh(upperOnly)).toThrow(/eigh: the matrix is not symmetric/)
    expect(() => L.choleskyJitter(upperOnly)).toThrow(/not symmetric/)
  })
  it('reads the symmetric part when asked, and gives the result the documentation promised', () => {
    const sym = toArray(L.cholesky(upperOnly, { symmetrise: true }))
    expect(sym).toEqual(
      toArray(
        L.cholesky([
          [4, 1],
          [1, 3],
        ]),
      ),
    )
    // The eigenvalues of [[1, 1], [1, 1]], the symmetric part of [[1, 2], [0, 1]], are 0 and 2.
    const w = toArray(
      L.eigh(
        [
          [1, 2],
          [0, 1],
        ],
        { symmetrise: true },
      ).eigenvalues,
    ) as number[]
    expect(w[0]).toBeCloseTo(0, 14)
    expect(w[1]).toBeCloseTo(2, 14)
  })
  it('accepts rounding-level asymmetry, a 1e-5 finite-difference perturbation, and scale', () => {
    expect(() =>
      L.cholesky([
        [4, 2 + 1e-15],
        [2, 3],
      ]),
    ).not.toThrow()
    expect(() =>
      L.eigh([
        [4, 2 + 1e-5],
        [2, 3],
      ]),
    ).not.toThrow()
    expect(() =>
      L.cholesky([
        [4e200, 2e200 * (1 + 1e-12)],
        [2e200, 3e200],
      ]),
    ).not.toThrow()
    expect(() =>
      L.cholesky([
        [4e-200, 0],
        [2e-200, 3e-200],
      ]),
    ).toThrow(/not symmetric/)
  })
})

describe('choleskyJitter reads its input in place and factors it once', () => {
  // A random symmetric positive-definite matrix of order n: Z Z^T + c I.
  const spd = (n: number, c: number, seed: number): Value => {
    const z = normal(key(seed), [n, n])
    return add(matmul(z, transpose(z)), mul(eye(n), c))
  }

  it('gives the factor cholesky gives, bit for bit, with and without the ladder', () => {
    for (const [n, seed] of [
      [1, 0],
      [3, 1],
      [12, 2],
      [40, 3],
    ] as const) {
      const a = spd(n, n, seed)
      const { l, jitter } = L.choleskyJitter(a)
      expect(jitter).toBe(0)
      expect(toArray(l)).toEqual(toArray(L.cholesky(a)))
    }
    // Rank 2 of order 6: singular, so the ladder adds a jitter, and the factor is that of A + jitter I.
    const z = normal(key(7), [6, 2])
    const singular = matmul(z, transpose(z))
    const { l, jitter } = L.choleskyJitter(singular)
    expect(jitter).toBeGreaterThan(0)
    expect(toArray(l)).toEqual(toArray(L.cholesky(add(singular, mul(eye(6), jitter)))))
  })

  it('keeps float32 input, batches and the derivative as cholesky has them', () => {
    const a = spd(5, 5, 4)
    const single = cast(a, 'float32')
    expect(toArray(L.choleskyJitter(single).l)).toEqual(toArray(L.cholesky(single)))
    const batch = [toArray(spd(4, 4, 5)), toArray(spd(4, 4, 6))]
    expect(toArray(L.choleskyJitter(batch).l)).toEqual(toArray(L.cholesky(batch)))
    const viaJitter = grad((m: Value) => sum(L.choleskyJitter(m).l))(a)
    const direct = grad((m: Value) => sum(L.cholesky(m)))(a)
    expect(toArray(viaJitter)).toEqual(toArray(direct))
  })
})
