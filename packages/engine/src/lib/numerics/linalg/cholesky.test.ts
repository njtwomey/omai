// The Cholesky solves on nearly singular matrices, the case behind the interior-point NaN of the nucleolus on a game with a
// subnormal worth (numerics review, 2026-11-14): `choSolve(cholesky(diag(2.7e-310, 1)), [1, 1])` divided by the pivot
// 1.64e-155 twice and returned [Infinity, 1], and the Infinity times a 0 further on was NaN.
import { describe, expect, it } from 'vitest'
import { grad, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  cast,
  eye,
  matmul,
  mul,
  reshape,
  sum,
  tensor,
  toArray,
  transpose,
  type Value,
} from '../../tensor/index.ts'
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

/** Every entry equal as by Object.is (the same bits, the sign of zero included). */
function expectSameBits(actual: unknown, expected: unknown): void {
  const a = [actual].flat(4) as number[]
  const e = [expected].flat(4) as number[]
  expect(a.length).toBe(e.length)
  for (const [i, v] of a.entries()) expect(Object.is(v, e[i]), `entry ${i}: ${v} against ${e[i]}`).toBe(true)
}

describe('choSolve with one factor for a batch of right-hand sides (numerics efficiency review, NE-4)', () => {
  const l = L.cholesky([
    [4, 2, 0.5],
    [2, 3, -1],
    [0.5, -1, 5],
  ])
  const b = tensor([
    [[1], [0], [0]],
    [[0], [1], [0]],
    [[0], [0], [1]],
    [[1], [-2], [0.25]],
  ])

  it('gives the bits of the member-by-member solves, directly, under vmap and in the gradient', () => {
    const batched = toArray(L.choSolve(l, b))
    const members = (toArray(b) as number[][][]).map((m) => toArray(L.choSolve(l, tensor(m))))
    expectSameBits(batched, members)
    expectSameBits(
      toArray(vmap((v: Value) => L.choSolve(l, v))(reshape(b, [4, 3]))),
      (members as number[][][]).map((m) => m.map((r) => r[0])),
    )
    const loss = (x: Value): Value => sum(mul(x, L.choSolve(l, x)))
    expectSameBits(
      toArray(grad(loss)(b)),
      (toArray(b) as number[][][]).map((m) => toArray(grad(loss)(tensor(m)))),
    )
  })

  it('is the inverse on the identity columns (numpy.linalg.inv of the matrix, to 1e-12)', () => {
    // inv([[4, 2, 0.5], [2, 3, -1], [0.5, -1, 5]]) from numpy.linalg.inv.
    const inverse = [
      [0.42105263157894735, -0.3157894736842105, -0.10526315789473684],
      [-0.3157894736842105, 0.5939849624060151, 0.15037593984962405],
      [-0.10526315789473684, 0.15037593984962405, 0.24060150375939848],
    ]
    const x = toArray(L.choSolve(l, b)) as number[][][]
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) expect(x[c]?.[r]?.[0]).toBeCloseTo(inverse[r]?.[c] ?? 0, 12)
  })
})

describe('cholesky measures its input in one pass (numerics efficiency review, NE-11)', () => {
  const spd = [
    [4, 2, 0.5],
    [2, 3, -1],
    [0.5, -1, 5],
  ]

  it('reports in the order of separate checks: a non-finite entry anywhere, then each matrix in turn', () => {
    const asymmetric = spd.map((row, i) => row.map((v, j) => (i === 0 && j === 1 ? v + 40 : v)))
    const withNaN = spd.map((row, i) => row.map((v, j) => (i === 1 && j === 2 ? Number.NaN : v)))
    // The NaN is entry 14 of the batch (matrix 1, row 1, column 2), and wins over the asymmetry of matrix 0.
    expect(() => L.cholesky([asymmetric, withNaN])).toThrow(
      'cholesky: input has a non-finite entry (NaN at index 14); the routine needs finite numbers',
    )
    const indefinite = spd.map((row, i) => row.map((v, j) => (i === 0 && j === 0 ? -1 : v)))
    expect(() => L.cholesky([indefinite, asymmetric])).toThrow('cholesky: matrix is not positive definite')
    expect(() => L.cholesky([spd, asymmetric])).toThrow(
      /cholesky: the matrix is not symmetric \(entries \[0, 1\] and \[1, 0\]/,
    )
  })

  it('reads the symmetric part 0.5 a_ij + 0.5 a_ji entry by entry, with its bits', () => {
    // Half of the smallest subnormal rounds to 0, so the symmetric part of [[1, 0], [5e-324, 1]] is the identity, where the
    // lower triangle alone (numpy) would keep 5e-324.
    expect(
      toArray(
        L.cholesky([
          [1, 0],
          [5e-324, 1],
        ]),
      ),
    ).toEqual([
      [1, 0],
      [0, 1],
    ])
    // At scale 1e-200 the matrix is scaled by a power of two first: the factor is that of the unit-scale matrix times 1e-100.
    const small = toArray(L.cholesky(spd.map((row) => row.map((v) => v * 1e-200)))) as number[][]
    const unit = toArray(L.cholesky(spd)) as number[][]
    for (const [i, row] of unit.entries())
      for (const [j, v] of row.entries()) expect(small[i]?.[j]).toBeCloseTo(v * 1e-100, 112)
  })
})
