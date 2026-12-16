// Linear algebra outside the ordinary range of doubles and the edge cases the numerics review (2026-11-14) found wrong: the
// reference values are exact (powers of two, square roots of 2 and a cube root of 2 times a power of ten), so each one is a
// literal. `1.2599210498948732` is the double nearest 2^(1/3).
import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import {
  abs,
  eye,
  item,
  matmul,
  max,
  mul,
  sub,
  swapaxes,
  tensor,
  toArray,
  toFlat,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import * as L from './index.ts'

const SQRT2 = Math.SQRT2
const CBRT2 = 1.2599210498948732

describe('symmetric eigendecomposition and Cholesky outside the double range of squares (F09)', () => {
  it.each([
    [1e-170, 'jacobi'],
    [1e200, 'jacobi'],
    [1e-170, 'ql'],
    [1e200, 'ql'],
    [1e-300, 'jacobi'],
    [1e300, 'jacobi'],
  ] as const)('the eigenvalues of %s [[1, 1], [1, 1]] (%s) are 0 and 2 times the scale', (scale, method) => {
    const [lo = 1, hi = 0] = toArray(
      L.eigh(
        [
          [scale, scale],
          [scale, scale],
        ],
        { method },
      ).eigenvalues,
    ) as number[]
    expect(Math.abs(lo) / scale).toBeLessThan(1e-15)
    expect(hi / scale).toBeCloseTo(2, 14)
  })

  it('eigenvalues of [[1e308, 1e308], [1e308, 1e308]] are 0 and the overflow of 2e308', () => {
    // True 0 and 2e308 > 1.797e308: the second is not representable and is Infinity; the symmetrised copy overflowed before.
    for (const method of ['ql', 'jacobi'] as const) {
      const [lo = 1, hi = 0] = toArray(
        L.eigh(
          [
            [1e308, 1e308],
            [1e308, 1e308],
          ],
          { method },
        ).eigenvalues,
      ) as number[]
      expect(Math.abs(lo)).toBeLessThan(1e293)
      expect(hi).toBe(Number.POSITIVE_INFINITY)
    }
  })

  it('the Jacobi sweeps report the off-diagonal norm in the units of the matrix', () => {
    const steps = L.jacobiEigenSteps([
      [2e200, 1e200],
      [1e200, 2e200],
    ])
    // The off-diagonal Frobenius norm of [[2, 1], [1, 2]] is sqrt 2 (both entries), the eigenvalues are 1 and 3.
    expect((steps.sweeps[0]?.offDiagonalNorm ?? 0) / 1e200).toBeCloseTo(SQRT2, 14)
    expect((steps.eigenvalues[0] ?? 0) / 1e200).toBeCloseTo(1, 14)
  })

  it('the Cholesky factor of 1e308 I is 1e154 I (the symmetrised copy overflowed to Infinity)', () => {
    expect(
      toArray(
        L.cholesky([
          [1e308, 0],
          [0, 1e308],
        ]),
      ),
    ).toEqual([
      [1e154, 0],
      [0, 1e154],
    ])
  })

  it.each([1e-300, 1e-200, 1e200, 4e307])(
    'the Cholesky factor of %s [[4, 2], [2, 2]] is that scale ^ 1/2 times [[2, 0], [1, 1]]',
    (scale) => {
      const l = toArray(
        L.cholesky([
          [4 * scale, 2 * scale],
          [2 * scale, 2 * scale],
        ]),
      ) as number[][]
      const root = Math.sqrt(scale)
      expect((l[0]?.[0] ?? 0) / root).toBeCloseTo(2, 14)
      expect((l[1]?.[0] ?? 0) / root).toBeCloseTo(1, 14)
      expect((l[1]?.[1] ?? 0) / root).toBeCloseTo(1, 14)
      expect(l[0]?.[1]).toBe(0)
    },
  )
})

describe('householderReflector is scaled (F10)', () => {
  it('[3e-200, 4e-200] is the reflector of [3, 4] at scale 1e-200', () => {
    // [3, 4] gives v = [1, 0.5], tau = 1.6, alpha = -5 (and the unscaled code returned tau = 0, alpha = 3e-200).
    const r = L.householderReflector([3e-200, 4e-200])
    expect(r.v[0]).toBe(1)
    expect(r.v[1]).toBeCloseTo(0.5, 15)
    expect(r.tau).toBeCloseTo(1.6, 15)
    expect(r.alpha / 1e-200).toBeCloseTo(-5, 14)
  })

  it('[1e200, 1e200] has alpha -sqrt 2 1e200 and tau 1 + 1 / sqrt 2 (it was NaN)', () => {
    const r = L.householderReflector([1e200, 1e200])
    expect(r.alpha / 1e200).toBeCloseTo(-SQRT2, 14)
    expect(r.tau).toBeCloseTo(1 + 1 / SQRT2, 14)
    expect(r.v[1]).toBeCloseTo(1 / (1 + SQRT2), 14)
  })

  it('[3, 4] is unchanged', () => {
    expect(L.householderReflector([3, 4])).toEqual({ v: [1, 0.5], tau: 1.6, alpha: -5 })
  })
})

describe('norm of order p does not overflow or underflow (F12)', () => {
  it('norm([1e200, 1e200], 3) is 2^(1/3) 1e200', () => {
    expect(item(L.norm([1e200, 1e200], 3)) / 1e200).toBeCloseTo(CBRT2, 14)
  })
  it('norm([1e-200, 1e-200], 3) is 2^(1/3) 1e-200', () => {
    expect(item(L.norm([1e-200, 1e-200], 3)) / 1e-200).toBeCloseTo(CBRT2, 14)
  })
  it('a large order on a modest vector stays finite: norm([1e5, 1e5], 100) is 2^(1/100) 1e5', () => {
    expect(item(L.norm([1e5, 1e5], 100)) / 1e5).toBeCloseTo(2 ** 0.01, 14)
  })
  it('keeps the plain value in the ordinary range', () => {
    expect(item(L.norm([3, 4], 3))).toBe((27 + 64) ** (1 / 3))
  })
})

describe('the gradient of the norm at the origin is 0 (F38)', () => {
  it('grad(norm)(0) = 0 for a vector and for a matrix', () => {
    expect(toArray(grad((x: Value) => L.norm(x))(zeros([3])))).toEqual([0, 0, 0])
    expect(toArray(grad((x: Value) => L.norm(x))(zeros([2, 2])))).toEqual([
      [0, 0],
      [0, 0],
    ])
  })
  it('keeps the gradient x / |x| elsewhere', () => {
    const g = toArray(grad((x: Value) => L.norm(x))(tensor([3, 4]))) as number[]
    expect(g[0]).toBeCloseTo(0.6, 15)
    expect(g[1]).toBeCloseTo(0.8, 15)
  })
})

describe('det is the product of the pivots (F23)', () => {
  it('det(2 I_50) is 2^50 exactly', () => {
    expect(item(L.det(mul(eye(50), 2)))).toBe(2 ** 50)
  })
  it('det(c I_3) at scales where exp(log) loses digits', () => {
    for (const c of [3, 1e50, 1e-50, 7]) expect(item(L.det(mul(eye(3), c))) / c ** 3).toBeCloseTo(1, 15)
  })
  it('does not overflow on the way: det of 1e200 I_2 is 1e400 -> Infinity, of diag(1e200, 1e-200) is 1', () => {
    expect(
      item(
        L.det([
          [1e200, 0],
          [0, 1e-200],
        ]),
      ),
    ).toBeCloseTo(1, 14)
    expect(
      item(
        L.det([
          [1e200, 0],
          [0, 1e200],
        ]),
      ),
    ).toBe(Number.POSITIVE_INFINITY)
  })
  it('keeps sign, singular and empty cases', () => {
    expect(
      item(
        L.det([
          [0, 2],
          [3, 0],
        ]),
      ),
    ).toBe(-6)
    expect(
      item(
        L.det([
          [1, 2],
          [2, 4],
        ]),
      ),
    ).toBe(0)
    expect(item(L.det(zeros([0, 0])))).toBe(1)
  })
  it('keeps the derivative d det / dA = det A^{-T}', () => {
    const g = toArray(
      grad((a: Value) => L.det(a))(
        tensor([
          [1, 2],
          [3, 4],
        ]),
      ),
    ) as number[][]
    expect(g[0]?.[0]).toBeCloseTo(4, 12)
    expect(g[0]?.[1]).toBeCloseTo(-3, 12)
    expect(g[1]?.[0]).toBeCloseTo(-2, 12)
    expect(g[1]?.[1]).toBeCloseTo(1, 12)
  })
})

describe('isSymmetric and isPositiveDefinite are scale free (F05)', () => {
  it('a positive definite matrix at scale 1e8 whose two off-diagonals differ by rounding (3.7e-9) is accepted', () => {
    const a = 1e8 * (0.1 + 0.2)
    const b = 1e8 * 0.3
    expect(a - b).toBeGreaterThan(1e-9)
    const m = [
      [2e8, a],
      [b, 2e8],
    ]
    expect(L.isSymmetric(m)).toBe(true)
    expect(L.isPositiveDefinite(m)).toBe(true)
  })
  it('an asymmetric matrix at scale 1e-12 is rejected', () => {
    expect(
      L.isPositiveDefinite([
        [1e-12, 5e-13],
        [0, 1e-12],
      ]),
    ).toBe(false)
    expect(
      L.isSymmetric([
        [1e-12, 2e-12],
        [3e-12, 1e-12],
      ]),
    ).toBe(false)
  })
  it('keeps the unit-scale answers, the zero matrix, a non-square matrix and non-finite entries', () => {
    expect(
      L.isSymmetric([
        [1, 2],
        [2, 1],
      ]),
    ).toBe(true)
    expect(
      L.isSymmetric([
        [1, 2],
        [2.001, 1],
      ]),
    ).toBe(false)
    expect(L.isSymmetric(zeros([3, 3]))).toBe(true)
    expect(L.isSymmetric(zeros([2, 3]))).toBe(false)
    expect(
      L.isSymmetric([
        [1, Number.NaN],
        [Number.NaN, 1],
      ]),
    ).toBe(false)
    expect(
      L.isPositiveDefinite([
        [2, 1],
        [1, 2],
      ]),
    ).toBe(true)
    expect(
      L.isPositiveDefinite([
        [1, 2],
        [2, 1],
      ]),
    ).toBe(false)
  })
  it('accepts a positive definite matrix at every scale', () => {
    for (const s of [1e-200, 1e-12, 1, 1e8, 1e200])
      expect(
        L.isPositiveDefinite([
          [2 * s, 1 * s],
          [1 * s, 2 * s],
        ]),
      ).toBe(true)
  })
})

describe('cond of a singular matrix is Infinity in every norm (F36)', () => {
  it.each([1, -1, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY] as const)('cond([[1, 2], [2, 4]], %s)', (p) => {
    expect(
      item(
        L.cond(
          [
            [1, 2],
            [2, 4],
          ],
          p,
        ),
      ),
    ).toBe(Number.POSITIVE_INFINITY)
  })
  it('cond of an invertible matrix is unchanged (numpy.linalg.cond([[1, 2], [3, 4]], 1) = 21)', () => {
    expect(
      item(
        L.cond(
          [
            [1, 2],
            [3, 4],
          ],
          1,
        ),
      ),
    ).toBeCloseTo(21, 12)
  })
})

describe('choleskyUpdate and choleskyDowndate check their shapes (F35)', () => {
  const l = [
    [2, 0],
    [1, 1],
  ]
  it('rejects a vector of the wrong length and a factor that is not square', () => {
    expect(() => L.choleskyUpdate(l, [1])).toThrow(OmaiError)
    expect(() => L.choleskyUpdate(l, [1, 1, 1])).toThrow(/2 entries/)
    expect(() => L.choleskyDowndate(l, [1])).toThrow(OmaiError)
    expect(() =>
      L.choleskyUpdate(
        [
          [1, 0, 0],
          [1, 1, 0],
        ],
        [1, 1],
      ),
    ).toThrow(/square/)
    expect(() => L.choleskyUpdate([1, 2], [1, 1])).toThrow(OmaiError)
  })
  it('updates a factor whose entries have squares outside the double range', () => {
    // A = 1e200 I and x = 1e200 e1: L' has 1e200 sqrt 2 in the corner (hypot), where x * x overflowed.
    const up = toArray(
      L.choleskyUpdate(
        [
          [1e200, 0],
          [0, 1e200],
        ],
        [1e200, 0],
      ),
    ) as number[][]
    expect((up[0]?.[0] ?? 0) / 1e200).toBeCloseTo(SQRT2, 14)
    expect((up[1]?.[1] ?? 0) / 1e200).toBeCloseTo(1, 14)
    const down = toArray(
      L.choleskyDowndate(
        [
          [SQRT2 * 1e200, 0],
          [0, 1e200],
        ],
        [1e200, 0],
      ),
    ) as number[][]
    expect((down[0]?.[0] ?? 0) / 1e200).toBeCloseTo(1, 14)
    expect(() =>
      L.choleskyDowndate(
        [
          [1e200, 0],
          [0, 1e200],
        ],
        [1e200, 0],
      ),
    ).toThrow(/not positive definite/)
  })
  it('keeps the ordinary update', () => {
    const up = toArray(L.choleskyUpdate(l, [1, 1])) as number[][]
    // A = [[4, 2], [2, 2]] + [1, 1][1, 1]^T = [[5, 3], [3, 3]], L = [[sqrt 5, 0], [3 / sqrt 5, sqrt(3 - 9 / 5)]].
    expect(up[0]?.[0]).toBeCloseTo(Math.sqrt(5), 14)
    expect(up[1]?.[0]).toBeCloseTo(3 / Math.sqrt(5), 14)
    expect(up[1]?.[1]).toBeCloseTo(Math.sqrt(1.2), 14)
  })
})

describe('sqrtm of a singular symmetric positive semidefinite matrix (F15)', () => {
  it('sqrtm([[1, 1], [1, 1]]) is [[1, 1], [1, 1]] / sqrt 2 (it threw)', () => {
    const r = toArray(
      L.sqrtm([
        [1, 1],
        [1, 1],
      ]),
    ) as number[][]
    for (const row of r) for (const v of row) expect(v).toBeCloseTo(1 / SQRT2, 14)
  })
  it('sqrtm([[2, 0], [0, 0]]) is [[sqrt 2, 0], [0, 0]]', () => {
    const r = toArray(
      L.sqrtm([
        [2, 0],
        [0, 0],
      ]),
    ) as number[][]
    expect(r[0]?.[0]).toBeCloseTo(SQRT2, 14)
    expect(r[0]?.[1]).toBeCloseTo(0, 15)
    expect(r[1]?.[1]).toBeCloseTo(0, 15)
  })
  it('a rank-deficient covariance squares back to itself', () => {
    const a = [
      [4, 2, 2],
      [2, 1, 1],
      [2, 1, 1],
    ] // v v^T with v = [2, 1, 1]
    const r = L.sqrtm(a)
    const back = toArray(L.sqrtm(a)) as number[][]
    expect(back.length).toBe(3)
    const sq = toArray(L.matrixPower(r, 2)) as number[][]
    for (const [i, row] of a.entries()) for (const [j, v] of row.entries()) expect(sq[i]?.[j]).toBeCloseTo(v, 12)
  })
  it('still throws for an indefinite matrix', () => {
    expect(() =>
      L.sqrtm([
        [1, 2],
        [2, 1],
      ]),
    ).toThrow(OmaiError)
    expect(() =>
      L.sqrtm([
        [0, 1],
        [0, 0],
      ]),
    ).toThrow(OmaiError)
  })
})

describe('expm of the empty matrix (F37)', () => {
  it('is the empty matrix', () => {
    expect(L.expm(zeros([0, 0])).shape).toEqual([0, 0])
  })
})

describe('Golub-Kahan with a subnormal entry beside ordinary ones (singular values of 3.5e-323 were NaN)', () => {
  // The last row is (1.1547005383792517, -1.504580737639114, e) and the row before it is (0, 0, 0.1): for a tiny e the singular values
  // are 1.8966013100828527, 0.1 and a third no larger than |e|. A Householder step whose column or row sum is subnormal had its
  // reflector multiplied by that sum and later divided by it (the quotient overflows), and the rotations of the QR sweeps took
  // the reciprocal of a subnormal (infinite, and zero times it is NaN).
  const withEntry = (e: number): number[][] => [
    [0, 0, 0],
    [0, 0, 0.1],
    [1.1547005383792517, -1.504580737639114, e],
  ]
  const LARGEST = 1.8966013100828527

  it.each([-3.5e-323, -1e-320, -1e-310, -1e-300, 1e-200, 0])(
    'finds the three singular values with the entry %s, as the Jacobi route does',
    (e) => {
      const [first = 0, second = 0, third = 1] = toFlat(L.svdvals(withEntry(e), { method: 'golub-kahan' }))
      expect(first).toBeCloseTo(LARGEST, 14)
      expect(second).toBeCloseTo(0.1, 14)
      expect(third).toBeGreaterThanOrEqual(0)
      expect(third).toBeLessThanOrEqual(Math.abs(e))
      const [jacobi = 0] = toFlat(L.svdvals(withEntry(e)))
      expect(Math.abs(first - jacobi)).toBeLessThan(1e-15)
    },
  )

  it('gives the spectral and the nuclear norm of the reproduction', () => {
    expect(item(L.norm(withEntry(-3.5e-323), 2))).toBeCloseTo(LARGEST, 14)
    expect(item(L.norm(withEntry(-3.5e-323), 'nuc'))).toBeCloseTo(LARGEST + 0.1, 14)
    expect(item(L.norm(withEntry(-1e-310), 2))).toBeCloseTo(LARGEST, 14)
    expect(item(L.norm(withEntry(-1e-310), 'nuc'))).toBeCloseTo(LARGEST + 0.1, 14)
  })

  it('finds the singular values of a matrix scaled entirely into the subnormal range', () => {
    // The entries are multiples of 2^-1074, so the scaling by 2^-1070 is exact; [[2, 1], [1, 2]] has the values 3 and 1.
    const scale = 2 ** -1070
    const [first = 0, second = 0] = toFlat(
      L.svdvals(
        [
          [2 * scale, scale],
          [scale, 2 * scale],
        ],
        { method: 'golub-kahan' },
      ),
    )
    expect(first / scale).toBeCloseTo(3, 13)
    expect(second / scale).toBeCloseTo(1, 13)
  })

  it.each([
    ['the reproduction', withEntry(-3.5e-323)],
    [
      'a tall matrix with the entries 1e-320, 2e-308 and 1e-323',
      [
        [0, 0, 0.6548022693023086],
        [1e-320, 0, 2e-308],
        [0, 0, -0.753749517723918],
        [0, 1e-323, 1.8491071732714772],
      ],
    ],
    [
      'a wide matrix with the entries -5e-324, 1e-323 and 1e-200',
      [
        [1.692275146022439, -5e-324, 0],
        [1e-323, -0.31304645631462336, 1e-200],
      ],
    ],
    [
      'a wide matrix with the entry 1e-320',
      [
        [-0.4219385804608464, 0.7960169287398458, 0, -1.637871703132987],
        [0, 1.2520750416442752, 0, -0.7576206028461456],
        [0, 0, -0.6186928562819958, 1e-320],
      ],
    ],
  ] as const)('reconstructs %s from its Golub-Kahan factors, which are orthonormal', (_, rows) => {
    const a = tensor(rows)
    const { u, s, vh } = L.svd(a, { method: 'golub-kahan' })
    const k = s.shape[0] ?? 0
    const gap = (x: Value, y: Value): number => item(max(abs(sub(x, y))))
    expect(gap(matmul(mul(u, s), vh), a)).toBeLessThan(1e-14)
    expect(gap(matmul(swapaxes(u, -1, -2), u), eye(k))).toBeLessThan(1e-14)
    expect(gap(matmul(vh, swapaxes(vh, -1, -2)), eye(k))).toBeLessThan(1e-14)
  })
})
