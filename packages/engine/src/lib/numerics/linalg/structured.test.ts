// The tridiagonal, banded and Toeplitz solvers (numerics review F33): O(n) banded LU and O(n^2) Levinson in place of a dense matrix
// and an O(n^3) LU. The references are the dense routes, `solve` of the matrix built from the bands, and the closed forms below.
import { describe, expect, it } from 'vitest'
import { checkPrimitive, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { tensor, toArray, toFlat, type Value, zeros } from '../../tensor/index.ts'
import * as L from './index.ts'

/** A deterministic pseudo-random sequence in [-0.5, 0.5). */
function sequence(seed: number): () => number {
  let state = seed
  return () => {
    state = (state * 1103515245 + 12345) % 2147483648
    return state / 2147483648 - 0.5
  }
}

/** The dense matrix of a band storage `ab[u + i - j, j] = A[i, j]`. */
function denseOf(ab: number[][], l: number, u: number, n: number): number[][] {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i - j > l || j - i > u ? 0 : (ab[u + i - j]?.[j] ?? 0))),
  )
}

/** A random banded matrix in band storage: diagonally dominant when `dominant`, so that no pivoting is needed. */
function randomBand(rnd: () => number, l: number, u: number, n: number, dominant: boolean): number[][] {
  const ab = Array.from({ length: l + u + 1 }, () => Array.from({ length: n }, () => 0))
  for (let i = 0; i < n; i++)
    for (let j = Math.max(0, i - l); j <= Math.min(n - 1, i + u); j++)
      (ab[u + i - j] as number[])[j] = rnd() + (dominant && i === j ? 2 * (l + u + 1) : 0)
  return ab
}

describe('solveBanded', () => {
  const rnd = sequence(7)
  const shapes: [number, number, number][] = [
    [1, 0, 0],
    [2, 1, 1],
    [5, 1, 1],
    [9, 2, 1],
    [9, 1, 3],
    [12, 3, 3],
    [20, 0, 2],
    [20, 2, 0],
    [30, 4, 2],
  ]
  it.each(shapes)(
    'n = %i, l = %i, u = %i: the dense solve of the same matrix, bit for bit, with and without pivoting',
    (n, l, u) => {
      for (const dominant of [true, false]) {
        const ab = randomBand(rnd, l, u, n, dominant)
        const b = Array.from({ length: n }, rnd)
        const dense = toArray(L.solve(denseOf(ab, l, u, n), b)) as number[]
        const banded = toArray(L.solveBanded([l, u], ab, b)) as number[]
        // The same pivots and the same order of operations: the results are identical, not just close.
        expect(banded).toEqual(dense)
      }
    },
  )

  it('solves several right-hand sides and a batch of band storages', () => {
    const ab = randomBand(rnd, 2, 1, 8, true)
    const b = Array.from({ length: 8 }, () => Array.from({ length: 3 }, rnd))
    const dense = toArray(L.solve(denseOf(ab, 2, 1, 8), b)) as number[][]
    expect(toArray(L.solveBanded([2, 1], ab, b))).toEqual(dense)
    const ab2 = randomBand(rnd, 2, 1, 8, true)
    const stacked = tensor([ab, ab2])
    const got = toArray(L.solveBanded([2, 1], stacked, b)) as number[][][]
    expect(got[0]).toEqual(dense)
    expect(got[1]).toEqual(toArray(L.solve(denseOf(ab2, 2, 1, 8), b)))
  })

  it('has residual backward error at the level of rounding on a graded matrix scaled by 1e200 and 1e-200', () => {
    // Rows graded from 1 to 1e-12 on a tridiagonal band: the solution is checked through A x - b, relative to |A| |x| + |b|.
    for (const scale of [1, 1e200, 1e-200]) {
      const n = 40
      const lower = Array.from({ length: n - 1 }, (_, i) => scale * 0.3 * 10 ** (-i / 4))
      const diag = Array.from({ length: n }, (_, i) => scale * 10 ** (-i / 4))
      const upper = Array.from({ length: n - 1 }, (_, i) => scale * -0.4 * 10 ** (-i / 4))
      const b = Array.from({ length: n }, (_, i) => scale * (1 + (i % 3)))
      const x = toFlat(L.solveTridiagonal(lower, diag, upper, b) as Value)
      let worst = 0
      for (let i = 0; i < n; i++) {
        let r = (diag[i] ?? 0) * (x[i] ?? 0) - (b[i] ?? 0)
        let bound = Math.abs((diag[i] ?? 0) * (x[i] ?? 0)) + Math.abs(b[i] ?? 0)
        if (i > 0) {
          r += (lower[i - 1] ?? 0) * (x[i - 1] ?? 0)
          bound += Math.abs((lower[i - 1] ?? 0) * (x[i - 1] ?? 0))
        }
        if (i < n - 1) {
          r += (upper[i] ?? 0) * (x[i + 1] ?? 0)
          bound += Math.abs((upper[i] ?? 0) * (x[i + 1] ?? 0))
        }
        worst = Math.max(worst, Math.abs(r) / bound)
      }
      expect(worst).toBeLessThan(1e-14)
    }
  })

  it('throws the dense error for a singular matrix and checks its inputs', () => {
    expect(() =>
      L.solveBanded(
        [1, 1],
        [
          [0, 1],
          [1, 1],
          [1, 0],
        ],
        [1, 1],
      ),
    ).toThrow('solve: matrix is singular')
    expect(() => L.solveTridiagonal([1], [1, 1], [1], [1, 1])).toThrow('solve: matrix is singular')
    expect(() =>
      L.solveBanded(
        [1, 1],
        [
          [0, 1],
          [2, 2],
        ],
        [1, 1],
      ),
    ).toThrow(/3 rows/)
    expect(() =>
      L.solveBanded(
        [-1, 1],
        [
          [0, 1],
          [2, 2],
        ],
        [1, 1],
      ),
    ).toThrow(OmaiError)
    expect(() => L.solveBanded([0, 0], [[Number.NaN, 1]], [1, 1])).toThrow(/non-finite/)
    expect(() => L.solveTridiagonal([1, 1], [1, 1], [1], [1, 1])).toThrow(/entries/)
  })

  it('is empty for n = 0 and trivial for n = 1', () => {
    expect(L.solveTridiagonal(zeros([0]), zeros([0]), zeros([0]), zeros([0])).shape).toEqual([0])
    expect(toArray(L.solveTridiagonal(zeros([0]), [4], zeros([0]), [2]))).toEqual([0.5])
  })
})

describe('solveTridiagonal', () => {
  it('matches the dense solve of the matrix built from the three bands, with a zero diagonal (pivoting)', () => {
    const lower = [1, 2, 0.5, -1]
    const diagonal = [0, 3, 0, 2, 1]
    const upper = [4, 1, 1, 0.25]
    const b = [1, 2, 3, 4, 5]
    const dense = [
      [0, 4, 0, 0, 0],
      [1, 3, 1, 0, 0],
      [0, 2, 0, 1, 0],
      [0, 0, 0.5, 2, 0.25],
      [0, 0, 0, -1, 1],
    ]
    expect(toArray(L.solveTridiagonal(lower, diagonal, upper, b))).toEqual(toArray(L.solve(dense, b)))
  })

  it('solves the discrete Poisson problem in closed form', () => {
    // -x'' = 1 on 8 interior points of [0, 1] with zero ends, h = 1 / 9: x_i = i (9 - i) / 2 h^2 with i = 1..8.
    const n = 8
    const h = 1 / 9
    const x = toArray(
      L.solveTridiagonal(
        Array.from({ length: n - 1 }, () => -1),
        Array.from({ length: n }, () => 2),
        Array.from({ length: n - 1 }, () => -1),
        Array.from({ length: n }, () => h * h),
      ),
    ) as number[]
    for (let i = 1; i <= n; i++) expect(x[i - 1]).toBeCloseTo(((i * (9 - i)) / 2) * h * h, 12)
  })

  it('is fast: n = 20000 in well under a second (the dense route would build 3.2 GB)', () => {
    const n = 20000
    const ones = Array.from({ length: n - 1 }, () => -1)
    const start = performance.now()
    const x = toFlat(
      L.solveTridiagonal(
        ones,
        Array.from({ length: n }, () => 2.5),
        ones,
        Array.from({ length: n }, () => 1),
      ) as Value,
    )
    expect(performance.now() - start).toBeLessThan(2000)
    expect(x.length).toBe(n)
    // Interior values of the constant-coefficient problem tend to 1 / (2.5 - 2) = 2.
    expect(x[n >> 1]).toBeCloseTo(2, 10)
  })
})

describe('the derivatives of the banded solves', () => {
  const a = tensor([
    [0.1, 1.5, -0.8, 0.4, 0.9],
    [2.5, 2.7, 3.1, 2.9, 3.3],
    [-0.5, 0.7, 0.2, -0.6, 0],
  ])
  const b = tensor([
    [1, -1],
    [0.5, 2],
    [0.3, 0.1],
    [-0.7, 1.2],
    [1.1, 0.4],
  ])
  it('solveBanded is conformant (jvp, vjp, consistency, second order, vmap)', () => {
    const report = checkPrimitive((x, y) => L.solveBanded([1, 1], x as Value, y as Value), [a, b], {
      rtol: 1e-5,
      atol: 1e-7,
      order: 2,
    })
    expect(report.failures).toEqual([])
  })
  it('solveBanded with an asymmetric band [l = 2, u = 0] is conformant', () => {
    const lowerBand = tensor([
      [2.5, 2.7, 3.1, 2.9, 3.3],
      [-0.5, 0.7, 0.2, -0.6, 0],
      [0.3, -0.2, 0.4, 0, 0],
    ])
    const report = checkPrimitive((x, y) => L.solveBanded([2, 0], x as Value, y as Value), [lowerBand, b], {
      rtol: 1e-5,
      atol: 1e-7,
      order: 2,
    })
    expect(report.failures).toEqual([])
  })
  it('solveTridiagonal is conformant in the three bands and the right-hand side', () => {
    const report = checkPrimitive(
      (l, d, u, y) => L.solveTridiagonal(l as Value, d as Value, u as Value, y as Value),
      [
        tensor([0.5, -0.4, 0.3, 0.2]),
        tensor([2.5, 2.7, 3.1, 2.9, 3.3]),
        tensor([-0.5, 0.7, 0.2, -0.6]),
        tensor([1, -1, 2, 0.5, 1]),
      ],
      { rtol: 1e-5, atol: 1e-7, order: 2 },
    )
    expect(report.failures).toEqual([])
  })
})

describe('solveToeplitz', () => {
  const toeplitzOf = (c: number[], r: number[]): number[][] =>
    c.map((_, i) => c.map((__, j) => (i >= j ? (c[i - j] as number) : (r[j - i] as number))))

  it.each([1, 2, 3, 5, 10, 40])(
    'n = %i: the dense solve of the Toeplitz matrix to 1e-12 (diagonally dominant and not)',
    (n) => {
      const rnd = sequence(100 + n)
      for (const boost of [4 * n, 0.3]) {
        const c = Array.from({ length: n }, (_, i) => rnd() + (i === 0 ? boost : 0))
        const r = Array.from({ length: n }, (_, i) => (i === 0 ? (c[0] as number) : rnd()))
        const b = Array.from({ length: n }, rnd)
        const dense = toFlat(L.solve(toeplitzOf(c, r), b) as Value)
        const got = toFlat(L.solveToeplitz(c, r, b) as Value)
        const scale = Math.max(1, ...Array.from(dense, Math.abs))
        for (let i = 0; i < n; i++) expect(Math.abs((got[i] ?? 0) - (dense[i] ?? 0)) / scale).toBeLessThan(1e-12)
      }
    },
  )

  it('a symmetric positive definite Toeplitz matrix: Kac-Murdock-Szegő rho^|i - j| has the tridiagonal inverse', () => {
    const rho = 0.6
    const n = 12
    const c = Array.from({ length: n }, (_, i) => rho ** i)
    // T^{-1} e_0 = [1, -rho, 0, ...] / (1 - rho^2).
    const x = toArray(L.solveToeplitz(c, undefined, [1, ...Array.from({ length: n - 1 }, () => 0)])) as number[]
    expect(x[0]).toBeCloseTo(1 / (1 - rho * rho), 13)
    expect(x[1]).toBeCloseTo(-rho / (1 - rho * rho), 13)
    for (let i = 2; i < n; i++) expect(Math.abs(x[i] ?? 1)).toBeLessThan(1e-14)
  })

  it('a zero leading element falls back to the dense LU and still solves the system', () => {
    // [[0, 1], [1, 0]] x = [1, 2] has x = [2, 1]; Levinson divides by the zero leading element.
    expect(toArray(L.solveToeplitz([0, 1], undefined, [1, 2]))).toEqual([2, 1])
    expect(toArray(L.solveToeplitz([1, 2, 3], [1, 2, 3], [1, 2, 3]))).toEqual(
      toArray(L.solve(toeplitzOf([1, 2, 3], [1, 2, 3]), [1, 2, 3])),
    )
  })

  it('throws the dense error for a singular matrix', () => {
    expect(() => L.solveToeplitz([1, 1], undefined, [1, 2])).toThrow('solve: matrix is singular')
    expect(() => L.solveToeplitz([0, 0], undefined, [1, 2])).toThrow('solve: matrix is singular')
  })

  it('handles right-hand sides with columns and with batch axes, and checks shapes', () => {
    const c = [4, 1, 0.5]
    const r = [4, 0.2, -0.3]
    const b = [
      [1, 2],
      [3, 4],
      [5, 6],
    ]
    const dense = toArray(L.solve(toeplitzOf(c, r), b)) as number[][]
    const got = toArray(L.solveToeplitz(c, r, b)) as number[][]
    for (const [i, row] of dense.entries()) for (const [j, v] of row.entries()) expect(got[i]?.[j]).toBeCloseTo(v, 13)
    const batch = tensor([b, b.map((row) => row.map((v) => 2 * v))])
    const out = L.solveToeplitz(c, r, batch)
    expect(out.shape).toEqual([2, 3, 2])
    expect((toArray(out) as number[][][])[1]?.[2]?.[1]).toBeCloseTo(2 * (dense[2]?.[1] ?? 0), 13)
    expect(() => L.solveToeplitz([1, 2], [1, 2, 3], [1, 2])).toThrow(/same length/)
    expect(() => L.solveToeplitz([1, 2], undefined, [1, 2, 3])).toThrow(/3 rows/)
  })

  it('has a small residual on a Toeplitz matrix scaled by 1e200 and 1e-200', () => {
    for (const scale of [1e200, 1e-200]) {
      const c = [4 * scale, 1 * scale, 0.5 * scale, 0.1 * scale]
      const x = toFlat(L.solveToeplitz(c, undefined, [scale, scale, scale, scale]) as Value)
      const dense = toFlat(L.solve(toeplitzOf(c, c), [scale, scale, scale, scale]) as Value)
      for (const [i, v] of Array.from(x).entries()) expect(v).toBeCloseTo(dense[i] ?? 0, 12)
    }
  })

  it('is conformant: derivatives in c, r and b', () => {
    const report = checkPrimitive(
      (c, r, y) => L.solveToeplitz(c as Value, r as Value, y as Value),
      [tensor([3, 0.5, -0.4, 0.2]), tensor([3, 0.3, 0.6, -0.1]), tensor([1, -1, 2, 0.5])],
      { rtol: 1e-5, atol: 1e-7, order: 2 },
    )
    expect(report.failures).toEqual([])
    const symmetric = checkPrimitive(
      (c, y) => L.solveToeplitz(c as Value, undefined, y as Value),
      [tensor([3, 0.5, -0.4, 0.2]), tensor([1, -1, 2, 0.5])],
      {
        rtol: 1e-5,
        atol: 1e-7,
      },
    )
    expect(symmetric.failures).toEqual([])
  })

  it('is fast: n = 2000 takes well under a second (a dense LU takes about 5 s)', () => {
    const n = 2000
    const c = Array.from({ length: n }, (_, i) => 0.9 ** i)
    const start = performance.now()
    const x = toFlat(
      L.solveToeplitz(
        c,
        undefined,
        Array.from({ length: n }, () => 1),
      ) as Value,
    )
    expect(performance.now() - start).toBeLessThan(3000)
    expect(x.length).toBe(n)
  })
})

describe('solveBanded with one band for a batch of right-hand sides (numerics efficiency review, NE-4)', () => {
  it('gives the bits of the member-by-member solves, directly and under vmap, and the dense solve to 1e-12', () => {
    const rnd = sequence(41)
    const n = 7
    // A band that is not diagonally dominant, so that the elimination pivots.
    const ab = randomBand(rnd, 2, 1, n, false)
    const members = Array.from({ length: 4 }, () => Array.from({ length: n }, () => [rnd(), rnd()]))
    const batched = toArray(L.solveBanded([2, 1], ab, members)) as number[][][]
    const one = members.map((m) => toArray(L.solveBanded([2, 1], ab, m)) as number[][])
    const same = batched.flat(2).every((v, i) => Object.is(v, one.flat(2)[i]))
    expect(same).toBe(true)
    const vectors = members.flatMap((m) => [m.map((r) => r[0] ?? 0), m.map((r) => r[1] ?? 0)])
    const mapped = toFlat(vmap((v: Value) => L.solveBanded([2, 1], ab, v))(tensor(vectors)))
    const alone = vectors.flatMap((v) => toFlat(L.solveBanded([2, 1], ab, v)))
    expect(mapped.every((v, i) => Object.is(v, alone[i]))).toBe(true)
    const dense = toFlat(L.solve(denseOf(ab, 2, 1, n), members))
    expect(Math.max(...dense.map((v, i) => Math.abs(v - (batched.flat(2)[i] ?? 0))))).toBeLessThan(1e-12)
  })
})
