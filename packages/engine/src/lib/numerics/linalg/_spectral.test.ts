// The values-only routes to the spectrum (numerics efficiency review, NE-8; `_spectral.ts`): eigenvalues of symmetric and of
// general matrices, and singular values, without the vectors. The Jacobi and the eigenvalue routes are checked bit for bit
// against the full decompositions they leave the vectors out of; the Golub-Kahan route against the Jacobi values and closed
// forms; the Jacobi route for tall and wide matrices (a QR factorisation first, audit finding 11) by reconstruction and
// orthogonality; and the public functions against `eigh`, `eig` and `svd`, concrete, batched and differentiated.
import { describe, expect, it } from 'vitest'
import { grad, vmap } from '../../autodiff/index.ts'
import {
  fromStorage,
  item,
  matmul,
  mul,
  sliceAxis,
  square,
  stack,
  sum,
  swapaxes,
  type Tensor,
  toArray,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { eighQlKernel, jacobiColumns, qrKernel, svdKernel, transposed } from './_kernels.ts'
import { schurEigenvalues, schurKernel } from './_schur.ts'
import { eigenvaluesKernel, eighValuesKernel, svdValuesKernel } from './_spectral.ts'
import { norm } from './basics.ts'
import { dgemm } from './blas.ts'
import { eig, eigvals } from './eig.ts'
import { eigh, eigvalsh } from './eigh.ts'
import { polar, svd, svdvals } from './svd.ts'

/** A rows x cols matrix of fixed entries in [-0.5, 0.5) from an integer hash (exact on every platform). */
function matrix(rows: number, cols: number, seed: number): Float64Array {
  const a = new Float64Array(rows * cols)
  for (let i = 0; i < a.length; i++) a[i] = (Math.imul(i + 7919 * seed, 2654435761) >>> 0) / 2 ** 32 - 0.5
  return a
}

/** Structures that the iterations treat differently: dense, integer, repeated, sparse and extreme scales. */
const KINDS: readonly (readonly [string, (a: Float64Array) => Float64Array])[] = [
  ['dense', (a) => a],
  ['integer', (a) => a.map((x) => Math.round(x * 8))],
  ['zero', (a) => a.map(() => 0)],
  ['ones', (a) => a.map(() => 1)],
  ['sparse', (a) => a.map((x, i) => (i % 3 === 0 ? x : 0))],
  ['huge', (a) => a.map((x) => x * 2 ** 600)],
  ['tiny', (a) => a.map((x) => x * 2 ** -600)],
]

/** (A + A^T) / 2 of an n x n matrix. */
function symmetricPart(a: Float64Array, n: number): Float64Array {
  const s = new Float64Array(n * n)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) s[i * n + j] = ((a[i * n + j] ?? 0) + (a[j * n + i] ?? 0)) / 2
  return s
}

/** Equal as numbers, bit for bit (-0 against 0 included). */
function expectSameBits(actual: ArrayLike<number>, expected: ArrayLike<number>): void {
  const text = (x: number): number | string => (Object.is(x, -0) ? '-0' : x)
  expect(Array.from(actual, text)).toEqual(Array.from(expected, text))
}

/** The largest |a_i - b_i| as a fraction of the largest |b_i| (the absolute accuracy of the values). */
function gapToLargest(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let largest = 0
  let worst = 0
  for (let i = 0; i < b.length; i++) {
    largest = Math.max(largest, Math.abs(b[i] ?? 0))
    worst = Math.max(worst, Math.abs((a[i] ?? 0) - (b[i] ?? 0)))
  }
  return largest === 0 ? worst : worst / largest
}

/** The largest |a_i - b_i| / |b_i| (the relative accuracy of every value, the small ones included). */
function relativeGap(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let worst = 0
  for (let i = 0; i < b.length; i++) worst = Math.max(worst, Math.abs((a[i] ?? 0) - (b[i] ?? 0)) / Math.abs(b[i] ?? 0))
  return worst
}

describe('eighValuesKernel', () => {
  it('has the bits of the eigenvalues of the full tridiagonal QL, for every size to 24 and every structure', () => {
    for (const [, shape] of KINDS)
      for (let n = 0; n <= 24; n++) {
        const a = symmetricPart(shape(matrix(n, n, n + 1)), n)
        expectSameBits(eighValuesKernel(a, n), eighQlKernel(a, n).w)
      }
  })

  it('finds the eigenvalues 2 - 2 cos(k pi / (n + 1)) of the second-difference matrix', () => {
    const n = 40
    const a = new Float64Array(n * n)
    for (let i = 0; i < n; i++) {
      a[i * n + i] = 2
      if (i > 0) a[i * n + i - 1] = -1
      if (i < n - 1) a[i * n + i + 1] = -1
    }
    const expected = Float64Array.from({ length: n }, (_, k) => 2 - 2 * Math.cos(((k + 1) * Math.PI) / (n + 1)))
    expect(gapToLargest(eighValuesKernel(a, n), expected)).toBeLessThan(1e-14)
  })

  it('orders a repeated spectrum: a diagonal matrix, ascending', () => {
    const d = [3, -1, 3, 0, -1, 2, 3]
    const n = d.length
    const a = new Float64Array(n * n)
    d.forEach((x, i) => {
      a[i * n + i] = x
    })
    expect(Array.from(eighValuesKernel(a, n))).toEqual([-1, -1, 0, 2, 3, 3, 3])
  })

  it('leaves its input as it was', () => {
    const a = symmetricPart(matrix(9, 9, 4), 9)
    const before = a.slice()
    eighValuesKernel(a, 9)
    expectSameBits(a, before)
  })
})

describe('eigenvaluesKernel', () => {
  it('has the bits of the eigenvalues of the real Schur form, for every size to 24 and every structure', () => {
    // Every structure converges, the matrices of the extreme scales and of ones included (they stalled before the iteration
    // kept its squares and products in the double range: see the scale tests of the eigenvalues).
    let compared = 0
    for (const [, shape] of KINDS)
      for (let n = 0; n <= 24; n++) {
        const a = shape(matrix(n, n, 3 * n + 2))
        const full = schurEigenvalues(schurKernel(a, n).t, n)
        const values = eigenvaluesKernel(a, n)
        expectSameBits(values.re, full.re)
        expectSameBits(values.im, full.im)
        compared += 1
      }
    expect(compared).toBe(KINDS.length * 25)
  })

  it('finds the roots of a polynomial from its companion matrix', () => {
    // (x - 1)(x + 2)(x - 3)(x^2 - x + 2.5) = x^5 - 3 x^4 - 0.5 x^3 + 6 x^2 - 18.5 x + 15: roots 1, -2, 3 and 0.5 +- 1.5 i.
    const companion = Float64Array.from([
      3, 0.5, -6, 18.5, -15, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0,
    ])
    const { re, im } = eigenvaluesKernel(companion, 5)
    const pairs = re.map((r, i) => [r, im[i] ?? 0] as const).sort((p, q) => p[0] - q[0] || p[1] - q[1])
    const expected = [
      [-2, 0],
      [0.5, -1.5],
      [0.5, 1.5],
      [1, 0],
      [3, 0],
    ]
    pairs.forEach(([r, i], k) => {
      expect(r).toBeCloseTo(expected[k]?.[0] ?? 0, 11)
      expect(i).toBeCloseTo(expected[k]?.[1] ?? 0, 11)
    })
  })

  it('finds the seventh roots of unity as the eigenvalues of a cyclic permutation', () => {
    const n = 7
    const p = new Float64Array(n * n)
    for (let i = 0; i < n; i++) p[i * n + ((i + 1) % n)] = 1
    const { re, im } = eigenvaluesKernel(p, n)
    const expected = Array.from({ length: n }, (_, k) => [
      Math.cos((2 * Math.PI * k) / n),
      Math.sin((2 * Math.PI * k) / n),
    ])
    const sorted = (xs: readonly (readonly number[])[]): number[][] =>
      xs.map((x) => [...x]).sort((p, q) => (p[0] ?? 0) - (q[0] ?? 0) || (p[1] ?? 0) - (q[1] ?? 0))
    const got = sorted(Array.from(re, (r, i) => [r, im[i] ?? 0]))
    sorted(expected).forEach(([r, i], k) => {
      expect(got[k]?.[0]).toBeCloseTo(r ?? 0, 12)
      expect(got[k]?.[1]).toBeCloseTo(i ?? 0, 12)
    })
  })

  it('reads the diagonal of a triangular matrix, a repeated Jordan block included', () => {
    const t = Float64Array.from([2, 1, 5, 0, 2, -3, 0, 0, 7])
    const { re, im } = eigenvaluesKernel(t, 3)
    expect(Array.from(re).sort((a, b) => a - b)).toEqual([2, 2, 7])
    expect(Array.from(im)).toEqual([0, 0, 0])
  })

  it('leaves its input as it was', () => {
    const a = matrix(9, 9, 5)
    const before = a.slice()
    eigenvaluesKernel(a, 9)
    expectSameBits(a, before)
  })
})

/** The (rows, columns) shapes of the singular value checks: square, nearly square, tall and wide on both sides of the ratio of two. */
const SHAPES: readonly (readonly [number, number])[] = [
  [1, 1],
  [3, 3],
  [8, 8],
  [9, 5],
  [10, 5],
  [11, 5],
  [30, 10],
  [40, 3],
  [7, 2],
  [6, 1],
  [5, 9],
  [5, 10],
  [10, 30],
  [2, 7],
  [1, 6],
]

describe('svdValuesKernel', () => {
  it('has the bits of the singular values of the full Jacobi decomposition, for every shape and structure', () => {
    for (const [, shape] of KINDS)
      for (const [m, n] of SHAPES) {
        const a = shape(matrix(m, n, 7 * m + n))
        expectSameBits(svdValuesKernel(a, m, n), svdKernel(a, m, n).s)
      }
  })

  it('has the bits of the singular values of the full Golub-Kahan decomposition where no QR factorisation comes first', () => {
    for (const [m, n] of [
      [1, 1],
      [3, 3],
      [8, 8],
      [9, 5],
      [5, 9],
      [24, 24],
    ] as const) {
      const a = matrix(m, n, 11 * m + n)
      expectSameBits(svdValuesKernel(a, m, n, 'golub-kahan'), svdKernel(a, m, n, 'golub-kahan').s)
    }
  })

  it('has Golub-Kahan values within rounding of the Jacobi values, tall and wide included', () => {
    for (const [m, n] of SHAPES) {
      const a = matrix(m, n, 5 * m + n)
      expect(gapToLargest(svdValuesKernel(a, m, n, 'golub-kahan'), svdValuesKernel(a, m, n))).toBeLessThan(1e-14)
    }
  })

  it('keeps every singular value of a graded matrix to relative rounding (Jacobi), where Golub-Kahan keeps the large ones', () => {
    // A Hadamard matrix over two has orthonormal columns, so the matrix times diag(d) has the singular values d exactly.
    const h = [
      [1, 1, 1, 1],
      [1, -1, 1, -1],
      [1, 1, -1, -1],
      [1, -1, -1, 1],
    ]
    const d = [1, 1e-5, 1e-10, 1e-15]
    const a = Float64Array.from(h.flatMap((row) => row.map((x, j) => 0.5 * x * (d[j] ?? 0))))
    expect(relativeGap(svdValuesKernel(a, 4, 4), d)).toBeLessThan(1e-14)
    expect(gapToLargest(svdValuesKernel(a, 4, 4, 'golub-kahan'), d)).toBeLessThan(1e-15)
  })

  it('finds a rank-one matrix and a zero matrix', () => {
    const u = [1, -2, 3, 0.5, 4, -1, 2, 2]
    const v = [3, -1, 2]
    const a = Float64Array.from(u.flatMap((x) => v.map((y) => x * y)))
    const norm = Math.hypot(...u) * Math.hypot(...v)
    for (const method of ['jacobi', 'golub-kahan'] as const) {
      const s = svdValuesKernel(a, 8, 3, method)
      expect(s[0]).toBeCloseTo(norm, 13)
      expect(Math.max(s[1] ?? 0, s[2] ?? 0)).toBeLessThan(1e-15 * norm)
      expect(Array.from(svdValuesKernel(new Float64Array(24), 8, 3, method))).toEqual([0, 0, 0])
    }
  })

  it('returns no values for a matrix with no rows or no columns', () => {
    expect(svdValuesKernel(new Float64Array(0), 0, 4).length).toBe(0)
    expect(svdValuesKernel(new Float64Array(0), 3, 0, 'golub-kahan').length).toBe(0)
  })

  it('leaves its input as it was', () => {
    for (const method of ['jacobi', 'golub-kahan'] as const)
      for (const [m, n] of [
        [12, 4],
        [4, 12],
        [6, 6],
      ] as const) {
        const a = matrix(m, n, 9)
        const before = a.slice()
        svdValuesKernel(a, m, n, method)
        expectSameBits(a, before)
      }
  })
})

describe('the Jacobi SVD of a tall or wide matrix, through the triangle of its QR factorisation', () => {
  const cases: readonly (readonly [number, number])[] = [
    [12, 4],
    [40, 5],
    [100, 3],
    [7, 2],
    [4, 12],
    [5, 40],
    [2, 7],
  ]

  it.each(cases)(
    '%i x %i: reconstructs, has orthonormal factors, descending values and the sign convention',
    (m, n) => {
      const a = matrix(m, n, 13 * m + n)
      const { u, s, v } = svdKernel(a, m, n)
      const k = Math.min(m, n)
      // A = U diag(s) V^T.
      let reconstruction = 0
      for (let i = 0; i < m; i++)
        for (let j = 0; j < n; j++) {
          let x = 0
          for (let l = 0; l < k; l++) x += (u[i * k + l] ?? 0) * (s[l] ?? 0) * (v[j * k + l] ?? 0)
          reconstruction = Math.max(reconstruction, Math.abs(x - (a[i * n + j] ?? 0)))
        }
      expect(reconstruction).toBeLessThan(1e-14 * Math.max(m, n))
      const orthogonality = (x: Float64Array, rows: number): number => {
        let worst = 0
        for (let c = 0; c < k; c++)
          for (let d = 0; d <= c; d++) {
            let dot = 0
            for (let i = 0; i < rows; i++) dot += (x[i * k + c] ?? 0) * (x[i * k + d] ?? 0)
            worst = Math.max(worst, Math.abs(dot - (c === d ? 1 : 0)))
          }
        return worst
      }
      expect(orthogonality(u, m)).toBeLessThan(1e-14)
      expect(orthogonality(v, n)).toBeLessThan(1e-14)
      for (let l = 1; l < k; l++) expect(s[l] ?? 0).toBeLessThanOrEqual(s[l - 1] ?? 0)
      for (let l = 0; l < k; l++) {
        let best = 0
        for (let i = 0; i < m; i++) if (Math.abs(u[i * k + l] ?? 0) > Math.abs(best)) best = u[i * k + l] ?? 0
        expect(best).toBeGreaterThan(0)
      }
      expect(gapToLargest(s, svdKernel(a, m, n, 'golub-kahan').s)).toBeLessThan(1e-14)
    },
  )

  it('completes the left vectors of a rank-deficient tall matrix to an orthonormal set', () => {
    // Rank 2 in 30 x 6: columns 2 to 5 are combinations of the first two.
    const m = 30
    const n = 6
    const base = matrix(m, 2, 21)
    const a = new Float64Array(m * n)
    for (let i = 0; i < m; i++)
      for (let j = 0; j < n; j++) a[i * n + j] = (base[i * 2] ?? 0) * (1 + j) + (base[i * 2 + 1] ?? 0) * (j % 2)
    const { u, s } = svdKernel(a, m, n)
    expect(s[1] ?? 0).toBeGreaterThan(1e-3)
    for (let l = 2; l < n; l++) expect(s[l] ?? 0).toBeLessThan(1e-14)
    let worst = 0
    for (let c = 0; c < n; c++)
      for (let d = 0; d <= c; d++) {
        let dot = 0
        for (let i = 0; i < m; i++) dot += (u[i * n + c] ?? 0) * (u[i * n + d] ?? 0)
        worst = Math.max(worst, Math.abs(dot - (c === d ? 1 : 0)))
      }
    expect(worst).toBeLessThan(1e-13)
  })
})

describe('jacobiColumns', () => {
  it('orthogonalises the rows of the work matrix and accumulates the rotations: row c of w is A v_c', () => {
    const m = 9
    const n = 5
    const a = matrix(m, n, 31)
    const w = transposed(a, m, n)
    const vt = new Float64Array(n * n)
    for (let i = 0; i < n; i++) vt[i * n + i] = 1
    jacobiColumns(w, n, m, vt)
    for (let p = 0; p < n; p++)
      for (let q = 0; q < p; q++) {
        let dot = 0
        for (let i = 0; i < m; i++) dot += (w[p * m + i] ?? 0) * (w[q * m + i] ?? 0)
        expect(Math.abs(dot)).toBeLessThan(1e-15)
      }
    for (let c = 0; c < n; c++)
      for (let i = 0; i < m; i++) {
        let x = 0
        for (let j = 0; j < n; j++) x += (a[i * n + j] ?? 0) * (vt[c * n + j] ?? 0)
        expect(w[c * m + i] ?? 0).toBeCloseTo(x, 14)
      }
  })
})

describe('qrKernel without Q, and dgemm', () => {
  it('gives the same R, bit for bit, with and without forming Q', () => {
    for (const [m, n] of [
      [12, 4],
      [5, 5],
      [3, 8],
    ] as const) {
      const a = matrix(m, n, 17)
      expectSameBits(qrKernel(a, m, n, false).r, qrKernel(a, m, n).r)
      expect(qrKernel(a, m, n, false).q.length).toBe(0)
    }
  })

  it('multiplies by the same sums in the same order on its plain and its transposed paths', () => {
    const m = 13
    const k = 7
    const n = 9
    const a = matrix(m, k, 3)
    const b = matrix(k, n, 4)
    expectSameBits(dgemm(a, b, m, k, n), dgemm(transposed(a, m, k), b, m, k, n, { transposeA: true }))
    expectSameBits(dgemm(a, b, m, k, n), dgemm(a, transposed(b, k, n), m, k, n, { transposeB: true }))
  })
})

describe('eigvalsh, eigvals and svdvals', () => {
  const symmetric = (n: number, seed: number): Tensor => {
    const s = symmetricPart(matrix(n, n, seed), n)
    return fromStorage(s, [n, n], 'float64')
  }
  const dense = (m: number, n: number, seed: number): Tensor => fromStorage(matrix(m, n, seed), [m, n], 'float64')

  it('give the values of eigh, eig and svd to the last bit, a batch included', () => {
    const batch = stack([symmetric(6, 1), symmetric(6, 2), symmetric(6, 3)])
    expectSameBits(toFlat(eigvalsh(batch)), toFlat(eigh(batch).eigenvalues))
    for (const n of [2, 5, 12]) {
      const a = dense(n, n, n)
      const full = eig(a).values
      const values = eigvals(a)
      expectSameBits(toFlat(values.re), toFlat(full.re))
      expectSameBits(toFlat(values.im), toFlat(full.im))
    }
    for (const [m, n] of SHAPES) {
      const a = dense(m, n, m + n)
      expectSameBits(toFlat(svdvals(a)), toFlat(svd(a).s))
    }
    const stacked = stack([dense(12, 4, 1), dense(12, 4, 2)])
    expect(svdvals(stacked).shape).toEqual([2, 4])
    expectSameBits(toFlat(svdvals(stacked)), toFlat(svd(stacked).s))
  })

  it('keep the dtype of the input, and accept integer entries', () => {
    const f32 = fromStorage(Float32Array.from([2, 1, 1, 2]), [2, 2], 'float32')
    expect(eigvalsh(f32).dtype).toBe('float32')
    expect(svdvals(f32).dtype).toBe('float32')
    expect(
      toArray(
        eigvalsh([
          [2, 1],
          [1, 2],
        ]),
      ),
    ).toEqual([1.0000000000000002, 3])
    expect(
      toArray(
        svdvals([
          [3, 0],
          [0, -2],
        ]),
      ),
    ).toEqual([3, 2])
  })

  it('name themselves when the input has a non-finite entry, and refuse an asymmetric matrix', () => {
    expect(() =>
      eigvalsh([
        [1, Number.NaN],
        [Number.NaN, 1],
      ]),
    ).toThrow(/eigvalsh: .*non-finite/)
    expect(() =>
      svdvals([
        [1, Number.POSITIVE_INFINITY],
        [0, 1],
      ]),
    ).toThrow(/svdvals: .*non-finite/)
    expect(() =>
      eigvalsh([
        [1, 5],
        [0, 1],
      ]),
    ).toThrow(/not symmetric/)
    expect(() =>
      eigvalsh([
        [1, 2, 3],
        [4, 5, 6],
      ]),
    ).toThrow(/square/)
  })

  it('take the method of the singular value decomposition: Golub-Kahan values agree with the Jacobi values', () => {
    const a = dense(20, 6, 8)
    expect(gapToLargest(toFlat(svdvals(a, { method: 'golub-kahan' })), toFlat(svdvals(a)))).toBeLessThan(1e-14)
  })

  it('differentiate through the full decompositions, and agree with them under vmap', () => {
    const a = symmetric(5, 6)
    // d/dA sum of the squared eigenvalues = d/dA |A|_F^2 = 2 A (A symmetric).
    const g = grad((x: Value) => sum(square(eigvalsh(x))))(a)
    const expected = toFlat(a).map((x) => 2 * x)
    toFlat(g).forEach((x, i) => {
      expect(x).toBeCloseTo(expected[i] ?? 0, 12)
    })
    // d/dA of the nuclear norm = U V^T, the unitary factor of the polar decomposition.
    const b = dense(7, 4, 9)
    const nuclear = grad((x: Value) => sum(svdvals(x)))(b)
    toFlat(nuclear).forEach((x, i) => {
      expect(x).toBeCloseTo(toFlat(polar(b).u)[i] ?? 0, 12)
    })
    const batch = stack([symmetric(4, 1), symmetric(4, 2)])
    expectSameBits(toFlat(vmap((x: Value) => eigvalsh(x))(batch)), toFlat(eigvalsh(batch)))
    const rectangles = stack([dense(10, 3, 1), dense(10, 3, 2)])
    expectSameBits(toFlat(vmap((x: Value) => svdvals(x))(rectangles)), toFlat(svdvals(rectangles)))
    expect(toFlat(matmul(a, swapaxes(a, 0, 1))).length).toBe(25)
  })
})

describe('the spectral norm, read from the Golub-Kahan route', () => {
  const EPS = Number.EPSILON
  // norm(a, 2), the H-infinity bisection, the Lipschitz bound of a network and the spectral errors of the kernel approximations need
  // the largest singular value only: its absolute accuracy eps max(s) is the relative accuracy of the largest.
  const dense = (m: number, n: number, seed: number): Tensor => fromStorage(matrix(m, n, seed), [m, n], 'float64')

  it('norm(a, 2) is the largest singular value of the Jacobi route to a few ulps, for every shape', () => {
    for (const [m, n] of SHAPES) {
      const a = dense(m, n, m + n)
      const largest = toFlat(svdvals(a))[0] ?? 0
      expect(Math.abs(item(norm(a, 2)) - largest)).toBeLessThan(8 * EPS * largest)
    }
  })

  it('keeps the largest of a graded matrix, singular values from 1 down to 1e-12', () => {
    const { u, vh } = svd(dense(5, 5, 7))
    const graded = matmul(mul(u, [1, 1e-3, 1e-6, 1e-9, 1e-12]), vh)
    expect(Math.abs(item(norm(graded, 2)) - 1)).toBeLessThan(8 * EPS)
    // The smallest singular value, which the Golub-Kahan route cannot keep, is what ord = -2 asks for, by the Jacobi route.
    expect(Math.abs(item(norm(graded, -2)) / 1e-12 - 1)).toBeLessThan(1e-3)
  })

  it('has the gradient u1 v1^T, through the traced decomposition', () => {
    const a = dense(6, 4, 3)
    const { u, vh } = svd(a)
    const expected = toFlat(matmul(sliceAxis(u, 1, 0, 1), sliceAxis(vh, 0, 0, 1)))
    const got = toFlat(grad((x: Value) => norm(x, 2))(a))
    got.forEach((x, i) => {
      expect(Math.abs(x - (expected[i] ?? 0))).toBeLessThan(1e-10)
    })
  })
})
