// The PDE solvers' linear-algebra helpers: the matrix-vector product written as one pass against the sparse product of the numerics
// (`spmv`) it stands in for, the shifted factor against a solve of the same matrix built from plain triplet arrays, and the
// two-dimensional heat equation under every scheme against the decay of its sine mode.
import { describe, expect, it } from 'vitest'
import { csr, fromCoo, spmv } from '../../numerics/sparse/index.ts'
import { key, normal, randint } from '../../random/index.ts'
import { fromStorage, primalOf, type Tensor, toFlat } from '../../tensor/index.ts'
import { sparseLu, sparseLuSolve } from '../ode/_sparse-lu.ts'
import { csrApply, shiftedLu } from './_linear.ts'
import { heat } from './finite-difference.ts'
import { dirichlet, grid2d, laplacian2d, neumann } from './grids.ts'

const vec = (a: ArrayLike<number>): Tensor => fromStorage(Float64Array.from(a), [a.length], 'float64')

/** A random sparse matrix of m rows and n columns with about `per` entries a row (some duplicates summed, some stored zeros). */
function randomCsr(seed: number, m: number, n: number, per: number) {
  const total = m * per
  const rows = Array.from(toFlat(randint(key(seed), [total], 0, m)))
  const cols = Array.from(toFlat(randint(key(seed + 1), [total], 0, n)))
  const values = Array.from(toFlat(normal(key(seed + 2), [total])))
  for (let i = 0; i < total; i += 7) values[i] = 0
  return fromCoo(rows, cols, vec(values), [m, n])
}

describe('csrApply is the sparse product on numbers', () => {
  it.each([
    [1, 1, 1, 1],
    [3, 5, 4, 2],
    [40, 40, 40, 5],
    [200, 150, 120, 6],
  ])('random matrix %i of %i x %i with %i entries a row', (seed, m, n, per) => {
    const a = randomCsr(seed, m, n, per)
    const x = toFlat(normal(key(seed + 9), [n]))
    const want = primalOf(spmv(a, fromStorage(Float64Array.from(x), [n], 'float64'))).data
    const got = csrApply(a, x)
    expect(got.length).toBe(m)
    for (let i = 0; i < m; i++) expect(Object.is(got[i], want[i])).toBe(true)
  })

  it('takes a plain array, and a matrix of single-precision values, as the product does', () => {
    const dense = csr([
      [0.1, 0, 2],
      [0, -3, 0.7],
    ])
    const single = { ...dense, values: fromStorage(Float32Array.from(toFlat(dense.values)), [4], 'float32') }
    const x = [0.3, -1.25, 2]
    for (const a of [dense, single]) {
      const want = primalOf(spmv(a, vec(x))).data
      const got = csrApply(a, x)
      for (let i = 0; i < 2; i++) expect(Object.is(got[i], want[i])).toBe(true)
    }
  })

  it('refuses a vector of the wrong length', () => {
    expect(() => csrApply(csr([[1, 2]]), [1, 2, 3])).toThrow(/one entry per column/)
  })
})

describe('shiftedLu factors alpha I + beta A with identity rows', () => {
  it('has the bits of the factor built from plain triplet arrays', () => {
    const grid = grid2d([0, 1], 9, [0, 1], 7)
    const d = dirichlet(0)
    const op = laplacian2d(grid, { left: d, right: d, bottom: d, top: neumann(0) }, 0.8)
    const fixed = new Set(op.fixed.map((f) => f.index))
    const vals = primalOf(op.matrix.values).data
    const rows: number[] = []
    const cols: number[] = []
    const v: number[] = []
    for (let r = 0; r < op.size; r++) {
      rows.push(r)
      cols.push(r)
      v.push(fixed.has(r) ? 1 : 1.5)
      if (fixed.has(r)) continue
      for (let e = op.matrix.indptr[r] ?? 0; e < (op.matrix.indptr[r + 1] ?? 0); e++) {
        rows.push(r)
        cols.push(op.matrix.indices[e] ?? 0)
        v.push(-0.013 * (vals[e] ?? 0))
      }
    }
    const reference = sparseLu(op.size, rows, cols, v)
    const lu = shiftedLu(op.matrix, 1.5, -0.013, fixed)
    const b = toFlat(normal(key(4), [op.size]))
    const want = sparseLuSolve(reference, b)
    const got = sparseLuSolve(lu, b)
    for (let i = 0; i < op.size; i++) expect(Object.is(got[i], want[i])).toBe(true)
  })
})

describe('the two-dimensional heat equation', () => {
  it.each(['crank-nicolson', 'implicit', 'explicit', 'theta'] as const)(
    'the %s scheme decays the sine mode as exp(-2 pi^2 t), to within a few percent',
    (scheme) => {
      const d = dirichlet(0)
      const grid = grid2d([0, 1], 21, [0, 1], 21)
      const op = laplacian2d(grid, { left: d, right: d, bottom: d, top: d })
      const u0 = vec(
        Array.from(
          { length: grid.size },
          (_, k) =>
            Math.sin(Math.PI * (grid.x.x[Math.floor(k / 21)] ?? 0)) * Math.sin(Math.PI * (grid.y.x[k % 21] ?? 0)),
        ),
      )
      const dt = scheme === 'explicit' ? 2e-4 : 5e-3
      const tEnd = 0.05
      const s = heat(op, u0, { dt, tEnd, scheme, ...(scheme === 'theta' ? { theta: 0.75 } : {}) })
      const centre = toFlat(s.u).slice(-grid.size)[10 * 21 + 10] ?? 0
      const ratio = centre / Math.exp(-2 * Math.PI ** 2 * tEnd)
      expect(ratio).toBeGreaterThan(0.96)
      expect(ratio).toBeLessThan(1.06)
    },
  )
})
