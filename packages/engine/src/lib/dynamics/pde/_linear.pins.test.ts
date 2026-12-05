// The PDE solvers after the sparse factor was packed and the matrix-vector product written as one pass, pinned bit for bit: the
// product against the sparse product of the numerics (`spmv`) it stands in for, the shifted factor against a solve of the same
// matrix built from plain triplet arrays, and the whole solutions of the heat equation (explicit, implicit, Crank-Nicolson, theta,
// mixed boundary conditions), the wave equation, the Poisson problem by each method, the finite elements (steady and heat) and
// the Fokker-Planck solvers by a hash of every value, taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { bitExact, bitsPin, tapePin, trajectoryPin } from '../../../testing/pins.ts'
import { csr, fromCoo, spmv } from '../../numerics/sparse/index.ts'
import { key, normal, randint } from '../../random/index.ts'
import { fromStorage, primalOf, type Tensor, toFlat } from '../../tensor/index.ts'
import { sparseLu, sparseLuSolve } from '../ode/_sparse-lu.ts'
import { csrApply, shiftedLu } from './_linear.ts'
import { heat, heat1d, heatAlgorithm, poisson, wave1d } from './finite-difference.ts'
import { assemble1d, assemble2d, heatFem, rectangleMesh, solveFem } from './finite-element.ts'
import { fokkerPlanck, stationaryDensity, stationaryDensityDiscrete } from './fokker-planck.ts'
import { dirichlet, grid1d, grid2d, laplacian2d, neumann, robin } from './grids.ts'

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

const PINS: Record<string, string> = {
  'Fokker-Planck Ornstein-Uhlenbeck': '9d5503ba263d4e22',
  'Fokker-Planck state-dependent diffusion': '2e9cd3f5c0a11393',
  'finite elements 1-D P1': '96d83757b26b967f',
  'finite elements 1-D P2': 'c4e61a632b3f21df',
  'finite elements 2-D': 'b43b80001fb55c46',
  'finite elements 2-D with boundary data': 'd7146fe601d77ece',
  'finite elements heat theta 1': '9ca62a546a09b5ba',
  'finite elements heat theta 1/2': '5e5d0c3f97afb58f',
  'heat 1-D implicit': 'addc409008332cea',
  'heat 2-D Crank-Nicolson/states': '10 converged 81f4073e1855d98a',
  'heat 2-D Crank-Nicolson/tape': '10 converged 316fd327eea27ebd',
  'heat 2-D crank-nicolson': '535906bce02a4fee',
  'heat 2-D explicit': '8d4282b5134888f1',
  'heat 2-D implicit': 'e6a9f66bbcea65e1',
  'heat 2-D mixed': 'dccaaeb09871ac22',
  'heat 2-D theta': '0faa5efa2454404a',
  'poisson 1-D Dirichlet and Neumann': '9e4134e321124a9b 330',
  'poisson cg': '0da2494c8b4484f6 50',
  'poisson gauss-seidel': 'dc12b218e7db67f6 200',
  'poisson jacobi': '87488b2c5e63ede6 200',
  'poisson multigrid': '0b7b495ab201235c 9',
  'poisson sor': '06f1f0483f68ca26 72',
  'stationary density': '6a1bcb9303c129cf',
  'stationary density, discrete': 'e9dc61d89b978eb4',
  'wave 1-D': '902f0e3e9ed82c62',
}

function solutionPins(): Record<string, string> {
  const out: Record<string, string> = {}
  const d = dirichlet(0)
  const grid = grid2d([0, 1], 21, [0, 1], 21)
  const op = laplacian2d(grid, { left: d, right: d, bottom: d, top: d })
  const u0 = vec(
    Array.from(
      { length: grid.size },
      (_, k) =>
        Math.sin(Math.PI * (grid.x.x[Math.floor(k / 21)] ?? 0)) * Math.sin(2 * Math.PI * (grid.y.x[k % 21] ?? 0)) +
        (k % 7) * 0.01,
    ),
  )
  const source = (i: number, t: number): number => (i % 11 === 0 ? Math.cos(t) : 0)
  for (const scheme of ['crank-nicolson', 'implicit', 'explicit', 'theta'] as const) {
    const dt = scheme === 'explicit' ? 2e-4 : 5e-3
    const options = { dt, tEnd: 40 * dt, scheme, source, ...(scheme === 'theta' ? { theta: 0.75 } : {}) }
    const s = heat(op, u0, options)
    out[`heat 2-D ${scheme}`] = bitsPin([s.u, vec(s.t)])
  }
  out['heat 2-D Crank-Nicolson/states'] = trajectoryPin(heatAlgorithm(op, u0, { dt: 5e-3, tEnd: 0.05, source }), 12)
  out['heat 2-D Crank-Nicolson/tape'] = tapePin(heatAlgorithm(op, u0, { dt: 5e-3, tEnd: 0.05, source }), 12)
  const mixed = laplacian2d(grid, { left: neumann(0), right: robin(1, 2, 0.5), bottom: d, top: neumann(0) }, 0.7)
  out['heat 2-D mixed'] = bitsPin([heat(mixed, u0, { dt: 5e-3, tEnd: 0.1, scheme: 'crank-nicolson' }).u])
  const g1 = grid1d(0, 1, 101)
  const implicit1d = heat1d((x) => Math.sin(Math.PI * x), g1, {
    dt: 1e-3,
    tEnd: 0.1,
    scheme: 'implicit',
    left: dirichlet(1),
    right: neumann(0),
  })
  out['heat 1-D implicit'] = bitsPin([implicit1d.u])
  const wave = wave1d(
    (x) => Math.exp(-100 * (x - 0.5) ** 2),
    () => 0,
    g1,
    {
      dt: 5e-3,
      tEnd: 0.5,
      left: dirichlet(0),
      right: dirichlet(0),
    },
  )
  out['wave 1-D'] = bitsPin([wave.u])
  const g9 = grid2d([0, 1], 17, [0, 1], 17)
  for (const method of ['cg', 'jacobi', 'gauss-seidel', 'sor', 'multigrid'] as const) {
    const r = poisson(
      (x, y) => Math.sin(3 * x) * y,
      g9,
      { left: d, right: d, bottom: d, top: d },
      { method, maxIterations: 200 },
    )
    out[`poisson ${method}`] = `${bitsPin([r.u, vec(r.residualHistory)])} ${r.iterations}`
  }
  const mixed1d = poisson(() => 2, grid1d(0, 1, 33), [dirichlet(), neumann(1)], { method: 'cg' })
  out['poisson 1-D Dirichlet and Neumann'] =
    `${bitsPin([mixed1d.u, vec(mixed1d.residualHistory)])} ${mixed1d.iterations}`

  const mesh = Array.from({ length: 33 }, (_, i) => i / 32)
  for (const order of [1, 2] as const) {
    const sys = assemble1d(mesh, { k: (x) => 1 + x, c: 2, f: (x) => Math.sin(3 * x) }, order)
    out[`finite elements 1-D P${order}`] = bitsPin([solveFem(sys)])
  }
  const sys2 = assemble2d(rectangleMesh([0, 1], 12, [0, 1], 12))
  out['finite elements 2-D with boundary data'] = bitsPin([
    solveFem(sys2, (x, y) => (x ?? 0) * (y ?? 0) + Math.sin(2 * (x ?? 0))),
  ])
  out['finite elements 2-D'] = bitsPin([solveFem(sys2)])
  const start = (x?: number, y?: number): number => Math.sin(Math.PI * (x ?? 0)) * Math.sin(Math.PI * (y ?? 0))
  out['finite elements heat theta 1/2'] = bitsPin([heatFem(sys2, start, { dt: 0.005, tEnd: 0.05, theta: 0.5 }).u])
  out['finite elements heat theta 1'] = bitsPin([heatFem(sys2, start, { dt: 0.005, tEnd: 0.05, theta: 1 }).u])

  const ou = { drift: (x: number) => -2 * x, sigma: () => 1 }
  const ev = fokkerPlanck(ou, (x) => Math.exp(-((x - 1) ** 2) / 0.02), [-4, 4], 400, { dt: 0.005, tEnd: 0.5 })
  out['Fokker-Planck Ornstein-Uhlenbeck'] = bitsPin([ev.p, vec(ev.mean), vec(ev.variance)])
  const swing = { drift: (x: number) => Math.sin(x), sigma: (x: number) => 1 + 0.5 * Math.cos(x) }
  const ev2 = fokkerPlanck(swing, (x) => Math.exp(-(x ** 2)), [-3, 3], 150, { dt: 0.01, tEnd: 0.3 })
  out['Fokker-Planck state-dependent diffusion'] = bitsPin([ev2.p])
  out['stationary density, discrete'] = bitsPin([vec(stationaryDensityDiscrete(ou, [-3, 3], 120).p)])
  out['stationary density'] = bitsPin([vec(stationaryDensity(ou, [-3, 3], 501).p)])
  return out
}

describe.skipIf(!bitExact)('PDE solutions, pinned', () => {
  it('their whole solutions keep their bits', () => {
    expect(solutionPins()).toEqual(PINS)
  })
})
