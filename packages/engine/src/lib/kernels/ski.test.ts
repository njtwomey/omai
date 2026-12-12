import { describe, expect, it } from 'vitest'
import { gpRegression } from '../gp/index.ts'
import { eigvalsh, solve } from '../numerics/linalg/index.ts'
import { batchedCg, cg, toDense } from '../numerics/sparse/index.ts'
import {
  add,
  asTensor,
  eye,
  linspace,
  matmul,
  mul,
  reshape,
  sub,
  swapaxes,
  type Tensor,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import { gramGradient, rbfKernel, skiKernel, skiOperator, skiWeights, theta, withTheta } from './index.ts'

const maxAbs = (a: ArrayLike<number>): number => Math.max(...Array.from(a, Math.abs))
const grid1 = (lo: number, hi: number, m: number): number[] => Array.from(toFlat(linspace(lo, hi, m)))
const column = (lo: number, hi: number, n: number): Tensor => reshape(linspace(lo, hi, n), [n, 1]) as Tensor

describe('skiWeights', () => {
  it('has rows that sum to one and reproduce a quadratic exactly (cubic) or a line exactly (linear)', () => {
    const u = grid1(0, 4, 17)
    const x = column(0.4, 3.5, 13)
    const f = (v: number): number => 1 + 2 * v - 3 * v * v
    const nodes = asTensor(u.map((v) => [f(v)]))
    const cubic = toDense(skiWeights(x, { grid: [u] }))
    expect(
      maxAbs(toFlat(sub(matmul(cubic, asTensor(u.map(() => [1]))), asTensor(toFlat(x).map(() => [1]))))),
    ).toBeLessThan(1e-14)
    const fitted = toFlat(matmul(cubic, nodes))
    expect(maxAbs(Array.from(fitted, (v, i) => v - f(toFlat(x)[i] as number)))).toBeLessThan(1e-12)
    const linearNodes = asTensor(u.map((v) => [3 - 2 * v]))
    const linear = toDense(skiWeights(x, { grid: [u], interpolation: 'linear' }))
    const fittedLine = toFlat(matmul(linear, linearNodes))
    expect(maxAbs(Array.from(fittedLine, (v, i) => v - (3 - 2 * (toFlat(x)[i] as number))))).toBeLessThan(1e-12)
  })

  it('takes a tensor product over dimensions: 16 weights per row for cubic in two dimensions, 4 for linear', () => {
    const grid = [grid1(0, 3, 10), grid1(0, 2, 8)]
    const pts = [
      [0.9, 0.5],
      [2.1, 1.4],
    ]
    const w = skiWeights(pts, { grid })
    expect(w.shape).toEqual([2, 80])
    const rows = toArray(toDense(w)) as number[][]
    for (const r of rows) {
      expect(r.filter((v) => v !== 0).length).toBeLessThanOrEqual(16)
      expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    }
    const f = (a: number, b: number): number => (1 + a - a * a) * (2 - b + 0.5 * b * b)
    const u = grid[0] as number[]
    const v = grid[1] as number[]
    const nodes = asTensor(u.flatMap((a) => v.map((b) => [f(a, b)])))
    const fitted = toFlat(matmul(toDense(w), nodes))
    expect(maxAbs(pts.map((p, i) => (fitted[i] as number) - f(p[0] as number, p[1] as number)))).toBeLessThan(1e-12)
    const linear = toDense(skiWeights(pts, { grid, interpolation: 'linear' }))
    expect((toArray(linear) as number[][])[0]?.filter((q) => q !== 0).length).toBe(4)
  })

  it('refuses points outside the interpolable range, an uneven grid, too few nodes and a wrong dimension', () => {
    expect(() => skiWeights([[0.1]], { grid: [grid1(0, 4, 17)] })).toThrow(/outside the interpolable range/)
    expect(() => skiWeights([[4]], { grid: [grid1(0, 4, 17)] })).toThrow(/outside the interpolable range/)
    expect(() => skiWeights([[1]], { grid: [[0, 1, 2.5, 3, 4, 5]] })).toThrow(/evenly spaced/)
    expect(() => skiWeights([[1]], { grid: [[0, 1, 2]] })).toThrow(/at least 4 points/)
    expect(() => skiWeights([[1, 2]], { grid: [grid1(0, 4, 17)] })).toThrow(/must be \[n, 1\]/)
  })
})

describe('skiKernel', () => {
  const base = rbfKernel({ lengthScale: 0.3 })
  const x = column(0.1, 0.9, 25)
  const exact = base.k(x)
  const error = (m: number, interpolation: 'cubic' | 'linear'): number => {
    const k = skiKernel(base, { grid: [grid1(-0.2, 1.2, m)], interpolation })
    return maxAbs(toFlat(sub(k.k(x), exact)))
  }

  it('approaches the base kernel with the grid: the error falls about 8 times per doubling (cubic) and 4 (linear)', () => {
    const cubic = [11, 21, 41].map((m) => error(m, 'cubic'))
    expect(cubic[2]).toBeLessThan(1e-4)
    expect((cubic[0] as number) / (cubic[1] as number)).toBeGreaterThan(6)
    expect((cubic[1] as number) / (cubic[2] as number)).toBeGreaterThan(6)
    const linear = [11, 21, 41].map((m) => error(m, 'linear'))
    expect((linear[0] as number) / (linear[1] as number)).toBeGreaterThan(3)
    expect((linear[1] as number) / (linear[2] as number)).toBeGreaterThan(3)
    expect(cubic[1]).toBeLessThan((linear[1] as number) / 10)
  })

  it('is a symmetric positive semi-definite kernel whose diagonal matches its matrix, and has rectangular cross terms', () => {
    const k = skiKernel(base, { grid: [grid1(-0.2, 1.2, 21)] })
    const gram = k.k(x)
    expect(Math.min(...toFlat(eigvalsh(gram)))).toBeGreaterThan(-1e-12)
    expect(maxAbs(toFlat(sub(gram, swapaxes(gram, 0, 1))))).toBeLessThan(1e-14)
    const d = toFlat(k.diag(x))
    const m = toArray(gram) as number[][]
    for (const [i, v] of Array.from(d).entries()) expect(v).toBeCloseTo((m[i] as number[])[i] as number, 12)
    const cross = k.k(column(0.2, 0.5, 4), x)
    expect(cross.shape).toEqual([4, 25])
  })

  it('has the hyperparameters of its base kernel, and an autodiff gradient that equals a finite difference', () => {
    const k = skiKernel(base, { grid: [grid1(-0.2, 1.2, 21)] })
    const t = theta(k)
    expect(t.shape).toEqual([1])
    const { gradient } = gramGradient(k, x)
    const h = 1e-6
    const up = withTheta(k, add(t, h)).k(x)
    const down = withTheta(k, sub(t, h)).k(x)
    const fd = mul(sub(up, down), 1 / (2 * h))
    const analytic = reshape(gradient, [25, 25])
    expect(maxAbs(toFlat(sub(analytic, fd)))).toBeLessThan(1e-7)
  })

  it('serves Gaussian-process regression: the SKI predictions are within 1e-3 of the exact ones on a smooth function', () => {
    const xs = column(0.05, 0.95, 30)
    const ys = asTensor(Array.from(toFlat(xs), (v) => Math.sin(6 * v)))
    const test = column(0.2, 0.8, 9)
    const common = { alpha: 1e-2, optimise: false }
    const ref = gpRegression.with({ kernel: rbfKernel({ lengthScale: 0.3 }), ...common }).fit({ x: xs, y: ys })
    const ski = gpRegression
      .with({ kernel: skiKernel(rbfKernel({ lengthScale: 0.3 }), { grid: [grid1(-0.2, 1.2, 60)] }), ...common })
      .fit({ x: xs, y: ys })
    expect(maxAbs(toFlat(sub(ref.predict(test), ski.predict(test))))).toBeLessThan(1e-3)
  })

  it('refuses a kernel that is not stationary and a grid that cannot interpolate', () => {
    const nonStationary = skiKernel(base, { grid: [grid1(0, 1, 8)] })
    expect(() => skiKernel(nonStationary, { grid: [grid1(0, 1, 8)] })).toThrow(/stationary/)
    expect(() => skiKernel(base, { grid: [[0, 1]] })).toThrow(/at least 4 points/)
  })
})

describe('skiOperator', () => {
  it('equals the dense matrix W K_UU W plus noise: one dimension with 40 nodes (not a power of two)', () => {
    const base = rbfKernel({ lengthScale: 0.3 })
    const x = column(0.1, 0.9, 25)
    const grid = [grid1(-0.2, 1.2, 40)]
    const op = skiOperator(base, x, { grid, noise: 0.1 })
    const dense = add(skiKernel(base, { grid }).k(x), mul(eye(25), 0.1))
    const v = asTensor(Array.from({ length: 25 }, (_, i) => Math.sin(i)))
    const expected = toFlat(matmul(dense, reshape(v, [25, 1])))
    expect(maxAbs(Array.from(toFlat(op.matvec(v)), (a, i) => a - (expected[i] as number)))).toBeLessThan(1e-12)
    expect(op.shape).toEqual([25, 25])
    expect(op.nodes).toBe(40)
    const block = asTensor(Array.from({ length: 25 }, (_, i) => [Math.sin(i), Math.cos(i), 1])) as Tensor
    const viaBlock = op.block(block)
    expect(maxAbs(toFlat(sub(viaBlock, matmul(dense, block))))).toBeLessThan(1e-12)
  })

  it('equals the dense matrix in two dimensions on a 15 by 18 grid, by the block-Toeplitz embedding', () => {
    const base = rbfKernel({ lengthScale: 0.4 })
    const pts = asTensor(
      Array.from({ length: 30 }, (_, i) => [0.2 + (0.6 * ((i * 7) % 30)) / 30, 0.1 + (0.8 * ((i * 11) % 30)) / 30]),
    )
    const grid = [grid1(-0.2, 1.2, 15), grid1(-0.2, 1.2, 18)]
    const op = skiOperator(base, pts, { grid })
    const dense = skiKernel(base, { grid }).k(pts)
    const v = asTensor(Array.from({ length: 30 }, (_, i) => Math.cos(i)))
    const expected = toFlat(matmul(dense, reshape(v, [30, 1])))
    expect(maxAbs(Array.from(toFlat(op.matvec(v)), (a, i) => a - (expected[i] as number)))).toBeLessThan(1e-12)
    expect(op.nodes).toBe(270)
  })

  it('lets conjugate gradients solve (K + noise I) a = y without forming the matrix, as the dense solve does', () => {
    const base = rbfKernel({ lengthScale: 0.3 })
    const x = column(0.1, 0.9, 40)
    const grid = [grid1(-0.2, 1.2, 50)]
    const op = skiOperator(base, x, { grid, noise: 0.05 })
    const y = asTensor(Array.from({ length: 40 }, (_, i) => Math.sin(i / 3)))
    const iterative = cg(op, y, { rtol: 1e-12, maxIterations: 200 })
    const dense = add(skiKernel(base, { grid }).k(x), mul(eye(40), 0.05))
    const direct = solve(dense, y)
    expect(maxAbs(toFlat(sub(iterative.x, direct)))).toBeLessThan(1e-8)
    const block = batchedCg(op.block, reshape(y, [40, 1]), { rtol: 1e-12, maxIterations: 200 })
    expect(maxAbs(toFlat(sub(reshape(block.x, [40]), direct)))).toBeLessThan(1e-8)
  })

  it('refuses a kernel that is not stationary', () => {
    const base = rbfKernel({ lengthScale: 0.3 })
    const k = skiKernel(base, { grid: [grid1(0, 1, 8)] })
    expect(() => skiOperator(k, column(0.3, 0.6, 4), { grid: [grid1(0, 1, 8)] })).toThrow(/stationary/)
  })
})
