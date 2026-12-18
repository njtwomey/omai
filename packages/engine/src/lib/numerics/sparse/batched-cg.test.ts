import { describe, expect, it } from 'vitest'
import { asTensor, matmul, sub, type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { decodeState, encodeState, runAlgorithm } from '../../trace/index.ts'
import { eigh, inv } from '../linalg/index.ts'
import { batchedCg, batchedCgAlgorithm, type LanczosTridiagonal, slqLogdet } from './batched-cg.ts'

const maxAbs = (a: ArrayLike<number>): number => Math.max(...Array.from(a, Math.abs))

const A = [
  [4, 1, 0, 0, 1],
  [1, 3, 1, 0, 0],
  [0, 1, 5, 1, 0],
  [0, 0, 1, 2, 1],
  [1, 0, 0, 1, 6],
]
const B = [
  [1, 0],
  [1, 1],
  [1, -1],
  [1, 2],
  [1, 0.5],
]

const tridiagonalMatrix = (t: LanczosTridiagonal): number[][] => {
  const m = t.diagonal.length
  return Array.from({ length: m }, (_, i) =>
    Array.from({ length: m }, (_, j) =>
      i === j ? (t.diagonal[i] as number) : Math.abs(i - j) === 1 ? (t.offDiagonal[Math.min(i, j)] as number) : 0,
    ),
  )
}

describe('batchedCg', () => {
  it('solves every column of a block and reports residuals under the tolerance', () => {
    const r = batchedCg(A, B, { rtol: 1e-12 })
    const residual = sub(matmul(asTensor(A), r.x), asTensor(B))
    expect(maxAbs(toFlat(residual))).toBeLessThan(1e-10)
    expect(r.converged).toBe(true)
    expect(r.iterations).toBeLessThanOrEqual(5)
    expect(r.residualNorms.every((v) => v < 1e-10)).toBe(true)
  })

  it('gives Lanczos tridiagonal matrices whose eigenvalues are those of the matrix after n steps', () => {
    const r = batchedCg(A, B, { rtol: 1e-14, maxIterations: 5 })
    const exact = toFlat(eigh(A).eigenvalues)
    for (const t of r.lanczos) {
      expect(t.diagonal).toHaveLength(5)
      const ritz = toFlat(eigh(tridiagonalMatrix(t)).eigenvalues)
      for (let i = 0; i < 5; i++) expect(ritz[i]).toBeCloseTo(exact[i] as number, 8)
    }
  })

  it('takes one step with the exact inverse as preconditioner, and accepts the matrix as a function', () => {
    const dense = asTensor(A)
    const inverse = inv(dense)
    const exact = batchedCg(dense, B, { rtol: 1e-10, preconditioner: (block) => matmul(inverse, block) as Tensor })
    expect(exact.iterations).toBe(1)
    const viaFunction = batchedCg((block) => matmul(dense, block) as Tensor, B, { rtol: 1e-12 })
    const viaMatrix = batchedCg(A, B, { rtol: 1e-12 })
    expect(maxAbs(toFlat(sub(viaFunction.x, viaMatrix.x)))).toBeLessThan(1e-12)
  })

  it('freezes a column that has converged and leaves a zero right-hand side at zero', () => {
    const rhs = [
      [1, 0, 1],
      [0, 0, 1],
      [0, 0, 1],
      [0, 0, 1],
      [0, 0, 1],
    ]
    const r = batchedCg(A, rhs, { rtol: 1e-12 })
    expect(maxAbs(toFlat(sub(matmul(asTensor(A), r.x), asTensor(rhs))))).toBeLessThan(1e-10)
    const zeroColumn = (toArray(r.x) as number[][]).map((row) => row[1])
    expect(zeroColumn.every((v) => v === 0)).toBe(true)
    expect(r.lanczos[1]?.diagonal).toHaveLength(0)
  })

  it('is a traced algorithm: one iteration per step, residual falling to the tolerance, state that survives a JSON round trip', () => {
    const algorithm = batchedCgAlgorithm(A, B, { rtol: 1e-12 })
    const run = runAlgorithm(algorithm, { maxSteps: 20 })
    expect(run.state.iteration).toBeLessThanOrEqual(5)
    expect(run.state.residual).toBeLessThanOrEqual(1)
    const restored = decodeState(algorithm, encodeState(algorithm, run.state) as never)
    expect(restored?.alphaLog).toEqual(run.state.alphaLog)
    expect(toFlat(restored?.x as Tensor)).toEqual(toFlat(run.state.x))
    const capped = batchedCg(A, B, { rtol: 1e-12, maxIterations: 2 })
    expect(capped.iterations).toBe(2)
    expect(capped.converged).toBe(false)
  })

  it('refuses a right-hand side that is not a matrix and a matrix of the wrong size', () => {
    expect(() => batchedCg(A, [1, 2, 3, 4, 5])).toThrow(/\[n, t\]/)
    expect(() =>
      batchedCg(
        [
          [1, 0],
          [0, 1],
        ],
        B,
      ),
    ).toThrow(/must be \[5, 5\]/)
  })
})

describe('slqLogdet', () => {
  it('is exact for one probe when the quadrature runs the full length: z log(A) z against the eigendecomposition', () => {
    const z = [1, -1, 2, 0.5, -0.3]
    const r = batchedCg(
      A,
      z.map((v) => [v]),
      { rtol: 1e-14, maxIterations: 5 },
    )
    const { eigenvalues, eigenvectors } = eigh(A)
    const projected = toFlat(matmul(asTensor([z]), eigenvectors))
    const exact = Array.from(projected).reduce(
      (acc, p, i) => acc + p * p * Math.log(toFlat(eigenvalues)[i] as number),
      0,
    )
    const slq = slqLogdet(r.lanczos, r.startNorms)
    expect(slq.estimate).toBeCloseTo(exact, 9)
    expect(slq.standardError).toBe(0)
  })

  it('has the trace of the logarithm as its mean over probes and a standard error that reports their spread', () => {
    const logdet = toFlat(eigh(A).eigenvalues).reduce((acc, v) => acc + Math.log(v), 0)
    // The unit vectors as probes: each quadrature is log(A)[i, i], so five times the mean is the log-determinant.
    const probes = [
      [1, 0, 0, 0, 0],
      [0, 1, 0, 0, 0],
      [0, 0, 1, 0, 0],
      [0, 0, 0, 1, 0],
      [0, 0, 0, 0, 1],
    ]
    const r = batchedCg(A, asTensor(probes), { rtol: 1e-14, maxIterations: 5 })
    const slq = slqLogdet(r.lanczos, r.startNorms)
    expect(slq.estimate * 5).toBeCloseTo(logdet, 8)
    expect(slq.standardError).toBeGreaterThan(0)
  })

  it('refuses an empty set of probes and mismatched weights', () => {
    expect(() => slqLogdet([], [])).toThrow(/one weight per probe/)
    expect(() => slqLogdet([{ diagonal: [1], offDiagonal: [] }], [1, 2])).toThrow(/one weight per probe/)
  })
})
