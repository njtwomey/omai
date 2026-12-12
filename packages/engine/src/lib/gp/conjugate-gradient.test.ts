import { describe, expect, it } from 'vitest'
import { rbfKernel } from '../kernels/index.ts'
import { cholesky, choSolve } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { add, asTensor, eye, linspace, mul, reshape, sin, sub, type Tensor, toFlat } from '../tensor/index.ts'
import { gpConjugateGradient } from './conjugate-gradient.ts'
import { logMarginalLikelihood } from './likelihood.ts'

const n = 60
const x = reshape(linspace(0, 6, n), [n, 1]) as Tensor
const y = add(sin(reshape(x, [n])), mul(normal(key(3), [n]), 0.1)) as Tensor
const kernel = rbfKernel({ lengthScale: 1 })
const dense = logMarginalLikelihood(kernel, x, y, { alpha: 0.01 })

describe('gpConjugateGradient', () => {
  it('solves K a = y to the tolerance for every preconditioner', () => {
    const gram = add(kernel.k(x), mul(eye(n), 0.01)) as Tensor
    const exact = toFlat(choSolve(cholesky(gram), y))
    for (const preconditioner of ['none', 'jacobi', { pivotedCholesky: 10 }] as const) {
      const r = gpConjugateGradient(kernel, x, y, { alpha: 0.01, preconditioner, rtol: 1e-10, maxIterations: 200 })
      expect(r.converged).toBe(true)
      const error = Math.max(...Array.from(toFlat(sub(r.solution, asTensor(exact))), Math.abs))
      expect(error).toBeLessThan(1e-6)
    }
  })

  it('is exact in the value and the log-determinant, in one iteration, when the preconditioner has the rank of the matrix', () => {
    const r = gpConjugateGradient(kernel, x, y, {
      alpha: 0.01,
      preconditioner: { pivotedCholesky: n },
      probes: 4,
      rtol: 1e-10,
    })
    expect(r.iterations).toBe(1)
    expect(r.logMarginalLikelihood).toBeCloseTo(dense.value, 6)
    expect(r.logdetStandardError).toBeLessThan(1e-8)
  })

  it('estimates the log marginal likelihood within its own standard error with a small preconditioner', () => {
    const r = gpConjugateGradient(kernel, x, y, {
      alpha: 0.01,
      preconditioner: { pivotedCholesky: 10 },
      probes: 64,
      key: key(5),
      rtol: 1e-8,
    })
    expect(r.iterations).toBeLessThan(10)
    expect(Math.abs(r.logMarginalLikelihood - dense.value)).toBeLessThan(4 * 0.5 * r.logdetStandardError + 0.05)
  })

  it('needs far fewer iterations and a far smaller log-determinant error with the pivoted Cholesky preconditioner', () => {
    const hard = rbfKernel({ lengthScale: 2 })
    const common = { alpha: 1e-4, probes: 8, key: key(1), rtol: 1e-6, maxIterations: 500 }
    const plain = gpConjugateGradient(hard, x, y, { ...common, preconditioner: 'none' })
    const jacobi = gpConjugateGradient(hard, x, y, { ...common, preconditioner: 'jacobi' })
    const pivoted = gpConjugateGradient(hard, x, y, { ...common, preconditioner: { pivotedCholesky: 10 } })
    expect(plain.converged && jacobi.converged && pivoted.converged).toBe(true)
    expect(pivoted.iterations).toBeLessThan(plain.iterations / 5)
    expect(pivoted.logdetStandardError).toBeLessThan(plain.logdetStandardError / 100)
  })

  it('has a gradient that approaches the exact one as the probes increase', () => {
    const r = gpConjugateGradient(kernel, x, y, {
      alpha: 0.01,
      preconditioner: { pivotedCholesky: 10 },
      probes: 2048,
      key: key(5),
      rtol: 1e-8,
    })
    const g = toFlat(r.gradient)
    expect(g).toHaveLength(1)
    expect(Math.abs((g[0] as number) - (dense.gradient[0] as number))).toBeLessThan(
      0.08 * Math.abs(dense.gradient[0] as number),
    )
  })

  it('evaluates at a given theta as the kernel with those hyperparameters, and repeats exactly for one key', () => {
    const a = gpConjugateGradient(kernel, x, y, { alpha: 0.01, theta: [Math.log(1.5)], key: key(2) })
    const b = gpConjugateGradient(rbfKernel({ lengthScale: 1.5 }), x, y, { alpha: 0.01, key: key(2) })
    expect(a.logMarginalLikelihood).toBeCloseTo(b.logMarginalLikelihood, 12)
    const c = gpConjugateGradient(kernel, x, y, { alpha: 0.01, key: key(2) })
    const d = gpConjugateGradient(kernel, x, y, { alpha: 0.01, key: key(3) })
    expect(c.logMarginalLikelihood).not.toBe(d.logMarginalLikelihood)
  })

  it('refuses a wrong-shaped y, a noise that is not positive and no probes', () => {
    expect(() => gpConjugateGradient(kernel, x, [1, 2, 3])).toThrow(/y must be/)
    expect(() => gpConjugateGradient(kernel, x, y, { alpha: 0 })).toThrow(/alpha must be positive/)
    expect(() => gpConjugateGradient(kernel, x, y, { probes: 0 })).toThrow(/probes/)
  })
})
