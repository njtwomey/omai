/**
 * The written-out derivatives of the Student-t log-likelihood against the same numbers by automatic differentiation of
 * its density: over degrees of freedom from heavy to nearly normal, scales and responses, with weights, and a
 * non-finite response.
 */

import { describe, expect, it } from 'vitest'
import { fromStorage } from '../../tensor/index.ts'
import { studentTDerivatives } from './_student-t-derivatives.ts'
import { gamlssStudentT } from './distributional.ts'
import { tensorExtendedFamily } from './extended.ts'

const family = gamlssStudentT()
const tensor = tensorExtendedFamily({
  name: 'reference',
  predictors: family.parameters.map((p) => p.name),
  links: family.parameters.map((p) => p.link),
  start: () => [0, 0, 0],
  logProb: (y, eta) => family.fromPredictors(eta).logProb(fromStorage(Float64Array.from(y), [y.length], 'float64')),
}).derivatives
const written = studentTDerivatives()

const close = (a: number, b: number, tol: number): void => {
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * (1 + Math.abs(b)))
}

describe('studentTDerivatives', () => {
  it('has the log-likelihood, gradient and Hessian of the tensor route', () => {
    const y = Float64Array.of(-6, -2.2, -0.4, 0, 0.3, 1.1, 3, 9)
    const w = Float64Array.of(1, 0.5, 2, 1, 1, 1.5, 1, 0.25)
    for (const nu of [0.7, 2, 5, 30, 400]) {
      for (const sigma of [0.3, 1, 2.5]) {
        for (const mu of [-0.5, 0.4]) {
          const n = y.length
          const eta = [
            new Float64Array(n).fill(mu),
            new Float64Array(n).fill(Math.log(sigma)),
            new Float64Array(n).fill(Math.log(nu)),
          ]
          const a = written(y, w, eta, [], 2)
          const b = tensor(y, w, eta, [], 2)
          close(a.logLik, b.logLik, 1e-12)
          for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) close(a.grad[k]?.[i] ?? 0, b.grad[k]?.[i] ?? 0, 1e-8)
          for (let k = 0; k < 6; k++) for (let i = 0; i < n; i++) close(a.hess[k]?.[i] ?? 0, b.hess[k]?.[i] ?? 0, 1e-7)
        }
      }
    }
  })

  it('gives minus infinity for a response that is not finite', () => {
    const eta = [Float64Array.of(0, 0), Float64Array.of(0, 0), Float64Array.of(1, 1)]
    expect(written(Float64Array.of(1, Number.NaN), Float64Array.of(1, 1), eta, [], 2).logLik).toBe(
      Number.NEGATIVE_INFINITY,
    )
  })
})
