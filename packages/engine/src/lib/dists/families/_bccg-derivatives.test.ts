/**
 * The written-out derivatives of the Box-Cox Cole-Green log-likelihood against the same numbers by automatic
 * differentiation of its density (the tensor route), over the power from far below to far above zero, through
 * zero itself, for both links of the location, with weights, and where the parameters are infeasible.
 */

import { describe, expect, it } from 'vitest'
import { fromStorage } from '../../tensor/index.ts'
import { bccgDerivatives } from './_bccg-derivatives.ts'
import { gamlssBccg } from './distributional.ts'
import { type ExtendedFamily, tensorExtendedFamily } from './extended.ts'

/** The family as the tensor route builds it, the reference. */
function reference(logMu: boolean): ExtendedFamily {
  const family = gamlssBccg({ muLink: logMu ? 'log' : 'identity' })
  return tensorExtendedFamily({
    name: 'reference',
    predictors: family.parameters.map((p) => p.name),
    links: family.parameters.map((p) => p.link),
    start: () => [0, 0, 0],
    logProb: (y, eta) => family.fromPredictors(eta).logProb(fromStorage(Float64Array.from(y), [y.length], 'float64')),
  })
}

const close = (a: number, b: number, tol: number): void => {
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * (1 + Math.abs(b)))
}

const powers = [-3, -1.5, -0.5, -0.05, -1e-4, -1e-9, 0, 1e-12, 1e-6, 0.004, 0.02, 0.3, 1, 2.5]
const scales = [0.05, 0.1, 0.3, 0.8]
const ratios = [0.2, 0.55, 0.9, 1, 1.3, 2, 4]

describe.each([false, true])('bccgDerivatives (log link of mu: %s)', (logMu) => {
  const written = bccgDerivatives(logMu)
  const tensor = reference(logMu).derivatives

  it('has the log-likelihood, gradient and Hessian of the tensor route at every power, scale and response', () => {
    const mu = 12
    for (const nu of powers) {
      for (const sigma of scales) {
        const y = Float64Array.from(ratios, (r) => r * mu)
        const n = y.length
        const eta = [
          new Float64Array(n).fill(logMu ? Math.log(mu) : mu),
          new Float64Array(n).fill(Math.log(sigma)),
          new Float64Array(n).fill(nu),
        ]
        const w = Float64Array.from(ratios, (_, i) => 0.5 + (i % 3) * 0.5)
        const a = written(y, w, eta, [], 2)
        const b = tensor(y, w, eta, [], 2)
        close(a.logLik, b.logLik, 1e-12)
        for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) close(a.grad[k]?.[i] ?? 0, b.grad[k]?.[i] ?? 0, 1e-8)
        for (let k = 0; k < 6; k++) for (let i = 0; i < n; i++) close(a.hess[k]?.[i] ?? 0, b.hess[k]?.[i] ?? 0, 1e-7)
      }
    }
  })

  it('differs from the tensor route by rounding where the predictors differ by observation', () => {
    const n = 40
    const y = Float64Array.from({ length: n }, (_, i) => 3 + ((i * 7) % 29))
    const w = new Float64Array(n).fill(1)
    const eta = [
      Float64Array.from({ length: n }, (_, i) => (logMu ? Math.log(8 + (i % 9)) : 8 + (i % 9))),
      Float64Array.from({ length: n }, (_, i) => Math.log(0.08 + 0.01 * (i % 5))),
      Float64Array.from({ length: n }, (_, i) => -1 + (2 * i) / n),
    ]
    const a = written(y, w, eta, [], 2)
    const b = tensor(y, w, eta, [], 2)
    close(a.logLik, b.logLik, 1e-12)
    for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) close(a.grad[k]?.[i] ?? 0, b.grad[k]?.[i] ?? 0, 1e-8)
    for (let k = 0; k < 6; k++) for (let i = 0; i < n; i++) close(a.hess[k]?.[i] ?? 0, b.hess[k]?.[i] ?? 0, 1e-7)
  })

  it('gives minus infinity, not an exception, for a non-positive location or response', () => {
    const w = Float64Array.of(1, 1)
    const eta = [Float64Array.of(logMu ? 0 : -1, logMu ? 0 : 2), Float64Array.of(-2, -2), Float64Array.of(0.1, 0.1)]
    if (!logMu) expect(written(Float64Array.of(5, 6), w, eta, [], 2).logLik).toBe(Number.NEGATIVE_INFINITY)
    expect(written(Float64Array.of(-5, 6), w, [eta[0] as Float64Array, ...eta.slice(1)], [], 2).logLik).toBe(
      Number.NEGATIVE_INFINITY,
    )
  })
})
