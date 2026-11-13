import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { jacobian } from '../../autodiff/index.ts'
import { cholesky, choleskyLogdet, choSolve, inv } from '../../numerics/linalg/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  concat,
  div,
  einsum,
  eye,
  item,
  linspace,
  matmul,
  mul,
  ones,
  reshape,
  sin,
  sliceAxis,
  softmax,
  sum,
  tanh,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { Tanh } from '../module/activations.ts'
import { Sequential } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import type { Params } from '../module/module.ts'
import { categoricalLikelihood, gaussianLikelihood } from './elbo.ts'
import { lastLayerLaplace } from './laplace.ts'

// A regression network whose last layer is exactly the posterior mean of the Bayesian linear regression on its features: the
// Laplace approximation of that layer is then exact, and its predictive is the Bayesian linear regression predictive.
const NOISE = 0.2
const TAU = 2
const hidden = new Linear(1, 5, { key: key(0) })
const xs = reshape(linspace(-2, 2, 25), [25, 1]) as Value
const ys = add(sin(mul(xs, 1.5)), mul(normal(key(1), [25, 1]), NOISE))
const features = (x: Value): Value =>
  tanh(add(matmul(x, transpose(hidden.params['weight'] as Value)), hidden.params['bias'] as Value))
const augmented = (x: Value): Value => concat([features(x), ones([x.shape[0] ?? 0, 1])], 1)
const phi = augmented(xs)
const exactPrecision = add(div(matmul(transpose(phi), phi), NOISE ** 2), mul(eye(6), TAU))
const exactMean = matmul(inv(exactPrecision), div(matmul(transpose(phi), reshape(ys, [25, 1])), NOISE ** 2))
const exactCovariance = inv(exactPrecision)

const network = (): { readonly model: Sequential; readonly params: Params } => {
  const model = new Sequential(new Linear(1, 5, { key: key(0) }), new Tanh(), new Linear(5, 1, { key: key(7) }))
  const params: Params = {
    ...model.params,
    '2': { weight: reshape(sliceAxis(exactMean, 0, 0, 5), [1, 5]), bias: reshape(sliceAxis(exactMean, 0, 5, 6), [1]) },
  }
  return { model, params }
}

describe('last-layer Laplace of a regression network', () => {
  const { model, params } = network()
  const likelihood = gaussianLikelihood({ noise: NOISE })
  const la = lastLayerLaplace(model, params, { x: xs, y: ys }, { likelihood, priorPrecision: TAU })
  const test = reshape(tensor([-5, -1.3, 0, 0.8, 3]), [5, 1]) as Value

  it('has the Bayesian linear regression precision and covariance on the last-layer features', () => {
    expectClose(la.features(xs), phi, 1e-12)
    expectClose(la.precision, exactPrecision, 1e-12)
    expectClose(la.covariance, exactCovariance, 1e-10)
    expectClose(la.weights, transpose(exactMean), 1e-12)
  })

  it('has the exact Bayesian linear regression predictive, mean and variance, to 1e-10', () => {
    const p = la.predictive(test)
    const phiStar = augmented(test)
    expectClose(p.mean, matmul(phiStar, exactMean), 1e-10)
    const epistemic = einsum('np,pq,nq->n', phiStar, exactCovariance, phiStar)
    expectClose(reshape(p.epistemic, [5]), epistemic, 1e-10)
    expectClose(p.aleatoric, mul(ones([5, 1]), NOISE ** 2), 1e-12)
    expectClose(reshape(p.variance, [5]), add(epistemic, NOISE ** 2), 1e-10)
    expectClose(p.sd, toFlat(p.variance).map(Math.sqrt), 1e-12)
  })

  it('has the exact log marginal likelihood of the Bayesian linear regression to 1e-8', () => {
    const covariance = add(mul(eye(25), NOISE ** 2), div(matmul(phi, transpose(phi)), TAU))
    const factor = cholesky(covariance)
    const y = reshape(ys, [25, 1])
    const quadratic = item(sum(mul(y, choSolve(factor, y))))
    const exact = -0.5 * quadratic - 0.5 * item(choleskyLogdet(factor)) - 0.5 * 25 * Math.log(2 * Math.PI)
    expect(Math.abs(la.logMarginalLikelihood() - exact)).toBeLessThan(1e-8)
  })

  it('has a sampled predictive that converges to the linearised one', () => {
    const exact = la.predictive(test)
    const sampled = la.predictive(test, { form: 'sampled', samples: 6000, key: key(3) })
    expect(sampled.samples).toBe(6000)
    for (const [i, v] of toFlat(exact.epistemic).entries()) {
      const mean = toFlat(exact.mean)[i] as number
      expect(Math.abs((toFlat(sampled.mean)[i] as number) - mean)).toBeLessThan(5 * Math.sqrt(v / 6000))
      expect(Math.abs((toFlat(sampled.epistemic)[i] as number) / v - 1)).toBeLessThan(0.12)
    }
  })

  it('is more uncertain away from the data than at it', () => {
    const p = la.predictive(tensor([[0], [6]]))
    const [near, far] = toFlat(p.epistemic)
    expect(far as number).toBeGreaterThan(5 * (near as number))
  })

  it('chooses the prior precision by the marginal likelihood and rescales the posterior with it', () => {
    const wide = la.withPriorPrecision(0.01)
    const tight = la.withPriorPrecision(100)
    expectClose(wide.precision, add(la.hessian, mul(eye(6), 0.01)), 1e-12)
    expect(item(sum(wide.covariance))).toBeGreaterThan(item(sum(tight.covariance)))
    const best = la.optimisePriorPrecision()
    for (const t of [1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3])
      expect(best.logMarginalLikelihood()).toBeGreaterThanOrEqual(
        la.withPriorPrecision(t).logMarginalLikelihood() - 1e-9,
      )
  })

  it('refuses a network without a linear last layer and a likelihood without a curvature', () => {
    expect(() =>
      lastLayerLaplace(
        new Sequential(new Linear(1, 2, { key: key(0) }), new Tanh()),
        {},
        { x: xs, y: ys },
        { likelihood },
      ),
    ).toThrow(/must end in a Linear/)
    expect(() => lastLayerLaplace(model, params, { x: xs, y: ys }, { likelihood: gaussianLikelihood() })).toThrow(
      /known noise/,
    )
  })
})

describe('last-layer Laplace of a classifier', () => {
  const model = new Sequential(new Linear(2, 4, { key: key(10) }), new Tanh(), new Linear(4, 3, { key: key(11) }))
  const x = normal(key(12), [20, 2])
  const labels = tensor(Array.from({ length: 20 }, (_, i) => i % 3))
  const likelihood = categoricalLikelihood()
  const la = lastLayerLaplace(model, model.params, { x, y: labels }, { likelihood, priorPrecision: 1 })

  it('has the Gauss-Newton Hessian sum_n J_n^T (diag p - p p^T) J_n of the logits', () => {
    const phi = la.features(x)
    const w = la.weights
    const logits = (flat: Value): Value => einsum('np,cp->nc', phi, reshape(flat, [3, 5]))
    const jac = jacobian(logits)(reshape(w, [15])) as Value
    const p = softmax(logits(reshape(w, [15])), -1)
    const lambda = likelihood.curvature(logits(reshape(w, [15])))
    expectClose(
      lambda,
      add(mul(reshape(p, [20, 3, 1]), eye(3)), mul(mul(reshape(p, [20, 3, 1]), reshape(p, [20, 1, 3])), -1)),
      1e-14,
    )
    expectClose(la.hessian, einsum('ncp,ncd,ndq->pq', jac, lambda, jac), 1e-10)
  })

  it('has a probit predictive that is less confident than the trained network, and normalised', () => {
    const test = tensor([
      [0, 0],
      [3, 3],
      [-4, 2],
    ])
    const p = la.predictive(test)
    const map = softmax(einsum('np,cp->nc', la.features(test), la.weights), -1)
    for (const row of toArray(p.mean) as number[][]) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    const maxOf = (t: Value): number[] => (toArray(t) as number[][]).map((r) => Math.max(...r))
    for (const [i, m] of maxOf(p.mean).entries()) expect(m).toBeLessThan((maxOf(map)[i] as number) + 1e-12)
    expect(item(sum(p.epistemic))).toBeGreaterThan(0)
  })

  it('has a sampled predictive with a mutual information that is positive, close to the probit predictive in the mean', () => {
    const test = tensor([
      [0, 0],
      [3, 3],
    ])
    const probit = la.predictive(test)
    const sampled = la.predictive(test, { form: 'sampled', samples: 4000, key: key(5) })
    expectClose(sampled.mean, probit.mean, 0.1)
    for (const v of toFlat(sampled.mutualInformation as Value)) expect(v).toBeGreaterThan(0)
    expect(sampled.entropy?.shape).toEqual([2])
  })
})
