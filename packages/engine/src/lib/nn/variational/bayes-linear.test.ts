import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { gradCheck, valueAndGrad } from '../../autodiff/index.ts'
import { xy } from '../../data/index.ts'
import { inv } from '../../numerics/linalg/index.ts'
import { adam } from '../../optim/index.ts'
import { foldIn, key, normal } from '../../random/index.ts'
import {
  add,
  concat,
  div,
  eye,
  full,
  item,
  matmul,
  mul,
  ones,
  reshape,
  softplus,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  treeFlatten,
  type Value,
} from '../../tensor/index.ts'
import { fit } from '../training/fit.ts'
import { BayesLinear } from './bayes-linear.ts'
import { bayesianElbo, gaussianLikelihood, klPenalty, meanNll } from './elbo.ts'
import { bayesEstimators, flipout, localReparameterisation, weightSampling } from './forward.ts'

// A Bayesian linear regression with a known noise and a Gaussian prior: the posterior is Gaussian with precision
// P = Phi^T Phi / sigma^2 + I / s^2 and mean P^-1 Phi^T y / sigma^2, and the mean-field optimum has the same mean and the
// variances 1 / P_ii.
const N = 30
const NOISE = 0.5
const PRIOR = 2
const x = normal(key(1), [N, 2])
const phi = concat([x, ones([N, 1])], 1)
const y = add(matmul(phi, tensor([1.5, -2, 0.7])), mul(normal(key(2), [N]), NOISE))
const precision = add(div(matmul(transpose(phi), phi), NOISE ** 2), mul(eye(3), 1 / PRIOR ** 2))
const exactMean = toFlat(matmul(inv(precision), div(matmul(transpose(phi), y), NOISE ** 2)))
const exactSd = Array.from(toFlat(matmul(precision, eye(3))))
  .filter((_, i) => i % 4 === 0)
  .map((p) => 1 / Math.sqrt(p))
const likelihood = gaussianLikelihood({ noise: NOISE })

type Tree = Record<string, Value>
const scales = (p: Tree): Value => softplus(concat([reshape(p['weight_rho'] as Value, [2]), p['bias_rho'] as Value]))
const means = (p: Tree): Value => concat([reshape(p['weight_mu'] as Value, [2]), p['bias_mu'] as Value])

/** The exact expected data term E_q[-sum log N(y_n | phi_n theta, sigma^2)] of the Gaussian posterior with these parameters. */
function exactNll(p: Tree): Value {
  const residual = sub(y, matmul(phi, means(p)))
  const spread = matmul(square(phi), square(scales(p)))
  return add(N * 0.5 * Math.log(2 * Math.PI * NOISE ** 2), div(add(sum(square(residual)), sum(spread)), 2 * NOISE ** 2))
}

/** The exact KL from a mean-field Gaussian to N(0, PRIOR^2), written out with plain numbers. */
function plainKl(mu: ArrayLike<number>, sd: ArrayLike<number>, prior: number, priorMean = 0): number {
  let total = 0
  for (let i = 0; i < mu.length; i++) {
    const m = mu[i] as number
    const s = sd[i] as number
    total += Math.log(prior / s) + (s * s + (m - priorMean) ** 2) / (2 * prior * prior) - 0.5
  }
  return total
}

const layerOf = (estimator: 'weight' | 'local' | 'flipout'): BayesLinear =>
  new BayesLinear(2, 1, { priorScale: PRIOR, estimator, initialScale: 0.3, key: key(3) })

const flatten = (tree: Record<string, unknown>): number[] =>
  treeFlatten(tree).leaves.flatMap((v) => Array.from(toFlat(v as Value)))

describe('BayesLinear', () => {
  it('has the parameters of a mean and a scale per weight and bias, and an eval mode at the means', () => {
    const layer = new BayesLinear(3, 2, { key: key(0) })
    expect(Object.keys(layer.params).sort()).toEqual(['bias_mu', 'bias_rho', 'weight_mu', 'weight_rho'])
    expect(layer.parameterCount()).toBe(2 * (6 + 2))
    expect(new BayesLinear(3, 2, { bias: false, key: key(0) }).parameterCount()).toBe(12)
    const input = tensor([[1, 2, 3]])
    const mean = add(matmul(input, transpose(layer.params['weight_mu'] as Value)), layer.params['bias_mu'] as Value)
    expectClose(layer.forward(input, { train: false }) as Value, mean, 1e-14)
    // the initial scale is the one asked for, under both parameterisations
    expectClose(softplus(layer.params['weight_rho'] as Value), full([2, 3], 0.05), 1e-12)
    const logLayer = new BayesLinear(3, 2, { parameterisation: 'log', initialScale: 0.2, key: key(0) })
    expectClose(logLayer.scales(logLayer.params), full([8], 0.2), 1e-12)
  })

  it('needs a key to draw weights in training mode and rejects a wrong input width', () => {
    const layer = new BayesLinear(2, 1, { key: key(0) })
    expect(() => layer.apply(layer.params, tensor([[1, 2]]), { train: true })).toThrow(/needs ctx.key/)
    expect(() => layer.outputShape([4, 3])).toThrow(/expected 2 input features/)
    expect(() => new BayesLinear(2, 1, { priorScale: 0 })).toThrow(/priorScale must be positive/)
  })

  it('has the closed-form KL to the prior, for either parameterisation and any prior', () => {
    for (const parameterisation of ['softplus', 'log'] as const) {
      const layer = new BayesLinear(2, 3, { priorScale: 0.7, priorMean: 0.2, parameterisation, key: key(4) })
      const p = {
        weight_mu: normal(key(5), [3, 2]),
        weight_rho: normal(key(6), [3, 2], { scale: 0.4 }),
        bias_mu: normal(key(7), [3]),
        bias_rho: normal(key(8), [3], { scale: 0.4 }),
      }
      const scaleValues = (r: Value): number[] =>
        Array.from(toFlat(r)).map((v) => (parameterisation === 'log' ? Math.exp(v) : Math.log1p(Math.exp(v))))
      const mu = [...toFlat(p.weight_mu), ...toFlat(p.bias_mu)]
      const s = [...scaleValues(p.weight_rho), ...scaleValues(p.bias_rho)]
      expect(Math.abs(item(layer.kl(p)) - plainKl(mu, s, 0.7, 0.2))).toBeLessThan(1e-12)
    }
  })

  it('has zero KL where the posterior is the prior, and a KL that grows with the scale and the distance', () => {
    const layer = new BayesLinear(2, 1, { priorScale: 1, parameterisation: 'log', key: key(0) })
    const atPrior = {
      weight_mu: tensor([[0, 0]]),
      weight_rho: tensor([[0, 0]]),
      bias_mu: tensor([0]),
      bias_rho: tensor([0]),
    }
    expect(Math.abs(item(layer.kl(atPrior)))).toBeLessThan(1e-15)
    expect(item(layer.kl({ ...atPrior, weight_mu: tensor([[1, 0]]) }))).toBeCloseTo(0.5, 12)
    expect(item(layer.kl({ ...atPrior, weight_rho: tensor([[Math.log(0.5), 0]]) }))).toBeCloseTo(
      Math.log(2) + (0.25 - 1) / 2,
      12,
    )
  })

  it('exposes the three forward estimators as a slot', () => {
    expect(bayesEstimators.names).toEqual(['weight', 'local', 'flipout'])
    expect(bayesEstimators.make({ kind: 'flipout' })).toBe(flipout)
    expect(bayesEstimators.make({ kind: 'weight' })).toBe(weightSampling)
    expect(bayesEstimators.make(undefined)).toBe(localReparameterisation)
    expect(bayesEstimators.where((p) => p.samplesPreActivations)).toEqual(['local'])
  })
})

describe('the forward estimators on a linear layer', () => {
  const x0 = tensor([toFlat(x).slice(0, 2)])
  const draws = (estimator: 'weight' | 'local' | 'flipout', input: Value, count: number): number[][] => {
    const layer = layerOf(estimator)
    return Array.from({ length: count }, (_, s) =>
      Array.from(toFlat(layer.apply(layer.params, input, { train: true, key: foldIn(key(11), s) }))),
    )
  }
  const moments = (rows: number[][], column: number): { mean: number; variance: number } => {
    const v = rows.map((r) => r[column] as number)
    const mean = v.reduce((a, b) => a + b, 0) / v.length
    return { mean, variance: v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1) }
  }

  it.each(['weight', 'local', 'flipout'] as const)(
    '%s: every example has the Gaussian pre-activation of the layer',
    (name) => {
      const layer = layerOf(name)
      const q = layer.posterior(layer.params)
      const mean = item(add(matmul(x0, transpose(q.weightMean)), q.biasMean as Value))
      const variance = item(add(matmul(square(x0), transpose(square(q.weightScale))), square(q.biasScale as Value)))
      const rows = draws(name, x0, 4000)
      const m = moments(rows, 0)
      expect(Math.abs(m.mean - mean)).toBeLessThan(5 * Math.sqrt(variance / 4000))
      expect(Math.abs(m.variance / variance - 1)).toBeLessThan(0.15)
    },
  )

  it('differ in how the examples of a batch share their noise: one draw, independent, or decorrelated by signs', () => {
    // the same input twice: weight sampling gives the two copies the same output, the others independent noise
    const twice = concat([x0, x0], 0)
    const correlation = (name: 'weight' | 'local' | 'flipout'): number => {
      const rows = draws(name, twice, 3000)
      const a = moments(rows, 0)
      const b = moments(rows, 1)
      const cov =
        rows.reduce((s, r) => s + ((r[0] as number) - a.mean) * ((r[1] as number) - b.mean), 0) / (rows.length - 1)
      return cov / Math.sqrt(a.variance * b.variance)
    }
    expect(correlation('weight')).toBeGreaterThan(0.999)
    expect(Math.abs(correlation('local'))).toBeLessThan(0.07)
    expect(Math.abs(correlation('flipout'))).toBeLessThan(0.07)
  })

  it('give the same output at zero scale, equal to the layer at the means', () => {
    const q = {
      weightMean: tensor([[1, -2]]),
      weightScale: tensor([[0, 0]]),
      biasMean: tensor([0.5]),
      biasScale: tensor([0]),
    }
    for (const f of [weightSampling, localReparameterisation, flipout])
      expectClose(
        f(
          tensor([
            [1, 1],
            [2, 0],
          ]),
          q,
          key(0),
        ),
        tensor([[-0.5], [2.5]]),
        1e-10,
      )
  })
})

describe('the ELBO of a one-layer network against Bayesian linear regression', () => {
  it('has the closed-form value at fixed parameters: KL, data term and ELBO to 1e-8', () => {
    const layer = layerOf('local')
    const p = {
      weight_mu: tensor([[1.4, -1.9]]),
      weight_rho: tensor([[-2.5, -2.2]]),
      bias_mu: tensor([0.6]),
      bias_rho: tensor([-2.8]),
    }
    const sd = [...toFlat(softplus(p.weight_rho)), ...toFlat(softplus(p.bias_rho))]
    const mu = [1.4, -1.9, 0.6]
    // the scales are small, so the Monte Carlo noise of one draw is of the order of the posterior spread: compare the
    // data term at the means plus the spread term, which a draw reproduces up to that noise, and the KL exactly
    const klExact = plainKl(mu, sd, PRIOR)
    expect(Math.abs(item(layer.kl(p)) - klExact)).toBeLessThan(1e-8)
    expect(Math.abs(item(exactNll(p)) - exactNllByHand(mu, sd))).toBeLessThan(1e-8)
    // a pass at (almost) zero scale is deterministic: the ELBO of the draw is the closed form
    const tiny = { ...p, weight_rho: tensor([[-30, -30]]), bias_rho: tensor([-30]) }
    const terms = bayesianElbo(layer, tiny, { x, y }, { likelihood, key: key(1) })
    const tinySd = [Math.log1p(Math.exp(-30)), Math.log1p(Math.exp(-30)), Math.log1p(Math.exp(-30))]
    expect(Math.abs(item(terms.nll) - exactNllByHand(mu, tinySd))).toBeLessThan(1e-8)
    expect(Math.abs(item(terms.kl) - plainKl(mu, tinySd, PRIOR))).toBeLessThan(1e-8)
    expect(Math.abs(item(terms.elbo) + exactNllByHand(mu, tinySd) + plainKl(mu, tinySd, PRIOR))).toBeLessThan(1e-8)
    expect(Math.abs(item(terms.loss) - item(terms.nll) - item(terms.kl))).toBeLessThan(1e-12)
  })

  it('scales the data term to the whole data set and weights the KL', () => {
    const layer = layerOf('local')
    const batch = { x, y }
    const full = bayesianElbo(layer, layer.params, batch, { likelihood, key: key(1) })
    const doubled = bayesianElbo(layer, layer.params, batch, {
      likelihood,
      dataSize: 2 * N,
      klWeight: 0.5,
      key: key(1),
    })
    expect(item(doubled.nll)).toBeCloseTo(2 * item(full.nll), 10)
    expect(item(doubled.loss)).toBeCloseTo(2 * item(full.nll) + 0.5 * item(full.kl), 10)
    expect(item(doubled.elbo)).toBeCloseTo(-(2 * item(full.nll) + item(full.kl)), 10)
  })

  it('has the same expected data term and gradient under every estimator, equal to the exact ones', () => {
    const count = 2500
    const exact = valueAndGrad(exactNll as (p: Tree) => Value)(layerOf('local').params as Tree)
    const exactGrad = flatten(exact.grad)
    for (const name of ['weight', 'local', 'flipout'] as const) {
      const layer = layerOf(name)
      const stats = runningStats()
      for (let s = 0; s < count; s++) {
        const { value, grad } = valueAndGrad(
          (p: Tree) => bayesianElbo(layer, p, { x, y }, { likelihood, key: foldIn(key(21), s) }).nll,
        )(layer.params as Tree)
        stats.add([item(value), ...flatten(grad)])
      }
      const { mean, se } = stats.summary()
      expect(Math.abs((mean[0] as number) - item(exact.value)), `${name} value`).toBeLessThan(5 * (se[0] as number))
      for (const [i, g] of exactGrad.entries())
        expect(Math.abs((mean[i + 1] as number) - g), `${name} gradient ${i}`).toBeLessThan(5 * (se[i + 1] as number))
    }
  })

  it('has lower gradient variance under local reparameterisation than under weight sampling, and flipout in between', () => {
    const count = 1500
    const variances = (name: 'weight' | 'local' | 'flipout'): number[] => {
      const layer = layerOf(name)
      const stats = runningStats()
      for (let s = 0; s < count; s++) {
        const { grad } = valueAndGrad(
          (p: Tree) => bayesianElbo(layer, p, { x, y }, { likelihood, key: foldIn(key(31), s) }).nll,
        )(layer.params as Tree)
        stats.add(flatten(grad))
      }
      return stats.summary().variance
    }
    const weight = variances('weight')
    const local = variances('local')
    const flip = variances('flipout')
    // parameters in tree order: bias_mu, bias_rho, weight_mu (2), weight_rho (2)
    const total = (v: number[]): number => v.reduce((a, b) => a + b, 0)
    expect(total(weight) / total(local)).toBeGreaterThan(5)
    expect(total(local)).toBeLessThan(total(flip))
    expect(total(flip)).toBeLessThan(total(weight))
    // the bias mean is where the draws of all the examples add up
    expect((weight[0] as number) / (local[0] as number)).toBeGreaterThan(8)
  })

  it('passes a finite-difference gradient check for every estimator, in the means and in the scales', () => {
    for (const name of ['weight', 'local', 'flipout'] as const) {
      const layer = layerOf(name)
      const fixed = layer.params as Tree
      const nll = (p: Tree): Value => bayesianElbo(layer, p, { x, y }, { likelihood, key: key(41) }).loss
      expect(gradCheck((m) => nll({ ...fixed, weight_mu: m }), fixed['weight_mu'] as Value).failures, name).toEqual([])
      expect(gradCheck((m) => nll({ ...fixed, bias_mu: m }), fixed['bias_mu'] as Value).failures, name).toEqual([])
      expect(gradCheck((r) => nll({ ...fixed, weight_rho: r }), fixed['weight_rho'] as Value).failures, name).toEqual(
        [],
      )
      expect(gradCheck((r) => nll({ ...fixed, bias_rho: r }), fixed['bias_rho'] as Value).failures, name).toEqual([])
    }
  })

  it('trained by Bayes by Backprop with local reparameterisation reaches the exact posterior mean and diagonal precision sds', () => {
    const model = layerOf('local')
    const r = fit(model, xy(x, y), {
      loss: meanNll(likelihood),
      penalty: klPenalty(model, { dataSize: N }),
      optimizer: adam({ learningRate: (t: number) => 0.05 / (1 + t / 300) }),
      epochs: 6000,
      key: key(5),
    })
    const mu = [...toFlat(r.params['weight_mu'] as Value), ...toFlat(r.params['bias_mu'] as Value)]
    const sd = [
      ...toFlat(softplus(r.params['weight_rho'] as Value)),
      ...toFlat(softplus(r.params['bias_rho'] as Value)),
    ]
    for (const [i, m] of mu.entries())
      expect(Math.abs(m - (exactMean[i] as number)) / (exactSd[i] as number), `mean ${i}`).toBeLessThan(0.15)
    for (const [i, s] of sd.entries()) expect(Math.abs(s / (exactSd[i] as number) - 1), `sd ${i}`).toBeLessThan(0.06)
    expect(r.status).toBe('completed')
  })
})

/** The expected data term for plain numbers: the same closed form as `exactNll`, written out by hand. */
function exactNllByHand(mu: readonly number[], sd: readonly number[]): number {
  const rows = toArray(phi) as number[][]
  const targets = Array.from(toFlat(y))
  let total = (N / 2) * Math.log(2 * Math.PI * NOISE ** 2)
  rows.forEach((row, n) => {
    const fitted = row.reduce((a, v, i) => a + v * (mu[i] as number), 0)
    const spread = row.reduce((a, v, i) => a + v * v * (sd[i] as number) ** 2, 0)
    total += (((targets[n] as number) - fitted) ** 2 + spread) / (2 * NOISE ** 2)
  })
  return total
}

/** Running mean, variance and standard error of the mean of vectors, from sums. */
function runningStats(): {
  add(v: readonly number[]): void
  summary(): { mean: number[]; variance: number[]; se: number[] }
} {
  let n = 0
  let sum1: number[] = []
  let sum2: number[] = []
  return {
    add: (v) => {
      if (sum1.length === 0) {
        sum1 = v.map(() => 0)
        sum2 = v.map(() => 0)
      }
      n++
      v.forEach((a, i) => {
        sum1[i] = (sum1[i] as number) + a
        sum2[i] = (sum2[i] as number) + a * a
      })
    },
    summary: () => {
      const mean = sum1.map((s) => s / n)
      const variance = sum2.map((s, i) => (s - n * (mean[i] as number) ** 2) / (n - 1))
      return { mean, variance, se: variance.map((v) => Math.sqrt(v / n)) }
    },
  }
}
