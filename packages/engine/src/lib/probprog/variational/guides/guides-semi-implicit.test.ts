// The semi-implicit guide (Yin and Zhou 2018). Its objective is the K-sample surrogate bound, which is checked against what is
// known in closed form: with a linear mixing map the guide is a Gaussian, so the expected log density of its draws is minus the
// entropy of that Gaussian as K grows and minus the entropy of the conditional Gaussian at K = 0, with the bound rising between
// the two. The fits are checked on a bimodal density, whose mode weights come from a grid: the semi-implicit guide puts mass
// on both modes where a mean-field normal takes one.
import { describe, expect, it } from 'vitest'
import { compose, normal } from '../../../dists/index.ts'
import { slogdet } from '../../../numerics/linalg/index.ts'
import { adam } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import {
  add,
  cast,
  exp,
  eye,
  greater,
  item,
  linspace,
  log,
  matmul,
  mean,
  mul,
  primalOf,
  square,
  sum,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../../../tensor/index.ts'
import { type Model, sample } from '../../primitives.ts'
import { guideRatios } from '../diagnostics/guide-ratios.ts'
import { svi } from '../engines/svi.ts'
import { traceElbo } from '../estimators/elbo.ts'
import { autoNormal } from './guides.ts'
import { autoSemiImplicit } from './guides-semi-implicit.ts'

describe('the semi-implicit bound with a linear mixing map, where q is a Gaussian', () => {
  // z = loc + W^T eps + scale xi over two coordinates: a Gaussian with covariance W^T W + diag(scale^2).
  const loc = tensor([0.4, -0.3])
  const scale = tensor([0.5, 0.7])
  const W = tensor([
    [1.1, 0.4],
    [-0.3, 0.9],
  ])
  const params = { auto_loc: loc, auto_scale: scale, auto_flow_0_w: W }
  const prior: Model = () => {
    sample('a', normal(0, 1))
    sample('b', normal(0, 1))
  }
  const logTwoPiE = Math.log(2 * Math.PI) + 1
  /** minus the entropy of the conditional Gaussian N(mean, diag(scale^2)): what the bound scores at K = 0. */
  const conditional = -(logTwoPiE + item(sum(log(scale))))
  /** minus the entropy of the whole Gaussian N(loc, W^T W + diag(scale^2)): what the bound reaches as K grows. */
  const whole =
    -0.5 * (2 * logTwoPiE + item(slogdet(add(matmul(transpose(W), W), mul(eye(2), square(scale)))).logabsdet))
  /** E log q_K(z) at the guide's own draws, from `draws` of it. */
  const expectedLogQ = (inner: number, draws = 8000): number => {
    const guide = autoSemiImplicit(prior, { inner, mixing: 'linear' })
    return item(mean(guideRatios(guide, prior, { params, key: key(inner + 1), draws }).logQ))
  }

  it('scores the conditional Gaussian at K = 0 and the whole Gaussian for large K, rising in between', () => {
    const values = [0, 1, 4, 16, 64, 400].map((k) => expectedLogQ(k))
    // The sampling error of a mean of 8,000 log densities with a spread of about one is 0.012.
    expect(Math.abs((values[0] ?? 0) - conditional)).toBeLessThan(0.04)
    expect(Math.abs((values[5] ?? 0) - whole)).toBeLessThan(0.05)
    // log q_K is above log q on average and falls towards it: the bound E[log p - log q_K] rises with K.
    for (let i = 1; i < values.length; i++) expect(values[i] ?? 0).toBeLessThan((values[i - 1] ?? 0) + 0.03)
    expect(conditional).toBeGreaterThan(whole + 0.3)
  })

  it('the bound is below the ELBO of the guide at every K: here the ELBO, whose value is closed form', () => {
    // E log p(z) for the standard normal prior is -0.5 (2 log 2 pi + E |z|^2); with the Gaussian's moments that is closed form.
    const second = item(sum(square(loc))) + item(sum(add(sum(mul(W, W), 0), square(scale))))
    const logP = -0.5 * (2 * Math.log(2 * Math.PI) + second)
    const elbo = logP - whole
    for (const k of [0, 3, 30]) expect(logP - expectedLogQ(k)).toBeLessThan(elbo + 0.03)
  })
})

describe('the semi-implicit guide on a bimodal density', () => {
  // An even mixture of two Gaussians at -3 and 3, sd 0.5; its mode weights are the masses of the two halves, found on a grid.
  const target = compose.mixtureSameFamily({ probs: [0.5, 0.5] }, normal([-3, 3], 0.5))
  const bimodal: Model = () => {
    sample('z', target)
  }
  const grid = linspace(-9, 9, 4001)
  const density = exp(target.logProb(grid))
  const massAbove = item(sum(mul(density, cast(greater(grid, 0), 'float64')))) / item(sum(density))
  const lr = (t: number) => 0.03 / (1 + t / 1500)
  const share = (draws: Value): number => {
    const z = toFlat(primalOf(draws))
    return z.filter((x) => x > 0).length / z.length
  }
  const fitted = (guide: Model, particles: number) =>
    svi(bimodal, undefined, {
      key: key(1),
      guide,
      numSteps: 6000,
      optimizer: adam({ learningRate: lr }),
      elbo: traceElbo({ numParticles: particles }),
      average: 500,
    })

  it('knows the weights of the modes from the grid', () => {
    expect(massAbove).toBeCloseTo(0.5, 6)
  })

  it('places mass on both modes, with weights within 0.1 of the grid, where a mean-field normal takes one', {
    // 29 s on a laptop; the CI runners have taken 123 s on a busy shard.
    timeout: 300_000,
  }, () => {
    const guide = autoSemiImplicit(bimodal, { inner: 50, hiddenDim: 32, noiseDim: 1 })
    const r = fitted(guide, 16)
    expect(r.status).toBe('completed')
    expect(Math.abs(share(r.posterior.sample(key(5), 20000)['z'] as Value) - massAbove)).toBeLessThan(0.1)
    const meanField = fitted(autoNormal(bimodal), 8)
    const one = share(meanField.posterior.sample(key(5), 20000)['z'] as Value)
    expect(Math.min(one, 1 - one)).toBeLessThan(0.02)
  })
})
