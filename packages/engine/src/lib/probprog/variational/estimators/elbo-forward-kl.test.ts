// The forward-KL (wake-phi) estimator against references that do not use it: the closed-form gradient of KL(posterior || q) between two
// normals, the posterior of a conjugate normal (the forward-KL optimum of a Gaussian guide is moment matching), the moments of a bimodal
// posterior from a dense grid (the forward fit covers both modes, the reverse fit picks one), and the exact posterior of a binary latent.
import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../../autodiff/index.ts'
import { bernoulli, normal } from '../../../dists/index.ts'
import { adam } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import {
  add,
  exp,
  item,
  linspace,
  logsumexp,
  mul,
  sigmoid,
  square,
  sub,
  sum,
  tensor,
  type Value,
} from '../../../tensor/index.ts'
import { type Model, observe, param, sample } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import { autoNormal } from '../guides/guides.ts'
import { traceElbo } from './elbo.ts'
import { forwardKlElbo } from './elbo-forward-kl.ts'

// m ~ N(0, 1), y = 2 ~ N(m, 1): the posterior is N(1, 1/2).
const model: Model = () => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const guide = autoNormal(model)
const q = (mean: number, scale: number) => ({ m_auto_loc: tensor(mean), m_auto_scale: tensor(scale) })

describe('the forward-KL estimator', () => {
  it('has a gradient that is that of KL(posterior || q) between two normals, by the closed form', () => {
    // KL(N(mu, v) || N(m, s^2)): d/dm = (m - mu) / s^2, d/ds = 1 / s - (v + (m - mu)^2) / s^3. The mean over six keys of 3000 particles.
    const [m, s, mu, v] = [0.3, 0.9, 1, 0.5]
    const est = forwardKlElbo({ numParticles: 3000 })
    const gs = [0, 1, 2, 3, 4, 5].map((k) => {
      const f = (p: Record<string, Value>): Value => est.estimate(key(k), model, guide, undefined, p, null).loss
      const r = valueAndGrad(f)(q(m, s) as Record<string, Value>)
      return [item(r.grad['m_auto_loc'] as Value), item(r.grad['m_auto_scale'] as Value)] as const
    })
    const loc = gs.reduce((a, g) => a + g[0] / 6, 0)
    const scale = gs.reduce((a, g) => a + g[1] / 6, 0)
    expect(Math.abs(loc - (m - mu) / (s * s))).toBeLessThan(0.08)
    expect(Math.abs(scale - (1 / s - (v + (m - mu) ** 2) / s ** 3))).toBeLessThan(0.08)
  })

  it('has no gradient signal at the posterior in expectation, and the weights are equal there', () => {
    const r = forwardKlElbo({ numParticles: 16 }).estimate(key(1), model, guide, undefined, q(1, Math.SQRT1_2), null)
    expect(r.diagnostics?.['ess']).toBeCloseTo(16, 8)
    expect(r.diagnostics?.['klForward']).toBeCloseTo(0, 8)
    // The reported number is the importance estimate of the log evidence, log N(2; 0, 2).
    expect(r.elbo).toBeCloseTo(-0.5 * Math.log(4 * Math.PI) - 1, 8)
  })

  it('fits a Gaussian guide to the posterior moments of a conjugate normal (the forward-KL optimum is moment matching)', () => {
    const r = svi(model, undefined, {
      key: key(0),
      numSteps: 1500,
      guide,
      elbo: forwardKlElbo({ numParticles: 32 }),
      optimiser: adam({ learningRate: 0.02 }),
      average: 300,
    })
    expect(item(r.params['m_auto_loc'] as Value)).toBeCloseTo(1, 1)
    expect(item(r.params['m_auto_scale'] as Value)).toBeCloseTo(Math.SQRT1_2, 1)
  })

  it('refuses one particle', () => {
    expect(() => forwardKlElbo({ numParticles: 1 })).toThrow(/at least 2/)
  })
})

// z ~ N(0, 3^2), y = 4 ~ N(z^2, 1/2): two modes near z = -2 and z = 2. Its moments come from a dense grid, written out here.
const bimodal: Model = () => {
  const z = sample('z', normal(0, 3))
  observe('y', normal(mul(z, z), 0.5), 4)
}
function bimodalMoments(): { readonly mean: number; readonly sd: number } {
  const z = linspace(-8, 8, 32001)
  const logp = sub(mul(square(mul(z, 1 / 3)), -0.5), mul(square(mul(sub(4, square(z)), 2)), 0.5))
  const w = exp(sub(logp, logsumexp(logp)))
  const mean = item(sum(mul(w, z)))
  return { mean, sd: Math.sqrt(item(sum(mul(w, square(sub(z, mean)))))) }
}

describe('on a bimodal posterior', () => {
  it('covers both modes with the forward KL and picks one with the reverse KL, by a grid of the posterior', () => {
    const truth = bimodalMoments()
    expect(Math.abs(truth.mean)).toBeLessThan(1e-9)
    expect(truth.sd).toBeGreaterThan(1.9)
    const start = { guide: autoNormal(bimodal), initParams: { z_auto_loc: tensor(0.6), z_auto_scale: tensor(2) } }
    const forward = svi(bimodal, undefined, {
      key: key(0),
      numSteps: 700,
      ...start,
      elbo: forwardKlElbo({ numParticles: 32 }),
      optimiser: adam({ learningRate: 0.05 }),
      average: 200,
    })
    const reverse = svi(bimodal, undefined, {
      key: key(0),
      numSteps: 700,
      ...start,
      elbo: traceElbo({ numParticles: 4 }),
      optimiser: adam({ learningRate: 0.05 }),
    })
    const fMean = item(forward.params['z_auto_loc'] as Value)
    const fSd = item(forward.params['z_auto_scale'] as Value)
    const rMean = item(reverse.params['z_auto_loc'] as Value)
    const rSd = item(reverse.params['z_auto_scale'] as Value)
    // Forward: the mean between the modes, the standard deviation spanning both (moment matching).
    expect(Math.abs(fMean - truth.mean)).toBeLessThan(0.4)
    expect(Math.abs(fSd / truth.sd - 1)).toBeLessThan(0.15)
    // Reverse: one mode (mean near +-2) and the spread of that mode alone.
    expect(Math.abs(rMean)).toBeGreaterThan(1.5)
    expect(rSd).toBeLessThan(0.5)
  })
})

describe('with a discrete guide site', () => {
  it('fits the exact posterior of a binary latent (the draws are held constant, so no sampler is needed)', () => {
    const y = 1.3
    const lpdf = (x: number, m: number): number => -0.5 * Math.log(2 * Math.PI) - 0.5 * (x - m) ** 2
    const post = (0.4 * Math.exp(lpdf(y, 3))) / (0.4 * Math.exp(lpdf(y, 3)) + 0.6 * Math.exp(lpdf(y, 0)))
    const binary: Model = () => {
      const c = sample('c', bernoulli({ probs: 0.4 }))
      observe('y', normal(mul(c, 3), 1), y)
    }
    const binaryGuide: Model = () => {
      sample('c', bernoulli({ logits: param('l', tensor(0)) }))
    }
    const r = svi(binary, undefined, {
      key: key(0),
      numSteps: 800,
      guide: binaryGuide,
      elbo: forwardKlElbo({ numParticles: 16 }),
      optimiser: adam({ learningRate: 0.05 }),
      average: 200,
    })
    expect(item(sigmoid(r.params['l'] as Value))).toBeCloseTo(post, 1)
  })
})

describe('the wake-theta step', () => {
  it('moves a model parameter to the maximum-likelihood estimate (y | theta ~ N(theta, 2), so theta = y)', () => {
    const withTheta: Model = () => {
      const z = sample('z', normal(0, 1))
      const theta = param('theta', tensor(0))
      observe('y', normal(add(z, theta), 1), 2)
    }
    const r = svi(withTheta, undefined, {
      key: key(0),
      numSteps: 1200,
      guide: autoNormal(withTheta),
      elbo: forwardKlElbo({ numParticles: 32, modelStep: 'wake' }),
      optimiser: adam({ learningRate: 0.03 }),
      average: 300,
    })
    expect(item(r.params['theta'] as Value)).toBeCloseTo(2, 0)
  })
})
