// The mean-field ELBO on a model with discrete latents: the assignments are summed out (not drawn from the prior, as they were
// until wave 2b), the continuous latents keep their closed-form KL. References written here: the exact ELBO of a mixture at a
// guide draw by brute force over the assignments, the plain estimator on the same model, and a dense trapezoid rule over a
// continuous latent whose prior is chosen by a discrete one.
import { describe, expect, it } from 'vitest'
import { bernoulli, categorical, normal } from '../../../dists/index.ts'
import { foldIn, key } from '../../../random/index.ts'
import {
  add,
  div,
  exp,
  item,
  linspace,
  log,
  mul,
  primalOf,
  square,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { seed, substitute, traceOf } from '../../handlers.ts'
import { type Model, observe, param, plate, sample } from '../../primitives.ts'
import { traceElbo, traceMeanFieldElbo } from './elbo.ts'

const lpdf = (x: number, m: number, s: number): number =>
  -0.5 * Math.log(2 * Math.PI * s * s) - 0.5 * ((x - m) / s) ** 2
const klNormal = (mq: number, sq: number, mp: number, sp: number): number =>
  Math.log(sp / sq) + (sq * sq + (mq - mp) ** 2) / (2 * sp * sp) - 0.5

const ys = [-2.1, 2.3, -1.8, 2.5, 2.0]
const mixture: Model = () => {
  const mu = sample('mu', normal(tensor([-2, 2]), 1))
  plate('n', ys.length, () => {
    const z = sample('z', categorical({ probs: [0.5, 0.5] }))
    observe('y', normal(take(mu, z), 0.5), ys)
  })
}
const mixtureGuide: Model = () => {
  sample('mu', normal(param('loc', tensor([-2.5, 1.5])), param('scale', tensor([0.4, 0.6]))))
}
const mixtureParams = { loc: tensor([-2.5, 1.5]), scale: tensor([0.4, 0.6]) }

describe('the mean-field ELBO of a model with discrete latents', () => {
  it('equals the exact mean-field bound at a guide draw: the closed-form KL plus the assignments summed out', () => {
    const r = traceMeanFieldElbo().estimate(key(2), mixture, mixtureGuide, undefined, mixtureParams, null)
    const draw = traceOf(seed(substitute(mixtureGuide, mixtureParams), foldIn(key(2), 0)), undefined).sites.get('mu')
    const mu = draw?.type === 'sample' ? toFlat(primalOf(draw.value)) : []
    let brute = -klNormal(-2.5, 0.4, -2, 1) - klNormal(1.5, 0.6, 2, 1)
    for (const y of ys)
      brute += Math.log(0.5 * Math.exp(lpdf(y, mu[0] ?? 0, 0.5)) + 0.5 * Math.exp(lpdf(y, mu[1] ?? 0, 0.5)))
    expect(Math.abs(r.elbo - brute)).toBeLessThan(1e-9)
  })

  it('has the same expectation as the plain estimator and a smaller variance', () => {
    const mf = traceMeanFieldElbo()
    const plain = traceElbo({ baselineDecay: 0 })
    const draws = Array.from({ length: 400 }, (_, i) => {
      const k = key(100 + i)
      return {
        mf: mf.estimate(k, mixture, mixtureGuide, undefined, mixtureParams, null).elbo,
        plain: plain.estimate(k, mixture, mixtureGuide, undefined, mixtureParams, { baseline: undefined }).elbo,
      }
    })
    const n = draws.length
    const mean = (f: (d: (typeof draws)[number]) => number): number => draws.reduce((a, d) => a + f(d), 0) / n
    const variance = (f: (d: (typeof draws)[number]) => number): number => {
      const m = mean(f)
      return draws.reduce((a, d) => a + (f(d) - m) ** 2, 0) / (n - 1)
    }
    const gap = mean((d) => d.mf - d.plain)
    expect(Math.abs(gap)).toBeLessThan(4.5 * Math.sqrt(variance((d) => d.mf - d.plain) / n))
    expect(variance((d) => d.mf)).toBeLessThan(variance((d) => d.plain))
  })

  it('keeps a continuous latent whose prior is chosen by a discrete one as a factor of the contraction', () => {
    // c ~ Bernoulli(0.4); m | c ~ N(3 c, 1); y = 1.1 ~ N(m, 1); the guide is q(m) = N(1.2, 0.8) and c is summed out of the model.
    const Y = 1.1
    const model: Model = () => {
      const c = sample('c', bernoulli({ probs: 0.4 }))
      const m = sample('m', normal(mul(c, 3), 1))
      observe('y', normal(m, 1), Y)
    }
    const guide: Model = () => {
      sample('m', normal(param('a', tensor(1.2)), param('b', tensor(0.8))))
    }
    const z = linspace(-12, 14, 6001)
    const logNormal = (x: Value, m: number, sd: number): Value =>
      sub(sub(mul(square(div(sub(x, m), sd)), -0.5), Math.log(sd)), 0.5 * Math.log(2 * Math.PI))
    const logq = logNormal(z, 1.2, 0.8)
    const marginalPrior = log(add(mul(exp(logNormal(z, 0, 1)), 0.6), mul(exp(logNormal(z, 3, 1)), 0.4)))
    const logp = add(marginalPrior, logNormal(z, Y, 1))
    const exact = item(mul(sum(mul(exp(logq), sub(logp, logq))), 26 / 6000))
    const est = traceMeanFieldElbo({ numParticles: 4000 }).estimate(
      key(3),
      model,
      guide,
      undefined,
      { a: tensor(1.2), b: tensor(0.8) },
      null,
    )
    expect(Math.abs(est.elbo - exact)).toBeLessThan(0.05)
  }, 60_000)
})
