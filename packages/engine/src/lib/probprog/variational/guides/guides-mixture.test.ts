// The mixture guide. On a bimodal density, with the component enumerated, it finds both modes and their weights and reaches a bound
// near the log normaliser (0), where the best single Gaussian can cover one mode only (at most -log 2). Its objective is the ELBO of
// the mixture, E_q[log p(z, x) - log q(z)] with q(z) = sum_c pi_c q_c(z), a lower bound on the log evidence for any number of
// components: checked against the exact ELBO of a given mixture (a dense trapezoid rule written here), against the closed-form
// evidence of a normal-normal model, and against finite differences.
import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../../autodiff/index.ts'
import { compose, normal } from '../../../dists/index.ts'
import { adam } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import {
  add,
  div,
  exp,
  eye,
  item,
  linspace,
  log,
  logSoftmax,
  logsumexp,
  mul,
  primalOf,
  reshape,
  softmax,
  square,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import { traceElbo } from '../estimators/elbo.ts'
import { gradientMoments } from '../estimators/elbo-diagnostics.ts'
import { traceEnumElbo } from '../estimators/elbo-enum.ts'
import { stlElbo } from '../estimators/elbo-extra.ts'
import { autoMultivariateNormal } from './guides.ts'
import { autoMixtureNormal } from './guides-mixture.ts'

const bimodal: Model = () => {
  sample('z', compose.mixtureSameFamily({ probs: [0.5, 0.5] }, normal([-3, 3], 0.5)))
}
const lr = (t: number) => 0.05 / (1 + t / 500)
const tail = (r: { elbos: readonly number[] }): number => r.elbos.slice(-200).reduce((a, b) => a + b, 0) / 200

describe('mixture guide', () => {
  it('finds both modes of a bimodal density and their weights', () => {
    const guide = autoMixtureNormal(bimodal, { components: 2 })
    const r = svi(bimodal, undefined, {
      key: key(2),
      guide,
      numSteps: 1500,
      optimizer: adam({ learningRate: lr }),
      elbo: traceEnumElbo({ numParticles: 4 }),
    })
    const locs = Array.from(toFlat(r.params['auto_locs'] as Value)).sort((a, b) => a - b)
    expect(Math.abs((locs[0] ?? 0) + 3)).toBeLessThan(0.3)
    expect(Math.abs((locs[1] ?? 0) - 3)).toBeLessThan(0.3)
    const logits = Array.from(toFlat(primalOf(r.params['auto_logits'] as Value)))
    expect(Math.abs((logits[0] ?? 0) - (logits[1] ?? 0))).toBeLessThan(0.5)
    expect(tail(r)).toBeGreaterThan(-0.35)
    // The posterior it reports has both modes.
    const draws = toFlat(primalOf(r.posterior.sample(key(5), 2000)['z'] as Value))
    expect(draws.filter((x) => x < 0).length / 2000).toBeGreaterThan(0.35)
    expect(draws.filter((x) => x > 0).length / 2000).toBeGreaterThan(0.35)
  }, 30_000)

  it('beats the best single Gaussian by more than a quarter of a nat', () => {
    const mix = svi(bimodal, undefined, {
      key: key(2),
      guide: autoMixtureNormal(bimodal),
      numSteps: 1500,
      optimizer: adam({ learningRate: lr }),
      elbo: traceEnumElbo({ numParticles: 4 }),
    })
    const gauss = svi(bimodal, undefined, {
      key: key(2),
      guide: autoMultivariateNormal(bimodal),
      numSteps: 1500,
      optimizer: adam({ learningRate: lr }),
      elbo: stlElbo({ numParticles: 4 }),
    })
    expect(tail(mix)).toBeGreaterThan(tail(gauss) + 0.25)
    expect(tail(gauss)).toBeLessThan(-0.6)
  }, 30_000)
})

// A normal-normal model whose evidence is closed form: z ~ N(0, 2^2), y ~ N(z, 1), y = 1.5 (the posterior is N(1.2, 0.8)).
const Y = 1.5
const PRIOR_SD = 2
const normalModel: Model = () => {
  const z = sample('z', normal(0, PRIOR_SD))
  observe('y', normal(z, 1), Y)
}
const logEvidence = Math.log(1 / Math.sqrt(2 * Math.PI * (PRIOR_SD ** 2 + 1))) - (0.5 * Y * Y) / (PRIOR_SD ** 2 + 1)
const logNormal = (x: Value | number, m: Value | number, s: Value | number): Value =>
  sub(sub(mul(square(div(sub(x, m), s)), -0.5), log(s)), 0.5 * Math.log(2 * Math.PI))

type Params = Record<'auto_logits' | 'auto_locs' | 'auto_scales', Value>

/** The exact ELBO of the mixture with these weights (logits), means and scales on the line, by a dense trapezoid rule. */
function mixtureElbo(p: Params): number {
  const z = linspace(-14, 14, 8001)
  const logw = reshape(logSoftmax(p.auto_logits), [1, -1])
  const lq = add(logNormal(reshape(z, [-1, 1]), reshape(p.auto_locs, [1, -1]), reshape(p.auto_scales, [1, -1])), logw)
  const logq = logsumexp(lq, 1)
  const logp = add(logNormal(z, 0, PRIOR_SD), logNormal(Y, z, 1))
  return item(mul(sum(mul(exp(logq), sub(logp, logq))), 28 / 8000))
}

/** The parameters with one coordinate of one of them moved by `d`. */
function moved(p: Params, name: keyof Params, i: number, d: number): Params {
  const v = p[name]
  const n = v.shape.reduce((a, b) => a * b, 1)
  return { ...p, [name]: add(v, mul(reshape(take(eye(n), i), v.shape), d)) }
}

const overlap: Params = {
  auto_logits: tensor([0.1, -0.1]),
  auto_locs: tensor([[0.2], [1.8]]),
  auto_scales: tensor([[1], [0.9]]),
}
const names: readonly (keyof Params)[] = ['auto_logits', 'auto_locs', 'auto_scales']

describe('the objective of the mixture guide is the ELBO of the mixture', () => {
  it('has an exact reference below the log evidence', () => {
    expect(mixtureElbo(overlap)).toBeLessThan(logEvidence)
  })

  it('estimates the exact ELBO of the mixture with the components enumerated (it used to be above it)', () => {
    const guide = autoMixtureNormal(normalModel, { components: 2 })
    const r = traceEnumElbo({ numParticles: 3000 }).estimate(key(0), normalModel, guide, undefined, overlap, {
      baseline: undefined,
    })
    expect(Math.abs(r.elbo - mixtureElbo(overlap))).toBeLessThan(0.05)
    expect(r.elbo).toBeLessThan(logEvidence + 0.05)
  }, 60_000)

  it('estimates the same value with a sampled component and the plain estimator', () => {
    const guide = autoMixtureNormal(normalModel, { components: 2 })
    const r = traceElbo({ numParticles: 3000 }).estimate(key(1), normalModel, guide, undefined, overlap, {
      baseline: undefined,
    })
    expect(Math.abs(r.elbo - mixtureElbo(overlap))).toBeLessThan(0.08)
  }, 60_000)

  it('has a gradient equal to the finite-difference gradient of the exact ELBO', () => {
    const guide = autoMixtureNormal(normalModel, { components: 2 })
    const m = gradientMoments({
      estimator: traceEnumElbo({ numParticles: 500 }),
      model: normalModel,
      guide,
      data: undefined,
      params: overlap,
      key: key(2),
      repeats: 8,
    })
    const h = 1e-4
    for (const name of names) {
      for (let i = 0; i < 2; i++) {
        const fd = (mixtureElbo(moved(overlap, name, i, h)) - mixtureElbo(moved(overlap, name, i, -h))) / (2 * h)
        // The loss is minus the ELBO.
        expect(Math.abs(-(toFlat(m.mean[name] as Tensor)[i] ?? Number.NaN) - fd)).toBeLessThan(0.08)
      }
    }
  }, 120_000)

  it('has a pathwise gradient that matches finite differences at a fixed key', () => {
    const guide = autoMixtureNormal(normalModel, { components: 3 })
    const base: Params = {
      auto_logits: tensor([0.1, -0.2, 0.4]),
      auto_locs: tensor([[-1], [0.5], [2]]),
      auto_scales: tensor([[0.8], [1.1], [0.6]]),
    }
    const est = traceEnumElbo({ numParticles: 2 })
    const lossAt = (p: Record<string, Value>): Value =>
      est.estimate(key(4), normalModel, guide, undefined, p, { baseline: undefined }).loss
    const { grad } = valueAndGrad(lossAt)(base)
    for (const name of names) {
      const g = toFlat(primalOf((grad as Record<string, Value>)[name] as Value))
      for (let i = 0; i < 3; i++) {
        const at = (d: number): number => item(primalOf(lossAt(moved(base, name, i, d))))
        expect(Math.abs((g[i] ?? Number.NaN) - (at(1e-6) - at(-1e-6)) / 2e-6)).toBeLessThan(1e-6)
      }
    }
  })

  it('at its optimum is below the log evidence for any number of components, and equal to it at one', () => {
    const tails = [1, 2, 3].map((components) =>
      tail(
        svi(normalModel, undefined, {
          key: key(7),
          guide: autoMixtureNormal(normalModel, { components }),
          numSteps: 1200,
          optimiser: adam({ learningRate: lr }),
          elbo: traceEnumElbo({ numParticles: 4 }),
        }),
      ),
    )
    // The posterior is Gaussian, so one component reaches the evidence (the tail average has a Monte Carlo error of about 0.03).
    expect(Math.abs((tails[0] ?? Number.NaN) - logEvidence)).toBeLessThan(0.06)
    for (const t of tails) expect(t).toBeLessThan(logEvidence + 0.04)
  }, 120_000)

  it('recovers the weights and the modes of a skewed two-mode target, and stays below its normaliser at three components', () => {
    const skewed: Model = () => {
      sample('z', compose.mixtureSameFamily({ probs: [0.3, 0.7] }, normal([-3, 3], 0.5)))
    }
    const fit = (components: number): ReturnType<typeof svi> =>
      svi(skewed, undefined, {
        key: key(2),
        guide: autoMixtureNormal(skewed, { components }),
        numSteps: 1500,
        optimiser: adam({ learningRate: lr }),
        elbo: traceEnumElbo({ numParticles: 4 }),
      })
    const two = fit(2)
    const locs = toFlat(two.params['auto_locs'] as Value)
    const w = toFlat(primalOf(softmax(two.params['auto_logits'] as Value)))
    const [low, high] = (locs[0] ?? 0) < (locs[1] ?? 0) ? [0, 1] : [1, 0]
    expect(Math.abs((locs[low as number] ?? 0) + 3)).toBeLessThan(0.15)
    expect(Math.abs((locs[high as number] ?? 0) - 3)).toBeLessThan(0.15)
    expect(Math.abs((w[low as number] ?? 0) - 0.3)).toBeLessThan(0.06)
    expect(Math.abs((w[high as number] ?? 0) - 0.7)).toBeLessThan(0.06)
    expect(Math.abs(tail(two))).toBeLessThan(0.1)
    // The target is normalised, so its evidence is one and no number of components can end above zero.
    expect(tail(fit(3))).toBeLessThan(0.04)
  }, 120_000)
})
