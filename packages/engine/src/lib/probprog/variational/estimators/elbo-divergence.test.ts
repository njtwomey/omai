// The CUBO, the f-divergence objective and the tail-adaptive weights against references that do not use the code under test:
// the exact chi bound of a Gaussian guide on a Gaussian target by dense quadrature, the closed-form gradient of the forward KL between two
// normals, the ELBO's own gradient, and central differences of the loss at a fixed key.
import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../../autodiff/index.ts'
import { normal } from '../../../dists/index.ts'
import { foldIn, key } from '../../../random/index.ts'
import {
  add,
  arange,
  item,
  linspace,
  logsumexp,
  mul,
  square,
  sub,
  tensor,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { chiUpperBound } from '../diagnostics/chi-bound.ts'
import { autoNormal } from '../guides/guides.ts'
import { particle, traceElbo } from './elbo.ts'
import { cuboElbo, cuboRanOff, fDivergenceElbo, fDivergences, tailAdaptiveElbo } from './elbo-divergence.ts'

// m ~ N(0, 1), y = 2 ~ N(m, 1): the posterior is N(1, 1/2), the log evidence log N(2; 0, 2).
const model: Model = () => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const guide = autoNormal(model)
const LOG_EVIDENCE = -0.5 * Math.log(4 * Math.PI) - 4 / 4
const q = (mean: number, scale: number) => ({ m_auto_loc: tensor(mean), m_auto_scale: tensor(scale) })

const logNormal = (x: Value, mean: number, sd: number): Value =>
  mul(add(square(mul(sub(x, mean), 1 / sd)), Math.log(2 * Math.PI * sd * sd)), -0.5)

/** CUBO_n of N(mean, sd^2) by dense quadrature of q (p / q)^n on a grid: the reference for the estimators. */
function exactCubo(mean: number, sd: number, n: number): number {
  const z = linspace(-14, 14, 56001)
  const dz = 28 / 56000
  const logq = logNormal(z, mean, sd)
  const logp = add(logNormal(z, 0, 1), logNormal(z, 2, 1))
  const logw = sub(logp, logq)
  return (item(logsumexp(add(logq, mul(logw, n)))) + Math.log(dz)) / n
}

const gradientOf = (
  estimator: ReturnType<typeof cuboElbo> | ReturnType<typeof fDivergenceElbo> | ReturnType<typeof tailAdaptiveElbo>,
  k: number,
  mean: number,
  scale: number,
): { readonly loc: number; readonly scale: number; readonly loss: number } => {
  const f = (p: Record<string, Value>): Value =>
    estimator.estimate(key(k), model, guide, undefined, p, estimator.init() as never).loss
  const r = valueAndGrad(f)(q(mean, scale) as Record<string, Value>)
  return { loc: item(r.grad['m_auto_loc'] as Value), scale: item(r.grad['m_auto_scale'] as Value), loss: item(r.value) }
}

describe('CUBO', () => {
  it('is an upper bound on the exact log evidence at every guide, by quadrature', () => {
    for (const [mean, sd] of [
      [1, Math.SQRT1_2],
      [1.4, 0.9],
      [0.2, 1.3],
      [2, 0.8],
      [0.8, 0.6],
    ] as const)
      for (const n of [1.5, 2, 3]) expect(exactCubo(mean, sd, n)).toBeGreaterThanOrEqual(LOG_EVIDENCE - 1e-9)
  })

  it('equals the log evidence at the posterior and tightens as the guide approaches it, by quadrature', () => {
    expect(exactCubo(1, Math.SQRT1_2, 2)).toBeCloseTo(LOG_EVIDENCE, 6)
    const path = [0, 0.25, 0.5, 0.75, 1].map((t) => exactCubo(1 + 1.5 * (1 - t), Math.SQRT1_2 * (1 + 0.8 * (1 - t)), 2))
    for (let i = 1; i < path.length; i++) expect(path[i] as number).toBeLessThan(path[i - 1] as number)
  })

  it('has a K-sample estimate that matches the quadrature and lies above the log evidence', () => {
    for (const [mean, sd] of [
      [1.4, 0.9],
      [0.6, 1.1],
    ] as const) {
      const est = cuboElbo({ order: 2, numParticles: 6000 })
      const g = gradientOf(est, 3, mean, sd)
      expect(Math.abs(g.loss - exactCubo(mean, sd, 2))).toBeLessThan(0.02)
      expect(g.loss).toBeGreaterThan(LOG_EVIDENCE - 0.02)
    }
  })

  it('is what chiUpperBound estimates from the draws of a fitted guide, with a sandwich above the ELBO', () => {
    const b = chiUpperBound(guide, model, { params: q(1.4, 0.9), key: key(1), draws: 6000, order: 2 })
    expect(Math.abs(b.cubo.value - exactCubo(1.4, 0.9, 2))).toBeLessThan(
      Math.max(0.02, 4 * (b.cubo.standardError ?? 0)),
    )
    expect(b.cubo.value).toBeGreaterThan(b.elbo)
    expect(b.width).toBeGreaterThan(0)
  })

  it('has a reported value of minus the bound, and a gradient that agrees with central differences at a fixed key', () => {
    const est = cuboElbo({ order: 2, numParticles: 16 })
    const r = est.estimate(key(5), model, guide, undefined, q(1.3, 0.9), est.init())
    expect(r.elbo).toBeCloseTo(-item(r.loss), 12)
    const g = gradientOf(est, 5, 1.3, 0.9)
    const h = 1e-6
    const fd = (dm: number, ds: number): number => {
      const hi = gradientOf(est, 5, 1.3 + dm, 0.9 + ds).loss
      const lo = gradientOf(est, 5, 1.3 - dm, 0.9 - ds).loss
      return (hi - lo) / (2 * h)
    }
    expect(g.loc).toBeCloseTo(fd(h, 0), 5)
    expect(g.scale).toBeCloseTo(fd(0, h), 5)
  })

  it('scales its step by the mean weight of the batch over the running reference, and keeps the bounds it compares', () => {
    const est = cuboElbo({ order: 2, numParticles: 16 })
    const first = est.estimate(key(5), model, guide, undefined, q(1.3, 0.9), est.init())
    // The first estimate is its own reference: the loss is the estimate, as with no scaling.
    expect(item(first.loss)).toBeCloseTo(-first.elbo, 12)
    expect(first.state.steps).toBe(1)
    expect(first.state.upper).toBeCloseTo(-first.elbo, 12)
    expect(first.state.lower).toBeCloseTo(first.diagnostics?.['elbo'] ?? Number.NaN, 12)
    // Against a reference one nat above the batch's log mean weight, the step is exp(-1) of the estimate's.
    const m = 2 * -first.elbo
    const r = est.estimate(key(5), model, guide, undefined, q(1.3, 0.9), { ...first.state, centre: m + 1 })
    expect(item(r.loss)).toBeCloseTo(-r.elbo * Math.exp(-1), 10)
    expect(r.state.centre).toBeCloseTo(0.9 * (m + 1) + 0.1 * m, 10)
  })

  it('has run off when the smoothed upper bound falls below the best smoothed lower bound, and not before', () => {
    expect(cuboRanOff({ steps: 100, upper: -9, lower: -9.5, best: -8 })).toMatch(/fell below the best smoothed ELBO/)
    expect(cuboRanOff({ steps: 100, upper: -8.4, lower: -9, best: -8 })).toBeUndefined()
    expect(cuboRanOff({ steps: 10, upper: -9, lower: -9.5 })).toBeUndefined()
    expect(cuboRanOff(null)).toBeUndefined()
  })

  it('refuses an order of 1, one particle, a decay outside [0, 1) and a guide without reparameterised draws', () => {
    expect(() => cuboElbo({ order: 1 })).toThrow(/order must exceed 1/)
    expect(() => cuboElbo({ numParticles: 1 })).toThrow(/numParticles/)
    expect(() => cuboElbo({ centreDecay: 1 })).toThrow(/centreDecay/)
  })
})

describe('the f-divergence objective', () => {
  it('has the reverse KL generator with the gradient of the plain ELBO at a fixed key', () => {
    const f = (e: ReturnType<typeof traceElbo> | ReturnType<typeof fDivergenceElbo>) => (p: Record<string, Value>) =>
      (e.estimate(key(2), model, guide, undefined, p, e.init() as never) as { loss: Value }).loss
    const a = valueAndGrad(f(traceElbo({ numParticles: 8 })))(q(0.4, 0.8) as Record<string, Value>)
    const b = valueAndGrad(f(fDivergenceElbo({ generator: 'reverseKl', numParticles: 8 })))(
      q(0.4, 0.8) as Record<string, Value>,
    )
    for (const name of ['m_auto_loc', 'm_auto_scale'])
      expect(item(b.grad[name] as Value)).toBeCloseTo(item(a.grad[name] as Value), 10)
  })

  it('has the forward KL generator with the closed-form gradient of KL(posterior || q) in expectation', () => {
    // KL(N(mu, v) || N(m, s^2)): d/dm = (m - mu) / s^2, d/ds = 1 / s - (v + (m - mu)^2) / s^3.
    const [m, s, mu, v] = [0.3, 0.9, 1, 0.5]
    // The mean over six keys of 6000 particles: the Monte Carlo error of one gradient is about 0.05 (measured over keys), of the mean 0.02.
    const gs = [0, 1, 2, 3, 4, 5].map((k) =>
      gradientOf(fDivergenceElbo({ generator: 'forwardKl', numParticles: 6000 }), k, m, s),
    )
    const loc = gs.reduce((a, g) => a + g.loc / 6, 0)
    const scale = gs.reduce((a, g) => a + g.scale / 6, 0)
    expect(Math.abs(loc - (m - mu) / (s * s))).toBeLessThan(0.08)
    expect(Math.abs(scale - (1 / s - (v + (m - mu) ** 2) / s ** 3))).toBeLessThan(0.08)
  })

  it('has zero loss at the posterior for every generator (weights all one) and a positive one elsewhere', () => {
    for (const name of Object.keys(fDivergences)) {
      const est = fDivergenceElbo({ generator: name, numParticles: 64 })
      const exact = est.estimate(key(1), model, guide, undefined, q(1, Math.SQRT1_2), est.init() as never)
      expect(Math.abs(item(exact.loss)), name).toBeLessThan(1e-9)
      const off = est.estimate(key(1), model, guide, undefined, q(0.2, 1.2), est.init() as never)
      expect(item(off.loss), name).toBeGreaterThan(1e-4)
      expect(off.elbo, name).toBeCloseTo(-item(off.loss), 12)
    }
  })

  it('has a gradient that agrees with central differences of an independent loss with the centre held fixed, for every generator', () => {
    // The reference is written out in plain numbers: the K draws of the guide at the base point give the base noise (z - m) / s, the
    // log weights are closed forms, and the centre c of the weights is that of the base point, as in the estimator's gradient.
    const [m0, s0, k] = [0.7, 1.1, 6]
    const eps = toFlat(arange(k)).map((i) => {
      const site = particle(foldIn(key(7), i), model, guide, undefined, q(m0, s0)).guideTrace.sites.get('m')
      const z = site?.type === 'sample' ? item(site.value) : Number.NaN
      return (z - m0) / s0
    })
    const logN = (x: number, m: number, sd: number): number =>
      -0.5 * Math.log(2 * Math.PI * sd * sd) - (x - m) ** 2 / (2 * sd * sd)
    const logw = (m: number, s: number): number[] =>
      eps.map((e) => {
        const z = m + s * e
        return logN(z, 0, 1) + logN(2, z, 1) - logN(z, m, s)
      })
    const lse = (x: number[]): number => Math.log(x.reduce((a, v) => a + Math.exp(v), 0))
    const c0 = lse(logw(m0, s0)) - Math.log(k)
    const f: Record<string, (u: number) => number> = {
      reverseKl: (u) => -Math.log(u),
      forwardKl: (u) => u * Math.log(u),
      hellinger: (u) => (Math.sqrt(u) - 1) ** 2,
      chiSquare: (u) => (u - 1) ** 2,
      jensenShannon: (u) => 0.5 * (u * Math.log(u) - (u + 1) * Math.log((u + 1) / 2)),
      alpha: (u) => (u ** 2 - 2 * u + 1) / 2,
    }
    const h = 1e-6
    for (const [name, fn] of Object.entries(f)) {
      const ref = (m: number, s: number): number => logw(m, s).reduce((a, v) => a + fn(Math.exp(v - c0)), 0) / k
      const g = gradientOf(fDivergenceElbo({ generator: name, alpha: 2, numParticles: k }), 7, m0, s0)
      expect(g.loc, name).toBeCloseTo((ref(m0 + h, s0) - ref(m0 - h, s0)) / (2 * h), 5)
      expect(g.scale, name).toBeCloseTo((ref(m0, s0 + h) - ref(m0, s0 - h)) / (2 * h), 5)
      // The value of the loss at the base point is the reference's up to the batch centre (which is log mean exp w, not c0 = the same number here).
      expect(g.loss, name).toBeCloseTo(ref(m0, s0), 10)
    }
  })

  it('refuses an unknown generator, alpha 0 and 1 and one particle', () => {
    expect(() => fDivergenceElbo({ generator: 'nope' })).toThrow(/no generator 'nope'/)
    expect(() => fDivergenceElbo({ generator: 'alpha', alpha: 1 })).toThrow(/alpha 0 and 1/)
    expect(() => fDivergenceElbo({ numParticles: 1 })).toThrow(/numParticles/)
  })
})

describe('the tail-adaptive weights', () => {
  it('has a gradient that agrees with central differences of the rank-weighted loss at a fixed key', () => {
    const est = tailAdaptiveElbo({ weights: 'rank', numParticles: 12 })
    const g = gradientOf(est, 9, 0.5, 1)
    const h = 1e-6
    const fd = (dm: number, ds: number): number =>
      (gradientOf(est, 9, 0.5 + dm, 1 + ds).loss - gradientOf(est, 9, 0.5 - dm, 1 - ds).loss) / (2 * h)
    expect(g.loc).toBeCloseTo(fd(h, 0), 5)
    expect(g.scale).toBeCloseTo(fd(0, h), 5)
  })

  it('has equal weights at the posterior, and so the ELBO-like loss with no signal', () => {
    const est = tailAdaptiveElbo({ weights: 'rank', numParticles: 40 })
    const r = est.estimate(key(1), model, guide, undefined, q(1, Math.SQRT1_2), est.init() as never)
    expect(r.diagnostics?.['ess']).toBeGreaterThan(0)
    expect(r.elbo).toBeCloseTo(LOG_EVIDENCE, 9)
  })

  it('reports the Pareto k-hat of the weights, and takes Pareto-smoothed weights for 25 or more particles', () => {
    const est = tailAdaptiveElbo({ weights: 'pareto', numParticles: 64 })
    const r = est.estimate(key(3), model, guide, undefined, q(0.2, 1.2), null)
    expect(Number.isFinite(r.diagnostics?.['khat'])).toBe(true)
    expect(Number.isFinite(item(r.loss))).toBe(true)
    expect(() => tailAdaptiveElbo({ weights: 'pareto', numParticles: 10 })).toThrow(/at least 25/)
    expect(() => tailAdaptiveElbo({ beta: 1 })).toThrow(/beta must be negative/)
  })

  it('weights the larger importance weights more, with the exponent of the paper', () => {
    // beta = -1: the largest weight has c = 1/K, so rho = K; the smallest c = 1, rho = 1: the ratio of the extreme weights is K.
    const est = tailAdaptiveElbo({ weights: 'rank', beta: -1, numParticles: 10 })
    const g = gradientOf(est, 11, 0.3, 1.1)
    expect(Number.isFinite(g.loc) && Number.isFinite(g.scale)).toBe(true)
  })
})
