// The sign of the Renyi bound, against a closed form. On the conjugate normal-mean model with a normal guide the exact variational
// Renyi bound L_alpha(q) = 1 / (1 - alpha) log E_q[(p / q)^(1 - alpha)] is an integral of a product of Gaussian powers, so it has a
// closed form (written below, independent of the sampler): it is an upper bound on the log evidence for alpha < 0, a lower bound for
// alpha > 0, and equal to it at the posterior (Li and Turner 2016, Theorem 1). The estimator `renyiElbo` reports the K-sample
// estimate and its loss is minus it, so the loop maximises it for every alpha, as the paper and NumPyro do. The tests hold that
// the estimator's mean tends to the closed form as K grows, that for a small K and a negative alpha it lies BELOW the log evidence
// (so it is not an upper bound and is declared `none`), and that a fit by the loop settles near the posterior with the loss falling.
import { describe, expect, it } from 'vitest'
import { MODELS } from '../../../../testing/probprog.ts'
import { adam } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import { item, primalOf, tensor, toFlat } from '../../../tensor/index.ts'
import { conjugateInference } from '../../engines/conjugate.ts'
import type { Model } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import { autoNormal } from '../guides/guides.ts'
import { estimators } from '../registry/estimators.ts'
import { renyiElbo } from './elbo.ts'

const model = MODELS['normalMean'] as Model
const guide = autoNormal(model)
const exact = conjugateInference(model, undefined)
const m0 = toFlat(primalOf(exact.mean('mu')))[0] ?? 0
const s0 = Math.sqrt(toFlat(primalOf(exact.variance('mu')))[0] ?? 1)
const logZ = exact.logEvidence?.value ?? Number.NaN
const at = (m: number, s: number) => ({ mu_auto_loc: tensor(m), mu_auto_scale: tensor(s) })

/**
 * The exact Renyi bound at a normal guide N(m, s^2). The joint is Z N(z; m0, s0^2) (Z the evidence, N the posterior), so
 * L = (log Z (1 - alpha) + log int N(z; m, s^2)^alpha N(z; m0, s0^2)^(1 - alpha) dz) / (1 - alpha), and the integral is that of a
 * product of two Gaussian powers, a Gaussian integral. Infinite where the combined precision alpha / s^2 + (1 - alpha) / s0^2 is not positive (a guide with lighter tails than the
 * posterior, for a negative alpha).
 */
function exactRenyi(alpha: number, m: number, s: number): number {
  const precision = alpha / (s * s) + (1 - alpha) / (s0 * s0)
  if (!(precision > 0)) return Number.POSITIVE_INFINITY
  const centre = ((alpha * m) / (s * s) + ((1 - alpha) * m0) / (s0 * s0)) / precision
  const logIntegral =
    (-alpha / 2) * Math.log(2 * Math.PI * s * s) -
    ((1 - alpha) / 2) * Math.log(2 * Math.PI * s0 * s0) +
    0.5 * Math.log((2 * Math.PI) / precision) -
    0.5 * ((alpha * m * m) / (s * s) + ((1 - alpha) * m0 * m0) / (s0 * s0) - precision * centre * centre)
  return (logIntegral + (1 - alpha) * logZ) / (1 - alpha)
}

/** The mean of `repeats` estimates of the K-sample Renyi bound at a guide. */
function meanEstimate(alpha: number, numParticles: number, m: number, s: number, repeats: number): number {
  const estimator = renyiElbo({ alpha, numParticles })
  let total = 0
  for (let i = 0; i < repeats; i++)
    total += estimator.estimate(key(1000 + i), model, guide, undefined, at(m, s), null).elbo
  return total / repeats
}

describe('the exact Renyi bound (the closed form)', () => {
  it('is the log evidence at the posterior, an upper bound for a negative alpha and a lower bound for a positive one', () => {
    for (const alpha of [-2, -1, 0.5]) expect(exactRenyi(alpha, m0, s0)).toBeCloseTo(logZ, 10)
    for (const [dm, scale] of [
      [0.3, 1.4],
      [0, 2.5],
      [1, 1],
    ] as const) {
      const [m, s] = [m0 + dm * s0, scale * s0]
      expect(exactRenyi(-1, m, s)).toBeGreaterThan(logZ)
      expect(exactRenyi(-2, m, s)).toBeGreaterThan(exactRenyi(-1, m, s))
      expect(exactRenyi(0.5, m, s)).toBeLessThan(logZ)
    }
    // A guide with lighter tails than the posterior has an infinite bound for a negative alpha.
    expect(exactRenyi(-1, m0, 0.7 * s0)).toBe(Number.POSITIVE_INFINITY)
  })
})

describe('the estimator against it', () => {
  it('has a mean that tends to the closed form as the particles grow, for a negative and a positive alpha', () => {
    const m = m0 + 0.3 * s0
    const s = 1.4 * s0
    for (const alpha of [-1, 0.5]) {
      const exactValue = exactRenyi(alpha, m, s)
      const k50 = meanEstimate(alpha, 50, m, s, 200)
      const k2 = meanEstimate(alpha, 2, m, s, 400)
      expect(Math.abs(k50 - exactValue), `alpha ${alpha}`).toBeLessThan(0.03)
      // The estimate rises with K towards the bound, whichever side of the log evidence the bound is on.
      expect(k2, `alpha ${alpha}`).toBeLessThan(k50 - 0.01)
    }
  })

  it('is not an upper bound for a negative alpha: at K = 2 it lies below the log evidence where the exact bound is infinite', () => {
    const m = m0 + 0.3 * s0
    const s = 0.7 * s0
    expect(exactRenyi(-1, m, s)).toBe(Number.POSITIVE_INFINITY)
    const estimate = meanEstimate(-1, 2, m, s, 400)
    expect(estimate).toBeLessThan(logZ - 0.04)
    const declared = estimators.get('renyi').bound
    expect(typeof declared === 'function' ? declared({ alpha: -1 }) : declared).toBe('none')
  })

  it('has the loss minus the estimate for every alpha, so descending the loss raises the estimate', () => {
    for (const alpha of [-1, 0.5]) {
      const r = renyiElbo({ alpha, numParticles: 3 }).estimate(key(4), model, guide, undefined, at(m0 + 0.2, s0), null)
      expect(item(r.loss)).toBeCloseTo(-r.elbo, 12)
    }
  })
})

describe('the loop on a negative alpha', () => {
  it('maximises the estimate: the loss falls and the fit settles near the posterior for K = 2', () => {
    const r = svi(model, undefined, {
      key: key(3),
      guide,
      elbo: renyiElbo({ alpha: -1, numParticles: 2 }),
      optimiser: adam({ learningRate: (t: number) => 0.05 / (1 + t / 150) }),
      numSteps: 800,
      initParams: { mu_auto_loc: tensor(m0 + 1), mu_auto_scale: tensor(0.4 * s0) },
    })
    const mean = (from: number, to: number): number =>
      r.elbos.slice(from, to).reduce((a, b) => a + b, 0) / (to - from)
    // The loss is minus the estimate: it falls, so the estimate rises from the poor start.
    expect(mean(740, 800)).toBeGreaterThan(mean(0, 60) + 0.05)
    expect(Math.abs(item(r.params['mu_auto_loc'] ?? tensor(0)) - m0)).toBeLessThan(0.3 * s0)
    const ratio = item(r.params['mu_auto_scale'] ?? tensor(0)) / s0
    expect(ratio).toBeGreaterThan(0.85)
    expect(ratio).toBeLessThan(1.6)
  })

  it('has a maximum that moves to a wider guide as K grows: the exact upper bound is not maximised at the posterior', () => {
    // At K = 2 the estimate is highest near the posterior's scale; at K = 20 it is higher at 3 times the scale than at 1.
    expect(meanEstimate(-1, 2, m0, 3 * s0, 300)).toBeLessThan(meanEstimate(-1, 2, m0, s0, 300) - 0.5)
    expect(meanEstimate(-1, 20, m0, 3 * s0, 300)).toBeGreaterThan(meanEstimate(-1, 20, m0, s0, 300) + 0.2)
  })
})
