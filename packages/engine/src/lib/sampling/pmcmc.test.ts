// Pseudo-marginal Metropolis against exact posteriors: with an exact likelihood and with a noisy unbiased estimate of it (the
// chain still has the closed-form posterior of a normal mean), with a prior that cuts the support (against a posterior
// integrated on a grid), with a full proposal covariance in two dimensions, and with an estimate that is not unbiased (the
// chain then has the distorted target that the estimate implies, which a grid also gives).
import { describe, expect, it } from 'vitest'
import { expectMoments } from '../../testing/sampling.ts'
import { normal as normalDist } from '../dists/index.ts'
import { foldIn, key, normal } from '../random/index.ts'
import { sampleChains } from './chains.ts'
import { pseudoMarginalMetropolis } from './pmcmc.ts'
import { proposalFromDistribution } from './target.ts'

const Y = [0.3, -1.2, 2.1, 0.8]
// Prior N(0, 2^2) and four observations with noise 1: the posterior is normal.
const precision = 1 / 4 + Y.length
const exactMean = Y.reduce((a, v) => a + v, 0) / precision
const exactSd = Math.sqrt(1 / precision)
const prior = proposalFromDistribution(normalDist(0, 2))
const logLik = (x: ArrayLike<number>): number => -0.5 * Y.reduce((a, v) => a + (v - (x[0] ?? 0)) ** 2, 0)

/** The log of an unbiased estimate of the likelihood: the log-normal noise of standard deviation `sigma` with its mean removed. */
const unbiased =
  (sigma: number) =>
  (x: Float64Array, k: Parameters<typeof normal>[0]): number =>
    logLik(x) + sigma * (normal(k, [1]).data[0] ?? 0) - 0.5 * sigma * sigma

/** The mean and standard deviation of a density known up to a constant, by the trapezoid rule on a grid. */
function gridMoments(logDensity: (x: number) => number, low: number, high: number): { mean: number; sd: number } {
  const n = 8001
  const h = (high - low) / (n - 1)
  let z = 0
  let m1 = 0
  let m2 = 0
  for (let i = 0; i < n; i++) {
    const x = low + i * h
    const w = Math.exp(logDensity(x)) * (i === 0 || i === n - 1 ? 0.5 : 1)
    z += w
    m1 += w * x
    m2 += w * x * x
  }
  const mean = m1 / z
  return { mean, sd: Math.sqrt(m2 / z - mean * mean) }
}

const priorLog = (x: number): number => -0.5 * (x / 2) ** 2

describe('pseudoMarginalMetropolis', () => {
  it('samples the exact posterior when the likelihood is exact', () => {
    const kernel = pseudoMarginalMetropolis(prior, (x) => logLik(x), { key: key(1), scale: 1 })
    const c = sampleChains(kernel, { key: key(2), numChains: 4, numWarmup: 200, numDraws: 3000, init: [0.5] })
    expectMoments(c, { mean: [exactMean], sd: [exactSd] })
  })

  it('samples the same posterior from a noisy unbiased estimate of the likelihood', () => {
    // A log-estimate with standard deviation one: the chain mixes more slowly and has the same limit.
    const kernel = pseudoMarginalMetropolis(prior, unbiased(1), { key: key(3), scale: 1 })
    const c = sampleChains(kernel, { key: key(4), numChains: 4, numWarmup: 300, numDraws: 6000, init: [0.5] })
    expectMoments(c, { mean: [exactMean], sd: [exactSd] })
  })

  it('accepts less often the noisier the estimate, and keeps the estimate of the point it keeps', () => {
    const run = (sigma: number): { rate: number; kept: boolean } => {
      const estimate = unbiased(sigma)
      const kernel = pseudoMarginalMetropolis(prior, estimate, { key: key(5), scale: 1 })
      let state = kernel.init([0.5])
      let accepted = 0
      let kept = true
      for (let i = 0; i < 1500; i++) {
        const moved = kernel.step(foldIn(key(6), i), state)
        if (moved.info.accepted === true) accepted += 1
        else kept = kept && moved.state === state
        state = moved.state
        kept = kept && Math.abs(state.logDensity - prior.logProb(state.position) - state.logLikelihood) < 1e-12
      }
      return { rate: accepted / 1500, kept }
    }
    const rates = [0, 1, 2.5].map(run)
    expect(rates.every((r) => r.kept)).toBe(true)
    expect(rates[0]?.rate).toBeGreaterThan(rates[1]?.rate ?? 1)
    expect(rates[1]?.rate).toBeGreaterThan(rates[2]?.rate ?? 1)
  })

  it('has the posterior that a biased estimate implies, not the exact one', () => {
    // The noise is the larger above 0.5 and the mean of the likelihood is not removed: the estimate is exp(sigma^2 / 2) too
    // large there, so the chain targets the posterior times that factor.
    const sigma = (x: number): number => (x > 0.5 ? 1.5 : 0.3)
    const biased = (x: Float64Array, k: Parameters<typeof normal>[0]): number =>
      logLik(x) + sigma(x[0] ?? 0) * (normal(k, [1]).data[0] ?? 0)
    const kernel = pseudoMarginalMetropolis(prior, biased, { key: key(7), scale: 1 })
    const c = sampleChains(kernel, { key: key(8), numChains: 4, numWarmup: 300, numDraws: 6000, init: [0.5] })
    const target = gridMoments((x) => priorLog(x) + logLik([x]) + 0.5 * sigma(x) ** 2, -8, 8)
    expectMoments(c, { mean: [target.mean], sd: [target.sd] })
    expect(target.mean - exactMean).toBeGreaterThan(0.1)
  })

  it('never estimates outside the support of the prior, and samples the truncated posterior', () => {
    const support = {
      dim: 1,
      logProb: (x: ArrayLike<number>) => ((x[0] ?? -1) >= -0.5 && (x[0] ?? -1) <= 1 ? 0 : Number.NEGATIVE_INFINITY),
    }
    let outside = 0
    const estimate = (x: Float64Array, k: Parameters<typeof normal>[0]): number => {
      if ((x[0] ?? 0) < -0.5 || (x[0] ?? 0) > 1) outside += 1
      return unbiased(0.8)(x, k)
    }
    const kernel = pseudoMarginalMetropolis(support, estimate, { key: key(9), scale: 0.6 })
    const c = sampleChains(kernel, { key: key(10), numChains: 4, numWarmup: 200, numDraws: 4000, init: [0.2] })
    expect(outside).toBe(0)
    const truth = gridMoments((x) => logLik([x]), -0.5, 1)
    expectMoments(c, { mean: [truth.mean], sd: [truth.sd] })
  })

  it('takes a full proposal covariance in two dimensions', () => {
    // Prior N(0, 4 I) and one observation y = (1, -1) with noise 1 per coordinate: mean 0.8 y, variance 0.8.
    const y = [1, -1]
    const prior2 = {
      dim: 2,
      logProb: (x: ArrayLike<number>) => -0.5 * (((x[0] ?? 0) / 2) ** 2 + ((x[1] ?? 0) / 2) ** 2),
    }
    const estimate = (x: Float64Array, k: Parameters<typeof normal>[0]): number =>
      -0.5 * ((y[0] ?? 0) - (x[0] ?? 0)) ** 2 -
      0.5 * ((y[1] ?? 0) - (x[1] ?? 0)) ** 2 +
      0.5 * (normal(k, [1]).data[0] ?? 0) -
      0.125
    const kernel = pseudoMarginalMetropolis(prior2, estimate, {
      key: key(11),
      covariance: [
        [0.8, 0.2],
        [0.2, 0.8],
      ],
    })
    const c = sampleChains(kernel, { key: key(12), numChains: 4, numWarmup: 300, numDraws: 5000, init: [0, 0] })
    expectMoments(c, { mean: [0.8, -0.8], sd: [Math.sqrt(0.8), Math.sqrt(0.8)] })
  })

  it('treats a NaN estimate as impossible, and checks its options and its start', () => {
    const nan = pseudoMarginalMetropolis(prior, (x) => ((x[0] ?? 0) > 0.6 ? Number.NaN : logLik(x)), {
      key: key(13),
      scale: 1,
    })
    const c = sampleChains(nan, { key: key(14), numChains: 2, numDraws: 800, init: [0.2] })
    expect(c.draws.data.every((v) => v <= 0.6)).toBe(true)
    expect(() => pseudoMarginalMetropolis(prior, (x) => logLik(x), { key: key(0), scale: 0 })).toThrow(/scale/)
    expect(() =>
      pseudoMarginalMetropolis(prior, (x) => logLik(x), {
        key: key(0),
        covariance: [
          [1, 2],
          [2, 1],
        ],
      }),
    ).toThrow()
    expect(() => pseudoMarginalMetropolis(prior, (x) => logLik(x), { key: key(0) }).init([0, 0])).toThrow(
      /needs 1 values/,
    )
  })
})
