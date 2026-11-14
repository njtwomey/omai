// Stein variational gradient descent on programs. The tensor direction equals `svgdDirection` of the sampling domain for the RBF
// kernel (to rounding) and a hand-written one for the rational quadratic kernel; with one particle the method is MAP; on a
// Gaussian target the particles recover the exact mean and covariance within the tolerance of fifty particles, and on a
// correlated one they keep the correlation that a mean-field normal cannot have; on a bimodal target they populate both modes.
import { describe, expect, it } from 'vitest'
import { compose, exponential, multivariateNormal, normal } from '../../../dists/index.ts'
import { rationalQuadraticKernel, rbfKernel } from '../../../kernels/index.ts'
import { key, normal as normalDraws } from '../../../random/index.ts'
import { svgdDirection } from '../../../sampling/index.ts'
import { primalOf, tensor, toFlat, type Value } from '../../../tensor/index.ts'
import { runAlgorithm } from '../../../trace/index.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { svgdPosterior, svgdProgramAlgorithm, svgdTensorDirection } from './svgd.ts'
import { svi } from './svi.ts'

describe('the Stein direction on tensors', () => {
  const n = 6
  const d = 3
  const x = normalDraws(key(1), [n, d])
  const g = normalDraws(key(2), [n, d])

  it('is the direction of the sampling domain for the RBF kernel, to rounding', () => {
    for (const h of [0.2, 0.7, 3]) {
      const reference = svgdDirection(Float64Array.from(toFlat(x)), Float64Array.from(toFlat(g)), d, h)
      const mine = toFlat(svgdTensorDirection(rbfKernel({ lengthScale: Math.sqrt(h / 2) }), x, g))
      for (const [i, v] of mine.entries()) expect(Math.abs(v - (reference[i] ?? 0))).toBeLessThan(1e-12)
    }
  })

  it('is the hand-written direction for the rational quadratic kernel, k = 1 / (1 + |x - y|^2 / (2 l^2)) with alpha 1', () => {
    const l = 0.9
    const xs = toFlat(x)
    const gs = toFlat(g)
    const row = (i: number): number[] => Array.from({ length: d }, (_, c) => xs[i * d + c] ?? 0)
    const mine = toFlat(svgdTensorDirection(rationalQuadraticKernel({ lengthScale: l, alpha: 1 }), x, g))
    for (let i = 0; i < n; i++)
      for (let c = 0; c < d; c++) {
        let sum = 0
        for (let j = 0; j < n; j++) {
          const diff = row(j).map((v, k) => v - (row(i)[k] ?? 0))
          const k = 1 / (1 + diff.reduce((a, b) => a + b * b, 0) / (2 * l * l))
          // grad over x_j of k(x_j, x_i) = -k^2 (x_j - x_i) / l^2
          sum += k * (gs[j * d + c] ?? 0) - (k * k * (diff[c] ?? 0)) / (l * l)
        }
        expect(Math.abs(sum / n - (mine[i * d + c] ?? 0))).toBeLessThan(1e-12)
      }
  })
})

const momentsOf = (draws: Value, dim: number) => {
  const flat = Array.from(toFlat(primalOf(draws)))
  const n = flat.length / dim
  const mean = Array.from({ length: dim }, (_, a) => flat.reduce((s, v, i) => s + (i % dim === a ? v : 0), 0) / n)
  const cov = (a: number, b: number): number =>
    flat.reduce(
      (s, _v, i) =>
        i % dim === 0 ? s + ((flat[i + a] ?? 0) - (mean[a] ?? 0)) * ((flat[i + b] ?? 0) - (mean[b] ?? 0)) : s,
      0,
    ) / n
  return { mean, cov }
}

const fit = (program: Model, particles: number, steps: number, options = {}, seed = 1) => {
  const r = runAlgorithm(svgdProgramAlgorithm(program, { particles, ...options }), { seed, maxSteps: steps })
  return { state: r.state, status: r.status, posterior: svgdPosterior(program, r.state) }
}

describe('SVGD on a Gaussian posterior', () => {
  // z ~ N(0, 2^2), y | z ~ N(z, 1), y = 1.5: the posterior is N(1.2, 0.8).
  const model: Model = () => {
    const z = sample('z', normal(0, 2))
    observe('y', normal(z, 1), 1.5)
  }

  it('with one particle is MAP: the mode of the posterior', () => {
    const { state, status } = fit(model, 1, 2000)
    expect(status).toBe('converged')
    expect(Math.abs((toFlat(state.particles)[0] ?? 0) - 1.2)).toBeLessThan(1e-5)
  })

  it('with fifty particles recovers the mean and the standard deviation of the exact posterior', () => {
    const { posterior } = fit(model, 50, 600)
    const m = momentsOf(posterior.draws?.['z'] as Value, 1)
    expect(Math.abs((m.mean[0] ?? 0) - 1.2)).toBeLessThan(0.05)
    // Fifty particles are a little under-dispersed (variance 0.75 against 0.8).
    expect(Math.abs(Math.sqrt(m.cov(0, 0)) / Math.sqrt(0.8) - 1)).toBeLessThan(0.1)
  })
})

describe('SVGD on a correlated target and a bimodal one', () => {
  const rho = 0.9
  const correlated: Model = () => {
    sample(
      'x',
      multivariateNormal([0, 0], {
        covariance: tensor([
          [1, rho],
          [rho, 1],
        ]),
      }),
    )
  }

  it('keeps the correlation of a Gaussian that a mean-field normal cannot have', { timeout: 60_000 }, () => {
    const { posterior } = fit(correlated, 50, 800)
    const m = momentsOf(posterior.draws?.['x'] as Value, 2)
    const corr = m.cov(0, 1) / Math.sqrt(m.cov(0, 0) * m.cov(1, 1))
    expect(Math.abs(corr - rho)).toBeLessThan(0.03)
    expect(Math.abs(m.mean[0] ?? 0)).toBeLessThan(0.05)
    expect(Math.abs(Math.sqrt(m.cov(0, 0)) - 1)).toBeLessThan(0.1)
    // The mean-field SVI fit of the same target has no correlation at all, and is narrower by sqrt(1 - rho^2).
    const meanField = svi(correlated, undefined, { key: key(1), numSteps: 1500 })
    const mf = momentsOf(meanField.posterior.sample(key(2), 4000)['x'] as Value, 2)
    const mfCorr = mf.cov(0, 1) / Math.sqrt(mf.cov(0, 0) * mf.cov(1, 1))
    expect(Math.abs(mfCorr)).toBeLessThan(0.1)
    expect(corr - mfCorr).toBeGreaterThan(0.75)
    expect(Math.sqrt(mf.cov(0, 0))).toBeLessThan(0.6)
  })

  it('populates both modes of a bimodal target, which a Gaussian guide takes one of', { timeout: 60_000 }, () => {
    const bimodal: Model = () => {
      sample('z', compose.mixtureSameFamily({ probs: [0.5, 0.5] }, normal([-3, 3], 0.5)))
    }
    const { posterior } = fit(bimodal, 50, 800)
    const z = toFlat(primalOf(posterior.draws?.['z'] as Value))
    const right = z.filter((v) => v > 0).length / z.length
    expect(right).toBeGreaterThan(0.3)
    expect(right).toBeLessThan(0.7)
    // Every particle is at one of the modes (-3 or 3), not between.
    expect(z.filter((v) => Math.abs(Math.abs(v) - 3) < 1.5).length / z.length).toBeGreaterThan(0.95)
  })
})

describe('the particles as a posterior', () => {
  it('are mapped back to the support of each site: positive draws for a positive site', () => {
    const positive: Model = () => {
      const s = sample('s', exponential(1))
      observe('y', normal(0, s), 0.5)
    }
    const { posterior } = fit(positive, 20, 100)
    const s = toFlat(primalOf(posterior.draws?.['s'] as Value))
    expect(s.length).toBe(20)
    expect(s.every((v) => v > 0)).toBe(true)
    expect(posterior.form).toBe('samples')
    expect(posterior.logEvidence).toBeUndefined()
  })

  it('refuses what it cannot do', () => {
    const program: Model = () => {
      sample('z', normal(0, 1))
    }
    expect(() => svgdProgramAlgorithm(program, { particles: 0 })).toThrow(/positive integer/)
    expect(() => svgdProgramAlgorithm(program, { learningRate: 0 })).toThrow(/learning rate must be positive/)
    expect(() => svgdProgramAlgorithm(program, { bandwidth: -1 })).toThrow(/bandwidth must be positive/)
  })
})
