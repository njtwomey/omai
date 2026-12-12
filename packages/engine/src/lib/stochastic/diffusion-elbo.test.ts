import { describe, expect, it } from 'vitest'
import { foldIn, key, normal } from '../random/index.ts'
import { mul, tensor, toArray, toFlat, type Value, zerosLike } from '../tensor/index.ts'
import { diffusionElbo } from './diffusion-elbo.ts'
import { linearBetas } from './diffusion-models.ts'

const root = key(3)
const x0 = tensor([
  [0.3, -0.5],
  [1.2, 0.4],
  [-0.8, 0.1],
])
const rows = toArray(x0) as number[][]
const d = 2

/** The noise of step t of draw j, as documented. */
const noiseAt = (draw: number, t: number): number[][] =>
  toArray(normal(foldIn(foldIn(root, draw), t), [3, d])) as number[][]

const alphaBars = (betas: readonly number[]): number[] => {
  const bars = [1]
  for (const b of betas) bars.push((bars.at(-1) as number) * (1 - b))
  return bars
}

/** L_T per point. */
const priorTerm = (betas: readonly number[]): number[] => {
  const bar = alphaBars(betas).at(-1) as number
  return rows.map((r) => 0.5 * r.reduce((a, v) => a + bar * v * v - bar - Math.log(1 - bar), 0))
}

describe('diffusionElbo', () => {
  it('with one step is the prior term plus the Gaussian decoder term, by hand', () => {
    const betas = [0.3]
    const bar = 0.7
    const eps = noiseAt(0, 1)
    // The model predicts no noise: mu_theta = x_1 / sqrt(alpha_1).
    const expected = rows.map((r, i) => {
      const x1 = r.map((v, j) => Math.sqrt(bar) * v + Math.sqrt(1 - bar) * (eps[i]?.[j] as number))
      const decoder = r.reduce((a, v, j) => a + (v - (x1[j] as number) / Math.sqrt(0.7)) ** 2, 0) / (2 * 0.3)
      return (priorTerm(betas)[i] as number) + decoder + 0.5 * d * Math.log(2 * Math.PI * 0.3)
    })
    const out = diffusionElbo((x) => zerosLike(x), betas, x0, root)
    expect(out.shape).toEqual([3])
    const got = Array.from(toFlat(out))
    for (const [i, v] of expected.entries()) expect(got[i]).toBeCloseTo(v, 10)
  })

  const betas = [0.05, 0.1, 0.15, 0.2, 0.25]
  const first = betas[0] as number
  const T = betas.length
  const bars = alphaBars(betas)
  // The model that is told the noise: it returns the epsilon of the draw whose step it is asked about.
  const oracle = (_xt: Value, tau: number): Value => tensor(noiseAt(0, Math.round(tau * T))) as Value

  it('an oracle that knows the noise leaves only the variance mismatch: zero reverse terms for the posterior variance', () => {
    // mu_theta is then exact, so L_0 is the Gaussian normaliser and every KL of the reverse steps vanishes.
    const out = Array.from(toFlat(diffusionElbo(oracle, betas, x0, root, { reverseVariance: 'posterior' })))
    for (const [i, v] of out.entries()) {
      expect(v).toBeCloseTo((priorTerm(betas)[i] as number) + 0.5 * d * Math.log(2 * Math.PI * first), 10)
    }
  })

  it('with the variance beta_t the oracle pays 1/2 d (r - 1 - log r) at each reverse step, r = beta-tilde / beta', () => {
    let mismatch = 0
    for (let t = 2; t <= T; t++) {
      const r = (1 - (bars[t - 1] as number)) / (1 - (bars[t] as number))
      mismatch += 0.5 * d * (r - 1 - Math.log(r))
    }
    const out = Array.from(toFlat(diffusionElbo(oracle, betas, x0, root)))
    for (const [i, v] of out.entries()) {
      expect(v).toBeCloseTo((priorTerm(betas)[i] as number) + 0.5 * d * Math.log(2 * Math.PI * first) + mismatch, 10)
    }
  })

  it('agrees with the noise-error form of the reverse KL for a model that is wrong', () => {
    // KL = 1/2 d (r - 1 - log r) + beta |eps_theta - eps|^2 / (2 alpha (1 - abar)) for the variance beta (Ho et al., 2020).
    const model = (xt: Value): Value => mul(xt, 0.3)
    const got = Array.from(toFlat(diffusionElbo(model, betas, x0, root)))
    for (const [i, r] of rows.entries()) {
      let total = priorTerm(betas)[i] as number
      for (let t = 1; t <= T; t++) {
        const [beta, bar, previous] = [betas[t - 1] as number, bars[t] as number, bars[t - 1] as number]
        const eps = noiseAt(0, t)[i] as number[]
        const xt = r.map((v, j) => Math.sqrt(bar) * v + Math.sqrt(1 - bar) * (eps[j] as number))
        const guess = xt.map((v) => 0.3 * v)
        if (t === 1) {
          const mu = xt.map((v, j) => (v - (beta / Math.sqrt(1 - bar)) * (guess[j] as number)) / Math.sqrt(1 - beta))
          total +=
            r.reduce((a, v, j) => a + (v - (mu[j] as number)) ** 2, 0) / (2 * beta) +
            0.5 * d * Math.log(2 * Math.PI * beta)
        } else {
          const ratio = (1 - previous) / (1 - bar)
          const error = guess.reduce((a, v, j) => a + (v - (eps[j] as number)) ** 2, 0)
          total += 0.5 * d * (ratio - 1 - Math.log(ratio)) + (beta * error) / (2 * (1 - beta) * (1 - bar))
        }
      }
      expect(got[i]).toBeCloseTo(total, 9)
    }
  })

  it('does not depend on how the model is parameterised: epsilon, x0, v and score oracles give one bound', () => {
    const at = (tau: number): { eps: number[][]; alpha: number; sigma: number } => {
      const t = Math.round(tau * T)
      return { eps: noiseAt(0, t), alpha: Math.sqrt(bars[t] as number), sigma: Math.sqrt(1 - (bars[t] as number)) }
    }
    const reference = Array.from(toFlat(diffusionElbo(oracle, betas, x0, root)))
    const models = {
      x0: (): Value => x0,
      v: (_: Value, tau: number): Value => {
        const { eps, alpha, sigma } = at(tau)
        return tensor(rows.map((r, i) => r.map((v, j) => alpha * (eps[i]?.[j] as number) - sigma * v)))
      },
      score: (_: Value, tau: number): Value => {
        const { eps, sigma } = at(tau)
        return tensor(eps.map((r) => r.map((v) => -v / sigma)))
      },
    } as const
    for (const prediction of ['x0', 'v', 'score'] as const) {
      const got = Array.from(toFlat(diffusionElbo(models[prediction], betas, x0, root, { prediction })))
      for (const [i, v] of reference.entries()) expect(got[i], prediction).toBeCloseTo(v, 8)
    }
  })

  it('averages independent draws: the spread of the bound over keys falls with more draws', () => {
    const data = normal(key(9), [20, 1])
    const model = (xt: Value): Value => mul(xt, 0.5)
    const spread = (draws: number): number => {
      const means = [0, 1, 2, 3, 4, 5, 6, 7].map((s) => {
        const v = Array.from(
          toFlat(diffusionElbo(model, linearBetas(10, { start: 0.01, end: 0.3 }), data, key(100 + s), { draws })),
        )
        return v.reduce((a, b) => a + b, 0) / v.length
      })
      const m = means.reduce((a, b) => a + b, 0) / means.length
      return Math.sqrt(means.reduce((a, b) => a + (b - m) ** 2, 0) / means.length)
    }
    expect(spread(6)).toBeLessThan(0.8 * spread(1))
  })

  it('for Gaussian data with the exact noise predictor the bound sits just above the exact negative log-likelihood', () => {
    const steps = 50
    const schedule = linearBetas(steps, { start: 1e-3, end: 0.2 })
    const bar = alphaBars(schedule)
    const data = normal(key(11), [1000, 1])
    // x_0 ~ N(0, 1): E[eps | x_t] = sqrt(1 - abar) x_t, since the marginal of x_t is N(0, 1) at every step.
    const model = (xt: Value, tau: number): Value => mul(xt, Math.sqrt(1 - (bar[Math.round(tau * steps)] as number)))
    const bound = Array.from(toFlat(diffusionElbo(model, schedule, data, key(5))))
    const nll = Array.from(toFlat(data)).map((v) => 0.5 * v * v + 0.5 * Math.log(2 * Math.PI))
    const gap = (bound.reduce((a, b) => a + b, 0) - nll.reduce((a, b) => a + b, 0)) / bound.length
    expect(gap).toBeGreaterThan(-0.03)
    expect(gap).toBeLessThan(0.12)
  })

  it('refuses betas outside (0, 1), no betas and a number of draws that is not a count', () => {
    const f = (x: Value): Value => zerosLike(x)
    expect(() => diffusionElbo(f, [], x0, root)).toThrow(/betas/)
    expect(() => diffusionElbo(f, [0, 0.1], x0, root)).toThrow(/betas/)
    expect(() => diffusionElbo(f, [0.1, 1], x0, root)).toThrow(/betas/)
    expect(() => diffusionElbo(f, [0.1], x0, root, { draws: 0 })).toThrow(/draws/)
  })
})
