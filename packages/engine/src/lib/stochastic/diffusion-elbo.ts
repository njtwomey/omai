/**
 * The variational bound of a discrete-time diffusion model on the negative log-likelihood of continuous data (Ho et al.,
 * 2020, equation 5): `diffusionElbo` adds the prior term L_T, the KL divergences L_{t-1} of the learned reverse steps
 * from the true posteriors q(x_{t-1} | x_t, x_0), and the Gaussian decoder term L_0, all in nats per point.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import {
  add,
  cumsum,
  div,
  exp,
  log1p,
  mul,
  neg,
  promoteFloat,
  reshape,
  square,
  sub,
  sum,
  type TensorLike,
  tensor,
  toFlat,
  toVector,
  type Value,
} from '../tensor/index.ts'
import { type DiffusionModel, type DiffusionPrediction, toX0AndNoise } from './diffusion-models.ts'

/** Options of {@link diffusionElbo}. */
export interface DiffusionElboOptions {
  /**
   * The variance of the reverse steps: 'beta' (default) uses sigma_t^2 = beta_t, 'posterior' the posterior variance
   * beta-tilde_t = (1 - alpha-bar_{t-1}) / (1 - alpha-bar_t) beta_t. The decoder term always uses beta_1.
   */
  readonly reverseVariance?: 'beta' | 'posterior'
  /** Independent noise draws averaged per point (default 1; the bound is unbiased, its variance falls as 1 / draws). */
  readonly draws?: number
  /** What the model predicts (default 'epsilon'). */
  readonly prediction?: DiffusionPrediction
}

/** Sum over every axis but the first: one value per point. */
const perPoint = (v: Value): Value => sum(reshape(v, [v.shape[0] ?? 1, -1]), 1)

/**
 * The variational bound of a DDPM on -log p(x_0), in nats per point: L_T + sum_{t >= 2} L_{t-1} + L_0 with
 * L_T = KL(q(x_T | x_0) || N(0, I)), L_{t-1} = KL(q(x_{t-1} | x_t, x_0) || p(x_{t-1} | x_t)) and L_0 = -log p(x_0 | x_1)
 * a Gaussian of variance beta_1 (continuous data). The reverse mean is mu_theta = (x_t - beta_t epsilon / sqrt(1 -
 * alpha-bar_t)) / sqrt(alpha_t) with epsilon the model's noise estimate at x_t = sqrt(alpha-bar_t) x_0 + sqrt(1 - alpha-bar_t)
 * noise, one draw of noise per point and step. The model is called at time t / T for step t of T, the times of
 * `discreteSchedule(betas)`; the noise of step t of draw j is `normal(foldIn(foldIn(key, j), t), shape)`.
 *
 * @param model - The model (x_t, time) giving the prediction of `options.prediction`.
 * @param betas - The noise variances beta_1 .. beta_T of the forward process, each in (0, 1).
 * @param x0 - Data `[N, ...]`.
 * @param key - Randomness for the noise draws.
 * @param options - Reverse variance, number of draws and the model's parameterisation.
 * @returns The bound per point `[N]`, in nats.
 * @throws OmaiError with code `value` when `betas` is empty or leaves (0, 1), or `draws` is not a positive integer.
 * @concept diffusion-models
 * @index function Variational bound (ELBO) of a DDPM on the negative log-likelihood, per point.
 * @example
 * ```ts
 * import { diffusionElbo } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * import { zerosLike } from 'omai-engine/tensor'
 * // A model that predicts no noise, on one point with one step.
 * diffusionElbo((x) => zerosLike(x), [0.5], [[0.3]], key(0)).shape // => [1]
 * ```
 */
export function diffusionElbo(
  model: DiffusionModel,
  betas: TensorLike,
  x0: TensorLike,
  key: Key,
  options: DiffusionElboOptions = {},
): Value {
  const betasFlat = toVector(betas, 'diffusionElbo')
  const steps = betasFlat.length
  if (steps === 0 || betasFlat.some((b) => !(b > 0 && b < 1)))
    throw new OmaiError('value', 'diffusionElbo: betas must be a non-empty list in (0, 1)')
  const draws = options.draws ?? 1
  if (!Number.isInteger(draws) || draws < 1)
    throw new OmaiError('value', `diffusionElbo: draws must be a positive integer, got ${draws}`)
  const posterior = (options.reverseVariance ?? 'beta') === 'posterior'
  const prediction = options.prediction ?? 'epsilon'
  const [x] = promoteFloat(x0) as [Value]
  const d = x.shape.slice(1).reduce((a, b) => a * b, 1)
  // alpha-bar_t = prod (1 - beta_s), with alpha-bar_0 = 1 in front.
  const bars = [1, ...toFlat(exp(cumsum(log1p(neg(tensor([...betasFlat]))))))]
  const barT = bars[steps] as number
  // L_T = KL(N(sqrt(abar) x_0, (1 - abar) I) || N(0, I)) = 1/2 sum (abar x_0^2 - abar - log(1 - abar)).
  const prior = mul(perPoint(sub(mul(square(x), barT), barT + Math.log(1 - barT))), 0.5)
  let total: Value | undefined
  for (let draw = 0; draw < draws; draw++) {
    let terms: Value = prior
    for (let t = 1; t <= steps; t++) {
      const [beta, bar, previous] = [betasFlat[t - 1] as number, bars[t] as number, bars[t - 1] as number]
      const alpha = 1 - beta
      const noise = normal(foldIn(foldIn(key, draw), t), x.shape)
      const xt = add(mul(x, Math.sqrt(bar)), mul(noise, Math.sqrt(1 - bar)))
      const estimate = toX0AndNoise(prediction, model(xt, t / steps), xt, Math.sqrt(bar), Math.sqrt(1 - bar)).noise
      const mu = div(sub(xt, mul(estimate, beta / Math.sqrt(1 - bar))), Math.sqrt(alpha))
      if (t === 1) {
        // L_0 = -log N(x_0; mu_theta(x_1, 1), beta_1 I).
        terms = add(terms, add(div(perPoint(square(sub(x, mu))), 2 * beta), 0.5 * d * Math.log(2 * Math.PI * beta)))
        continue
      }
      // q(x_{t-1} | x_t, x_0) = N(mu-tilde, beta-tilde I) against p = N(mu_theta, sigma^2 I).
      const tilde = ((1 - previous) / (1 - bar)) * beta
      const muTilde = add(
        mul(x, (Math.sqrt(previous) * beta) / (1 - bar)),
        mul(xt, (Math.sqrt(alpha) * (1 - previous)) / (1 - bar)),
      )
      const variance = posterior ? tilde : beta
      const ratio = tilde / variance
      terms = add(
        terms,
        add(div(perPoint(square(sub(muTilde, mu))), 2 * variance), 0.5 * d * (ratio - 1 - Math.log(ratio))),
      )
    }
    total = total === undefined ? terms : add(total, terms)
  }
  return div(total as Value, draws)
}
