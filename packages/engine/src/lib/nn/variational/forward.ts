/**
 * The forward estimators of a linear layer whose weights have a factorised Gaussian posterior: how one pass through the
 * layer draws its randomness. `weightSampling` draws one weight matrix per pass (Blundell et al. 2015), the same for
 * every example of the batch. `localReparameterisation` (Kingma, Salimans and Welling 2015) draws the pre-activations
 * instead, whose mean and variance are exact for independent Gaussian weights, with independent noise per example.
 * `flipout` (Wen et al. 2018) draws one weight perturbation per pass and decorrelates it across the examples with random
 * sign matrices. All three have the same expected output, the same expected log-likelihood and the same expected
 * gradient; they differ in the variance of the gradient. `bayesEstimators` is the slot of the three as an option table.
 */

import { bernoulli, foldIn, type Key, normal } from '../../random/index.ts'
import { dict, type Option, type OptionTable, optionTable } from '../../space/index.ts'
import { add, mul, ones, sqrt, square, type Tensor, type Value, where } from '../../tensor/index.ts'
import { linear } from '../functional/linear.ts'

/**
 * The factorised Gaussian posterior of a linear layer `y = x W^T + b`: the mean and the standard deviation of every weight
 * `[out, in]` and, when the layer has a bias, of every bias `[out]`.
 */
export interface GaussianLinear {
  readonly weightMean: Value
  readonly weightScale: Value
  readonly biasMean?: Value
  readonly biasScale?: Value
}

/** A forward estimator: the layer's output `[..., out]` for an input `[..., in]` and a key. */
export type ForwardEstimator = (x: Value, q: GaussianLinear, key: Key) => Value

const noise = (key: Key, like: Value | Tensor): Tensor<'float64'> => normal(key, like.shape)

/** A tensor of independent random signs, plus or minus one with probability one half. */
function signs(key: Key, shape: readonly number[]): Value {
  return where(bernoulli(key, 0.5, shape), ones(shape), mul(ones(shape), -1))
}

/**
 * One draw of the weights and the bias per forward pass, shared by every example of the batch (Bayes by Backprop,
 * Blundell et al. 2015): `W = mu + sigma * eps`, `y = x W^T + b`.
 *
 * @param x - Input `[..., in]`.
 * @param q - The posterior.
 * @param key - The key of the draw.
 * @returns The output `[..., out]`, differentiable in the means and the scales.
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { weightSampling } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { tensor } from 'omai-engine/tensor'
 * const q = { weightMean: tensor([[1, 2]]), weightScale: tensor([[0, 0]]) }
 * weightSampling(tensor([[1, 1]]), q, key(0)).shape // => [1, 1]
 * ```
 */
export function weightSampling(x: Value, q: GaussianLinear, key: Key): Value {
  const w = add(q.weightMean, mul(q.weightScale, noise(foldIn(key, 0), q.weightMean)))
  const b =
    q.biasMean === undefined || q.biasScale === undefined
      ? undefined
      : add(q.biasMean, mul(q.biasScale, noise(foldIn(key, 1), q.biasMean)))
  return linear(x, w, b)
}

/**
 * Local reparameterisation (Kingma, Salimans and Welling 2015): with independent Gaussian weights the pre-activation of
 * each example is Gaussian with mean `x mu^T + b_mu` and variance `x^2 (sigma^2)^T + sigma_b^2`, so it is sampled
 * directly, with independent noise for every example and unit. The expected output and the expected gradient are those
 * of weight sampling; the noise of different examples is independent, which lowers the variance of the gradient of
 * the data term.
 *
 * @param x - Input `[..., in]`.
 * @param q - The posterior.
 * @param key - The key of the draw.
 * @returns The output `[..., out]`, differentiable in the means and the scales.
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { localReparameterisation } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * const q = { weightMean: tensor([[1, 2]]), weightScale: tensor([[0, 0]]) }
 * toArray(localReparameterisation(tensor([[1, 1]]), q, key(0))) // => [[3]]
 * ```
 */
export function localReparameterisation(x: Value, q: GaussianLinear, key: Key): Value {
  const mean = linear(x, q.weightMean, q.biasMean)
  let variance = linear(square(x), square(q.weightScale))
  if (q.biasScale !== undefined) variance = add(variance, square(q.biasScale))
  // A tiny floor keeps the gradient of the square root finite where the variance is zero.
  return add(mean, mul(sqrt(add(variance, 1e-24)), noise(foldIn(key, 0), mean)))
}

/**
 * Flipout (Wen et al. 2018): one perturbation `dW = sigma * eps` of the weights per forward pass, made pseudo-independent
 * across the examples by random sign matrices, `y_n = x_n mu^T + b_mu + r_n * ((x_n * s_n) dW^T + db)` with `s_n` and `r_n`
 * random signs on the input and output units of example `n`. A Gaussian perturbation is symmetric, so each example's output
 * has the marginal law of weight sampling and the same expected gradient; the sign matrices decorrelate the examples.
 *
 * @param x - Input `[..., in]`.
 * @param q - The posterior.
 * @param key - The key of the draw.
 * @returns The output `[..., out]`, differentiable in the means and the scales.
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { flipout } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * const q = { weightMean: tensor([[1, 2]]), weightScale: tensor([[0, 0]]) }
 * toArray(flipout(tensor([[1, 1]]), q, key(0))) // => [[3]]
 * ```
 */
export function flipout(x: Value, q: GaussianLinear, key: Key): Value {
  const mean = linear(x, q.weightMean, q.biasMean)
  const deltaW = mul(q.weightScale, noise(foldIn(key, 0), q.weightMean))
  let perturbation = linear(mul(x, signs(foldIn(key, 1), x.shape)), deltaW)
  if (q.biasScale !== undefined && q.biasMean !== undefined)
    perturbation = add(perturbation, mul(q.biasScale, noise(foldIn(key, 2), q.biasMean)))
  return add(mean, mul(perturbation, signs(foldIn(key, 3), mean.shape)))
}

/** What a forward estimator does, for selectors. */
export interface BayesEstimatorProperties {
  /** Whether the noise of different examples of a batch is independent (not a single shared draw of the weights). */
  readonly independentAcrossExamples: boolean
  /** Whether it samples the pre-activations (exact for a linear layer, but not a draw of the weights). */
  readonly samplesPreActivations: boolean
}

/**
 * The forward estimators as one slot: `weight` (one weight draw per pass), `local` (local reparameterisation) and
 * `flipout`. One `union` space for controls and grids.
 *
 * @concept bayesian-neural-networks
 * @index table Forward estimators of a Bayesian linear layer: weight sampling, local reparameterisation, flipout.
 * @example
 * ```ts
 * import { bayesEstimators } from 'omai-engine/nn'
 * bayesEstimators.names // => ['weight', 'local', 'flipout']
 * ```
 */
export const bayesEstimators: OptionTable<ForwardEstimator, BayesEstimatorProperties> = optionTable(
  {
    weight: {
      description: 'one draw of the weights per pass, shared by the whole batch (Blundell et al. 2015)',
      properties: { independentAcrossExamples: false, samplesPreActivations: false },
      space: dict({}),
      make: (): ForwardEstimator => weightSampling,
    } satisfies Option<ForwardEstimator, BayesEstimatorProperties>,
    local: {
      description: 'sample the pre-activations, independent across examples (Kingma et al. 2015)',
      properties: { independentAcrossExamples: true, samplesPreActivations: true },
      space: dict({}),
      make: (): ForwardEstimator => localReparameterisation,
    } satisfies Option<ForwardEstimator, BayesEstimatorProperties>,
    flipout: {
      description: 'one weight perturbation per pass, decorrelated across examples by random signs (Wen et al. 2018)',
      properties: { independentAcrossExamples: true, samplesPreActivations: false },
      space: dict({}),
      make: (): ForwardEstimator => flipout,
    } satisfies Option<ForwardEstimator, BayesEstimatorProperties>,
  },
  { default: 'local', label: 'forward estimator', description: 'How a Bayesian layer draws its randomness in a pass.' },
)
