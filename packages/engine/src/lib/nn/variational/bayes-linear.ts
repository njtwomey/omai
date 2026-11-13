/**
 * `BayesLinear`, a fully connected layer with a mean-field Gaussian posterior over its weights and biases (Blundell et al.
 * 2015): each weight has a mean and a scale (a softplus or a log parameterisation of an unconstrained parameter), the
 * prior is a Gaussian with a configurable scale, and the KL divergence from the posterior to the prior is available in
 * closed form. In training mode a forward pass draws its randomness with the layer's forward estimator (weight sampling,
 * local reparameterisation or flipout, see `forward.ts`) from the pass's key; in evaluation mode it uses the means. A
 * network of these layers is trained by maximising the ELBO (`elbo.ts`, `learn/bayes-by-backprop.ts`).
 */

import { OmaiError } from '../../base/index.ts'
import { gaussianKl } from '../../losses/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  add,
  concat,
  div,
  exp,
  full,
  log,
  mul,
  reshape,
  softplus,
  sub,
  type Tensor,
  type Value,
} from '../../tensor/index.ts'
import { linear } from '../functional/linear.ts'
import { torchDefaultUniform } from '../init.ts'
import { type ApplyContext, initKey, isTraining, Module, type Params } from '../module/module.ts'
import { bayesEstimators, type ForwardEstimator, type GaussianLinear } from './forward.ts'

/** How the unconstrained parameter `rho` makes the posterior scale: `softplus(rho)` or `exp(rho)`. */
export type ScaleParameterisation = 'softplus' | 'log'

/** Options of {@link BayesLinear}. */
export interface BayesLinearOptions {
  /** A bias with its own posterior (default true). */
  readonly bias?: boolean
  /** The prior standard deviation of every weight and bias (default 1). */
  readonly priorScale?: number
  /** The prior mean of every weight and bias (default 0). */
  readonly priorMean?: number
  /** The initial posterior standard deviation of every weight and bias (default 0.05). */
  readonly initialScale?: number
  /** The parameterisation of the posterior scale (default `softplus`). */
  readonly parameterisation?: ScaleParameterisation
  /** The `bayesEstimators` option for the forward pass: `{ kind: 'local' }` (default), `weight` or `flipout`. */
  readonly estimator?: 'weight' | 'local' | 'flipout'
  /** The key of the initialisation. */
  readonly key?: Key
}

/** The scale of the posterior from its unconstrained parameter. */
const scaleOf = (rho: Value, how: ScaleParameterisation): Value => (how === 'log' ? exp(rho) : softplus(rho))

/** The log of the posterior scale from its unconstrained parameter (exact for the log parameterisation). */
const logScaleOf = (rho: Value, how: ScaleParameterisation): Value => (how === 'log' ? rho : log(softplus(rho)))

/** The unconstrained parameter whose scale is `sigma`. */
const rhoOf = (sigma: number, how: ScaleParameterisation): number =>
  how === 'log' ? Math.log(sigma) : sigma + Math.log(-Math.expm1(-sigma))

/**
 * A fully connected layer `y = x W^T + b` with an independent Gaussian posterior `N(mu, sigma^2)` over every weight and
 * bias and the prior `N(priorMean, priorScale^2)`. The parameters are `weight_mu`, `weight_rho`, `bias_mu` and `bias_rho`
 * (the scale is `softplus(rho)`, or `exp(rho)` with the log parameterisation). In training mode (the default of a
 * forward pass) the output is a draw by the layer's forward estimator, which needs the pass's key (`ctx.key`; a
 * `Sequential` gives each layer its own); in evaluation mode it is the output at the posterior means. `kl(params)` is
 * the closed-form `KL(q || prior)` summed over the layer's weights and biases, differentiable in the parameters.
 *
 * @concept bayesian-neural-networks
 * @index module Fully connected layer with a mean-field Gaussian posterior over weights, with closed-form KL.
 * @example
 * ```ts
 * import { BayesLinear } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const layer = new BayesLinear(2, 1, { key: key(0) })
 * layer.parameterCount() // => 6
 * layer.kl(layer.params).shape // => []
 * ```
 */
export class BayesLinear extends Module {
  readonly kind = 'BayesLinear'
  readonly inFeatures: number
  readonly outFeatures: number
  readonly bias: boolean
  readonly priorScale: number
  readonly priorMean: number
  readonly initialScale: number
  readonly parameterisation: ScaleParameterisation
  readonly estimator: 'weight' | 'local' | 'flipout'

  constructor(inFeatures: number, outFeatures: number, options: BayesLinearOptions = {}) {
    super()
    this.inFeatures = inFeatures
    this.outFeatures = outFeatures
    this.bias = options.bias ?? true
    this.priorScale = options.priorScale ?? 1
    this.priorMean = options.priorMean ?? 0
    this.initialScale = options.initialScale ?? 0.05
    this.parameterisation = options.parameterisation ?? 'softplus'
    this.estimator = options.estimator ?? 'local'
    if (!(this.priorScale > 0))
      throw new OmaiError('value', `BayesLinear: priorScale must be positive, got ${this.priorScale}`)
    if (!(this.initialScale > 0))
      throw new OmaiError('value', `BayesLinear: initialScale must be positive, got ${this.initialScale}`)
    this.params = this.initParams(initKey('BayesLinear', options.key))
  }

  override initParams(key: Key): Params {
    const rho = rhoOf(this.initialScale, this.parameterisation)
    return {
      weight_mu: torchDefaultUniform(foldIn(key, 0), [this.outFeatures, this.inFeatures], this.inFeatures),
      weight_rho: full([this.outFeatures, this.inFeatures], rho),
      ...(this.bias
        ? {
            bias_mu: torchDefaultUniform(foldIn(key, 1), [this.outFeatures], this.inFeatures),
            bias_rho: full([this.outFeatures], rho),
          }
        : {}),
    }
  }

  /**
   * The posterior's means and standard deviations in the form the forward estimators take.
   *
   * @param params - The layer's parameters.
   * @returns The posterior.
   */
  posterior(params: Params): GaussianLinear {
    const weightMean = params['weight_mu'] as Value
    const weightScale = scaleOf(params['weight_rho'] as Value, this.parameterisation)
    if (!this.bias) return { weightMean, weightScale }
    return {
      weightMean,
      weightScale,
      biasMean: params['bias_mu'] as Value,
      biasScale: scaleOf(params['bias_rho'] as Value, this.parameterisation),
    }
  }

  /**
   * The closed-form `KL(q || prior)` of the layer, summed over its weights and biases (nats).
   *
   * @param params - The layer's parameters.
   * @returns A scalar, differentiable in the parameters.
   */
  kl(params: Params): Value {
    const term = (mu: Value, rho: Value): Value =>
      // KL(N(mu, s^2) || N(m, p^2)) = KL(N((mu - m) / p, (s / p)^2) || N(0, 1)).
      gaussianKl(
        div(sub(mu, this.priorMean), this.priorScale),
        mul(sub(logScaleOf(rho, this.parameterisation), Math.log(this.priorScale)), 2),
        {
          reduction: 'sum',
        },
      )
    const weights = term(params['weight_mu'] as Value, params['weight_rho'] as Value)
    if (!this.bias) return weights
    return add(weights, term(params['bias_mu'] as Value, params['bias_rho'] as Value))
  }

  /**
   * The posterior standard deviations of all the layer's weights and biases, flattened (for summaries).
   *
   * @param params - The layer's parameters.
   * @returns The scales, `[outFeatures * inFeatures (+ outFeatures)]`.
   */
  scales(params: Params): Tensor {
    const q = this.posterior(params)
    const flat = (v: Value): Value => reshape(v, [-1])
    return (
      q.biasScale === undefined ? flat(q.weightScale) : concat([flat(q.weightScale), flat(q.biasScale)])
    ) as Tensor
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const q = this.posterior(params)
    if (!isTraining(ctx)) return linear(x, q.weightMean, q.biasMean)
    if (ctx.key === undefined)
      throw new OmaiError('value', 'BayesLinear: a forward pass in training mode draws weights and needs ctx.key')
    const estimator: ForwardEstimator = bayesEstimators.make({ kind: this.estimator })
    return estimator(x, q, ctx.key)
  }

  outputShape(inputShape: readonly number[]): number[] {
    if (inputShape[inputShape.length - 1] !== this.inFeatures) {
      throw new OmaiError(
        'shape',
        `BayesLinear: expected ${this.inFeatures} input features, got [${inputShape.join(', ')}]`,
      )
    }
    return [...inputShape.slice(0, -1), this.outFeatures]
  }

  override extraRepr(): string {
    return `in_features=${this.inFeatures}, out_features=${this.outFeatures}, bias=${this.bias}, prior_scale=${this.priorScale}, estimator=${this.estimator}`
  }
}
