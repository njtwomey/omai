/**
 * The evidence lower bound of a variational network (Bayes by Backprop, Blundell et al. 2015): likelihoods for regression
 * (Gaussian with a known or a learned noise) and classification (categorical), the minibatch ELBO with the data term scaled
 * to the whole data set and the KL term with an optional annealing weight (`bayesianElbo`), and the two pieces that plug
 * into `fit`: the per-row loss (`meanNll`) and the KL penalty with its schedule (`klPenalty`, `klWarmup`). With a full
 * batch and unit KL weight the loss `meanNll + klPenalty` is the negative ELBO divided by the number of rows.
 */

import { OmaiError } from '../../base/index.ts'
import { crossEntropy, gaussianLogLikelihood } from '../../losses/index.ts'
import type { Key } from '../../random/index.ts'
import {
  add,
  asTensor,
  exp,
  expandDims,
  eye,
  mean,
  mul,
  neg,
  reshape,
  sliceAxis,
  softmax,
  sub,
  sum,
  type TensorLike,
  type Value,
  zeros,
  zerosLike,
} from '../../tensor/index.ts'
import type { Module, Params } from '../module/module.ts'
import { networkKl } from './bayes-network.ts'

/** A likelihood over a network's output: the log-probability of each row's target. */
export interface Likelihood {
  readonly name: 'gaussian' | 'categorical'
  /**
   * The log-likelihood of each row's target given the network's output for it.
   *
   * @param output - The network's output `[n, ...]`: means (and log standard deviations when the noise is learned), or logits.
   * @param target - The targets `[n]` or `[n, o]` (class indices for the categorical likelihood).
   * @returns The log-likelihood of every row `[n]`, differentiable in the output.
   */
  logLikelihood(output: Value, target: Value): Value
  /**
   * The part of an output that is the predicted mean (or the logits): the output itself, or its first half when the noise is learned.
   *
   * @param output - The network's output.
   * @returns The means or logits `[n, o]`.
   */
  meanOf(output: Value): Value
  /**
   * The observation noise variance of each output column, zero for the categorical likelihood.
   *
   * @param output - The network's output.
   * @returns The variances, with the shape of `meanOf(output)`.
   */
  noiseVariance(output: Value): Value
  /**
   * The Hessian of the negative log-likelihood with respect to the mean (or the logits), per row, which is also its
   * Gauss-Newton curvature: `I / sigma^2` for the Gaussian likelihood with a known noise, `diag(p) - p p^T` for the
   * categorical one.
   *
   * @param output - The network's output.
   * @returns The curvature `[n, o, o]`.
   */
  curvature(output: Value): Value
}

/** Options of {@link gaussianLikelihood}. */
export interface GaussianLikelihoodOptions {
  /**
   * The known observation standard deviation. Without it the noise is learned: the output ends in log standard
   * deviations, as a `GaussianNoiseHead` makes it.
   */
  readonly noise?: number
}

/**
 * The Gaussian regression likelihood `y ~ N(f(x), sigma^2)`: with a known `noise` the network's output is the mean; without,
 * the output has twice the width, the means and then the log standard deviations (a `GaussianNoiseHead`).
 *
 * @param options - The known noise standard deviation, if any.
 * @returns The likelihood.
 * @concept bayesian-neural-networks
 * @index function Gaussian regression likelihood for a variational network, known or learned noise.
 * @example
 * ```ts
 * import { gaussianLikelihood } from 'omai-engine/nn'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(gaussianLikelihood({ noise: 1 }).logLikelihood(tensor([[0]]), tensor([0]))).map((v) => v + 0.5 * Math.log(2 * Math.PI)) // => [0]
 * ```
 */
export function gaussianLikelihood(options: GaussianLikelihoodOptions = {}): Likelihood {
  const known = options.noise
  if (known !== undefined && !(known > 0))
    throw new OmaiError('value', `gaussianLikelihood: noise must be positive, got ${known}`)
  const split = (output: Value): { readonly f: Value; readonly logSd: Value | undefined } => {
    if (known !== undefined) return { f: output, logSd: undefined }
    const axis = output.shape.length - 1
    const width = output.shape[axis] ?? 0
    if (width % 2 !== 0)
      throw new OmaiError('shape', `gaussianLikelihood: a learned noise needs an even output width, got ${width}`)
    return { f: sliceAxis(output, axis, 0, width / 2), logSd: sliceAxis(output, axis, width / 2, width) }
  }
  return {
    name: 'gaussian',
    logLikelihood: (output, target) => {
      const { f, logSd } = split(output)
      return gaussianLogLikelihood(f, reshape(target, f.shape), {
        logVariance: logSd === undefined ? 2 * Math.log(known as number) : mul(logSd, 2),
      })
    },
    meanOf: (output) => split(output).f,
    noiseVariance: (output) => {
      const { f, logSd } = split(output)
      return logSd === undefined ? add(zerosLike(f), (known as number) ** 2) : exp(mul(logSd, 2))
    },
    curvature: (output) => {
      if (known === undefined) throw new OmaiError('value', 'gaussianLikelihood: the curvature needs a known noise')
      const width = output.shape[output.shape.length - 1] ?? 1
      return add(zeros([output.shape[0] ?? 1, width, width]), mul(eye(width), 1 / known ** 2))
    },
  }
}

/**
 * The categorical likelihood of class targets given the network's logits.
 *
 * @returns The likelihood.
 * @concept bayesian-neural-networks
 * @index function Categorical likelihood of class labels for a variational network.
 * @example
 * ```ts
 * import { categoricalLikelihood } from 'omai-engine/nn'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(categoricalLikelihood().logLikelihood(tensor([[0, 0]]), tensor([1]))) // => [-0.6931471805599453]
 * ```
 */
export function categoricalLikelihood(): Likelihood {
  return {
    name: 'categorical',
    logLikelihood: (output, target) => neg(crossEntropy(output, target, { reduction: 'none' })),
    meanOf: (output) => output,
    noiseVariance: (output) => zerosLike(output),
    curvature: (output) => {
      const p = softmax(output, -1)
      const width = output.shape[output.shape.length - 1] ?? 1
      return sub(mul(expandDims(p, -1), eye(width)), mul(expandDims(p, -1), expandDims(p, -2)))
    },
  }
}

/** The weight of the KL term at a training step: a constant, or a schedule (annealing). */
export type KlWeight = number | ((step: number) => number)

/**
 * A linear warm-up of the KL weight from 0 to 1 over the first `steps` steps (KL annealing, Bowman et al. 2016; Sonderby
 * et al. 2016), for the `klWeight` of the ELBO.
 *
 * @param steps - The number of steps to reach full weight.
 * @returns The schedule.
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { klWarmup } from 'omai-engine/nn'
 * [0, 50, 100, 500].map(klWarmup(100)) // => [0, 0.5, 1, 1]
 * ```
 */
export function klWarmup(steps: number): (step: number) => number {
  if (!(steps > 0)) throw new OmaiError('value', `klWarmup: steps must be positive, got ${steps}`)
  return (step) => Math.min(1, Math.max(0, step / steps))
}

const weightAt = (w: KlWeight | undefined, step: number): number =>
  w === undefined ? 1 : typeof w === 'number' ? w : w(step)

/** Options of {@link bayesianElbo}. */
export interface BayesianElboOptions {
  readonly likelihood: Likelihood
  /** The number of rows of the whole data set the minibatch comes from (default the minibatch's own size). */
  readonly dataSize?: number
  /** The weight of the KL term in `loss` (default 1; an annealing weight, a number here, is fixed at the step). */
  readonly klWeight?: number
  /** The key of the forward pass's draw. */
  readonly key: Key
}

/** The terms of a minibatch ELBO. */
export interface BayesianElbo {
  /** The data term `-(N / B) sum_b log p(y_b | x_b, w)`, scaled to the whole data set, for one draw of the weights. */
  readonly nll: Value
  /** The closed-form `KL(q || prior)`. */
  readonly kl: Value
  /** The loss to minimise, `nll + klWeight * kl`. */
  readonly loss: Value
  /** The ELBO estimate `-(nll + kl)` (unit KL weight). */
  readonly elbo: Value
}

/**
 * The minibatch ELBO of a variational network at its parameters, for one draw of the weights by the layers' forward
 * estimators: the data term `-(N / B) sum_b log p(y_b | x_b)` scaled to the whole data set of `N` rows (the minibatch has
 * `B`), and the KL of the posterior from the prior in closed form. Differentiable in the parameters, so the gradient of
 * `loss` is the Bayes-by-Backprop gradient.
 *
 * @param model - The network (variational layers in training mode draw from `options.key`).
 * @param params - The parameters to evaluate at.
 * @param batch - The minibatch inputs and targets.
 * @param options - The likelihood, the data-set size, the KL weight and the key.
 * @returns The terms.
 * @concept bayesian-neural-networks
 * @index function Minibatch ELBO of a variational network: scaled data term and closed-form KL.
 * @example
 * ```ts
 * import { bayesianElbo, bayesianMlp, gaussianLikelihood } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * const net = bayesianMlp([1, 4, 1], { key: key(0) })
 * const t = bayesianElbo(net, net.params, { x: [[0], [1]], y: [0, 1] }, { likelihood: gaussianLikelihood({ noise: 0.1 }), key: key(1) })
 * item(t.elbo) < 0 // => true
 * ```
 */
export function bayesianElbo(
  model: Module,
  params: Params,
  batch: { readonly x: TensorLike; readonly y: TensorLike },
  options: BayesianElboOptions,
): BayesianElbo {
  const output = model.apply(params, asTensor(batch.x), { train: true, key: options.key })
  const logLik = options.likelihood.logLikelihood(output, asTensor(batch.y))
  const rows = logLik.shape[0] ?? 1
  const nll = mul(neg(sum(logLik)), (options.dataSize ?? rows) / rows)
  const kl = networkKl(model, params)
  const loss = add(nll, mul(kl, options.klWeight ?? 1))
  return { nll, kl, loss, elbo: neg(add(nll, kl)) }
}

/**
 * The per-row loss of Bayes by Backprop for `fit`: the mean over the minibatch rows of the negative log-likelihood. With
 * the data term scaled to `N` rows and the KL term divided by `N` (`klPenalty`), the loss is the negative ELBO per row.
 *
 * @param likelihood - The likelihood.
 * @returns A loss of the network's output and the targets.
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { gaussianLikelihood, meanNll } from 'omai-engine/nn'
 * import { item, tensor } from 'omai-engine/tensor'
 * Math.abs(item(meanNll(gaussianLikelihood({ noise: 1 }))(tensor([[0]]), tensor([0]))) - 0.5 * Math.log(2 * Math.PI)) < 1e-12 // => true
 * ```
 */
export function meanNll(likelihood: Likelihood): (output: Value, target: Value) => Value {
  return (output, target) => neg(mean(likelihood.logLikelihood(output, target)))
}

/**
 * The KL term of Bayes by Backprop per row, `weight(step) * KL(q || prior) / N`, as the `penalty` of `fit` (the trainer
 * base's `penalty`): added to `meanNll` it makes the minibatch loss `(1 / N)` times the negative ELBO, with the data
 * term scaled to `N` rows. The weight is a number or a schedule of the step (`klWarmup`).
 *
 * @param model - The network.
 * @param options - The number of rows `N` of the whole data set and the KL weight (default 1).
 * @returns A penalty of the parameters and the step.
 * @concept bayesian-neural-networks
 * @index function KL penalty per training row for fit: weight(step) * KL(q || prior) / N.
 * @example
 * ```ts
 * import { bayesianMlp, klPenalty } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * const net = bayesianMlp([1, 2, 1], { key: key(0) })
 * item(klPenalty(net, { dataSize: 10, klWeight: 0 })(net.params, 0)) // => 0
 * ```
 */
export function klPenalty(
  model: Module<never, unknown>,
  options: { readonly dataSize: number; readonly klWeight?: KlWeight },
): (params: Params, step: number) => Value {
  if (!(options.dataSize > 0))
    throw new OmaiError('value', `klPenalty: dataSize must be positive, got ${options.dataSize}`)
  return (params, step) => mul(networkKl(model, params), weightAt(options.klWeight, step) / options.dataSize)
}
