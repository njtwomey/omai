/**
 * The Monte Carlo predictive distribution of a variational network: run `S` forward passes, each with its own draw of the
 * weights, and summarise the outputs. For a Gaussian likelihood the summary is the predictive mean and the law of total
 * variance (the epistemic variance of the mean over the draws plus the aleatoric noise variance); for a categorical
 * likelihood it is the mean class probabilities, their variance over the draws, the entropy of the mean and the mutual
 * information between the label and the weights (the epistemic part of the entropy, BALD).
 */

import { OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  add,
  asTensor,
  log,
  logSoftmax,
  mean,
  mul,
  neg,
  softmax,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  type Value,
  variance,
} from '../../tensor/index.ts'
import type { Module, Params } from '../module/module.ts'
import type { Likelihood } from './elbo.ts'

/** The summary of a predictive distribution at `n` inputs with `o` outputs (or `k` classes). */
export interface PredictiveSummary {
  /** The number of draws behind it (a sampled predictive), or 0 when it is analytic. */
  readonly samples: number
  /** The predictive mean `[n, o]` (class probabilities `[n, k]` for the categorical likelihood). */
  readonly mean: Tensor
  /** The variance of the mean over the draws, `[n, o]` (the weights' contribution, epistemic). */
  readonly epistemic: Tensor
  /** The mean noise variance, `[n, o]` (aleatoric; for the categorical likelihood the mean of `p (1 - p)`). */
  readonly aleatoric: Tensor
  /** The total predictive variance, `epistemic + aleatoric`. */
  readonly variance: Tensor
  /** The predictive standard deviation `[n, o]`. */
  readonly sd: Tensor
  /** Categorical likelihood only: the entropy of the mean class probabilities `[n]`. */
  readonly entropy?: Tensor
  /** Categorical likelihood only: the mutual information between the label and the weights `[n]`. */
  readonly mutualInformation?: Tensor
}

/** Options of {@link mcPredictive}. */
export interface McPredictiveOptions {
  readonly likelihood: Likelihood
  /** The number of draws of the weights (default 50, at least 2). */
  readonly samples?: number
  /** The key the draws derive from (default `key(0)`). */
  readonly key?: Key
}

/**
 * The summary of `S` sampled network outputs.
 *
 * @param likelihood - The likelihood the outputs belong to.
 * @param outputs - The network's outputs for each draw, `[S, n, w]`.
 * @returns The summary (the draws counted in `samples`).
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { gaussianLikelihood, summarisePredictions } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * const s = summarisePredictions(gaussianLikelihood({ noise: 0.5 }), [[[1]], [[3]]])
 * [toArray(s.mean), toArray(s.epistemic), toArray(s.aleatoric)] // => [[[2]], [[2]], [[0.25]]]
 * ```
 */
export function summarisePredictions(likelihood: Likelihood, outputs: TensorLike): PredictiveSummary {
  const all = asTensor(outputs) as Value
  const draws = all.shape[0] ?? 0
  if (draws < 2) throw new OmaiError('value', `summarisePredictions: need at least two draws, got ${draws}`)
  const f = likelihood.meanOf(all)
  if (likelihood.name === 'categorical') {
    const p = softmax(f, -1)
    const meanP = mean(p, 0)
    const epistemic = variance(p, 0, { ddof: 1 })
    const aleatoric = mean(sub(p, square(p)), 0)
    const total = add(epistemic, aleatoric)
    const entropy = neg(sum(mul(meanP, log(add(meanP, 1e-300))), -1))
    const expected = mean(neg(sum(mul(p, logSoftmax(f, -1)), -1)), 0)
    return {
      samples: draws,
      mean: meanP as Tensor,
      epistemic: epistemic as Tensor,
      aleatoric: aleatoric as Tensor,
      variance: total as Tensor,
      sd: sqrt(total) as Tensor,
      entropy: entropy as Tensor,
      mutualInformation: sub(entropy, expected) as Tensor,
    }
  }
  const epistemic = variance(f, 0, { ddof: 1 })
  const aleatoric = mean(likelihood.noiseVariance(all), 0)
  const total = add(epistemic, aleatoric)
  return {
    samples: draws,
    mean: mean(f, 0) as Tensor,
    epistemic: epistemic as Tensor,
    aleatoric: aleatoric as Tensor,
    variance: total as Tensor,
    sd: sqrt(total) as Tensor,
  }
}

/**
 * The Monte Carlo predictive of a variational network at inputs `x`: `S` forward passes in training mode, each with its own
 * draw of the weights (the layers' forward estimators, from keys derived from `options.key`), summarised by
 * {@link summarisePredictions}. For a Gaussian likelihood `variance` is the epistemic plus the aleatoric variance; for a
 * categorical likelihood `mean` holds the class probabilities.
 *
 * @param model - The network.
 * @param params - The parameters (the posterior's).
 * @param x - The inputs `[n, d]`.
 * @param options - The likelihood, the number of draws and the key.
 * @returns The summary.
 * @concept bayesian-neural-networks
 * @index function Monte Carlo predictive of a variational network: mean, epistemic and aleatoric variance, class probabilities.
 * @example
 * ```ts
 * import { bayesianMlp, gaussianLikelihood, mcPredictive } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const net = bayesianMlp([1, 4, 1], { key: key(0) })
 * mcPredictive(net, net.params, [[0], [1]], { likelihood: gaussianLikelihood({ noise: 0.1 }), samples: 8 }).mean.shape // => [2, 1]
 * ```
 */
export function mcPredictive(
  model: Module,
  params: Params,
  x: TensorLike,
  options: McPredictiveOptions,
): PredictiveSummary {
  const draws = options.samples ?? 50
  if (!Number.isInteger(draws) || draws < 2)
    throw new OmaiError('value', `mcPredictive: samples must be an integer of at least 2, got ${draws}`)
  const base = resolveKey(options, 'mcPredictive')
  const input = asTensor(x) as Value
  const outputs: Value[] = []
  for (let s = 0; s < draws; s++) outputs.push(model.apply(params, input, { train: true, key: foldIn(base, s) }))
  return summarisePredictions(options.likelihood, stack(outputs))
}
