/**
 * Last-layer Laplace for networks (Daxberger et al. 2021, Laplace Redux; Kristiadi, Hein and Hennig 2020): after a network
 * has been trained to a MAP solution by any means, treat the weights of its last linear layer as the only uncertain ones.
 * The Gauss-Newton Hessian of the negative log-likelihood with respect to those weights, on the training data and the
 * features of the layers before, plus a Gaussian prior precision, is the precision of a Gaussian posterior around the
 * trained weights. The predictive is the linearised network (exact for a Gaussian likelihood: the output is linear in the
 * last layer), a probit approximation of the softmax for classification, or the Monte Carlo average over weight draws. The
 * log marginal likelihood of the Laplace approximation chooses the prior precision (`optimisePriorPrecision` of the result).
 */

import { OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { cholesky, choleskyLogdet, choSolve, solveTriangular } from '../../numerics/linalg/index.ts'
import { fminbound } from '../../optim/index.ts'
import { type Key, normal } from '../../random/index.ts'
import {
  add,
  asTensor,
  concat,
  div,
  einsum,
  eye,
  item,
  minimum,
  mul,
  ones,
  reshape,
  softmax,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { type TraceTarget, traceFit } from '../../trace/index.ts'
import type { Sequential } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import type { Params } from '../module/module.ts'
import { BayesLinear } from './bayes-linear.ts'
import type { Likelihood } from './elbo.ts'
import { type PredictiveSummary, summarisePredictions } from './predictive.ts'

/** The predictive forms of a last-layer Laplace. */
export type LaplacePredictiveForm = 'linearised' | 'sampled'

/** Options of {@link lastLayerLaplace}. */
export interface LastLayerLaplaceOptions extends TraceTarget {
  /** The likelihood: Gaussian with a known noise, or categorical. */
  readonly likelihood: Likelihood
  /** The precision `tau` of the Gaussian prior `N(0, 1 / tau)` on every last-layer weight and bias (default 1). */
  readonly priorPrecision?: number
}

/** Options of the predictive of a last-layer Laplace. */
export interface LaplacePredictiveOptions {
  /**
   * `linearised` (default): the network linearised at the trained weights, with a Gaussian posterior over the output (exact for a
   * Gaussian likelihood; for a categorical one the softmax of the output scaled by the probit factor); `sampled`: the average
   * over draws of the last layer's weights from the posterior.
   */
  readonly form?: LaplacePredictiveForm
  /** The number of weight draws of the sampled form (default 100). */
  readonly samples?: number
  /** The key of the draws (default `key(0)`). */
  readonly key?: Key
}

/** A Gaussian posterior over the last layer of a trained network. */
export interface LastLayerLaplace {
  readonly likelihood: Likelihood
  /** The precision of the prior of the weights. */
  readonly priorPrecision: number
  /** The trained last layer's weights with the bias as the last column, `[outputs, features + 1]` (`features` when the layer has no bias). */
  readonly weights: Tensor
  /** The Gauss-Newton Hessian of the negative log-likelihood, `[D, D]` with `D = outputs * columns`, output-major. */
  readonly hessian: Tensor
  /** The log likelihood of the training data at the trained weights. */
  readonly logLikelihood: number
  /** The posterior precision `hessian + priorPrecision * I`. */
  readonly precision: Tensor
  /** The posterior covariance, the inverse of the precision. */
  readonly covariance: Tensor
  /**
   * The features the last layer sees, with the constant column of the bias when the layer has one.
   *
   * @param x - Inputs `[n, d]`.
   * @returns The features `[n, columns]`.
   */
  features(x: TensorLike): Tensor
  /**
   * The log marginal likelihood of the Laplace approximation, `log p(y | theta*) - tau |theta*|^2 / 2 + (D / 2) log tau - log|H + tau I| / 2`
   * (exact when the likelihood is Gaussian and `theta*` is the posterior mean).
   */
  logMarginalLikelihood(): number
  /**
   * The predictive distribution at inputs.
   *
   * @param x - Inputs `[n, d]`.
   * @param options - The form, the draws and the key.
   * @returns The summary: the mean, the epistemic variance of the output (the weights' posterior), the noise and the total.
   */
  predictive(x: TensorLike, options?: LaplacePredictiveOptions): PredictiveSummary
  /**
   * The same posterior with another prior precision (the Hessian is reused).
   *
   * @param precision - The new prior precision.
   * @returns The Laplace approximation.
   */
  withPriorPrecision(precision: number): LastLayerLaplace
  /**
   * The same posterior with the prior precision that maximises the log marginal likelihood (Brent's bounded method on the log
   * precision).
   *
   * @param bounds - The interval of the log10 precision (default `[-6, 6]`).
   * @returns The Laplace approximation.
   */
  optimisePriorPrecision(bounds?: readonly [number, number]): LastLayerLaplace
}

/** What the data tell a last-layer Laplace: the curvature of their likelihood at the trained weights, and its value. */
export interface LastLayerCurvature {
  /** The Gauss-Newton Hessian of the negative log-likelihood, `[D, D]`. */
  readonly hessian: Tensor
  /** The log likelihood of the data at the trained weights. */
  readonly logLikelihood: number
}

interface LastLayer {
  readonly features: (x: Value) => Value
  /** `[outputs, features + (bias ? 1 : 0)]`. */
  readonly weights: Value
  readonly bias: boolean
}

const subtree = (tree: Params, name: string): Params => (tree[name] ?? {}) as Params

/** The features before the last layer of a `Sequential` that ends in a linear layer, and that layer's weights. */
function lastLayerOf(model: Sequential, params: Params): LastLayer {
  const layers = model.layers
  const last = layers[layers.length - 1]
  const name = String(layers.length - 1)
  const own = subtree(params, name)
  let weight: Value
  let bias: Value | undefined
  if (last instanceof Linear) {
    weight = own['weight'] as Value
    bias = own['bias'] as Value | undefined
  } else if (last instanceof BayesLinear) {
    weight = own['weight_mu'] as Value
    bias = own['bias_mu'] as Value | undefined
  } else throw new OmaiError('value', 'lastLayerLaplace: the network must end in a Linear or BayesLinear layer')
  const body = layers.slice(0, -1)
  const features = (x: Value): Value =>
    body.reduce(
      (h, layer, i) =>
        layer.apply(subtree(params, String(i)), h, { train: false, buffers: subtree(model.buffers, String(i)) }),
      x,
    )
  const outputs = weight.shape[0] ?? 1
  return {
    features,
    weights: bias === undefined ? weight : concat([weight, reshape(bias, [outputs, 1])], 1),
    bias: bias !== undefined,
  }
}

// The work of `lastLayerLaplace`: the Gauss-Newton precision of the last layer and what follows from it.
function gaussNewtonPosterior(
  model: Sequential,
  params: Params,
  data: { readonly x: TensorLike; readonly y: TensorLike },
  options: LastLayerLaplaceOptions,
): LastLayerLaplace {
  const layer = lastLayerOf(model, params)
  const { likelihood } = options
  const phi = augmented(layer, data.x)
  const w = layer.weights
  const dim = (w.shape[0] ?? 1) * (w.shape[1] ?? 1)
  const output = einsum('np,cp->nc', phi, w)
  // H[c, j, d, k] = sum_n Lambda_n[c, d] phi_nj phi_nk, laid out output-major (index c * columns + j).
  const hessian = reshape(einsum('ncd,nj,nk->cjdk', likelihood.curvature(output), phi, phi), [dim, dim]) as Tensor
  const logLikelihood = item(sum(likelihood.logLikelihood(output, asTensor(data.y) as Value)))
  return posteriorOf(layer, likelihood, { hessian, logLikelihood }, options.priorPrecision ?? 1)
}

// The features the last layer sees, with the constant column of the bias.
function augmented(layer: LastLayer, x: TensorLike): Value {
  const h = layer.features(asTensor(x) as Value)
  return layer.bias ? concat([h, ones([h.shape[0] ?? 0, 1])], 1) : h
}

// The posterior of a last layer from the curvature of the data's likelihood at its weights.
function posteriorOf(
  layer: LastLayer,
  likelihood: Likelihood,
  curvature: LastLayerCurvature,
  priorPrecision: number,
): LastLayerLaplace {
  const augment = (x: TensorLike): Value => augmented(layer, x)
  const w = layer.weights
  const outputs = w.shape[0] ?? 1
  const columns = w.shape[1] ?? 1
  const dim = outputs * columns
  const { hessian, logLikelihood } = curvature
  const weightNorm = item(sum(square(w)))
  const build = (tau: number): LastLayerLaplace => {
    if (!(tau > 0)) throw new OmaiError('value', `lastLayerLaplace: priorPrecision must be positive, got ${tau}`)
    const precision = add(hessian, mul(eye(dim), tau)) as Tensor
    const factor = cholesky(precision)
    const covariance = choSolve(factor, eye(dim)) as Tensor
    const logMarginalLikelihood = (): number =>
      logLikelihood - 0.5 * tau * weightNorm + 0.5 * dim * Math.log(tau) - 0.5 * item(choleskyLogdet(factor))
    const outputCovariance = (phiStar: Value): Value =>
      einsum('np,cpdq,nq->ncd', phiStar, reshape(covariance, [outputs, columns, outputs, columns]), phiStar)
    const predictive = (x: TensorLike, o: LaplacePredictiveOptions = {}): PredictiveSummary => {
      const phiStar = augment(x)
      if ((o.form ?? 'linearised') === 'sampled') {
        const draws = o.samples ?? 100
        const z = normal(resolveKey(o, 'laplacePosterior'), [dim, draws])
        // theta = theta* + L^{-T} z has the covariance (L L^T)^{-1}.
        const delta = transpose(solveTriangular(factor, z, { lower: true, transpose: true }))
        const ws = add(w, reshape(delta, [draws, outputs, columns]))
        return summarisePredictions(likelihood, einsum('np,scp->snc', phiStar, ws))
      }
      const f = einsum('np,cp->nc', phiStar, w)
      const cov = outputCovariance(phiStar)
      const varF = einsum('ncc->nc', cov)
      if (likelihood.name === 'gaussian') {
        const aleatoric = likelihood.noiseVariance(f)
        const total = add(varF, aleatoric)
        return {
          samples: 0,
          mean: f as Tensor,
          epistemic: varF as Tensor,
          aleatoric: aleatoric as Tensor,
          variance: total as Tensor,
          sd: sqrt(total) as Tensor,
        }
      }
      // Probit approximation of the softmax of a Gaussian output (MacKay 1992), and the delta method for the variance.
      const p = softmax(div(f, sqrt(add(mul(varF, Math.PI / 8), 1))), -1)
      const jacobian = likelihood.curvature(f)
      const epistemicRaw = einsum('ncd,nde,nce->nc', jacobian, cov, jacobian)
      const total = sub(p, square(p))
      const epistemic = minimum(epistemicRaw, total)
      return {
        samples: 0,
        mean: p as Tensor,
        epistemic: epistemic as Tensor,
        aleatoric: sub(total, epistemic) as Tensor,
        variance: total as Tensor,
        sd: sqrt(total) as Tensor,
      }
    }
    const result: LastLayerLaplace = {
      likelihood,
      priorPrecision: tau,
      weights: w as Tensor,
      hessian,
      logLikelihood,
      precision,
      covariance,
      features: (x) => augment(x) as Tensor,
      logMarginalLikelihood,
      predictive,
      withPriorPrecision: (precision2) => build(precision2),
      optimisePriorPrecision: (bounds = [-6, 6]) => {
        const best = fminbound((t) => -build(10 ** t).logMarginalLikelihood(), { bounds }).x
        return build(10 ** best)
      },
    }
    return result
  }
  return build(priorPrecision)
}

/**
 * A last-layer Laplace posterior from a curvature already computed (the Hessian and the log likelihood that
 * {@link lastLayerLaplace} found), so that a fitted posterior is rebuilt from stored numbers without the data.
 *
 * @param model - The network.
 * @param params - Its trained parameters.
 * @param likelihood - The likelihood the curvature was computed with.
 * @param curvature - The Gauss-Newton Hessian `[D, D]` and the log likelihood of the data at the trained weights.
 * @param priorPrecision - The precision of the prior of the weights.
 * @returns The Laplace approximation.
 * @throws OmaiError with code `value` when the network does not end in a linear layer or the precision is not positive.
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { gaussianLikelihood, lastLayerLaplace, lastLayerPosterior, mlp } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const net = mlp([1, 4, 1], { key: key(0) })
 * const likelihood = gaussianLikelihood({ noise: 0.1 })
 * const la = lastLayerLaplace(net, net.params, { x: [[0], [1]], y: [0, 1] }, { likelihood })
 * const again = lastLayerPosterior(net, net.params, likelihood, la, la.priorPrecision)
 * again.logMarginalLikelihood() === la.logMarginalLikelihood() // => true
 * ```
 */
export function lastLayerPosterior(
  model: Sequential,
  params: Params,
  likelihood: Likelihood,
  curvature: LastLayerCurvature,
  priorPrecision: number,
): LastLayerLaplace {
  return posteriorOf(lastLayerOf(model, params), likelihood, curvature, priorPrecision)
}

/**
 * A last-layer Laplace approximation of a trained network: the Gauss-Newton Hessian of the last linear layer's weights and
 * bias on the training data plus a Gaussian prior precision is the precision of a Gaussian posterior around the trained
 * weights (Daxberger et al. 2021). The network is any `Sequential` that ends in a `Linear` layer (or the means of a
 * `BayesLinear`), trained by any means to a MAP solution.
 *
 * @param model - The network.
 * @param params - Its trained parameters.
 * @param data - The training inputs and targets (the targets only for the marginal likelihood).
 * @param options - The likelihood and the prior precision.
 * @returns The Laplace approximation.
 * @throws OmaiError with code `value` when the network does not end in a linear layer, or the likelihood has no curvature (a learned noise).
 * @concept bayesian-neural-networks
 * @index function Last-layer Laplace of a trained network: Gauss-Newton posterior, linearised or sampled predictive, marginal likelihood.
 * @example
 * ```ts
 * import { gaussianLikelihood, lastLayerLaplace, mlp } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * const net = mlp([1, 4, 1], { key: key(0) })
 * const la = lastLayerLaplace(net, net.params, { x: [[0], [1], [2]], y: [0, 1, 2] }, { likelihood: gaussianLikelihood({ noise: 0.1 }) })
 * toArray(la.predictive([[0.5]]).epistemic)[0]![0]! > 0 // => true
 * ```
 */
export function lastLayerLaplace(
  model: Sequential,
  params: Params,
  data: { readonly x: TensorLike; readonly y: TensorLike },
  options: LastLayerLaplaceOptions,
): LastLayerLaplace {
  return traceFit('lastLayerLaplace', options, () => gaussNewtonPosterior(model, params, data, options))
}
