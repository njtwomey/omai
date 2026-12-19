/**
 * The last-layer Laplace approximation as an estimator with typed observables: given a trained network, the posterior of
 * its last layer is fitted to data (`lastLayerLaplace`) and queries answer with the linearised predictive. A fit records
 * the Hessian, the posterior covariance and the marginal likelihood; a query records the features the last layer sees
 * and the part of the variance that comes from the weights.
 */

import { argmaxOf, range } from '../base/index.ts'
import type { Chain } from '../estimator/bases/observable.ts'
import {
  type DirectValue,
  type ObservableDirectEstimator,
  observableEstimator,
} from '../estimator/bases/observable-direct.ts'
import { requireTargets } from '../estimator/estimator.ts'
import {
  type LaplacePredictiveOptions,
  type LastLayerLaplace,
  type Likelihood,
  lastLayerLaplace,
  lastLayerPosterior,
  type Params,
  type PredictiveSummary,
  type Sequential,
} from '../nn/index.ts'
import { asTensor, squeeze, type Tensor, type TensorLike, toArray } from '../tensor/index.ts'
import { type ChannelTable, onceChannel, traceTarget, valueTypes } from '../trace/index.ts'

/** The hyperparameters of {@link lastLayerLaplaceEstimator}. */
export interface LastLayerLaplaceHyper {
  /** The network, ending in a linear layer. */
  readonly network: Sequential
  /** Its trained parameters. */
  readonly params: Params
  /** Gaussian with a known noise, or categorical. */
  readonly likelihood: Likelihood
  /** The precision of the prior of the last layer's weights (default 1). */
  readonly priorPrecision?: number
  /** Choose the prior precision by the marginal likelihood, starting from `priorPrecision` (default false). */
  readonly optimisePrior?: boolean
}

/** What a fit of a last-layer Laplace records. */
export interface LaplaceFitChannels {
  /** The Gauss-Newton Hessian of the last layer `[D, D]`. */
  readonly 'solver/hessian': Tensor<'float64'>
  /** The posterior covariance of the last layer's weights `[D, D]`. */
  readonly 'solver/covariance': Tensor<'float64'>
  /** The prior precision of the posterior. */
  readonly 'solver/priorPrecision': number
  /** The log marginal likelihood at that precision. */
  readonly 'solver/logMarginalLikelihood': number
}

/** What lies behind a last-layer Laplace prediction. */
export interface LaplacePredictChannels {
  /** The features the last layer sees `[queries, columns]`. */
  readonly 'query/features': Tensor<'float64'>
  /** The variance of the output that comes from the weights `[queries, outputs]`. */
  readonly 'query/epistemic': Tensor<'float64'>
}

const LAPLACE_FIT: ChannelTable<LaplaceFitChannels> = {
  'solver/hessian': onceChannel(
    'the Gauss-Newton Hessian of the last layer',
    valueTypes.float64(['weights', 'weights']),
  ),
  'solver/covariance': onceChannel(
    'the posterior covariance of the weights',
    valueTypes.float64(['weights', 'weights']),
  ),
  'solver/priorPrecision': onceChannel('the prior precision of the posterior', valueTypes.real()),
  'solver/logMarginalLikelihood': onceChannel('the log marginal likelihood', valueTypes.real()),
}

const LAPLACE_PREDICT: ChannelTable<LaplacePredictChannels> = {
  'query/features': onceChannel('the features of the last layer', valueTypes.float64(['queries', 'columns'])),
  'query/epistemic': onceChannel('the variance from the weights', valueTypes.float64(['queries', 'outputs'])),
}

/** The learnt parameters of a last-layer Laplace: the curvature and the prior precision. */
export type LastLayerLaplaceParams = {
  /** The Gauss-Newton Hessian `[D][D]`. */
  readonly hessian: number[][]
  /** The log likelihood of the training data at the trained weights. */
  readonly logLikelihood: number
  readonly priorPrecision: number
  readonly logMarginalLikelihood: number
}

/** The answers of a last-layer Laplace query. */
export interface LaplaceAnswers {
  /** The predicted value `[queries]` or `[queries, outputs]`, or the class for a categorical likelihood. */
  readonly predicted: Tensor
  /** The predictive mean `[queries, outputs]`: the value, or the class probabilities. */
  readonly mean: Tensor
  /** The predictive variance `[queries, outputs]`. */
  readonly variance: Tensor
}

/** The verbs of a fitted last-layer Laplace. */
export interface LaplaceVerbs {
  readonly predict: (x: TensorLike) => Tensor
  /** Class probabilities `[queries, classes]` (categorical likelihood). */
  readonly predictProba?: (x: TensorLike) => Tensor
  /** The predictive summary in either form ({@link LastLayerLaplace.predictive}). */
  readonly predictive: (x: TensorLike, options?: LaplacePredictiveOptions) => PredictiveSummary
  /** The posterior as `lastLayerLaplace` returns it. */
  readonly posterior: LastLayerLaplace
  readonly classes?: readonly number[]
}

/** A last-layer Laplace with observables. */
export type LastLayerLaplaceEstimator = ObservableDirectEstimator<
  LastLayerLaplaceHyper,
  DirectValue<LastLayerLaplaceParams, LaplaceVerbs>,
  LaplaceAnswers,
  LaplaceFitChannels,
  LaplacePredictChannels
>

const posteriorOf = (p: LastLayerLaplaceParams, h: LastLayerLaplaceHyper): LastLayerLaplace =>
  lastLayerPosterior(
    h.network,
    h.params,
    h.likelihood,
    { hessian: asTensor(p.hessian) as Tensor, logLikelihood: p.logLikelihood },
    p.priorPrecision,
  )

// The class of each row of probabilities.
const classesOf = (probabilities: Tensor): Tensor =>
  asTensor(
    (toArray(probabilities) as number[][]).map((row) => argmaxOf(row)),
    'int32',
  ) as Tensor

const laplaceChain =
  (posterior: LastLayerLaplace, categorical: boolean): Chain<LaplaceAnswers, LaplacePredictChannels> =>
  (x, step) => {
    const summary = step('predictive', () => posterior.predictive(x))
    return {
      answers: {
        predicted: step('predicted', () => {
          const { mean } = summary()
          if (categorical) return classesOf(mean)
          return (mean.shape[1] === 1 ? squeeze(mean, 1) : mean) as Tensor
        }),
        mean: step('mean', () => summary().mean),
        variance: step('variance', () => summary().variance),
      },
      channels: {
        'query/features': step('query/features', () => posterior.features(x) as Tensor<'float64'>),
        'query/epistemic': step('query/epistemic', () => summary().epistemic as Tensor<'float64'>),
      },
    }
  }

/**
 * A last-layer Laplace approximation of a trained network as an estimator (Daxberger et al. 2021): a fit computes the
 * Gauss-Newton posterior of the last linear layer on the rows of `x` and `y`, and queries answer with the linearised
 * predictive. The network and its parameters are hyperparameters: they are not trained here.
 *
 * @param hyper - The network, its parameters, the likelihood and the prior precision.
 * @returns The estimator, a regressor for a Gaussian likelihood and a classifier for a categorical one.
 * @throws OmaiError with code `value` without targets, and the errors of `lastLayerLaplace`.
 * @concept bayesian-neural-networks
 * @index estimator Last-layer Laplace of a trained network with a linearised predictive.
 * @example
 * ```ts
 * import { lastLayerLaplaceEstimator } from 'omai-engine/networks'
 * import { gaussianLikelihood, mlp } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const network = mlp([1, 4, 1], { key: key(0) })
 * const likelihood = gaussianLikelihood({ noise: 0.1 })
 * const la = lastLayerLaplaceEstimator({ network, params: network.params, likelihood })
 * la.fit({ x: [[0], [1], [2]], y: [0, 1, 2] }).predict([[0.5], [3]]).shape // => [2]
 * ```
 */
export function lastLayerLaplaceEstimator(hyper: LastLayerLaplaceHyper): LastLayerLaplaceEstimator {
  const categorical = hyper.likelihood.name === 'categorical'
  return observableEstimator<
    LastLayerLaplaceHyper,
    LastLayerLaplaceParams,
    LaplaceVerbs,
    LaplaceAnswers,
    LaplaceFitChannels,
    LaplacePredictChannels
  >(
    {
      name: 'last-layer-laplace',
      kind: categorical ? 'classifier' : 'regressor',
      defaults: hyper,
      channels: { fit: LAPLACE_FIT, predict: LAPLACE_PREDICT },
      fit: (data, h, options, report) => {
        const y = requireTargets(data, 'lastLayerLaplaceEstimator')
        const first = lastLayerLaplace(
          h.network,
          h.params,
          { x: data.x, y },
          {
            likelihood: h.likelihood,
            ...(h.priorPrecision === undefined ? {} : { priorPrecision: h.priorPrecision }),
            ...traceTarget(options),
          },
        )
        const posterior = h.optimisePrior === true ? first.optimisePriorPrecision() : first
        const logMarginalLikelihood = posterior.logMarginalLikelihood()
        const at = report.at(0)
        at('solver/hessian', () => posterior.hessian as Tensor<'float64'>)
        at('solver/covariance', () => posterior.covariance as Tensor<'float64'>)
        at('solver/priorPrecision', () => posterior.priorPrecision)
        at('solver/logMarginalLikelihood', () => logMarginalLikelihood)
        return {
          hessian: toArray(posterior.hessian) as number[][],
          logLikelihood: posterior.logLikelihood,
          priorPrecision: posterior.priorPrecision,
          logMarginalLikelihood,
        }
      },
      chain: (p, h) => laplaceChain(posteriorOf(p, h), h.likelihood.name === 'categorical'),
      verbs: (p, h, chain) => {
        const posterior = posteriorOf(p, h)
        const classification =
          h.likelihood.name === 'categorical'
            ? {
                predictProba: (x: TensorLike): Tensor => chain(x).answers.mean(),
                classes: range(0, posterior.weights.shape[0] ?? 0),
              }
            : {}
        return {
          posterior,
          predict: (x) => chain(x).answers.predicted(),
          predictive: (x, options) => posterior.predictive(x, options),
          ...classification,
        }
      },
    },
    hyper,
  )
}
