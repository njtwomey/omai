/**
 * What the Gaussian-process models can report: while fitting, what the fit records at every step (the typed form of the
 * paths of its contract); for a query, the kernel values between the query rows and the rows or inducing points the model
 * keeps, what each adds to the prediction, and the spread of the latent function. The interfaces give the type each
 * channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the Gaussian-process models.
 */

import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const { real, integer, float64 } = stepChannels

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

const OPTIMISED = 'with optimise, when the model has something to optimise'

/** What a hyperparameter search records: how far the optimiser is from flat, and its run. */
export interface SearchChannels {
  readonly gradNorm: RealSteps
  readonly run: CountSteps
}

/**
 * The channels of a hyperparameter search over the gradient of `of`; the schemas of the searches of
 * `gpRegression`, `gpClassifier` and `sparseGp` are derived from them.
 *
 * @param of - What the gradient is of.
 * @param run - What the run channel says.
 * @returns The table.
 * @example
 * ```ts
 * import { searchChannels } from 'omai-engine/gp'
 * Object.keys(searchChannels('the bound')) // => ['gradNorm', 'run']
 * ```
 */
export function searchChannels(of: string, run = 'the optimiser run in progress'): ChannelTable<SearchChannels> {
  return {
    gradNorm: onlyWhen(
      OPTIMISED,
      real(`the infinity norm of the projected gradient of ${of}`, 'lower', 'stationarity'),
    ),
    run: integer(run),
  }
}

/** What a hyperparameter search reports in a fit: its channels under `solver/`. */
interface SearchFitChannels extends PrefixedChannels<'solver', SearchChannels> {}

const search = (of: string): ChannelTable<SearchFitChannels> =>
  prefixChannels('solver', searchChannels(of, 'the optimiser run in progress (0 is the kernel’s own start)'))

/** What a fit of Gaussian-process regression can report. */
export interface GpRegressionFitChannels extends SearchFitChannels {
  readonly 'gp/logMarginalLikelihood': RealSteps
  readonly 'gp/hyper': TensorSteps
}

/** The fit channels of `gpRegression`. */
export const GP_REGRESSION_FIT: ChannelTable<GpRegressionFitChannels> = {
  'gp/logMarginalLikelihood': onlyWhen(
    OPTIMISED,
    real('the log marginal likelihood at the current hyperparameters', 'higher'),
  ),
  'gp/hyper': onlyWhen(OPTIMISED, float64('the kernel hyperparameters in natural units', 'hyperparameters')),
  ...search('the likelihood in theta'),
}

/** What a fit of the Gaussian-process classifier can report. */
export interface GpClassifierFitChannels extends SearchFitChannels {
  readonly 'gp/logMarginalLikelihood': RealSteps
  readonly 'gp/hyper': TensorSteps
  readonly 'gp/latent': TensorSteps
}

/** The fit channels of `gpClassifier`. */
export const GP_CLASSIFIER_FIT: ChannelTable<GpClassifierFitChannels> = {
  'gp/logMarginalLikelihood': real('the approximate log marginal likelihood', 'higher'),
  'gp/hyper': onlyWhen(OPTIMISED, float64('the kernel hyperparameters in natural units', 'hyperparameters')),
  'gp/latent': float64('the latent function at the training points (the mode, or the EP mean)', 'rows'),
  ...search('the approximate likelihood in theta'),
}

/** What the relevance vector machine's iteration writes. */
export interface RvmChannels {
  readonly logEvidence: RealSteps
  readonly relevant: CountSteps
  readonly noise: RealSteps
  readonly change: RealSteps
  readonly precisions: TensorSteps
}

/**
 * The channels of the relevance vector machine's iteration; its schema is derived from them.
 *
 * @example
 * ```ts
 * import { rvmChannels } from 'omai-engine/gp'
 * Object.keys(rvmChannels) // => ['logEvidence', 'relevant', 'noise', 'change', 'precisions']
 * ```
 */
export const rvmChannels: ChannelTable<RvmChannels> = {
  logEvidence: real('the log evidence of the targets under the current precisions', 'higher', 'evidence'),
  relevant: integer('the relevance vectors left'),
  noise: real('the noise precision'),
  change: real('the L1 change of the weights in the last step', 'lower', 'change'),
  precisions: withRole('param', float64('the precision of every weight (large: pruned)', 'rows')),
}

/** What a fit of the relevance vector machine can report: its iteration's channels. */
export interface RvmFitChannels extends PrefixedChannels<'solver', RvmChannels> {}

/** The fit channels of `relevanceVectorMachine`. */
export const RVM_FIT: ChannelTable<RvmFitChannels> = prefixChannels('solver', rvmChannels)

/** What a fit of the sparse Gaussian process can report. */
export interface SparseGpFitChannels extends SearchFitChannels {
  readonly 'gp/bound': RealSteps
  readonly 'gp/hyper': TensorSteps
  readonly 'gp/inducing': TensorSteps
}

/** The fit channels of `sparseGp`. */
export const SPARSE_GP_FIT: ChannelTable<SparseGpFitChannels> = {
  'gp/bound': onlyWhen(OPTIMISED, real('the bound (or approximate log marginal likelihood) being maximised', 'higher')),
  'gp/hyper': onlyWhen(
    OPTIMISED,
    float64('the kernel hyperparameters in natural units, then the noise variance', 'hyperparameters'),
  ),
  'gp/inducing': onlyWhen(OPTIMISED, float64('the inducing inputs', 'inducing', 'features')),
  ...search('the bound'),
}

/** What the stochastic variational Gaussian process's optimiser reports of its parameters. */
export interface SvgpSolverChannels {
  readonly gradNorm: RealSteps
  readonly lengthScale: RealSteps
  readonly noiseVariance: RealSteps
}

/**
 * The metrics of `svgpAlgorithm`; its schema is derived from them.
 *
 * @example
 * ```ts
 * import { svgpSolverChannels } from 'omai-engine/gp'
 * Object.keys(svgpSolverChannels) // => ['gradNorm', 'lengthScale', 'noiseVariance']
 * ```
 */
export const svgpSolverChannels: ChannelTable<SvgpSolverChannels> = {
  gradNorm: real(
    'the norm of the gradient of the minibatch bound in the parameters the optimiser moves',
    'lower',
    'stationarity',
  ),
  lengthScale: onlyWhen('a kernel with a length scale', real('the first length scale of the kernel, in natural units')),
  noiseVariance: onlyWhen('a Gaussian likelihood', real('the noise variance of the Gaussian likelihood')),
}

/** What `svgpAlgorithm` logs of the bound and the parameters at each step. */
export interface SvgpBoundChannels {
  readonly 'svgp/elbo': RealSteps
  readonly 'svgp/expectedLogLik': RealSteps
  readonly 'svgp/kl': RealSteps
  readonly 'svgp/hyper': TensorSteps<'float64'>
  readonly 'svgp/likelihood': TensorSteps<'float64'>
  readonly 'svgp/inducing': TensorSteps<'float64'>
}

/**
 * The bound and the parameters `svgpAlgorithm` logs at each step.
 *
 * @example
 * ```ts
 * import { svgpBoundChannels } from 'omai-engine/gp'
 * Object.keys(svgpBoundChannels).length // => 6
 * ```
 */
export const svgpBoundChannels: ChannelTable<SvgpBoundChannels> = {
  'svgp/elbo': real("the bound on the step's batch (scaled to all the points)", 'higher'),
  'svgp/expectedLogLik': real('the expected log likelihood part of the bound (scaled to all the points)'),
  'svgp/kl': real('KL(q(u) || p(u))', 'lower'),
  'svgp/hyper': float64('the kernel hyperparameters in natural units', 'hyperparameters'),
  'svgp/likelihood': float64("the likelihood's parameters in natural units", 'parameters'),
  'svgp/inducing': float64('the inducing inputs [m, d]', 'inducing', 'features'),
}

/** What a fit of the stochastic variational Gaussian process can report. */
export interface SvgpFitChannels extends SvgpBoundChannels, PrefixedChannels<'solver', SvgpSolverChannels> {}

/** The fit channels of `svgp`: the bound and parameters it logs, and its optimiser's metrics under `solver/`. */
export const SVGP_FIT: ChannelTable<SvgpFitChannels> = {
  ...svgpBoundChannels,
  ...prefixChannels('solver', svgpSolverChannels),
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/** What lies behind a prediction of Gaussian-process regression. */
export interface GpRegressionPredictChannels {
  /** The kernel of each query with each training row `[queries, rows]`. */
  readonly 'query/kernel': Tensor<'float64'>
  /** What each training row adds to the mean, in the units of the targets `[queries, rows]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The standard deviation of the latent function at each query, in the units of the targets `[queries]`. */
  readonly 'query/std': Tensor<'float64'>
}

const std = onceChannel('the standard deviation of the latent function at each query', valueTypes.float64(['queries']))

/** The predict channels of `gpRegression`. */
export const GP_REGRESSION_PREDICT: ChannelTable<GpRegressionPredictChannels> = {
  'query/kernel': onceChannel(
    'the kernel of each query with each training row',
    valueTypes.float64(['queries', 'rows']),
  ),
  'query/contributions': onceChannel(
    'what each training row adds to the mean',
    valueTypes.float64(['queries', 'rows']),
  ),
  'query/std': std,
}

/** What lies behind a prediction of the Gaussian-process classifier. */
export interface GpClassifierPredictChannels {
  /** The kernel of each query with each training row `[queries, rows]`. */
  readonly 'query/kernel': Tensor<'float64'>
  /** The mean of the latent function at each query, what `decisionFunction` returns `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** The variance of the latent function at each query `[queries]`. */
  readonly 'query/variance': Tensor<'float64'>
}

const variance = onceChannel('the variance of the latent function at each query', valueTypes.float64(['queries']))

/** The predict channels of `gpClassifier`. */
export const GP_CLASSIFIER_PREDICT: ChannelTable<GpClassifierPredictChannels> = {
  'query/kernel': onceChannel(
    'the kernel of each query with each training row',
    valueTypes.float64(['queries', 'rows']),
  ),
  'query/score': onceChannel('the mean of the latent function at each query', valueTypes.float64(['queries'])),
  'query/variance': variance,
}

/** What lies behind a prediction of the relevance vector machine. */
export interface RvmPredictChannels {
  /** The kernel of each query with each relevance vector `[queries, relevant]`. */
  readonly 'query/kernel': Tensor<'float64'>
  /** What each relevance vector adds to the intercept `[queries, relevant]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The standard deviation of a new observation at each query `[queries]`. */
  readonly 'query/std': Tensor<'float64'>
}

/** The predict channels of `relevanceVectorMachine`. */
export const RVM_PREDICT: ChannelTable<RvmPredictChannels> = {
  'query/kernel': onceChannel(
    'the kernel of each query with each relevance vector',
    valueTypes.float64(['queries', 'relevant']),
  ),
  'query/contributions': onceChannel(
    'what each relevance vector adds to the intercept',
    valueTypes.float64(['queries', 'relevant']),
  ),
  'query/std': onceChannel('the standard deviation of a new observation', valueTypes.float64(['queries'])),
}

/** What lies behind a prediction of the sparse Gaussian process. */
export interface SparseGpPredictChannels {
  /** The kernel of each query with each inducing point `[queries, inducing]`. */
  readonly 'query/kernel': Tensor<'float64'>
  /** The standard deviation of the latent function at each query, in the units of the targets `[queries]`. */
  readonly 'query/std': Tensor<'float64'>
}

const inducingKernel = onceChannel(
  'the kernel of each query with each inducing point',
  valueTypes.float64(['queries', 'inducing']),
)

/** The predict channels of `sparseGp`. */
export const SPARSE_GP_PREDICT: ChannelTable<SparseGpPredictChannels> = {
  'query/kernel': inducingKernel,
  'query/std': std,
}

/** What lies behind a prediction of the stochastic variational Gaussian process. */
export interface SvgpPredictChannels {
  /** The kernel of each query with each inducing point `[queries, inducing]`. */
  readonly 'query/kernel': Tensor<'float64'>
  /** The mean of the latent function at each query, in the units of the targets `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** The variance of the latent function at each query `[queries]`. */
  readonly 'query/variance': Tensor<'float64'>
}

/** The predict channels of `svgp`. */
export const SVGP_PREDICT: ChannelTable<SvgpPredictChannels> = {
  'query/kernel': inducingKernel,
  'query/score': onceChannel('the mean of the latent function at each query', valueTypes.float64(['queries'])),
  'query/variance': variance,
}
