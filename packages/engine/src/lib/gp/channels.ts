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
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const { real, integer, float64 } = stepChannels

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

const OPTIMISED = 'with optimise, when the model has something to optimise'

/** What a hyperparameter search records: the optimiser's run and how far it is from flat. */
interface SearchFitChannels {
  readonly 'solver/run': CountSteps
  readonly 'solver/gradNorm': RealSteps
}

const search = (of: string): ChannelTable<SearchFitChannels> => ({
  'solver/run': integer('the optimiser run in progress (0 is the kernel’s own start)'),
  'solver/gradNorm': onlyWhen(OPTIMISED, real(`the infinity norm of the projected gradient of ${of}`, 'lower')),
})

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

/** What a fit of the relevance vector machine can report. */
export interface RvmFitChannels {
  readonly 'solver/logEvidence': RealSteps
  readonly 'solver/relevant': CountSteps
  readonly 'solver/noise': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/precisions': TensorSteps
}

/** The fit channels of `relevanceVectorMachine`. */
export const RVM_FIT: ChannelTable<RvmFitChannels> = {
  'solver/logEvidence': real('the log evidence of the targets under the current precisions', 'higher'),
  'solver/relevant': integer('the relevance vectors left'),
  'solver/noise': real('the noise precision'),
  'solver/change': real('the L1 change of the weights in the step', 'lower'),
  'solver/precisions': float64('the precision of every weight (large: pruned)', 'rows'),
}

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

/** What a fit of the stochastic variational Gaussian process can report. */
export interface SvgpFitChannels {
  readonly 'svgp/elbo': RealSteps
  readonly 'svgp/expectedLogLik': RealSteps
  readonly 'svgp/kl': RealSteps
  readonly 'svgp/hyper': TensorSteps
  readonly 'svgp/likelihood': TensorSteps
  readonly 'svgp/inducing': TensorSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/lengthScale': RealSteps
  readonly 'solver/noiseVariance': RealSteps
}

/** The fit channels of `svgp`. */
export const SVGP_FIT: ChannelTable<SvgpFitChannels> = {
  'svgp/elbo': real('the bound on the step’s batch (scaled to all the points)', 'higher'),
  'svgp/expectedLogLik': real('the expected log likelihood part of the bound (scaled to all the points)'),
  'svgp/kl': real('KL(q(u) || p(u))', 'lower'),
  'svgp/hyper': float64('the kernel hyperparameters in natural units', 'hyperparameters'),
  'svgp/likelihood': float64('the likelihood’s parameters in natural units', 'parameters'),
  'svgp/inducing': float64('the inducing inputs', 'inducing', 'features'),
  'solver/gradNorm': real('the norm of the gradient of the step', 'lower'),
  'solver/lengthScale': onlyWhen('a kernel with a length scale', real('the first length scale of the kernel')),
  'solver/noiseVariance': onlyWhen('a Gaussian likelihood', real('the noise variance of the likelihood')),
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
