/**
 * What the kernel estimators can report: while fitting, what each algorithm records at every step (the typed form of the
 * paths of its contract); for a query, the kernel values with the rows the model keeps, what each of them adds to the
 * answer and their sum. The interfaces give the type each channel is read as, and the tables beside them are what the
 * estimators declare.
 *
 * @index structure The typed channels of the kernel estimators.
 */

import type { Json } from '../base/index.ts'
import type { FittedFacts, ObservableEstimator, RegressorAnswers, TransformerAnswers, Verbs } from '../learn/index.ts'
import { KERNEL_PREDICT, type KernelPredictChannels } from '../linear/index.ts'
import { type SolverChannels, solverChannels } from '../optim/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const { real, integer, float64 } = stepChannels

/** A kernel model on the observable base: `A` its answers, `F` and `Q` its fit and predict channels. */
export type KernelEstimator<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  Q = ExpansionPredictChannels,
  A = RegressorAnswers,
  K extends string = never,
> = ObservableEstimator<H, S, P, V, K, A, F, Q>

/** The answers of a ridge regression in a feature space: the prediction and the features. */
export interface FeatureRidgeAnswers extends RegressorAnswers, TransformerAnswers {}

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** What a fit of a model solved through the solver slot can report. */
export interface KernelSlotFitChannels extends SolverChannels {
  readonly 'solver/gradient': RealSteps
}

/**
 * The fit channels of `kernelLogisticRegression`, `lssvm`, `kernelRidgeClassifier`, `kernelExpectileRegression` and
 * `approximateKernelRidge`.
 */
export const KERNEL_SLOT_FIT: ChannelTable<KernelSlotFitChannels> = {
  ...solverChannels,
  'solver/gradient': real('the largest entry of the gradient, what the fit stops on', 'lower'),
}

/** What the fit of `kernelRidge` can report. */
export interface KernelRidgeFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/looMse': RealSteps
  readonly 'solver/effectiveDf': RealSteps
}

/** The fit channels of `kernelRidge`. */
export const KERNEL_RIDGE_FIT: ChannelTable<KernelRidgeFitChannels> = {
  'solver/objective': real("the penalised sum of squares ||y - K c||^2 + alpha c' K c", 'lower'),
  'solver/looMse': real('the exact leave-one-out mean squared error', 'lower'),
  'solver/effectiveDf': real('the effective degrees of freedom tr(K (K + alpha I)^(-1))'),
}

/** What a fit of the import vector machine can report. */
export interface ImportVectorFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/imports': CountSteps
}

/** The fit channels of `importVectorMachine`. */
export const IMPORT_VECTOR_FIT: ChannelTable<ImportVectorFitChannels> = {
  'solver/objective': real('the regularised negative log likelihood', 'lower'),
  'solver/imports': integer('the number of import vectors'),
}

/** What a fit of kernel partial least squares can report. */
export interface KernelPlsFitChannels {
  readonly 'solver/residual': RealSteps
  readonly 'solver/iterations': CountSteps
}

/** The fit channels of `kernelPlsRegression`. */
export const KERNEL_PLS_FIT: ChannelTable<KernelPlsFitChannels> = {
  'solver/residual': real('the squared norm of the targets left after the components so far', 'lower'),
  'solver/iterations': integer('NIPALS iterations the last component took'),
}

/** What a fit of an online expansion by a gradient step can report (`klms`, `qklms`, `norma`). */
export interface OnlineRegressionFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/meanLoss': RealSteps
  readonly 'solver/centres': CountSteps
  readonly 'solver/coef': TensorSteps
}

/** The fit channels of `klms`, `qklms` and `norma`. */
export const ONLINE_REGRESSION_FIT: ChannelTable<OnlineRegressionFitChannels> = {
  'solver/loss': real('the loss of the observation before the update', 'lower'),
  'solver/meanLoss': real('the mean online loss so far', 'lower'),
  'solver/centres': integer('the number of centres of the expansion'),
  'solver/coef': float64('the coefficients of the expansion', 'centres'),
}

/** What a fit of an online kernel classifier can report. */
export interface OnlineClassifierFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/mistakes': CountSteps
  readonly 'solver/supportVectors': CountSteps
  readonly 'solver/residual': RealSteps
  readonly 'solver/coef': TensorSteps
}

/** The fit channels of `kernelPerceptron` and `kernelPassiveAggressive`. */
export const ONLINE_CLASSIFIER_FIT: ChannelTable<OnlineClassifierFitChannels> = {
  'solver/loss': real('the hinge loss of the observation before the update', 'lower'),
  'solver/mistakes': integer('the mistakes so far', 'lower'),
  'solver/supportVectors': integer('the number of support vectors'),
  'solver/residual': real('the squared distance to the span of the dictionary of the last Projectron projection'),
  'solver/coef': float64('the coefficients of the expansion', 'centres'),
}

/** What a fit of kernel recursive least squares can report. */
export interface KrlsFitChannels {
  readonly 'solver/dictionarySize': CountSteps
  readonly 'solver/novelty': RealSteps
  readonly 'solver/loss': RealSteps
  readonly 'solver/runningMse': RealSteps
  readonly 'solver/alpha': TensorSteps
}

/** The fit channels of `krls`. */
export const KRLS_FIT: ChannelTable<KrlsFitChannels> = {
  'solver/dictionarySize': integer('the number of centres in the dictionary'),
  'solver/novelty': real('the novelty score of the observation (ALD residual, or one minus the coherence)'),
  'solver/loss': real('the squared one-step-ahead error of the observation', 'lower'),
  'solver/runningMse': real('the mean squared one-step-ahead error so far', 'lower'),
  'solver/alpha': float64('the coefficients over the dictionary', 'centres'),
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/**
 * What lies behind a prediction of a kernel expansion: the kernel values with the rows kept, what each adds (its kernel
 * value times its coefficient) and the sum. With the model's intercept, when it has one, the parts add up to the score.
 */
export interface ExpansionPredictChannels extends KernelPredictChannels {
  /** The kernel of each query with each row kept `[queries, support]`. */
  readonly 'query/kernel': Tensor<'float64'>
}

const kernelValues = onceChannel(
  'the kernel of each query with each row kept',
  valueTypes.float64(['queries', 'support']),
)

/** The predict channels of the single-output expansions. */
export const EXPANSION_PREDICT: ChannelTable<ExpansionPredictChannels> = {
  ...KERNEL_PREDICT,
  'query/kernel': kernelValues,
}

/** {@link ExpansionPredictChannels} of a model with several outputs: the score and what each row adds have one more axis. */
export interface OutputsPredictChannels {
  /** The kernel of each query with each row kept `[queries, support]`. */
  readonly 'query/kernel': Tensor<'float64'>
  /** What each row kept adds to each output `[queries, support, outputs]`. */
  readonly 'query/support': Tensor<'float64'>
  /** The value of each output `[queries, outputs]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `kernelRidge`, `lssvm` and `kernelRidgeClassifier`. */
export const OUTPUTS_PREDICT: ChannelTable<OutputsPredictChannels> = {
  'query/kernel': kernelValues,
  'query/support': onceChannel(
    'what each row kept adds to each output',
    valueTypes.float64(['queries', 'support', 'outputs']),
  ),
  'query/score': onceChannel('the value of each output', valueTypes.float64(['queries', 'outputs'])),
}

/** {@link OutputsPredictChannels} of kernel partial least squares, whose kernel is centred before it is used. */
export interface KernelPlsPredictChannels extends OutputsPredictChannels {
  /** The kernel values centred on the training Gram matrix `[queries, support]`. */
  readonly 'query/centred': Tensor<'float64'>
}

/** The predict channels of `kernelPlsRegression`. */
export const KERNEL_PLS_PREDICT: ChannelTable<KernelPlsPredictChannels> = {
  ...OUTPUTS_PREDICT,
  'query/centred': onceChannel(
    'the kernel values centred on the training Gram matrix',
    valueTypes.float64(['queries', 'support']),
  ),
}

/** What lies behind a prediction of a ridge regression on explicit features. */
export interface FeatureRidgePredictChannels {
  /** What each feature adds to each output `[queries, features, outputs]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The value of each output `[queries, outputs]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `approximateKernelRidge`. */
export const FEATURE_RIDGE_PREDICT: ChannelTable<FeatureRidgePredictChannels> = {
  'query/contributions': onceChannel(
    'each feature times its weight, output by output',
    valueTypes.float64(['queries', 'features', 'outputs']),
  ),
  'query/score': onceChannel('the value of each output', valueTypes.float64(['queries', 'outputs'])),
}
