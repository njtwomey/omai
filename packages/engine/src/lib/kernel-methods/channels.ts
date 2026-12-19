/**
 * What the kernel estimators can report: while fitting, what each algorithm records at every step (the typed form of the
 * paths of its contract); for a query, the kernel values with the rows the model keeps, what each of them adds to the
 * answer and their sum. The interfaces give the type each channel is read as, and the tables beside them are what the
 * estimators declare.
 *
 * @index structure The typed channels of the kernel estimators.
 */

import type { Json } from '../base/index.ts'
import type {
  FittedFacts,
  ObservableEstimator,
  RegressorAnswers,
  TransformerAnswers,
  Verbs,
} from '../estimator/index.ts'
import { KERNEL_PREDICT, type KernelPredictChannels } from '../linear/index.ts'
import { type SolverChannels, solverChannels } from '../optim/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const { real, integer } = stepChannels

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

/** What a kernel model fitted through the solver slot writes beside its solver: its objective and the largest gradient entry. */
export interface KernelSlotChannels {
  readonly objective: RealSteps
  readonly gradient: RealSteps
}

/**
 * The channels of a kernel model fitted through the solver slot; the schemas of those fits are derived from them.
 *
 * @param objective - What the objective is.
 * @returns The table.
 * @example
 * ```ts
 * import { kernelSlotChannels } from 'omai-engine/kernel-methods'
 * Object.keys(kernelSlotChannels('the ridge objective')) // => ['objective', 'gradient']
 * ```
 */
export function kernelSlotChannels(objective: string): ChannelTable<KernelSlotChannels> {
  return {
    objective: real(objective, 'lower', 'objective'),
    gradient: real('the largest gradient entry', 'lower', 'stationarity'),
  }
}

/** What a fit of a model solved through the solver slot can report: the solver's channels and the gradient entry. */
export interface KernelSlotFitChannels
  extends SolverChannels,
    PrefixedChannels<'solver', Pick<KernelSlotChannels, 'gradient'>> {}

const { gradient } = kernelSlotChannels('the objective at the iterate')

/**
 * The fit channels of `kernelLogisticRegression`, `lssvm`, `kernelRidgeClassifier`, `kernelExpectileRegression` and
 * `approximateKernelRidge`.
 */
export const KERNEL_SLOT_FIT: ChannelTable<KernelSlotFitChannels> = {
  ...solverChannels,
  ...prefixChannels('solver', { gradient }),
}

/** What the closed-form fit of `kernelRidge` writes. */
export interface KernelRidgeChannels {
  readonly objective: RealSteps
  readonly looMse: RealSteps
  readonly effectiveDf: RealSteps
}

/**
 * The channels of the fit of `kernelRidge`; its schema is derived from them.
 *
 * @example
 * ```ts
 * import { kernelRidgeChannels } from 'omai-engine/kernel-methods'
 * Object.keys(kernelRidgeChannels) // => ['objective', 'looMse', 'effectiveDf']
 * ```
 */
export const kernelRidgeChannels: ChannelTable<KernelRidgeChannels> = {
  objective: real(
    "the penalised sum of squares ||y - K c||^2 + alpha c' K c, summed over the outputs",
    'lower',
    'objective',
  ),
  looMse: real('the exact leave-one-out mean squared error', 'lower'),
  effectiveDf: real('the effective degrees of freedom tr(K (K + alpha I)^(-1))'),
}

/** What the fit of `kernelRidge` can report: its channels under `solver/`. */
export interface KernelRidgeFitChannels extends PrefixedChannels<'solver', KernelRidgeChannels> {}

/** The fit channels of `kernelRidge`. */
export const KERNEL_RIDGE_FIT: ChannelTable<KernelRidgeFitChannels> = prefixChannels('solver', kernelRidgeChannels)

/** What the greedy fit of the import vector machine writes. */
export interface ImportVectorChannels {
  readonly objective: RealSteps
  readonly imports: CountSteps
}

/**
 * The channels of the fit of `importVectorMachine`; its schema is derived from them.
 *
 * @example
 * ```ts
 * import { importVectorChannels } from 'omai-engine/kernel-methods'
 * Object.keys(importVectorChannels) // => ['objective', 'imports']
 * ```
 */
export const importVectorChannels: ChannelTable<ImportVectorChannels> = {
  objective: real('the regularised negative log likelihood', 'lower', 'objective'),
  imports: integer('the number of import vectors'),
}

/** What a fit of the import vector machine can report: its channels under `solver/`. */
export interface ImportVectorFitChannels extends PrefixedChannels<'solver', ImportVectorChannels> {}

/** The fit channels of `importVectorMachine`. */
export const IMPORT_VECTOR_FIT: ChannelTable<ImportVectorFitChannels> = prefixChannels('solver', importVectorChannels)

/** What `klmsAlgorithm` writes. */
export interface KlmsChannels {
  readonly loss: RealSteps
  readonly meanLoss: RealSteps
  readonly centres: CountSteps
  readonly coef: TensorSteps<'float64'>
}

/**
 * The channels of `klmsAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { klmsChannels } from 'omai-engine/kernel-methods'
 * Object.keys(klmsChannels) // => ['loss', 'meanLoss', 'centres', 'coef']
 * ```
 */
export const klmsChannels: ChannelTable<KlmsChannels> = {
  loss: stepChannels.real('the squared prediction error before the update', 'lower'),
  meanLoss: stepChannels.real('the mean squared error so far', 'lower'),
  centres: stepChannels.integer('the number of centres'),
  coef: withRole('param', stepChannels.float64('the coefficients of the expansion', 'centres')),
}

/** What `kernelPerceptronAlgorithm` and `kernelPassiveAggressiveAlgorithm` write. */
export interface ExpansionChannels {
  readonly loss: RealSteps
  readonly mistakes: RealSteps
  readonly supportVectors: CountSteps
  readonly residual: RealSteps
  readonly coef: TensorSteps<'float64'>
}

/**
 * The channels of `kernelPerceptronAlgorithm` and `kernelPassiveAggressiveAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { expansionChannels } from 'omai-engine/kernel-methods'
 * Object.keys(expansionChannels) // => ['loss', 'mistakes', 'supportVectors', 'residual', 'coef']
 * ```
 */
export const expansionChannels: ChannelTable<ExpansionChannels> = {
  loss: stepChannels.real('the hinge loss of the observation before the update', 'lower'),
  mistakes: stepChannels.real('the mistakes so far', 'lower'),
  supportVectors: stepChannels.integer('the number of support vectors'),
  residual: stepChannels.real('the squared distance to the span of the dictionary of the last Projectron projection'),
  coef: withRole('param', stepChannels.float64('the coefficients of the expansion', 'centres')),
}

/** What `krlsAlgorithm` writes. */
export interface KrlsChannels {
  readonly dictionarySize: CountSteps
  readonly novelty: RealSteps
  readonly loss: RealSteps
  readonly runningMse: RealSteps
  readonly alpha: TensorSteps<'float64'>
  readonly dictionaryAdd: Stepped<readonly (readonly number[])[]>
}

/**
 * The channels of `krlsAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { krlsChannels } from 'omai-engine/kernel-methods'
 * Object.keys(krlsChannels).length // => 6
 * ```
 */
export const krlsChannels: ChannelTable<KrlsChannels> = {
  dictionarySize: stepChannels.integer('the number of centres in the dictionary'),
  novelty: stepChannels.real('the novelty score of the observation (ALD residual, or one minus the coherence)'),
  loss: stepChannels.real('the squared one-step-ahead error of the observation', 'lower'),
  runningMse: stepChannels.real('the mean squared one-step-ahead error so far', 'lower'),
  alpha: withRole('param', stepChannels.float64('the coefficients over the dictionary', 'centres')),
  dictionaryAdd: stepChannel(
    'an observation entered the dictionary: [row, size]',
    valueTypes.list(valueTypes.integer()),
  ),
}

/** What `kernelPlsAlgorithm` writes. */
export interface KernelPlsChannels {
  readonly residual: RealSteps
  readonly iterations: RealSteps
}

/**
 * The channels of `kernelPlsAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { kernelPlsChannels } from 'omai-engine/kernel-methods'
 * Object.keys(kernelPlsChannels) // => ['residual', 'iterations']
 * ```
 */
export const kernelPlsChannels: ChannelTable<KernelPlsChannels> = {
  residual: stepChannels.real('the squared norm of the targets left after the components so far', 'lower'),
  iterations: stepChannels.real('NIPALS iterations the last component took'),
}

/** What a fit of kernel partial least squares can report. */
export interface KernelPlsFitChannels extends PrefixedChannels<'solver', KernelPlsChannels> {}

/** The fit channels of `kernelPlsRegression`. */
export const KERNEL_PLS_FIT: ChannelTable<KernelPlsFitChannels> = {
  ...prefixChannels('solver', kernelPlsChannels),
}

/** What a fit of an online expansion by a gradient step can report (`klms`, `qklms`, `norma`). */
export interface OnlineRegressionFitChannels extends PrefixedChannels<'solver', KlmsChannels> {}

/** The fit channels of `klms`, `qklms` and `norma`. */
export const ONLINE_REGRESSION_FIT: ChannelTable<OnlineRegressionFitChannels> = {
  ...prefixChannels('solver', klmsChannels),
}

/** What a fit of an online kernel classifier can report. */
export interface OnlineClassifierFitChannels extends PrefixedChannels<'solver', ExpansionChannels> {}

/** The fit channels of `kernelPerceptron` and `kernelPassiveAggressive`. */
export const ONLINE_CLASSIFIER_FIT: ChannelTable<OnlineClassifierFitChannels> = {
  ...prefixChannels('solver', expansionChannels),
}

/** What a fit of kernel recursive least squares can report. */
export interface KrlsFitChannels extends PrefixedChannels<'solver', KrlsChannels> {}

/** The fit channels of `krls`. */
export const KRLS_FIT: ChannelTable<KrlsFitChannels> = {
  ...prefixChannels('solver', krlsChannels),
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
