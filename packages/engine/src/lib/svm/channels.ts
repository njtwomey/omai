/**
 * What the support vector machines can report: while fitting, what the solver records at every step (the typed form of the
 * paths of its contract); for a query, the kernel values with the support vectors, what each adds to the decision value
 * and, for a linear machine, what each feature adds. The interfaces give the type each channel is read as, and the tables
 * beside them are what the estimators declare.
 *
 * @index structure The typed channels of the support vector machines.
 */

import type { Json } from '../base/index.ts'
import {
  EXPANSION_PREDICT,
  type ExpansionPredictChannels,
  OUTPUTS_PREDICT,
  type OutputsPredictChannels,
} from '../kernel-methods/index.ts'
import type { FittedFacts, ObservableEstimator, Verbs } from '../learn/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const { real, integer, float64 } = stepChannels

/** A support vector machine on the observable base: `A` its answers, `F` and `Q` its fit and predict channels. */
export type SvmEstimator<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  Q,
  A,
  K extends string = never,
> = ObservableEstimator<H, S, P, V, K, A, F, Q>

/** The answers of a support vector classifier's query: `proba` is there only when probabilities were fitted. */
export interface SvcAnswers {
  /** The class of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** The probability of every class `[queries, classes]`, what `predictProba` returns. */
  readonly proba?: Tensor
}

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** What a fit by sequential minimal optimisation can report. */
export interface SmoFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/dual': RealSteps
  readonly 'solver/gap': RealSteps
  readonly 'solver/violation': RealSteps
  readonly 'solver/support': CountSteps
  readonly 'solver/alphas': TensorSteps
  /** The solver's bias: libsvm's rho, which the decision value takes from the kernel expansion. */
  readonly 'solver/rho': RealSteps
  readonly 'smo/alphaChanged': RealSteps
}

/** The fit channels of `oneClassSvm` and `svdd`. */
export const SMO_FIT: ChannelTable<SmoFitChannels> = {
  'solver/objective': onlyWhen(
    'with a smooth solver',
    real('the primal objective at the iterate, which a smooth solver lowers', 'lower'),
  ),
  'solver/dual': real('the dual objective, to be maximised', 'higher'),
  'solver/gap': real('the primal-dual gap, zero at the optimum', 'lower'),
  'solver/violation': real('the largest KKT violation of the working-set selection'),
  'solver/support': integer('the support vectors so far'),
  'solver/alphas': float64('the dual variables', 'variables'),
  'solver/rho': real("libsvm's rho at this step: the decision value is the kernel expansion less rho"),
  'smo/alphaChanged': onlyWhen('with the smo solver', real('the change of the two dual variables updated in the step')),
}

/** One working pair of a classifier's step: the training rows and the labels being separated. */
export interface WorkingPair {
  readonly i: number
  readonly j: number
  readonly positive: number
  readonly negative: number
}

/** What a fit of a support vector classifier can report. */
export interface SvcFitChannels extends SmoFitChannels {
  readonly 'solver/pair': Stepped<readonly WorkingPair[]>
}

/** The fit channels of `svc` and `nuSvc`. */
export const SVC_FIT: ChannelTable<SvcFitChannels> = {
  ...SMO_FIT,
  'solver/pair': onlyWhen(
    'with the smo solver',
    stepChannel(
      'the working pair of the step (record): its training rows and the labels being separated',
      valueTypes.record({
        i: valueTypes.integer(),
        j: valueTypes.integer(),
        positive: valueTypes.real(),
        negative: valueTypes.real(),
      }),
    ),
  ),
}

/** What a fit of a support vector regression can report. */
export interface SvrFitChannels extends SmoFitChannels {
  readonly 'solver/tube': RealSteps
}

/** The fit channels of `svr` and `nuSvr`. */
export const SVR_FIT: ChannelTable<SvrFitChannels> = {
  ...SMO_FIT,
  'solver/tube': real('the half-width of the tube, given or found by the nu form'),
}

/** The fit channels of `invCal`: those of the regression, the tube being the mean over the bags. */
export const INV_CAL_FIT: ChannelTable<SvrFitChannels> = {
  ...SMO_FIT,
  'solver/tube': real('the mean over the bags of the half-width of their tubes, in log odds'),
}

/** What a fit of a linear support vector machine can report. */
export interface LinearSvmFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/violation': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/problem': CountSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `linearSvc` and `linearSvr`. */
export const LINEAR_SVM_FIT: ChannelTable<LinearSvmFitChannels> = {
  'solver/objective': real('the primal objective of the problem being solved, at its weights', 'lower'),
  'solver/violation': onlyWhen(
    'with dual coordinate descent',
    real('the spread of the projected gradient over the sweep, which its stop test reads', 'lower'),
  ),
  'solver/gradNorm': onlyWhen(
    'with a smooth solver or owlqn',
    real('the size of the gradient of the problem being solved, which the stop test reads', 'lower'),
  ),
  'solver/problem': integer('the index of the problem being solved'),
  'solver/weights': float64('the weights and the scaled intercept of each problem', 'problems', 'width'),
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/**
 * What lies behind a support vector classifier's answer: the kernel values with the support vectors, what each adds to the
 * decision value of each pair of classes and those values (with the pair's intercept the parts add up to them), the votes
 * of the pairs and, with fitted probabilities, each pair's probability before they are coupled.
 */
export interface SvcPredictChannels extends OutputsPredictChannels {
  /** The pairs that vote for each class `[queries, classes]`. */
  readonly 'query/votes': Tensor<'float64'>
  /** The Platt probability of each pair's positive class `[queries, pairs]`, or `null` without fitted probabilities. */
  readonly 'query/pairwise': Tensor<'float64'> | null
}

/** The predict channels of `svc` and `nuSvc`. */
export const SVC_PREDICT: ChannelTable<SvcPredictChannels> = {
  ...OUTPUTS_PREDICT,
  'query/votes': onceChannel('the pairs that vote for each class', valueTypes.float64(['queries', 'classes'])),
  'query/pairwise': onlyWhen(
    'the probabilities were fitted',
    onceChannel(
      'the Platt probability of the positive class of each pair',
      valueTypes.nullable(valueTypes.float64(['queries', 'pairs'])),
    ),
  ),
}

/** The predict channels of `svr`, `nuSvr`, and with `query/self` of the novelty detectors. */
export const SVR_PREDICT: ChannelTable<ExpansionPredictChannels> = EXPANSION_PREDICT

/**
 * What lies behind a novelty score: the kernel values with the support vectors, what each adds (its kernel value times its
 * coefficient) and the score. The one-class machine's score is their sum less `rho`; the data description's is twice
 * their sum less the query's kernel with itself and less `rho`.
 */
export interface NoveltyPredictChannels extends ExpansionPredictChannels {
  /** The kernel of each query with itself `[queries]` (`svdd`), or `null`. */
  readonly 'query/self': Tensor<'float64'> | null
}

/** The predict channels of `oneClassSvm` and `svdd`. */
export const NOVELTY_PREDICT: ChannelTable<NoveltyPredictChannels> = {
  ...EXPANSION_PREDICT,
  'query/self': onlyWhen(
    'the data description (svdd)',
    onceChannel('the kernel of each query with itself', valueTypes.nullable(valueTypes.float64(['queries']))),
  ),
}

/** What lies behind a linear classifier's decision: one linear predictor per problem and each feature's part in it. */
export interface LinearSvcPredictChannels {
  /** Each feature times its weight `[queries, features, outputs]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The decision value of each problem `[queries, outputs]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `linearSvc`. */
export const LINEAR_SVC_PREDICT: ChannelTable<LinearSvcPredictChannels> = {
  'query/contributions': onceChannel(
    'each feature times its weight, problem by problem',
    valueTypes.float64(['queries', 'features', 'outputs']),
  ),
  'query/score': onceChannel('the decision value of each problem', valueTypes.float64(['queries', 'outputs'])),
}
