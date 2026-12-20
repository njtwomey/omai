/**
 * What the support vector machines can report: while fitting, what the solver records at every step (the typed form of the
 * paths of its contract); for a query, the kernel values with the support vectors, what each adds to the decision value
 * and, for a linear machine, what each feature adds. The interfaces give the type each channel is read as, and the tables
 * beside them are what the estimators declare.
 *
 * @index structure The typed channels of the support vector machines.
 */

import type { Json } from '../base/index.ts'
import type {
  FittedFacts,
  ModelProbeContext,
  NoChannels,
  NoProbes,
  ObservableEstimator,
  Verbs,
} from '../estimator/index.ts'
import type { MarginRecord } from '../exposition/index.ts'
import {
  EXPANSION_PREDICT,
  type ExpansionPredictChannels,
  OUTPUTS_PREDICT,
  type OutputsPredictChannels,
} from '../kernel-methods/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  type NoArgs,
  onceChannel,
  onlyWhen,
  type PrefixedChannels,
  type ProbeDecl,
  prefixChannels,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const { real, integer, float64 } = stepChannels

/**
 * A support vector machine on the observable base: `A` its answers, `F` and `Q` its fit and predict channels, `R` its
 * own probes (the dual machines': {@link SvmProbes}).
 */
export type SvmEstimator<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  Q,
  A,
  K extends string = never,
  R = NoProbes,
> = ObservableEstimator<H, S, P, V, K, A, F, Q, NoChannels, NoChannels, never, R>

/**
 * The probe of a dual support vector machine over states `S`: the support vectors so far, with their coefficients, the
 * intercept and the margin (or residual, or score) of every training row. (libsvm's rho is the fit channel
 * `solver/rho`, derived from the state as before.)
 */
export type SvmProbes<S, H> = {
  /** The support vectors so far as a margin record. */
  readonly 'model/support-vectors': ProbeDecl<S, NoArgs, MarginRecord, ModelProbeContext<S, H>>
}

/** The answers of a support vector classifier's query: `proba` is there only when probabilities were fitted. */
export interface SvcAnswers {
  /** The class of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** The probability of every class `[queries, classes]`, what `predictProba` returns. */
  readonly proba?: Tensor
}

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/**
 * What the dual solver of a kernel machine writes at each step, by the names it writes them under (the iterative base
 * records them under `solver/`). With a smooth solver the primal objective is the objective and the violation is the
 * largest entry of the primal's gradient; with SMO the dual is the objective and the violation is the working-set
 * selection's.
 */
export interface DualChannels {
  readonly objective: RealSteps
  readonly dual: RealSteps
  readonly gap: RealSteps
  readonly violation: RealSteps
}

/**
 * The dual channels of one solver.
 *
 * @param smooth - Whether the solver is a smooth one rather than SMO.
 * @param of - What the quantities are of, after the noun (`' of the pair being solved'`), or nothing.
 * @returns The table.
 * @example
 * ```ts
 * import { dualChannels } from 'omai-engine/svm'
 * dualChannels(false).dual.quantity // => 'objective'
 * dualChannels(true).objective.quantity // => 'objective'
 * ```
 */
export function dualChannels(smooth: boolean, of = ''): ChannelTable<DualChannels> {
  return {
    objective: onlyWhen(
      'with a smooth solver',
      smooth
        ? real(`the primal objective${of} at the iterate, which the smooth solver lowers`, 'lower', 'objective')
        : real('the primal objective at the iterate, which a smooth solver lowers', 'lower'),
    ),
    dual: real(`the dual objective${of} (to be maximised)`, 'higher', smooth ? undefined : 'objective'),
    gap: real(`the primal-dual gap${of} (zero at the optimum)`, 'lower', 'gap'),
    violation: real(
      smooth
        ? 'the largest entry of the gradient of the primal'
        : 'the largest KKT violation m(alpha) - M(alpha) of the working-set selection',
      'lower',
      'stationarity',
    ),
  }
}

/** One working pair of a classifier's step: the training rows and the labels being separated. */
export interface WorkingPair {
  readonly i: number
  readonly j: number
  readonly positive: number
  readonly negative: number
}

/** What the solver of a support vector classifier writes, pair by pair of classes. */
export interface SvcSolverChannels extends DualChannels {
  readonly support: CountSteps
  readonly alphas: TensorSteps
  readonly pair: Stepped<readonly WorkingPair[]>
}

/**
 * The channels of the solver of `svc` and `nuSvc`.
 *
 * @param smooth - Whether the solver is a smooth one rather than SMO.
 * @returns The table.
 * @example
 * ```ts
 * import { svcSolverChannels } from 'omai-engine/svm'
 * svcSolverChannels(false).pair.when // => 'with the smo solver'
 * ```
 */
export function svcSolverChannels(smooth: boolean): ChannelTable<SvcSolverChannels> {
  return {
    ...dualChannels(smooth, ' of the pair being solved'),
    support: integer('the support vectors of the pair being solved'),
    alphas: withRole('param', float64('the dual variables of the pair being solved', 'variables')),
    pair: onlyWhen(
      'with the smo solver',
      stepChannel(
        'the working pair (i, j) of the step, as training rows, and the classes being separated',
        valueTypes.record({
          i: valueTypes.integer('the first training row'),
          j: valueTypes.integer('the second training row'),
          positive: valueTypes.real('the label of the positive class'),
          negative: valueTypes.real('the label of the negative class'),
        }),
      ),
    ),
  }
}

/** What the solver of a support vector regression writes. */
export interface SvrSolverChannels extends DualChannels {
  readonly support: CountSteps
  readonly tube: RealSteps
  readonly alphas: TensorSteps
  readonly pair: Stepped<readonly Json[]>
}

/**
 * The channels of the solver of `svr`, `nuSvr` and `invCal`.
 *
 * @param smooth - Whether the solver is a smooth one rather than SMO.
 * @returns The table.
 * @example
 * ```ts
 * import { svrSolverChannels } from 'omai-engine/svm'
 * svrSolverChannels(false).tube.written // => 'perStep'
 * ```
 */
export function svrSolverChannels(smooth: boolean): ChannelTable<SvrSolverChannels> {
  return {
    ...dualChannels(smooth),
    support: integer('the support vectors (variables of the 2n with alpha > 0)'),
    tube: real('the half-width of the tube (given, found by the nu form, or the mean of those per row)'),
    alphas: withRole('param', float64('the dual variables (alpha, alpha*)', 'variables')),
    pair: onlyWhen(
      'with the smo solver',
      stepChannel('the working pair (i, j) of the step, as variables of the 2n', valueTypes.json()),
    ),
  }
}

/** What the solver of a one-class machine or a data description writes. */
export interface NoveltySolverChannels extends DualChannels {
  readonly support: CountSteps
  readonly alphas: TensorSteps
  readonly pair: Stepped<readonly Json[]>
}

/**
 * The channels of the solver of `oneClassSvm` and `svdd`.
 *
 * @param smooth - Whether the solver is a smooth one rather than SMO.
 * @returns The table.
 * @example
 * ```ts
 * import { noveltySolverChannels } from 'omai-engine/svm'
 * Object.keys(noveltySolverChannels(true)).length // => 7
 * ```
 */
export function noveltySolverChannels(smooth: boolean): ChannelTable<NoveltySolverChannels> {
  return {
    ...dualChannels(smooth),
    support: integer('the support vectors (alpha > 0)'),
    alphas: withRole('param', float64('the dual variables', 'variables')),
    pair: onlyWhen(
      'with the smo solver',
      stepChannel('the working pair (i, j) of the step, as training rows', valueTypes.json()),
    ),
  }
}

/** What a kernel machine reports beside its solver's channels: its bias and the step's change of the dual. */
export interface SmoOwnChannels {
  /** The solver's bias: libsvm's rho, which the decision value takes from the kernel expansion. */
  readonly 'solver/rho': RealSteps
  readonly 'smo/alphaChanged': RealSteps
}

const SMO_OWN: ChannelTable<SmoOwnChannels> = {
  'solver/rho': real("libsvm's rho at this step: the decision value is the kernel expansion less rho"),
  'smo/alphaChanged': onlyWhen('with the smo solver', real('the change of the two dual variables updated in the step')),
}

/** What a fit of `oneClassSvm` or `svdd` can report. */
export interface SmoFitChannels extends PrefixedChannels<'solver', NoveltySolverChannels>, SmoOwnChannels {}

/** The fit channels of `oneClassSvm` and `svdd`: their solver's, under `solver/`, and their own. */
export const SMO_FIT: ChannelTable<SmoFitChannels> = {
  ...prefixChannels('solver', noveltySolverChannels(false)),
  ...SMO_OWN,
}

/** What a fit of a support vector classifier can report. */
export interface SvcFitChannels extends PrefixedChannels<'solver', SvcSolverChannels>, SmoOwnChannels {}

/** The fit channels of `svc` and `nuSvc`. */
export const SVC_FIT: ChannelTable<SvcFitChannels> = {
  ...prefixChannels('solver', svcSolverChannels(false)),
  ...SMO_OWN,
}

/** What a fit of a support vector regression can report. */
export interface SvrFitChannels extends PrefixedChannels<'solver', SvrSolverChannels>, SmoOwnChannels {}

/** The fit channels of `svr`, `nuSvr` and `invCal` (whose tube is the mean of those of its bags). */
export const SVR_FIT: ChannelTable<SvrFitChannels> = {
  ...prefixChannels('solver', svrSolverChannels(false)),
  ...SMO_OWN,
}

/** The fit channels of `invCal`: those of the regression. */
export const INV_CAL_FIT: ChannelTable<SvrFitChannels> = SVR_FIT

/** What the solver of a linear support vector machine writes. */
export interface LinearSvmSolverChannels {
  readonly objective: RealSteps
  readonly violation: RealSteps
  readonly gradNorm: RealSteps
  readonly problem: CountSteps
  readonly weights: TensorSteps
}

/** The channels of the solver of `linearSvc` and `linearSvr`: one of `violation` and `gradNorm`, by solver. */
export const LINEAR_SVM_SOLVER: ChannelTable<LinearSvmSolverChannels> = {
  objective: real('the primal objective of the problem being solved, at its weights', 'lower', 'objective'),
  violation: onlyWhen(
    'with dual coordinate descent',
    real('the spread of the projected gradient over the sweep, which its stop test reads', 'lower', 'stationarity'),
  ),
  gradNorm: onlyWhen(
    'with a smooth solver or owlqn',
    real('the size of the gradient of the problem being solved, which the stop test reads', 'lower', 'stationarity'),
  ),
  problem: integer('the index of the problem being solved'),
  weights: withRole('param', float64('the weights and the scaled intercept of each problem', 'problems', 'width')),
}

/** What a fit of a linear support vector machine can report. */
export interface LinearSvmFitChannels extends PrefixedChannels<'solver', LinearSvmSolverChannels> {}

/** The fit channels of `linearSvc` and `linearSvr`. */
export const LINEAR_SVM_FIT: ChannelTable<LinearSvmFitChannels> = prefixChannels('solver', LINEAR_SVM_SOLVER)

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
