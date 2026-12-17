/**
 * What the linear estimators can report: while fitting, what each solver or search records at every step (the typed form
 * of the paths of its contract); for a query, the linear predictor or decision value behind the answer and what each
 * feature contributed to it. The interfaces give the type each channel is read as, and the tables beside them are what
 * the estimators declare.
 *
 * @index structure The typed channels of the linear estimators.
 */

import type { Json } from '../base/index.ts'
import {
  type ClassifierAnswers,
  type DirectValue,
  type ExplainedValue,
  type FittedFacts,
  type Hyper,
  NO_CHANNELS,
  type ObservableDirectEstimator,
  type ObservableEstimator,
  type RegressorAnswers,
  type Verbs,
} from '../learn/index.ts'
import {
  type SolverChannels,
  type SolverRecordChannels,
  type SolverStepChannels,
  solverChannels,
  solverRecordChannels,
  solverStepChannels,
} from '../optim/index.ts'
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
import type { LarsEvent } from './lars.ts'

/** A yes or no per row or feature at each step. */
type Indicators = TensorSteps<'bool'>

const real = stepChannels.real
const count = stepChannels.integer
const floats = stepChannels.float64
const flags = stepChannels.bool

/** A linear regressor on the observable base: its queries answer `predicted`. */
export type LinearEstimator<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  Q = LinearPredictChannels,
> = ObservableEstimator<H, S, P, V, never, RegressorAnswers, F, Q>

/** A linear regressor fitted in one call, on the direct observable surface. */
export type DirectLinearEstimator<
  H extends Hyper,
  P extends Json,
  V extends Verbs & FittedFacts,
  F = NoFitChannels,
  Q = LinearPredictChannels,
> = ObservableDirectEstimator<H, DirectValue<P, V>, RegressorAnswers, F, Q>

/** A {@link DirectLinearEstimator} whose fit also returns exposition records. */
export type ExplainedLinearEstimator<
  H extends Hyper,
  P extends Json,
  V extends Verbs & FittedFacts,
  F = NoFitChannels,
  Q = LinearPredictChannels,
> = ObservableDirectEstimator<H, ExplainedValue<P, V>, RegressorAnswers, F, Q>

/** A linear classifier on the observable base: its queries answer `predicted` and `proba`. */
export type LinearClassifier<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  Q = LinearPredictChannels,
  A = ClassifierAnswers,
> = ObservableEstimator<H, S, P, V, never, A, F, Q>

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** What a fit by automatic relevance determination can report. */
export interface ArdFitChannels {
  readonly 'solver/alpha': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/active': CountSteps
  readonly 'solver/logEvidence': RealSteps
  readonly 'solver/coefficients': TensorSteps
  readonly 'solver/precisions': TensorSteps
}

/** The fit channels of `ardRegression`. */
export const ARD_FIT: ChannelTable<ArdFitChannels> = {
  'solver/alpha': real('the noise precision'),
  'solver/change': real('the L1 distance the weights moved', 'lower'),
  'solver/active': count('the weights not yet pruned'),
  'solver/logEvidence': real('the log marginal likelihood', 'higher'),
  'solver/coefficients': floats('the posterior mean of the weights', 'features'),
  'solver/precisions': floats('the precision of the prior of each weight', 'features'),
}

/** What a fit with autoregressive errors can report. */
export interface GlsarFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/rho': TensorSteps
  readonly 'solver/parameters': TensorSteps
}

/** The fit channels of `glsar`. */
export const GLSAR_FIT: ChannelTable<GlsarFitChannels> = {
  'solver/objective': real('the sum of squared residuals of the whitened fit', 'lower'),
  'solver/change': real('the largest relative change of the coefficients', 'lower'),
  'solver/rho': floats('the AR coefficients', 'order'),
  'solver/parameters': floats('the slopes then the intercept', 'parameters'),
}

/** The objective and largest gradient entry of a model fitted through the solver slot, with the solver's own. */
export interface SlotFitChannels extends SolverChannels {
  readonly 'solver/gradient': RealSteps
}

const SLOT: ChannelTable<SlotFitChannels> = {
  ...solverChannels,
  'solver/gradient': real('the largest entry of the gradient, what the fit stops on', 'lower'),
}

/** {@link SlotFitChannels} with the parameter vector. */
export interface ParameterFitChannels extends SlotFitChannels {
  readonly 'solver/parameters': TensorSteps
}

const parameters = (description: string): ChannelTable<ParameterFitChannels> => ({
  ...SLOT,
  'solver/parameters': floats(description, 'parameters'),
})

/** The fit channels of `expectileRegressor`. */
export const EXPECTILE_FIT: ChannelTable<ParameterFitChannels> = parameters('the slopes, then the intercept')

/** The fit channels of `tobit`. */
export const TOBIT_FIT: ChannelTable<ParameterFitChannels> = parameters(
  'the slopes over sigma (intercept last), then one over sigma',
)

/** The fit channels of `ordinal`. */
export const ORDINAL_FIT: ChannelTable<ParameterFitChannels> = parameters('the slopes, then the threshold parameters')

/** The fit channels of `multiTaskRidge`. */
export const MULTI_TASK_RIDGE_FIT: ChannelTable<SlotFitChannels> = SLOT

/** What a fit of a multinomial model can report. */
export interface MultinomialFitChannels extends SlotFitChannels, SolverRecordChannels {
  readonly 'solver/coefficients': TensorSteps
}

/** The fit channels of `multinomial`. */
export const MULTINOMIAL_FIT: ChannelTable<MultinomialFitChannels> = {
  ...SLOT,
  ...solverRecordChannels,
  'solver/coefficients': floats('the free coefficients, class by class', 'parameters'),
}

/** What a fit of a mixed model can report: the deviance is its objective. */
export interface MixedFitChannels extends SolverStepChannels {
  readonly 'solver/deviance': RealSteps
  readonly 'solver/gradient': RealSteps
  readonly 'solver/sigma2': RealSteps
  readonly 'solver/theta': TensorSteps
}

/** The fit channels of `mixedModel`. */
export const MIXED_FIT: ChannelTable<MixedFitChannels> = {
  ...solverStepChannels,
  'solver/deviance': real('minus twice the (restricted) log-likelihood', 'lower'),
  'solver/gradient': real('the largest entry of the gradient, what the fit stops on', 'lower'),
  'solver/sigma2': real('the residual variance profiled out at these parameters'),
  'solver/theta': floats('the relative covariance factor', 'parameters'),
}

/** What a fit of a zero-inflated or hurdle count model can report. */
export interface CountFitChannels extends ParameterFitChannels {
  readonly 'solver/structuralProbability': TensorSteps
}

/** The fit channels of `zeroInflated` and `hurdle`. */
export const COUNT_FIT: ChannelTable<CountFitChannels> = {
  ...parameters('the parameters of the count part, the zero part and the dispersion'),
  'solver/structuralProbability': floats('the probability that each row is a structural zero', 'rows'),
}

/**
 * What a fit of a heteroscedastic regression can report. Its two methods record different things: `change` and
 * `gamma` by `fgls`, the solver's channels by `ml`. The other method's series are empty.
 */
export interface HeteroscedasticFitChannels extends SlotFitChannels {
  readonly 'solver/change': RealSteps
  readonly 'solver/parameters': TensorSteps
  readonly 'solver/gamma': TensorSteps
}

const ML = 'method ml'
const FGLS = 'method fgls'

/** The fit channels of `heteroscedasticRegressor`. */
export const HETEROSCEDASTIC_FIT: ChannelTable<HeteroscedasticFitChannels> = {
  'solver/objective': real('the negative log-likelihood per observation, constants dropped', 'lower'),
  'solver/gradient': onlyWhen(ML, SLOT['solver/gradient']),
  'solver/gradNorm': onlyWhen(ML, SLOT['solver/gradNorm']),
  'solver/step': onlyWhen(ML, SLOT['solver/step']),
  'solver/lr': onlyWhen('method ml with the gradient solver', SLOT['solver/lr']),
  'solver/change': onlyWhen(FGLS, real('the largest change of the mean coefficients', 'lower')),
  'solver/parameters': floats(
    'the mean coefficients (fgls), or the mean then the log-variance ones (ml)',
    'parameters',
  ),
  'solver/gamma': onlyWhen(FGLS, floats('the log-variance coefficients', 'variance parameters')),
}

/** What a fit of a group lasso can report. */
export interface GroupLassoFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/kkt': RealSteps
  readonly 'solver/active': CountSteps
  readonly 'solver/coefficients': TensorSteps
}

const groupLasso = (...axes: string[]): ChannelTable<GroupLassoFitChannels> => ({
  'solver/objective': real('the penalised objective', 'lower'),
  'solver/kkt': real('the largest violation of the optimality conditions', 'lower'),
  'solver/active': count('the coefficients that are not zero'),
  'solver/coefficients': floats('the coefficients', ...axes),
})

/** The fit channels of `groupLasso`. */
export const GROUP_LASSO_FIT: ChannelTable<GroupLassoFitChannels> = groupLasso('features')

/** The fit channels of `multiTaskLasso`. */
export const MULTI_TASK_LASSO_FIT: ChannelTable<GroupLassoFitChannels> = groupLasso('features', 'outputs')

/** What a path by least angle regression can report, one step per knot. */
export interface LarsFitChannels {
  readonly 'solver/alpha': RealSteps
  readonly 'solver/active': CountSteps
  readonly 'solver/coefficients': TensorSteps
  /** The variables that entered or left at a knot; a knot with two events is there twice. */
  readonly 'solver/event': Stepped<readonly LarsEvent[]>
}

/** The fit channels of `lars` and `lassoLarsIC`. */
export const LARS_FIT: ChannelTable<LarsFitChannels> = {
  'solver/alpha': real('the penalty at the knot', 'lower'),
  'solver/active': count('the variables in the active set'),
  'solver/coefficients': floats('the coefficients at the knot', 'features'),
  'solver/event': stepChannel(
    'a variable entering or leaving the active set',
    valueTypes.record({ kind: valueTypes.text('enter or leave'), feature: valueTypes.integer('the variable') }),
  ),
}

/** What a search over elemental subsets can report. */
export interface LmsFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/tried': CountSteps
  readonly 'solver/coefficients': TensorSteps
  readonly 'solver/subset': Indicators
}

/** The fit channels of `leastMedianOfSquares`. */
export const LMS_FIT: ChannelTable<LmsFitChannels> = {
  'solver/objective': real('the h-th smallest squared residual of the best fit', 'lower'),
  'solver/tried': count('the subsets tried so far'),
  'solver/coefficients': floats('the slopes of the best fit', 'features'),
  'solver/subset': flags('the h rows closest to the best fit', 'rows'),
}

/** What a fit by least trimmed squares can report. */
export interface LtsFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/active': CountSteps
  readonly 'solver/coefficients': TensorSteps
  readonly 'solver/subset': Indicators
}

/** The fit channels of `leastTrimmedSquares`. */
export const LTS_FIT: ChannelTable<LtsFitChannels> = {
  'solver/objective': real('the sum of the h smallest squared residuals of the best fit', 'lower'),
  'solver/active': count('the candidates still improving'),
  'solver/coefficients': floats('the slopes of the best fit', 'features'),
  'solver/subset': flags('the rows the best fit explains', 'rows'),
}

/** What an S-estimate can report. */
export interface SFitChannels {
  readonly 'solver/scale': RealSteps
  readonly 'solver/active': CountSteps
  readonly 'solver/coefficients': TensorSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `sEstimator`. */
export const S_FIT: ChannelTable<SFitChannels> = {
  'solver/scale': real('the M-scale of the residuals of the best fit', 'lower'),
  'solver/active': count('the candidates still improving'),
  'solver/coefficients': floats('the slopes of the best fit', 'features'),
  'solver/weights': floats('the biweight weight of each row at the best fit', 'rows'),
}

/** What an MM-estimate can report: the S search, then the M iterations at its scale. */
export interface MmFitChannels extends SFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/rejected': CountSteps
}

/** The fit channels of `mmEstimator`. */
export const MM_FIT: ChannelTable<MmFitChannels> = {
  ...S_FIT,
  'solver/scale': real('the S scale of the residuals, held fixed in the M step', 'lower'),
  'solver/change': real('the largest coefficient change', 'lower'),
  'solver/rejected': count('the rows with weight zero'),
  'solver/objective': onlyWhen('the M step', real('the mean biweight loss at the S scale', 'lower')),
}

/** What a robust M-estimate can report. */
export interface RobustFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/scale': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/rejected': CountSteps
  readonly 'solver/coefficients': TensorSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `robustLinearModel`. */
export const ROBUST_FIT: ChannelTable<RobustFitChannels> = {
  'solver/objective': real('the mean loss of the residuals over the scale', 'lower'),
  'solver/scale': real('the estimated scale of the errors'),
  'solver/change': real('the largest coefficient change', 'lower'),
  'solver/rejected': count('the rows with weight zero'),
  'solver/coefficients': floats('the slopes', 'features'),
  'solver/weights': floats('the robust weight of each row', 'rows'),
}

/** What a Theil-Sen fit can report. */
export interface TheilSenFitChannels {
  readonly 'solver/change': RealSteps
  readonly 'solver/coefficients': TensorSteps
}

/** The fit channels of `theilSen`. */
export const THEIL_SEN_FIT: ChannelTable<TheilSenFitChannels> = {
  'solver/change': real('how far the spatial median moved', 'lower'),
  'solver/coefficients': floats('the spatial median (intercept first)', 'parameters'),
}

/** What a Huber regression can report. */
export interface HuberFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/scale': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/coefficients': TensorSteps
}

/** The fit channels of `huber`. */
export const HUBER_FIT: ChannelTable<HuberFitChannels> = {
  'solver/objective': real('the Huber objective with concomitant scale', 'lower'),
  'solver/scale': real('the scale of the errors'),
  'solver/change': real('the largest coefficient change', 'lower'),
  'solver/coefficients': floats('the coefficients', 'features'),
}

/** What a stochastic gradient regression can report, one step per epoch. */
export interface SgdFitChannels {
  readonly 'solver/change': RealSteps
  readonly 'solver/loss': RealSteps
  readonly 'solver/nonzero': CountSteps
  readonly 'solver/coefficients': TensorSteps
}

/** The fit channels of `sgdRegressor`. */
export const SGD_FIT: ChannelTable<SgdFitChannels> = {
  'solver/loss': onlyWhen('the loss stays finite', real('the mean loss over the epoch', 'lower')),
  'solver/change': real('the largest change of a coefficient over the epoch', 'lower'),
  'solver/nonzero': count('the coefficients that are not zero'),
  'solver/coefficients': floats('the slopes', 'features'),
}

/** What a subset selection can report. */
export interface SubsetFitChannels {
  readonly 'solver/criterion': RealSteps
  readonly 'solver/size': CountSteps
  readonly 'solver/support': Indicators
}

/** The fit channels of `subsetRegression`. */
export const SUBSET_FIT: ChannelTable<SubsetFitChannels> = {
  'solver/criterion': real('the criterion of the current subset'),
  'solver/size': count('the features in the current subset'),
  'solver/support': flags('whether each feature is in the current subset', 'features'),
}

/** What a seemingly unrelated regression can report. */
export interface SurFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/parameters': TensorSteps
  readonly 'solver/sigma': TensorSteps
}

/** The fit channels of `sur`. */
export const SUR_FIT: ChannelTable<SurFitChannels> = {
  'solver/objective': real('the log determinant of the covariance of the residuals', 'lower'),
  'solver/change': real('the largest change of the coefficients', 'lower'),
  'solver/parameters': floats('the coefficients of the equations, stacked', 'parameters'),
  'solver/sigma': floats('the covariance of the errors across equations', 'equations', 'equations'),
}

/** What a RANSAC fit can report, one step per trial. */
export interface RansacFitChannels {
  readonly 'solver/inliers': CountSteps
  readonly 'solver/required': CountSteps
  readonly 'solver/trialInliers': CountSteps
  readonly 'solver/sample': Indicators
  readonly 'solver/consensus': Indicators
}

/** The fit channels of `ransacRegressor`. */
export const RANSAC_FIT: ChannelTable<RansacFitChannels> = {
  'solver/inliers': count('the inliers of the best model so far', 'higher'),
  'solver/required': count('the trials needed for the stop probability'),
  'solver/trialInliers': count('the inliers of the latest trial'),
  'solver/sample': flags('the rows of the latest minimal sample', 'rows'),
  'solver/consensus': flags('the rows within the threshold at the latest trial', 'rows'),
}

/** What a perceptron can report, one step per example. */
export interface PerceptronFitChannels {
  readonly 'solver/mistakes': CountSteps
  readonly 'solver/epoch': CountSteps
  /** The `voted` variant only. */
  readonly 'solver/votes': CountSteps
  /** The `pocket` variant only. */
  readonly 'solver/pocketErrors': CountSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `perceptron`. */
export const PERCEPTRON_FIT: ChannelTable<PerceptronFitChannels> = {
  'solver/mistakes': count('the examples classified wrongly so far', 'lower'),
  'solver/epoch': count('the passes over the data completed'),
  'solver/votes': onlyWhen('variant voted', count('the weight vectors kept')),
  'solver/pocketErrors': onlyWhen('variant pocket', count('the training errors of the pocket weights', 'lower')),
  'solver/weights': floats('the weights shown by the model', 'features'),
}

/** What a kernel perceptron can report, one step per example. */
export interface KernelPerceptronFitChannels {
  readonly 'solver/mistakes': CountSteps
  readonly 'solver/epoch': CountSteps
  readonly 'solver/support': CountSteps
  readonly 'solver/alpha': Stepped<readonly Tensor<'int32'>[]>
}

/** The fit channels of `kernelPerceptron`. */
export const KERNEL_PERCEPTRON_FIT: ChannelTable<KernelPerceptronFitChannels> = {
  'solver/mistakes': count('the examples classified wrongly so far', 'lower'),
  'solver/epoch': count('the passes over the data completed'),
  'solver/support': count('the examples with a nonzero mistake count'),
  'solver/alpha': stepChannel('the mistake count of every example', valueTypes.int32(['rows'])),
}

/** What a passive-aggressive learner can report, one step per example. */
export interface PassiveAggressiveFitChannels {
  readonly 'solver/mistakes': CountSteps
  readonly 'solver/loss': RealSteps
  readonly 'solver/updates': CountSteps
  readonly 'solver/epoch': CountSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `passiveAggressive` and `passiveAggressiveRegressor`. */
export const PASSIVE_AGGRESSIVE_FIT: ChannelTable<PassiveAggressiveFitChannels> = {
  'solver/mistakes': count('the examples with a mistake (outside the tube, for regression) so far', 'lower'),
  'solver/loss': real('the cumulative hinge or epsilon-insensitive loss', 'lower'),
  'solver/updates': count('the updates made so far'),
  'solver/epoch': count('the passes over the data completed'),
  'solver/weights': floats('the weights', 'features'),
}

/** What an online Bayesian linear regression can report, one step per row. */
export interface BayesianOnlineFitChannels {
  readonly 'blr/mean': TensorSteps
  readonly 'blr/covariance': TensorSteps
  readonly 'blr/log-evidence': RealSteps
  readonly 'blr/surprise': RealSteps
  readonly 'blr/predictive-std': RealSteps
  readonly 'blr/observation': TensorSteps
}

/** The fit channels of `bayesianOnlineLinear`. */
export const BAYESIAN_ONLINE_FIT: ChannelTable<BayesianOnlineFitChannels> = {
  'blr/mean': floats('the posterior mean of the weights', 'weights'),
  'blr/covariance': floats('the posterior covariance of the weights', 'weights', 'weights'),
  'blr/log-evidence': real('the log evidence of the targets so far', 'higher'),
  'blr/surprise': real('minus the log density of the new target under the belief before it', 'lower'),
  'blr/predictive-std': real('the standard deviation of the new target, noise included, before seeing it'),
  'blr/observation': floats('the basis functions of the new point followed by its target', 'observation'),
}

/** What each training row did to a linear fit, beyond its residual. */
export interface FitInfluence {
  /** The scaled Pearson residual of each row over `sqrt(1 - h)`, not finite where the leverage is 1 `[rows]`. */
  readonly studentised: Tensor<'float64'>
  /** Cook's distance of each row, not finite where the leverage is 1 `[rows]`. */
  readonly cooksDistance: Tensor<'float64'>
}

/**
 * The residuals of a linear fit and what each row did to it: written once, when the fit is done. Leverage and influence
 * belong to an unpenalised fit (no `alpha`, no sign constraint, no feature left out) with more rows than coefficients,
 * and are `null` for any other.
 */
export interface FitDiagnosticChannels {
  /** The response residual `y - mu` of each training row `[rows]`. */
  readonly 'fit/residuals': Tensor<'float64'>
  /** The leverage of each row: the diagonal of the hat matrix of the design under the fit's weights `[rows]`. */
  readonly 'fit/leverage': Tensor<'float64'> | null
  /** The studentised residuals and Cook's distances. */
  readonly 'fit/influence': FitInfluence | null
}

/** The table of {@link FitDiagnosticChannels}. */
const DIAGNOSTICS: ChannelTable<FitDiagnosticChannels> = {
  'fit/residuals': onceChannel('the response residual of each training row', valueTypes.float64(['rows'])),
  'fit/leverage': onceChannel(
    'the leverage of each training row, null for a penalised or constrained fit',
    valueTypes.nullable(valueTypes.float64(['rows'])),
  ),
  'fit/influence': onceChannel(
    'the studentised residual and Cook’s distance of each training row, null for a penalised or constrained fit',
    valueTypes.nullable(
      valueTypes.record({
        studentised: valueTypes.float64(['rows']),
        cooksDistance: valueTypes.float64(['rows']),
      }),
    ),
  ),
}

/**
 * What a generalised linear model fitted in one call can report, one step per iteration of its solver: the objective,
 * the gradient and step of the iterative solvers, and the solver's own records; and, once it is done, its residuals,
 * leverage and influence ({@link FitDiagnosticChannels}).
 */
export interface GlmFitChannels extends SolverStepChannels, SolverRecordChannels, FitDiagnosticChannels {
  /** The solver's objective after each iteration (one value from a direct solve). */
  readonly 'solver/objective': RealSteps
  /** The coefficients after each iteration, one per feature: the last are the fitted ones. */
  readonly 'solver/coefficients': TensorSteps
  /** The intercept after each iteration (0 in a model without one). */
  readonly 'solver/intercept': RealSteps
}

const SMOOTH = 'an iterative solver of a smooth objective'

/** The fit channels of `linearModel` and `negativeBinomialRegression`. */
export const GLM_FIT: ChannelTable<GlmFitChannels> = {
  'solver/objective': real('the objective after each iteration of the solver', 'lower'),
  'solver/coefficients': floats('the coefficients after each iteration', 'features'),
  'solver/intercept': real('the intercept after each iteration'),
  'solver/gradNorm': onlyWhen(SMOOTH, solverStepChannels['solver/gradNorm']),
  'solver/step': onlyWhen('an iterative solver', solverStepChannels['solver/step']),
  'solver/lr': solverStepChannels['solver/lr'],
  ...solverRecordChannels,
  ...DIAGNOSTICS,
}

/** A fit with nothing to report: one direct computation, or a search that keeps no history. */
export type NoFitChannels = Record<never, never>

/** The empty table of fit channels. */
export const NO_FIT: ChannelTable<NoFitChannels> = NO_CHANNELS

// ---------------------------------------------------------------------------------------------------------------------
// Answers.

/** The answers of a generalised linear model's query: `proba` is there only for the binomial family. */
export interface GlmAnswers {
  /** The mean response of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** Binomial family only: the probabilities of classes 0 and 1 `[queries, 2]`, what `predictProba` returns. */
  readonly proba?: Tensor
}

/** The answers of a classifier that gives labels and no probabilities. */
export interface LabelAnswers {
  /** The class of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/**
 * What lies behind a prediction of a model linear in its features. With the model's intercept (and the offset, when one
 * is given) the contributions of a row add up to its score.
 */
export interface LinearPredictChannels {
  /** The linear predictor of each query `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** Each feature times its coefficient `[queries, features]`. */
  readonly 'query/contributions': Tensor<'float64'>
}

const CONTRIBUTIONS = 'each feature times its coefficient'

/** The predict channels of a model linear in its features. */
export const LINEAR_PREDICT: ChannelTable<LinearPredictChannels> = {
  'query/score': onceChannel('the linear predictor of each query', valueTypes.float64(['queries'])),
  'query/contributions': onceChannel(CONTRIBUTIONS, valueTypes.float64(['queries', 'features'])),
}

/** {@link LinearPredictChannels} with the spread of a new target. */
export interface StdPredictChannels extends LinearPredictChannels {
  /**
   * The standard deviation of a new target at each query `[queries]`, what `predictStd` returns: the noise of a new row
   * and the uncertainty of the weights, so never below the noise. It is not the standard error of the mean alone.
   */
  readonly 'query/std': Tensor<'float64'>
}

/** The predict channels of the Bayesian regressions. */
export const STD_PREDICT: ChannelTable<StdPredictChannels> = {
  ...LINEAR_PREDICT,
  'query/std': onceChannel('the standard deviation of a new target, noise included', valueTypes.float64(['queries'])),
}

/** {@link LinearPredictChannels} of a censored regression. */
export interface CensoredPredictChannels extends LinearPredictChannels {
  /** The expected value of the censored target `[queries]`, what `predictCensored` returns. */
  readonly 'query/censored': Tensor<'float64'>
}

/** The predict channels of `tobit`. */
export const CENSORED_PREDICT: ChannelTable<CensoredPredictChannels> = {
  ...LINEAR_PREDICT,
  'query/censored': onceChannel('the expected value of the censored target', valueTypes.float64(['queries'])),
}

/** {@link LinearPredictChannels} of a Bayesian classifier: the score is the mean of the latent value. */
export interface LatentPredictChannels extends LinearPredictChannels {
  /** The posterior variance of the latent value of each query `[queries]`. */
  readonly 'query/variance': Tensor<'float64'>
}

/** The predict channels of `bayesianLogistic`. */
export const LATENT_PREDICT: ChannelTable<LatentPredictChannels> = {
  ...LINEAR_PREDICT,
  'query/variance': onceChannel('the posterior variance of the latent value', valueTypes.float64(['queries'])),
}

/** {@link LinearPredictChannels} of a mixed model: the contributions are those of the fixed effects. */
export interface MixedPredictChannels extends LinearPredictChannels {
  /** The fixed part of the prediction `[queries]`, what `predictFixed` returns. */
  readonly 'query/fixed': Tensor<'float64'>
  /** What the random effects of the row's group add `[queries]`, 0 for a group not seen in training. */
  readonly 'query/random': Tensor<'float64'>
}

/** The predict channels of `mixedModel`. */
export const MIXED_PREDICT: ChannelTable<MixedPredictChannels> = {
  'query/score': onceChannel('the prediction: fixed and random effects', valueTypes.float64(['queries'])),
  'query/contributions': onceChannel(
    'each fixed-effect feature (the group column left out) times its coefficient',
    valueTypes.float64(['queries', 'features']),
  ),
  'query/fixed': onceChannel('the intercept and the fixed effects', valueTypes.float64(['queries'])),
  'query/random': onceChannel("the random effects of the row's group", valueTypes.float64(['queries'])),
}

/** What lies behind a prediction with several outputs, one column each. */
export interface OutputsPredictChannels {
  /** The linear predictor of each query and output `[queries, outputs]`. */
  readonly 'query/score': Tensor<'float64'>
  /** Each feature times its coefficient for each output `[queries, features, outputs]`. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of the models with several outputs. */
export const OUTPUTS_PREDICT: ChannelTable<OutputsPredictChannels> = {
  'query/score': onceChannel('the linear predictor of each output', valueTypes.float64(['queries', 'outputs'])),
  'query/contributions': onceChannel(CONTRIBUTIONS, valueTypes.float64(['queries', 'features', 'outputs'])),
}

/** What lies behind a prediction of a model that may not be linear in its features. */
export interface MaybeLinearPredictChannels {
  /** The linear predictor or decision value of each query `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** Each feature times its coefficient `[queries, features]`, or `null` when this model is not linear in them. */
  readonly 'query/contributions': Tensor<'float64'> | null
}

/** The predict channels of `ransacRegressor` (null contributions for a base that is not affine) and of the perceptron. */
export const MAYBE_LINEAR_PREDICT: ChannelTable<MaybeLinearPredictChannels> = {
  'query/score': onceChannel('the linear predictor or decision value of each query', valueTypes.float64(['queries'])),
  'query/contributions': onceChannel(
    'each feature times its coefficient, null when the model is not linear in them',
    valueTypes.nullable(valueTypes.float64(['queries', 'features'])),
  ),
}

/** What lies behind a prediction of a kernel classifier. */
export interface KernelPredictChannels {
  /** The decision value of each query `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** What each training example adds to the decision value `[queries, rows]`; with the bias they add up to it. */
  readonly 'query/support': Tensor<'float64'>
}

/** The predict channels of `kernelPerceptron`. */
export const KERNEL_PREDICT: ChannelTable<KernelPredictChannels> = {
  'query/score': onceChannel('the decision value of each query', valueTypes.float64(['queries'])),
  'query/support': onceChannel(
    'what each example kept adds to the decision value',
    valueTypes.float64(['queries', 'support']),
  ),
}

/** What lies behind a prediction of a zero-inflated or hurdle count model: two linear predictors and their laws. */
export interface CountPredictChannels {
  /** The linear predictor of the count part, the log of its mean `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** Each feature times its coefficient in the count part `[queries, features]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The linear predictor of the zero part, the logit of `inflation` `[queries]`. */
  readonly 'query/zero-score': Tensor<'float64'>
  /** Each feature of the zero part times its coefficient `[queries, zeroFeatures]`. */
  readonly 'query/zero-contributions': Tensor<'float64'>
  /** The probability of the zero part `[queries]`, what `predictInflation` returns. */
  readonly 'query/inflation': Tensor<'float64'>
  /** The mean of the count part `[queries]`, what `predictCount` returns. */
  readonly 'query/count': Tensor<'float64'>
  /** The probability of a zero `[queries]`, what `predictZero` returns. */
  readonly 'query/zero': Tensor<'float64'>
}

/** The predict channels of `zeroInflated` and `hurdle`. */
export const COUNT_PREDICT: ChannelTable<CountPredictChannels> = {
  'query/score': onceChannel('the log of the mean of the count part', valueTypes.float64(['queries'])),
  'query/contributions': onceChannel(CONTRIBUTIONS, valueTypes.float64(['queries', 'features'])),
  'query/zero-score': onceChannel('the logit of the zero part', valueTypes.float64(['queries'])),
  'query/zero-contributions': onceChannel(
    'each feature of the zero part times its coefficient',
    valueTypes.float64(['queries', 'zeroFeatures']),
  ),
  'query/inflation': onceChannel('the probability of the zero part', valueTypes.float64(['queries'])),
  'query/count': onceChannel('the mean of the count part', valueTypes.float64(['queries'])),
  'query/zero': onceChannel('the probability of a zero', valueTypes.float64(['queries'])),
}

/** What lies behind a prediction over several classes. */
export interface ClassScorePredictChannels {
  /** The logit of every class for each query `[queries, classes]`. */
  readonly 'query/score': Tensor<'float64'>
  /** Each feature times its coefficient for each class `[queries, features, classes]`. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of `multinomial`. */
export const CLASS_SCORE_PREDICT: ChannelTable<ClassScorePredictChannels> = {
  'query/score': onceChannel('the logit of every class', valueTypes.float64(['queries', 'classes'])),
  'query/contributions': onceChannel(CONTRIBUTIONS, valueTypes.float64(['queries', 'features', 'classes'])),
}
