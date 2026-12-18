/**
 * What the survival estimators can report. For `coxRegression`: at every step of the solver the partial likelihood, the
 * coefficients, the score, the risk-set means each failure is compared with, the baseline hazard and the martingale
 * residuals; for a query, the linear predictor and what each covariate contributes. For the random survival forest:
 * while fitting, the size of each tree as it is grown; for a query, the leaf each row reaches in each tree and each
 * tree's mortality, whose mean is the forest's. The interfaces give the type each channel is read as, and the tables
 * beside them are what the estimators declare.
 *
 * @index structure The typed channels of the survival estimators.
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

const { integer, real, float64: floats } = stepChannels

/** What a fit of the Cox model can report, one value per step of the solver. */
export interface CoxFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/logLikelihood': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/step': RealSteps
  readonly 'solver/lr': RealSteps
  readonly 'solver/coefficients': TensorSteps
  readonly 'solver/score': TensorSteps
  readonly 'solver/riskMeans': TensorSteps
  readonly 'solver/baseline': TensorSteps
  readonly 'solver/martingale': TensorSteps
}

/** The fit channels of `coxRegression`. */
export const COX_FIT: ChannelTable<CoxFitChannels> = {
  'solver/objective': real('the negative partial log-likelihood per row, plus the ridge penalty', 'lower'),
  'solver/logLikelihood': real('the partial log-likelihood', 'higher'),
  'solver/gradNorm': real('the Euclidean norm of the gradient of the objective', 'lower'),
  'solver/step': real('the length of the last step'),
  'solver/lr': onlyWhen('the gradient solver', real('the learning rate of the last step')),
  'solver/coefficients': floats('the coefficients (log hazard ratios)', 'features'),
  'solver/score': floats('the gradient of the partial log-likelihood: observed less expected covariates', 'features'),
  'solver/riskMeans': floats(
    'the mean covariates of each risk set weighted by the risk scores, per distinct event time',
    'events',
    'features',
  ),
  'solver/baseline': floats("Breslow's baseline cumulative hazard at each distinct event time", 'events'),
  'solver/martingale': floats('the martingale residual of each row: events less the expected number', 'rows'),
}

/** What lies behind a prediction of the Cox model. */
export interface CoxPredictChannels {
  /** The linear predictor of each query `[queries]`, the log hazard ratio against covariates of zero. */
  readonly 'query/score': Tensor<'float64'>
  /** What each covariate adds to it `[queries, features]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The hazard ratio of each query against covariates of zero `[queries]`. */
  readonly 'query/hazardRatio': Tensor<'float64'>
}

/** The predict channels of `coxRegression`. */
export const COX_PREDICT: ChannelTable<CoxPredictChannels> = {
  'query/score': onceChannel('the linear predictor of each query', valueTypes.float64(['queries'])),
  'query/contributions': onceChannel(
    'what each covariate adds to the linear predictor',
    valueTypes.float64(['queries', 'features']),
  ),
  'query/hazardRatio': onceChannel('the hazard ratio of each query', valueTypes.float64(['queries'])),
}

/** What a fit of the forest can report, one value per tree. */
export interface SurvivalForestFitChannels {
  readonly 'forest/trees': CountSteps
  readonly 'forest/leaves': CountSteps
}

/** The fit channels of `randomSurvivalForest`. */
export const SURVIVAL_FOREST_FIT: ChannelTable<SurvivalForestFitChannels> = {
  'forest/trees': integer('trees so far'),
  'forest/leaves': integer('leaves of the tree just grown'),
}

/** What lies behind a prediction of the forest. */
export interface SurvivalForestPredictChannels {
  /** Node id of the leaf each query reaches in each tree `[queries, members]`. */
  readonly 'query/leaves': Tensor<'int32'>
  /** The mortality each tree gives each query `[queries, members]`; their mean over the trees is the forest's. */
  readonly 'query/members': Tensor<'float64'>
}

/** The predict channels of `randomSurvivalForest`. */
export const SURVIVAL_FOREST_PREDICT: ChannelTable<SurvivalForestPredictChannels> = {
  'query/leaves': onceChannel('the leaf each query reaches in each tree', valueTypes.int32(['queries', 'members'])),
  'query/members': onceChannel('each tree’s mortality of each query', valueTypes.float64(['queries', 'members'])),
}
