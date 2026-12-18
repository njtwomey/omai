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

import { type SolverStepChannels, solverStepChannels } from '../optim/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const { integer, real, float64: floats } = stepChannels

/** What the Cox model's own iteration writes, beside what its smooth solver writes. */
export interface CoxSolverChannels {
  readonly objective: RealSteps
  readonly logLikelihood: RealSteps
  readonly coefficients: TensorSteps
  readonly score: TensorSteps
}

/**
 * The channels of the Cox model's iteration; its schema is derived from them.
 *
 * @example
 * ```ts
 * import { coxSolverChannels } from 'omai-engine/survival'
 * Object.keys(coxSolverChannels) // => ['objective', 'logLikelihood', 'coefficients', 'score']
 * ```
 */
export const coxSolverChannels: ChannelTable<CoxSolverChannels> = {
  objective: real('the negative partial log-likelihood per row, plus the ridge penalty', 'lower', 'objective'),
  logLikelihood: real('the partial log-likelihood', 'higher'),
  coefficients: withRole('param', floats('the coefficients (log hazard ratios)', 'features')),
  score: withRole(
    'grad',
    floats('the gradient of the partial log-likelihood: observed less expected covariates', 'features'),
  ),
}

/** What the Cox model computes from the coefficients, only when asked. */
export interface CoxDerivedChannels {
  readonly 'solver/riskMeans': TensorSteps
  readonly 'solver/baseline': TensorSteps
  readonly 'solver/martingale': TensorSteps
}

/** What a fit of the Cox model can report, one value per step of the solver. */
export interface CoxFitChannels
  extends PrefixedChannels<'solver', CoxSolverChannels>,
    SolverStepChannels,
    CoxDerivedChannels {}

const {
  'solver/objective': objective,
  'solver/logLikelihood': logLikelihood,
  ...tensors
} = prefixChannels('solver', coxSolverChannels)

/** The fit channels of `coxRegression`: its iteration's, its solver's, and what is derived from the coefficients. */
export const COX_FIT: ChannelTable<CoxFitChannels> = {
  'solver/objective': objective,
  'solver/logLikelihood': logLikelihood,
  ...solverStepChannels,
  ...tensors,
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
