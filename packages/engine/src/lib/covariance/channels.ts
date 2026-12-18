/**
 * What the covariance estimators can report: while fitting, what each method records at every step (the typed form of its
 * algorithm's metrics and tensors); for a query, the centred row and what each feature adds to its squared Mahalanobis
 * distance. The interfaces give the type each channel is read as, and the tables beside them are what the estimators
 * declare.
 *
 * @index structure The typed channels of the covariance estimators.
 */

import type { Json } from '../base/index.ts'
import type { ObservableEstimator, OutlierAnswers, Verbs } from '../learn/index.ts'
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

const { real, integer, float64, int32 } = stepChannels

/** The answers of a covariance estimator's query. */
export interface MahalanobisAnswers {
  /** The squared Mahalanobis distance of each query `[queries]`, what `mahalanobis` returns. */
  readonly mahalanobis: Tensor
}

/** The answers of the elliptic envelope's query: an outlier detector's, and the distances behind its scores. */
export type EnvelopeAnswers = OutlierAnswers & MahalanobisAnswers

/** A covariance estimator on the observable base: `F` its fit channels. */
export type CovarianceModel<H extends object, S, P extends Json, V extends Verbs, F> = ObservableEstimator<
  H,
  S,
  P,
  V,
  never,
  MahalanobisAnswers,
  F,
  MahalanobisPredictChannels
>

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/** What lies behind a squared Mahalanobis distance. */
export interface MahalanobisPredictChannels {
  /** Each query less the fitted location `[queries, features]`. */
  readonly 'query/centred': Tensor<'float64'>
  /** Each feature's part of the squared distance `[queries, features]`; a row's parts add up to the distance. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of every covariance estimator. */
export const MAHALANOBIS_PREDICT: ChannelTable<MahalanobisPredictChannels> = {
  'query/centred': onceChannel('each query less the fitted location', valueTypes.float64(['queries', 'features'])),
  'query/contributions': onceChannel(
    'the part of the squared Mahalanobis distance each feature accounts for',
    valueTypes.float64(['queries', 'features']),
  ),
}

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

const covariance = float64('the estimated covariance matrix', 'features', 'features')
const precision = float64('the precision matrix', 'features', 'features')
const logdet = real('log-determinant of the estimated covariance matrix')

/** What a fit of the empirical and shrunk estimators can report. */
export interface ShrinkageFitChannels {
  readonly 'solver/shrinkage': RealSteps
  readonly 'solver/logdet': RealSteps
  readonly 'solver/covariance': TensorSteps
  readonly 'solver/precision': TensorSteps
}

/** The fit channels of `covarianceEstimator` and `targetShrinkageEstimator`. */
export const SHRINKAGE_FIT: ChannelTable<ShrinkageFitChannels> = {
  'solver/shrinkage': real('the shrinkage intensity'),
  'solver/logdet': logdet,
  'solver/covariance': covariance,
  'solver/precision': precision,
}

/** What a fit of the multivariate Student t can report, iteration by iteration. */
export interface StudentTFitChannels {
  readonly 'solver/logLikelihood': RealSteps
  readonly 'solver/df': RealSteps
  readonly 'solver/gain': RealSteps
  readonly 'solver/location': TensorSteps
  readonly 'solver/scatter': TensorSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `multivariateStudentTEstimator`. */
export const STUDENT_T_FIT: ChannelTable<StudentTFitChannels> = {
  'solver/logLikelihood': real('the log likelihood of the data', 'higher'),
  'solver/df': real('the degrees of freedom'),
  'solver/gain': real('what the step gained in log likelihood per observation', 'lower'),
  'solver/location': float64('the location', 'features'),
  'solver/scatter': float64('the scatter matrix', 'features', 'features'),
  'solver/weights': float64('the weight of each observation', 'points'),
}

/** What a fit by the graphical lasso can report. */
export interface GraphicalLassoFitChannels {
  readonly 'solver/gap': RealSteps
  readonly 'solver/objective': RealSteps
  readonly 'solver/edges': CountSteps
  readonly 'solver/precision': TensorSteps
  readonly 'solver/covariance': TensorSteps
}

/** The fit channels of `graphicalLassoEstimator`. */
export const GRAPHICAL_LASSO_FIT: ChannelTable<GraphicalLassoFitChannels> = {
  'solver/gap': real('the primal-dual gap', 'lower'),
  'solver/objective': real('the L1-penalised negative log likelihood', 'lower'),
  'solver/edges': integer('the edges of the precision matrix'),
  'solver/precision': precision,
  'solver/covariance': covariance,
}

/** What a fit that chooses the graphical-lasso penalty can report, penalty by penalty. */
export interface PenaltySelectionFitChannels {
  readonly 'solver/alpha': RealSteps
  readonly 'solver/criterion': RealSteps
  readonly 'solver/edges': CountSteps
  readonly 'solver/gap': RealSteps
  readonly 'solver/precision': TensorSteps
}

/** The fit channels of `graphicalLassoSelectionEstimator`. */
export const PENALTY_SELECTION_FIT: ChannelTable<PenaltySelectionFitChannels> = {
  'solver/alpha': real('the penalty being evaluated'),
  'solver/criterion': real('the rule’s criterion at the penalty'),
  'solver/edges': integer('the edges of the full-data fit at the penalty'),
  'solver/gap': real('the duality gap of the full-data fit', 'lower'),
  'solver/precision': float64('the full-data precision at the penalty', 'features', 'features'),
}

/** What the choice of a covariance estimator can report, candidate by candidate. */
export interface CovarianceSelectionFitChannels {
  readonly 'solver/score': RealSteps
  readonly 'solver/best': RealSteps
  readonly 'solver/covariance': TensorSteps
}

/** The fit channels of `covarianceSelectionEstimator`. */
export const COVARIANCE_SELECTION_FIT: ChannelTable<CovarianceSelectionFitChannels> = {
  'solver/score': real('the mean held-out log likelihood of the candidate scored in this step', 'higher'),
  'solver/best': real('the best mean held-out log likelihood so far', 'higher'),
  'solver/covariance': float64('the selected covariance, refitted on all the data', 'features', 'features'),
}

/** What a POET fit can report. */
export interface PoetFitChannels {
  readonly 'solver/factors': CountSteps
  readonly 'solver/threshold': RealSteps
  readonly 'solver/logdet': RealSteps
  readonly 'solver/covariance': TensorSteps
}

/** The fit channels of `poetEstimator`. */
export const POET_FIT: ChannelTable<PoetFitChannels> = {
  'solver/factors': integer('the principal components kept as factors'),
  'solver/threshold': real('the correlation-scale threshold of the residual covariance'),
  'solver/logdet': logdet,
  'solver/covariance': covariance,
}

/** What a nonlinear shrinkage fit can report. */
export interface NonlinearShrinkageFitChannels {
  readonly 'solver/bandwidth': RealSteps
  readonly 'solver/logdet': RealSteps
  readonly 'solver/conditionBefore': RealSteps
  readonly 'solver/conditionAfter': RealSteps
  readonly 'solver/covariance': TensorSteps
  readonly 'solver/precision': TensorSteps
  readonly 'solver/sampleEigenvalues': TensorSteps
  readonly 'solver/shrunkEigenvalues': TensorSteps
}

/** The fit channels of `nonlinearShrinkageEstimator`. */
export const NONLINEAR_SHRINKAGE_FIT: ChannelTable<NonlinearShrinkageFitChannels> = {
  'solver/bandwidth': real('the smoothing bandwidth of the kernel'),
  'solver/logdet': logdet,
  'solver/conditionBefore': real('condition number of the sample covariance'),
  'solver/conditionAfter': real('condition number of the shrunk covariance', 'lower'),
  'solver/covariance': covariance,
  'solver/precision': precision,
  'solver/sampleEigenvalues': float64('the sample eigenvalues, descending', 'features'),
  'solver/shrunkEigenvalues': float64('the shrunk eigenvalues, descending', 'features'),
}

/** What a spectral cleaning fit can report. */
export interface SpectralCleaningFitChannels {
  readonly 'solver/nSignal': CountSteps
  readonly 'solver/edge': RealSteps
  readonly 'solver/variance': RealSteps
  readonly 'solver/conditionBefore': RealSteps
  readonly 'solver/conditionAfter': RealSteps
  readonly 'solver/correlation': TensorSteps
  readonly 'solver/eigenvalues': TensorSteps
}

/** The fit channels of `spectralCleaningEstimator`. */
export const SPECTRAL_CLEANING_FIT: ChannelTable<SpectralCleaningFitChannels> = {
  'solver/nSignal': integer('the sample eigenvalues above the Marchenko-Pastur edge'),
  'solver/edge': real('the upper edge of the Marchenko-Pastur bulk'),
  'solver/variance': real('the noise variance of the bulk'),
  'solver/conditionBefore': real('condition number of the sample correlation matrix'),
  'solver/conditionAfter': real('condition number of the cleaned correlation matrix', 'lower'),
  'solver/correlation': float64('the cleaned correlation matrix', 'features', 'features'),
  'solver/eigenvalues': float64('the sample eigenvalues, descending', 'features'),
}

/** What a fit by concentration steps (FastMCD) can report. */
export interface McdFitChannels {
  readonly 'solver/determinant': RealSteps
  readonly 'solver/logdet': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/subset': TensorSteps<'int32'>
}

/** The fit channels of `minCovDet`. */
export const MCD_FIT: ChannelTable<McdFitChannels> = {
  'solver/determinant': real('determinant of the estimated covariance'),
  'solver/logdet': logdet,
  'solver/change': real('the fall of the log-determinant in the step'),
  'solver/subset': int32('the rows of the support the covariance is computed from', 'support'),
}

/** The fit channels of `ellipticEnvelope`, whose other covariance methods have no subset. */
export const ENVELOPE_FIT: ChannelTable<McdFitChannels> = {
  ...MCD_FIT,
  'solver/change': onlyWhen('the minimum covariance determinant', MCD_FIT['solver/change']),
  'solver/subset': onlyWhen('the minimum covariance determinant', MCD_FIT['solver/subset']),
}

/** What a fit of a robust scatter by fixed-point iteration can report. */
export interface ScatterFitChannels {
  /** The largest change of the scatter, relative to its largest entry. */
  readonly 'solver/change': RealSteps
  /** The scatter at every iteration (for Tyler's, at trace equal to the number of features). */
  readonly 'solver/scatter': TensorSteps
  /** The weight of each row under that scatter: what the next iteration gives it. */
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `tylerScatterEstimator` and `mEstimatorScatterEstimator`. */
export const SCATTER_FIT: ChannelTable<ScatterFitChannels> = {
  'solver/change': real('the largest change of the scatter, relative to its largest entry', 'lower'),
  'solver/scatter': float64('the scatter matrix at the iteration', 'features', 'features'),
  'solver/weights': float64('the weight of each row under that scatter (0 for a row at the location)', 'rows'),
}
