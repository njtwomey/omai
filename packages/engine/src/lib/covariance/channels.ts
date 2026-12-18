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
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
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

/** What `shrinkageAlgorithm` writes. */
export interface ShrinkageChannels {
  readonly shrinkage: RealSteps
  readonly logdet: RealSteps
  readonly covariance: TensorSteps<'float64'>
  readonly precision: TensorSteps<'float64'>
}

/**
 * The channels of `shrinkageAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { shrinkageChannels } from 'omai-engine/covariance'
 * Object.keys(shrinkageChannels) // => ['shrinkage', 'logdet', 'covariance', 'precision']
 * ```
 */
export const shrinkageChannels: ChannelTable<ShrinkageChannels> = {
  shrinkage: stepChannels.real('the shrinkage intensity pulling the covariance towards a scaled identity'),
  logdet: stepChannels.real('log-determinant of the estimated covariance matrix'),
  covariance: withRole('param', stepChannels.float64('the estimated covariance matrix', 'd', 'd')),
  precision: withRole('param', stepChannels.float64('the pseudo-inverse precision matrix', 'd', 'd')),
}

/** What `multivariateStudentTAlgorithm` writes. */
export interface StudentTSeries {
  readonly logLikelihood: RealSteps
  readonly df: RealSteps
  readonly gain: RealSteps
  readonly location: TensorSteps<'float64'>
  readonly scatter: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of `multivariateStudentTAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { studentTSeries } from 'omai-engine/covariance'
 * Object.keys(studentTSeries) // => ['logLikelihood', 'df', 'gain', 'location', 'scatter', 'weights']
 * ```
 */
export const studentTSeries: ChannelTable<StudentTSeries> = {
  logLikelihood: stepChannels.real('the log likelihood of the data', 'higher', 'objective'),
  df: stepChannels.real('the degrees of freedom'),
  gain: stepChannels.real('what the step gained in log likelihood per observation', 'lower', 'change'),
  location: withRole('param', stepChannels.float64('the location', 'p')),
  scatter: withRole('param', stepChannels.float64('the scatter matrix', 'p', 'p')),
  weights: withRole('state', stepChannels.float64('the weight of each observation', 'n')),
}

/** What `graphicalLassoAlgorithm` writes. */
export interface GraphicalLassoChannels {
  readonly gap: RealSteps
  readonly objective: RealSteps
  readonly edges: RealSteps
  readonly precision: TensorSteps<'float64'>
  readonly covariance: TensorSteps<'float64'>
}

/**
 * The channels of `graphicalLassoAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { graphicalLassoChannels } from 'omai-engine/covariance'
 * Object.keys(graphicalLassoChannels) // => ['gap', 'objective', 'edges', 'precision', 'covariance']
 * ```
 */
export const graphicalLassoChannels: ChannelTable<GraphicalLassoChannels> = {
  gap: stepChannels.real('the primal-dual gap', 'lower', 'gap'),
  objective: stepChannels.real('the L1-penalised negative log-likelihood objective', 'lower', 'objective'),
  edges: stepChannels.real('the number of active off-diagonal edges in the precision matrix'),
  precision: withRole('param', stepChannels.float64('the sparse precision matrix', 'p', 'p')),
  covariance: withRole('state', stepChannels.float64('the estimated covariance matrix', 'p', 'p')),
}

/** What `graphicalLassoSelectionAlgorithm` writes. */
export interface GraphicalLassoSelectionChannels {
  readonly alpha: RealSteps
  readonly criterion: RealSteps
  readonly edges: RealSteps
  readonly gap: RealSteps
  readonly precision: TensorSteps<'float64'>
}

/**
 * The channels of `graphicalLassoSelectionAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { graphicalLassoSelectionChannels } from 'omai-engine/covariance'
 * Object.keys(graphicalLassoSelectionChannels) // => ['alpha', 'criterion', 'edges', 'gap', 'precision']
 * ```
 */
export const graphicalLassoSelectionChannels: ChannelTable<GraphicalLassoSelectionChannels> = {
  alpha: stepChannels.real('the penalty being evaluated'),
  criterion: stepChannels.real(
    "the rule's criterion at the penalty: held-out log-likelihood (cv), EBIC or instability (lower is better)",
  ),
  edges: stepChannels.real('the number of edges of the full-data fit at the penalty'),
  gap: stepChannels.real('the duality gap of the full-data fit', 'lower', 'gap'),
  precision: withRole('param', stepChannels.float64('the full-data precision at the penalty', 'p', 'p')),
}

/** What `selectCovarianceAlgorithm` writes. */
export interface SelectCovarianceChannels {
  readonly score: RealSteps
  readonly best: RealSteps
  readonly covariance: TensorSteps<'float64'>
}

/**
 * The channels of `selectCovarianceAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { selectCovarianceChannels } from 'omai-engine/covariance'
 * Object.keys(selectCovarianceChannels) // => ['score', 'best', 'covariance']
 * ```
 */
export const selectCovarianceChannels: ChannelTable<SelectCovarianceChannels> = {
  score: stepChannels.real('the mean held-out log likelihood of the candidate scored in this step', 'higher'),
  best: stepChannels.real('the best mean held-out log likelihood so far', 'higher'),
  covariance: withRole('param', stepChannels.float64('the selected covariance, refitted on all the data', 'd', 'd')),
}

/** What `poetAlgorithm` writes. */
export interface PoetChannels {
  readonly factors: CountSteps
  readonly threshold: RealSteps
  readonly logdet: RealSteps
  readonly covariance: TensorSteps<'float64'>
}

/**
 * The channels of `poetAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { poetChannels } from 'omai-engine/covariance'
 * Object.keys(poetChannels) // => ['factors', 'threshold', 'logdet', 'covariance']
 * ```
 */
export const poetChannels: ChannelTable<PoetChannels> = {
  factors: stepChannels.integer('the number of principal components kept as factors'),
  threshold: stepChannels.real('the correlation-scale threshold of the residual covariance'),
  logdet: stepChannels.real('log-determinant of the estimated covariance matrix'),
  covariance: withRole('param', stepChannels.float64('the POET covariance matrix', 'd', 'd')),
}

/** What `nonlinearShrinkageAlgorithm` writes. */
export interface NonlinearShrinkageChannels {
  readonly logdet: RealSteps
  readonly conditionBefore: RealSteps
  readonly conditionAfter: RealSteps
  readonly bandwidth: RealSteps
  readonly covariance: TensorSteps<'float64'>
  readonly precision: TensorSteps<'float64'>
  readonly sampleEigenvalues: TensorSteps<'float64'>
  readonly shrunkEigenvalues: TensorSteps<'float64'>
}

/**
 * The channels of `nonlinearShrinkageAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { nonlinearShrinkageChannels } from 'omai-engine/covariance'
 * Object.keys(nonlinearShrinkageChannels).length // => 8
 * ```
 */
export const nonlinearShrinkageChannels: ChannelTable<NonlinearShrinkageChannels> = {
  logdet: stepChannels.real('log-determinant of the estimated covariance matrix'),
  conditionBefore: stepChannels.real('condition number of the sample covariance'),
  conditionAfter: stepChannels.real('condition number of the shrunk covariance', 'lower'),
  bandwidth: stepChannels.real('the smoothing bandwidth of the kernel'),
  covariance: withRole('param', stepChannels.float64('the shrunk covariance matrix', 'p', 'p')),
  precision: withRole('param', stepChannels.float64('the pseudo-inverse precision matrix', 'p', 'p')),
  sampleEigenvalues: withRole('state', stepChannels.float64('the sample eigenvalues, descending', 'p')),
  shrunkEigenvalues: withRole('state', stepChannels.float64('the shrunk eigenvalues, descending', 'p')),
}

/** What `spectralCleaningAlgorithm` writes. */
export interface SpectralCleaningChannels {
  readonly nSignal: CountSteps
  readonly edge: RealSteps
  readonly variance: RealSteps
  readonly conditionBefore: RealSteps
  readonly conditionAfter: RealSteps
  readonly correlation: TensorSteps<'float64'>
  readonly eigenvalues: TensorSteps<'float64'>
}

/**
 * The channels of `spectralCleaningAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { spectralCleaningChannels } from 'omai-engine/covariance'
 * Object.keys(spectralCleaningChannels).length // => 7
 * ```
 */
export const spectralCleaningChannels: ChannelTable<SpectralCleaningChannels> = {
  nSignal: stepChannels.integer('the number of sample eigenvalues above the Marchenko-Pastur edge'),
  edge: stepChannels.real('the upper edge of the Marchenko-Pastur bulk'),
  variance: stepChannels.real('the noise variance of the bulk'),
  conditionBefore: stepChannels.real('condition number of the sample correlation matrix'),
  conditionAfter: stepChannels.real('condition number of the cleaned correlation matrix', 'lower'),
  correlation: withRole('param', stepChannels.float64('the cleaned correlation matrix', 'd', 'd')),
  eigenvalues: withRole('state', stepChannels.float64('the sample eigenvalues, descending', 'd')),
}

/** What `cStepAlgorithm` and `fastMcdAlgorithm` write. */
export interface CStepChannels {
  readonly logdet: RealSteps
  readonly determinant: RealSteps
  readonly change: RealSteps
  readonly subset: TensorSteps<'int32'>
}

/**
 * The channels of `cStepAlgorithm` and `fastMcdAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { cStepChannels } from 'omai-engine/covariance'
 * Object.keys(cStepChannels) // => ['logdet', 'determinant', 'change', 'subset']
 * ```
 */
export const cStepChannels: ChannelTable<CStepChannels> = {
  logdet: stepChannels.real('log-determinant of the current h-subset covariance', 'lower', 'objective'),
  determinant: stepChannels.real('determinant of the current h-subset covariance', 'lower'),
  change: stepChannels.real('the fall of the log-determinant in the step', undefined, 'change'),
  subset: withRole('state', stepChannels.int32('row indices in the current h-subset', 'h')),
}

/** What a fit of the empirical and shrunk estimators can report. */
export interface ShrinkageFitChannels extends PrefixedChannels<'solver', ShrinkageChannels> {}

/** The fit channels of `covarianceEstimator` and `targetShrinkageEstimator`. */
export const SHRINKAGE_FIT: ChannelTable<ShrinkageFitChannels> = {
  ...prefixChannels('solver', shrinkageChannels),
}

/** What a fit of the multivariate Student t can report, iteration by iteration. */
export interface StudentTFitChannels extends PrefixedChannels<'solver', StudentTSeries> {}

/** The fit channels of `multivariateStudentTEstimator`. */
export const STUDENT_T_FIT: ChannelTable<StudentTFitChannels> = {
  ...prefixChannels('solver', studentTSeries),
}

/** What a fit by the graphical lasso can report. */
export interface GraphicalLassoFitChannels extends PrefixedChannels<'solver', GraphicalLassoChannels> {}

/** The fit channels of `graphicalLassoEstimator`. */
export const GRAPHICAL_LASSO_FIT: ChannelTable<GraphicalLassoFitChannels> = {
  ...prefixChannels('solver', graphicalLassoChannels),
}

/** What a fit that chooses the graphical-lasso penalty can report, penalty by penalty. */
export interface PenaltySelectionFitChannels extends PrefixedChannels<'solver', GraphicalLassoSelectionChannels> {}

/** The fit channels of `graphicalLassoSelectionEstimator`. */
export const PENALTY_SELECTION_FIT: ChannelTable<PenaltySelectionFitChannels> = {
  ...prefixChannels('solver', graphicalLassoSelectionChannels),
}

/** What the choice of a covariance estimator can report, candidate by candidate. */
export interface CovarianceSelectionFitChannels extends PrefixedChannels<'solver', SelectCovarianceChannels> {}

/** The fit channels of `covarianceSelectionEstimator`. */
export const COVARIANCE_SELECTION_FIT: ChannelTable<CovarianceSelectionFitChannels> = {
  ...prefixChannels('solver', selectCovarianceChannels),
}

/** What a POET fit can report. */
export interface PoetFitChannels extends PrefixedChannels<'solver', PoetChannels> {}

/** The fit channels of `poetEstimator`. */
export const POET_FIT: ChannelTable<PoetFitChannels> = {
  ...prefixChannels('solver', poetChannels),
}

/** What a nonlinear shrinkage fit can report. */
export interface NonlinearShrinkageFitChannels extends PrefixedChannels<'solver', NonlinearShrinkageChannels> {}

/** The fit channels of `nonlinearShrinkageEstimator`. */
export const NONLINEAR_SHRINKAGE_FIT: ChannelTable<NonlinearShrinkageFitChannels> = {
  ...prefixChannels('solver', nonlinearShrinkageChannels),
}

/** What a spectral cleaning fit can report. */
export interface SpectralCleaningFitChannels extends PrefixedChannels<'solver', SpectralCleaningChannels> {}

/** The fit channels of `spectralCleaningEstimator`. */
export const SPECTRAL_CLEANING_FIT: ChannelTable<SpectralCleaningFitChannels> = {
  ...prefixChannels('solver', spectralCleaningChannels),
}

/** What a fit by concentration steps (FastMCD) can report. */
export interface McdFitChannels extends PrefixedChannels<'solver', CStepChannels> {}

/** The fit channels of `minCovDet`. */
export const MCD_FIT: ChannelTable<McdFitChannels> = {
  ...prefixChannels('solver', cStepChannels),
}

/** The fit channels of `ellipticEnvelope`, whose other covariance methods have no subset. */
export const ENVELOPE_FIT: ChannelTable<McdFitChannels> = {
  ...MCD_FIT,
  'solver/change': onlyWhen('the minimum covariance determinant', MCD_FIT['solver/change']),
  'solver/subset': onlyWhen('the minimum covariance determinant', MCD_FIT['solver/subset']),
}

/** What a robust scatter by fixed-point iteration writes. */
export interface ScatterChannels {
  /** The largest change of the scatter, relative to its largest entry. */
  readonly change: RealSteps
  /** The scatter at every iteration (for Tyler's, at trace equal to the number of features). */
  readonly scatter: TensorSteps
  /** The weight of each row under that scatter: what the next iteration gives it. */
  readonly weights: TensorSteps
}

/**
 * The channels of the fixed-point iteration of `tylerScatter` and `mEstimatorScatter`; its schema is derived from
 * them (the weights are logged, not observed).
 *
 * @example
 * ```ts
 * import { scatterChannels } from 'omai-engine/covariance'
 * Object.keys(scatterChannels) // => ['change', 'scatter', 'weights']
 * ```
 */
export const scatterChannels: ChannelTable<ScatterChannels> = {
  change: real('the largest change of the scatter, relative to its largest entry', 'lower', 'change'),
  scatter: withRole('param', float64('the scatter matrix', 'features', 'features')),
  weights: float64('the weight of each row under that scatter (0 for a row at the location)', 'rows'),
}

/** What a fit of a robust scatter by fixed-point iteration can report: its channels under `solver/`. */
export interface ScatterFitChannels extends PrefixedChannels<'solver', ScatterChannels> {}

/** The fit channels of `tylerScatterEstimator` and `mEstimatorScatterEstimator`. */
export const SCATTER_FIT: ChannelTable<ScatterFitChannels> = prefixChannels('solver', scatterChannels)
