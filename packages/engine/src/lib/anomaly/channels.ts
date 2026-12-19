/**
 * What the outlier detectors can report: while fitting, what each records at every step; for a query, what lies behind
 * its anomaly score (the path lengths in the trees, the neighbourhood and its densities, the tail probabilities of each
 * feature, the projection onto the principal axes). The interfaces give the type each channel is read as, and the tables
 * beside them are what the estimators declare.
 *
 * @index structure The typed channels of the outlier detectors.
 */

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

const { real, integer, float64 } = stepChannels

const perQuery = (description: string) => onceChannel(description, valueTypes.float64(['queries']))
const perFeature = (description: string) => onceChannel(description, valueTypes.float64(['queries', 'features']))

// ---------------------------------------------------------------------------------------------------------------------
// The kernel density detector.

/** What lies behind a score of `kernelDensityDetector`. */
export interface DensityDetectorPredictChannels {
  /** The log density of each query `[queries]`; the score is its negative. */
  readonly 'query/logDensity': Tensor<'float64'>
  /** The share of each query's density that each training row's kernel gives `[queries, rows]`. */
  readonly 'query/shares': Tensor<'float64'>
}

/** The predict channels of `kernelDensityDetector`. */
export const DENSITY_DETECTOR_PREDICT: ChannelTable<DensityDetectorPredictChannels> = {
  'query/logDensity': perQuery('the log density of each query'),
  'query/shares': onceChannel(
    'the share of the density of each query given by the kernel of each training row',
    valueTypes.float64(['queries', 'rows']),
  ),
}

// ---------------------------------------------------------------------------------------------------------------------
// Isolation forests.

/** What `isolationForestAlgorithm` and `extendedIsolationForestAlgorithm` write. */
export interface ForestChannels {
  readonly trees: CountSteps
  readonly scoreChange: RealSteps
  readonly scores: TensorSteps<'float64'>
  readonly meanPaths: TensorSteps<'float64'>
}

/**
 * The channels of `isolationForestAlgorithm` and `extendedIsolationForestAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { forestChannels } from 'omai-engine/anomaly'
 * Object.keys(forestChannels) // => ['trees', 'scoreChange', 'scores', 'meanPaths']
 * ```
 */
export const forestChannels: ChannelTable<ForestChannels> = {
  trees: stepChannels.integer('the number of isolation trees grown so far'),
  scoreChange: stepChannels.real('mean absolute change in anomaly scores this step', 'lower'),
  scores: withRole('state', stepChannels.float64('anomaly score of each training row', 'n')),
  meanPaths: withRole('state', stepChannels.float64('mean path length of each training row', 'n')),
}

/** What a fit of an isolation forest can report, tree by tree. */
export interface IsolationFitChannels extends PrefixedChannels<'solver', ForestChannels> {
  readonly 'forest/trees': CountSteps
  readonly 'forest/scoreChange': RealSteps
}

/** The fit channels of the isolation forests. */
export const ISOLATION_FIT: ChannelTable<IsolationFitChannels> = {
  'forest/trees': integer('the isolation trees grown so far'),
  'forest/scoreChange': real('the mean absolute change in the anomaly scores', 'lower'),
  ...prefixChannels('solver', forestChannels),
}

/** What lies behind a score of an isolation forest. */
export interface IsolationPredictChannels {
  /** The path length of each query in each tree `[queries, trees]`. */
  readonly 'query/paths': Tensor<'float64'>
  /** The path length averaged over the trees `[queries]`; the score is `2^(-meanPath / c)`. */
  readonly 'query/meanPath': Tensor<'float64'>
}

/** The predict channels of the isolation forests. */
export const ISOLATION_PREDICT: ChannelTable<IsolationPredictChannels> = {
  'query/paths': onceChannel('the path length of each query in each tree', valueTypes.float64(['queries', 'trees'])),
  'query/meanPath': perQuery('the path length of each query averaged over the trees'),
}

// ---------------------------------------------------------------------------------------------------------------------
// Neighbour detectors.

/** What `lofAlgorithm` writes. */
export interface LofChannels {
  readonly stage: CountSteps
  readonly maxFactor: RealSteps
  readonly kDistance: TensorSteps<'float64'>
  readonly lrd: TensorSteps<'float64'>
  readonly lof: TensorSteps<'float64'>
}

/**
 * The channels of `lofAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lofChannels } from 'omai-engine/anomaly'
 * Object.keys(lofChannels) // => ['stage', 'maxFactor', 'kDistance', 'lrd', 'lof']
 * ```
 */
export const lofChannels: ChannelTable<LofChannels> = {
  stage: stepChannels.integer('the stage reached: 1 neighbourhoods, 2 densities, 3 factors', undefined, 'progress'),
  maxFactor: stepChannels.real('the largest local outlier factor'),
  kDistance: withRole('state', stepChannels.float64('distance to the k-th neighbour of each row', 'n')),
  lrd: withRole('state', stepChannels.float64('local reachability density of each row', 'n')),
  lof: withRole('state', stepChannels.float64('local outlier factor of each row', 'n')),
}

/** What `cofAlgorithm` writes. */
export interface CofChannels {
  readonly stage: CountSteps
  readonly maxFactor: RealSteps
  readonly acDist: TensorSteps<'float64'>
  readonly cof: TensorSteps<'float64'>
}

/**
 * The channels of `cofAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { cofChannels } from 'omai-engine/anomaly'
 * Object.keys(cofChannels) // => ['stage', 'maxFactor', 'acDist', 'cof']
 * ```
 */
export const cofChannels: ChannelTable<CofChannels> = {
  stage: stepChannels.integer(
    'the stage reached: 1 neighbourhoods, 2 chaining distances, 3 factors',
    undefined,
    'progress',
  ),
  maxFactor: stepChannels.real('the largest connectivity-based outlier factor'),
  acDist: withRole('state', stepChannels.float64('average chaining distance of each row', 'n')),
  cof: withRole('state', stepChannels.float64('connectivity-based outlier factor of each row', 'n')),
}

/** What `knnAlgorithm` writes. */
export interface KnnChannels {
  readonly stage: CountSteps
  readonly maxScore: RealSteps
  readonly scores: TensorSteps<'float64'>
}

/**
 * The channels of `knnAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { knnChannels } from 'omai-engine/anomaly'
 * Object.keys(knnChannels) // => ['stage', 'maxScore', 'scores']
 * ```
 */
export const knnChannels: ChannelTable<KnnChannels> = {
  stage: stepChannels.integer('the stage reached: 1 neighbourhoods, 2 scores', undefined, 'progress'),
  maxScore: stepChannels.real('the largest neighbour-distance score'),
  scores: withRole('state', stepChannels.float64('neighbour-distance score of each row', 'n')),
}

/** What a fit of the local outlier factor can report. */
export interface LofFitChannels extends PrefixedChannels<'solver', LofChannels> {}

/** The fit channels of `localOutlierFactor`. */
export const LOF_FIT: ChannelTable<LofFitChannels> = {
  ...prefixChannels('solver', lofChannels),
}

/** What a fit of the connectivity-based outlier factor can report. */
export interface CofFitChannels extends PrefixedChannels<'solver', CofChannels> {}

/** The fit channels of `connectivityOutlierFactor`. */
export const COF_FIT: ChannelTable<CofFitChannels> = {
  ...prefixChannels('solver', cofChannels),
}

/** What a fit of the neighbour-distance detector can report. */
export interface KnnDetectorFitChannels extends PrefixedChannels<'solver', KnnChannels> {}

/** The fit channels of `knnDetector`. */
export const KNN_DETECTOR_FIT: ChannelTable<KnnDetectorFitChannels> = {
  ...prefixChannels('solver', knnChannels),
}

/** The neighbourhood behind a neighbour detector's score. */
export interface NeighbourPredictChannels {
  /** The nearest training rows of each query `[queries, neighbours]`, nearest first. */
  readonly 'query/neighbours': Tensor<'int32'>
  /** Their distances `[queries, neighbours]`. */
  readonly 'query/distances': Tensor<'float64'>
}

/** The predict channels of `knnDetector`. */
export const NEIGHBOUR_PREDICT: ChannelTable<NeighbourPredictChannels> = {
  'query/neighbours': onceChannel(
    'the nearest training rows of each query',
    valueTypes.int32(['queries', 'neighbours']),
  ),
  'query/distances': onceChannel('their distances', valueTypes.float64(['queries', 'neighbours'])),
}

/** What lies behind a local outlier factor. */
export interface LofPredictChannels extends NeighbourPredictChannels {
  /** The reachability distance of each query from each neighbour `[queries, neighbours]`. */
  readonly 'query/reach': Tensor<'float64'>
  /** The local reachability density of each query `[queries]`. */
  readonly 'query/lrd': Tensor<'float64'>
}

/** The predict channels of `localOutlierFactor`. */
export const LOF_PREDICT: ChannelTable<LofPredictChannels> = {
  ...NEIGHBOUR_PREDICT,
  'query/reach': onceChannel(
    'the reachability distance of each query from each neighbour',
    valueTypes.float64(['queries', 'neighbours']),
  ),
  'query/lrd': perQuery('the local reachability density of each query'),
}

/** What lies behind a connectivity-based outlier factor. */
export interface CofPredictChannels extends NeighbourPredictChannels {
  /** The average chaining distance of each query with its neighbours `[queries]`. */
  readonly 'query/chaining': Tensor<'float64'>
}

/** The predict channels of `connectivityOutlierFactor`. */
export const COF_PREDICT: ChannelTable<CofPredictChannels> = {
  ...NEIGHBOUR_PREDICT,
  'query/chaining': perQuery('the average chaining distance of each query with its neighbours'),
}

// ---------------------------------------------------------------------------------------------------------------------
// Marginal detectors.

/** What each feature adds to an HBOS score. */
export interface HbosPredictChannels {
  /** Minus the log of the height of each value's bin `[queries, features]`; a row's terms add up to its score. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of `hbos`. */
export const HBOS_PREDICT: ChannelTable<HbosPredictChannels> = {
  'query/contributions': perFeature('minus the log of the height of the bin each value falls in'),
}

/** The tail terms behind an ECOD score. */
export interface EcodPredictChannels {
  /** Minus the log of each value's left-tail probability `[queries, features]`. */
  readonly 'query/left': Tensor<'float64'>
  /** Minus the log of its right-tail probability `[queries, features]`. */
  readonly 'query/right': Tensor<'float64'>
  /** The tail on the side each feature's skewness points away from `[queries, features]`. */
  readonly 'query/skewed': Tensor<'float64'>
  /** The terms of the largest of the three sums `[queries, features]`; a row's terms add up to its score. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of `ecod` and `copod`. */
export const ECOD_PREDICT: ChannelTable<EcodPredictChannels> = {
  'query/left': perFeature('minus the log of the left-tail probability of each value'),
  'query/right': perFeature('minus the log of the right-tail probability of each value'),
  'query/skewed': perFeature('the tail term on the side the skewness of the feature chooses'),
  'query/contributions': perFeature('the terms of the largest of the three sums, which add up to the score'),
}

// ---------------------------------------------------------------------------------------------------------------------
// The principal-component detector.

/** What lies behind a score of the principal-component detector. */
export interface PcaDetectorPredictChannels {
  /** The coordinates of each query on the kept axes `[queries, components]`. */
  readonly 'query/projections': Tensor<'float64'>
  /** Each query rebuilt from them `[queries, features]`. */
  readonly 'query/reconstruction': Tensor<'float64'>
  /** The squared residual of each feature `[queries, features]`; a row's terms add up to Q. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The squared reconstruction residual `[queries]`. */
  readonly 'query/q': Tensor<'float64'>
  /** Hotelling's T-squared `[queries]`. */
  readonly 'query/t2': Tensor<'float64'>
}

/** The predict channels of `pcaDetector`. */
export const PCA_DETECTOR_PREDICT: ChannelTable<PcaDetectorPredictChannels> = {
  'query/projections': onceChannel(
    'the coordinates of each query on the kept principal axes',
    valueTypes.float64(['queries', 'components']),
  ),
  'query/reconstruction': perFeature('each query rebuilt from the kept axes'),
  'query/contributions': perFeature('the squared residual of each feature, which add up to Q'),
  'query/q': perQuery('the squared reconstruction residual Q'),
  'query/t2': perQuery('Hotelling’s T-squared'),
}

// ---------------------------------------------------------------------------------------------------------------------
// Detectors over a fit of something else: an autoencoder, a network drawn to a centre, a forest over a stream.

/** What every detector over a fit can report while it is fitted, beside what the fit itself writes. */
export interface DetectorFitChannels {
  readonly 'detector/scores': TensorSteps<'float64'>
  readonly 'detector/threshold': RealSteps
}

/** The fit channels of every detector over a fit. */
export const DETECTOR_FIT: ChannelTable<DetectorFitChannels> = {
  'detector/scores': float64('the anomaly score of each training row under the model at this step', 'rows'),
  'detector/threshold': real('the score above which a row is flagged'),
}

/** What lies behind the score of a reconstruction detector. */
export interface ReconstructionPredictChannels {
  /** The code of each query `[queries, code]`. */
  readonly 'query/code': Tensor<'float64'>
  /** Each query rebuilt from its code `[queries, features]`. */
  readonly 'query/reconstruction': Tensor<'float64'>
  /** The squared error of each feature over the number of features; a row's terms add up to its score. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of `reconstructionDetector` and `autoencoderDetector`. */
export const RECONSTRUCTION_PREDICT: ChannelTable<ReconstructionPredictChannels> = {
  'query/code': onceChannel('the code of each query', valueTypes.float64(['queries', 'code'])),
  'query/reconstruction': perFeature('each query rebuilt from its code'),
  'query/contributions': perFeature('the squared error of each feature over their number, which add up to the score'),
}

/** What lies behind a score of the forecast-error detector, per value of the series. */
export interface ForecastResidualPredictChannels {
  /** The forecast of each value, made from the ones before it `[queries]`. */
  readonly 'query/forecast': Tensor<'float64'>
  /** The standard deviation the model gives that forecast `[queries]`. */
  readonly 'query/spread': Tensor<'float64'>
  /** The value less its forecast (0 where it is missing) `[queries]`. */
  readonly 'query/residual': Tensor<'float64'>
}

/** The predict channels of `forecastResidualDetector`. */
export const FORECAST_RESIDUAL_PREDICT: ChannelTable<ForecastResidualPredictChannels> = {
  'query/forecast': perQuery('the forecast of each value from the ones before it'),
  'query/spread': perQuery('the standard deviation of each forecast'),
  'query/residual': perQuery('each value less its forecast'),
}

/** What a matrix profile detector writes while the profile is computed, a batch of diagonals at a time. */
export interface MatrixProfileFitChannels {
  readonly 'matrixProfile/profile': TensorSteps<'float64'>
  readonly 'matrixProfile/progress': RealSteps
}

/** The fit channels of `matrixProfileDetector`, beside those of every detector over a fit. */
export const MATRIX_PROFILE_FIT: ChannelTable<MatrixProfileFitChannels> = {
  'matrixProfile/profile': float64('the distance of each window to the nearest seen so far (0: none yet)', 'windows'),
  'matrixProfile/progress': real('the share of the diagonals of the distance matrix evaluated'),
}

/** What lies behind a score of the matrix profile detector. */
export interface MatrixProfilePredictChannels {
  /** The distance from each window of the query to the nearest training window `[windows]`. */
  readonly 'query/profile': Tensor<'float64'>
}

/** The predict channels of `matrixProfileDetector`. */
export const MATRIX_PROFILE_PREDICT: ChannelTable<MatrixProfilePredictChannels> = {
  'query/profile': onceChannel(
    'the distance from each window to the nearest training window',
    valueTypes.float64(['windows']),
  ),
}

/** What a change-point detector writes, one observation at a time. */
export interface ChangePointFitChannels {
  readonly 'change/runLength': CountSteps
  readonly 'change/probability': RealSteps
}

/** The fit channels of `changePointDetector`, beside those of every detector over a fit. */
export const CHANGE_POINT_FIT: ChannelTable<ChangePointFitChannels> = {
  'change/runLength': integer('the most probable length of the segment at the latest value'),
  'change/probability': real('the probability that a segment starts at the latest value, from that value alone'),
}

/** What lies behind a score of the change-point detector. */
export interface ChangePointPredictChannels {
  /** The most probable segment length at each value `[queries]`. */
  readonly 'query/runLength': Tensor<'float64'>
  /** The probability that a segment starts at each value, from that value alone `[queries]`. */
  readonly 'query/probability': Tensor<'float64'>
}

/** The predict channels of `changePointDetector`. */
export const CHANGE_POINT_PREDICT: ChannelTable<ChangePointPredictChannels> = {
  'query/runLength': perQuery('the most probable segment length at each value'),
  'query/probability': perQuery('the probability that a segment starts at each value, from that value alone'),
}

/** What a deep SVDD fit writes, step by step. */
export interface DeepSvddFitChannels {
  readonly 'svdd/meanDistance': RealSteps
  readonly 'svdd/radius2': RealSteps
  readonly 'svdd/embedding': TensorSteps<'float64'>
}

/** The fit channels of `deepSvdd`, beside those of every detector over a fit. */
export const DEEP_SVDD_FIT: ChannelTable<DeepSvddFitChannels> = {
  'svdd/meanDistance': real('the mean squared distance of the training rows to the centre', 'lower'),
  'svdd/radius2': real('the squared radius of the soft boundary (0 for the one-class objective)'),
  'svdd/embedding': float64('where the network puts each training row', 'rows', 'code'),
}

/** What lies behind a deep SVDD score. */
export interface DeepSvddPredictChannels {
  /** Where the network puts each query `[queries, code]`. */
  readonly 'query/embedding': Tensor<'float64'>
  /** The squared distance of each query to the centre `[queries]`. */
  readonly 'query/distance': Tensor<'float64'>
}

/** The predict channels of `deepSvdd`. */
export const DEEP_SVDD_PREDICT: ChannelTable<DeepSvddPredictChannels> = {
  'query/embedding': onceChannel('where the network puts each query', valueTypes.float64(['queries', 'code'])),
  'query/distance': perQuery('the squared distance of each query to the centre'),
}

/** What a stream through `halfSpaceTrees` writes, row by row. */
export interface HalfSpaceFitChannels {
  readonly 'stream/score': RealSteps
  readonly 'stream/windows': CountSteps
}

/** The fit channels of `halfSpaceTrees`, beside those of every detector over a fit. */
export const HALF_SPACE_FIT: ChannelTable<HalfSpaceFitChannels> = {
  'stream/score': real('the score of the row just consumed (1 while the first window is filling)'),
  'stream/windows': integer('windows completed, after each of which the masses are replaced'),
}

/** What lies behind a score of half-space trees. */
export interface HalfSpacePredictChannels {
  /** The mass around each query over that of an even spread `[queries]`. */
  readonly 'query/density': Tensor<'float64'>
  /** The mass of the node each query ends in, in each tree `[queries, trees]`. */
  readonly 'query/mass': Tensor<'float64'>
  /** How deep it gets `[queries, trees]`. */
  readonly 'query/depth': Tensor<'float64'>
}

/** The predict channels of `halfSpaceTrees`. */
export const HALF_SPACE_PREDICT: ChannelTable<HalfSpacePredictChannels> = {
  'query/density': perQuery('the mass around each query over an even spread'),
  'query/mass': onceChannel('the mass of the node each query ends in', valueTypes.float64(['queries', 'trees'])),
  'query/depth': onceChannel('how deep each query gets in each tree', valueTypes.float64(['queries', 'trees'])),
}
