/**
 * What the preprocessing transformers can report: the value each computes on the way to its answer (a centred value, a
 * row's norm, the index of a category, the entries that were missing), for the iterative imputer the change of each
 * round, and for the resamplers the choices behind the rows they return. A value that keeps a missing input missing is a record, which a saved tape holds with its NaN. The interfaces
 * give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the preprocessing transformers.
 */

import type { Tensor } from '../../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../../trace/index.ts'

const { integer, real, int32, float64 } = stepChannels

/** A value per query and feature that is NaN where the input was missing: a record, so a saved tape keeps it. */
export interface FeatureValues {
  /** `[queries, features]`. */
  readonly values: Tensor<'float64'>
}

const featureValues = (description: string) =>
  onceChannel(description, valueTypes.record({ values: valueTypes.float64(['queries', 'features']) }))

/** What lies behind a standardised or robustly scaled value. */
export interface CentredPredictChannels {
  /** Each value less the fitted centre (the value itself without centring), before it is divided by the scale. */
  readonly 'query/centred': FeatureValues
}

/** The predict channels of `standardScaler` and `robustScaler`. */
export const CENTRED_PREDICT: ChannelTable<CentredPredictChannels> = {
  'query/centred': featureValues('each value less the fitted centre'),
}

/** What lies behind a value scaled to a range. */
export interface UnclippedPredictChannels {
  /** The scaled value before it is clipped to the range (the answer itself without clipping). */
  readonly 'query/unclipped': FeatureValues
}

/** The predict channels of `minMaxScaler`. */
export const UNCLIPPED_PREDICT: ChannelTable<UnclippedPredictChannels> = {
  'query/unclipped': featureValues('the scaled value before it is clipped'),
}

/** What lies behind a row scaled to unit norm. */
export interface NormPredictChannels {
  /** The norm each row is divided by, before a zero norm is replaced by one `[queries]`. */
  readonly 'query/norms': Tensor<'float64'>
}

/** The predict channels of `normalizer`. */
export const NORM_PREDICT: ChannelTable<NormPredictChannels> = {
  'query/norms': onceChannel('the norm of each row', valueTypes.float64(['queries'])),
}

/** What lies behind a quantile transform. */
export interface UniformPredictChannels {
  /** Each value's place in the fitted distribution, between 0 and 1, before any map to a normal distribution. */
  readonly 'query/uniform': FeatureValues
}

/** The predict channels of `quantileTransformer`. */
export const UNIFORM_PREDICT: ChannelTable<UniformPredictChannels> = {
  'query/uniform': featureValues('the place of each value in the fitted distribution, between 0 and 1'),
}

/** What lies behind a power transform. */
export interface PowerPredictChannels {
  /** Each value after the power law of its feature, before it is standardised. */
  readonly 'query/power': FeatureValues
}

/** The predict channels of `powerTransformer`. */
export const POWER_PREDICT: ChannelTable<PowerPredictChannels> = {
  'query/power': featureValues('each value after the power law, before standardising'),
}

/** What lies behind a whitened row. */
export interface WhiteningPredictChannels {
  /** Each query less the fitted mean `[queries, features]`. */
  readonly 'query/centred': Tensor<'float64'>
}

/** The predict channels of `whitening`. */
export const WHITENING_PREDICT: ChannelTable<WhiteningPredictChannels> = {
  'query/centred': onceChannel('each query less the fitted mean', valueTypes.float64(['queries', 'features'])),
}

/** What lies behind the encoding of categorical features. */
export interface CategoryCodePredictChannels {
  /** The category of each value among those of its feature, -1 for one not seen in fit `[queries, features]`. */
  readonly 'query/codes': Tensor<'int32'>
}

/** The predict channels of `oneHotEncoder`, `ordinalEncoder` and the encoders by the target. */
export const CATEGORY_CODE_PREDICT: ChannelTable<CategoryCodePredictChannels> = {
  'query/codes': onceChannel('the category of each value, -1 if unseen', valueTypes.int32(['queries', 'features'])),
}

/** What lies behind the parts of a date. */
export interface PartsPredictChannels {
  /** Every part of every time, before a periodic one is put on the circle `[queries, columns x parts]`. */
  readonly 'query/parts': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `datePartsEncoder`. */
export const PARTS_PREDICT: ChannelTable<PartsPredictChannels> = {
  'query/parts': onceChannel(
    'the parts of each time',
    valueTypes.record({ values: valueTypes.float64(['queries', 'parts']) }),
  ),
}

/** What lies behind a value put on a circle. */
export interface PhasePredictChannels {
  /** The fraction of its cycle each value of a periodic column has passed `[queries, periodic]`. */
  readonly 'query/phase': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `cyclicalEncoder`. */
export const PHASE_PREDICT: ChannelTable<PhasePredictChannels> = {
  'query/phase': onceChannel(
    'the fraction of its cycle each periodic value has passed',
    valueTypes.record({ values: valueTypes.float64(['queries', 'periodic']) }),
  ),
}

/** What lies behind a binarised label. */
export interface LabelCodePredictChannels {
  /** The index of each label among the classes, -1 for one not seen in fit `[queries]`. */
  readonly 'query/codes': Tensor<'int32'>
}

/** The predict channels of `labelBinarizer`. */
export const LABEL_CODE_PREDICT: ChannelTable<LabelCodePredictChannels> = {
  'query/codes': onceChannel('the index of each label among the classes, -1 if unseen', valueTypes.int32(['queries'])),
}

/** What lies behind a discretised value. */
export interface BinPredictChannels {
  /** The bin of each value `[queries, features]`. */
  readonly 'query/bins': Tensor<'int32'>
}

/** The predict channels of `kBinsDiscretizer`. */
export const BIN_PREDICT: ChannelTable<BinPredictChannels> = {
  'query/bins': onceChannel('the bin of each value', valueTypes.int32(['queries', 'features'])),
}

/** What lies behind a spline basis. */
export interface SplinePredictChannels {
  /** Whether each value lies within the base interval of its feature's knots `[queries, features]`. */
  readonly 'query/inside': Tensor<'bool'>
}

/** The predict channels of `splineFeatures`. */
export const SPLINE_PREDICT: ChannelTable<SplinePredictChannels> = {
  'query/inside': onceChannel(
    'whether each value lies within the base knots',
    valueTypes.bool(['queries', 'features']),
  ),
}

/** What every imputer reports of a query. */
export interface MissingPredictChannels {
  /** Which entries are missing `[queries, features]`. */
  readonly 'query/missing': Tensor<'bool'>
}

/** The predict channels of `simpleImputer` and `missingIndicator`. */
export const MISSING_PREDICT: ChannelTable<MissingPredictChannels> = {
  'query/missing': onceChannel('which entries are missing', valueTypes.bool(['queries', 'features'])),
}

/** What lies behind a nearest-neighbour imputation. */
export interface KnnImputerPredictChannels extends MissingPredictChannels {
  /**
   * The fitted rows averaged into each missing entry, nearest first `[queries, features, neighbours]`: -1 where the
   * entry was not missing, had fewer donors, or took the mean of its feature.
   */
  readonly 'query/neighbours': Tensor<'int32'>
}

/** The predict channels of `knnImputer`. */
export const KNN_IMPUTER_PREDICT: ChannelTable<KnnImputerPredictChannels> = {
  ...MISSING_PREDICT,
  'query/neighbours': onceChannel(
    'the fitted rows averaged into each missing entry, -1 for none',
    valueTypes.int32(['queries', 'features', 'neighbours']),
  ),
}

/** What lies behind a round-robin imputation. */
export interface IterativeImputerPredictChannels extends MissingPredictChannels {
  /** The rows as the initial fill leaves them, before the first round `[queries, kept features]`. */
  readonly 'query/initial': Tensor<'float64'>
}

/** The predict channels of `iterativeImputer`. */
export const ITERATIVE_IMPUTER_PREDICT: ChannelTable<IterativeImputerPredictChannels> = {
  ...MISSING_PREDICT,
  'query/initial': onceChannel('the rows after the initial fill', valueTypes.float64(['queries', 'kept'])),
}

/** What a fit of `iterativeImputer` can report, one value per round. */
export interface IterativeImputerFitChannels {
  readonly change: RealSteps
}

/** The fit channels of `iterativeImputer`. */
export const ITERATIVE_IMPUTER_FIT: ChannelTable<IterativeImputerFitChannels> = {
  change: stepChannels.real('the largest row sum of absolute changes in the round', 'lower'),
}

/** What a chain of resamplers can report, one value per step of the chain. */
export interface ResamplerChainChannels {
  readonly 'step/rows': CountSteps
  /** For each row after the step, the row of the data it copies (-1 if synthetic). */
  readonly 'step/indices': TensorSteps<'int32'>
}

/** The fit channels of `chainResamplers`, `smoteEnn` and `smoteTomek`. */
export const RESAMPLER_CHAIN_FIT: ChannelTable<ResamplerChainChannels> = {
  'step/rows': integer('rows after the step'),
  'step/indices': int32('the row of the data each row after the step copies (-1 if synthetic)', 'rows'),
}

/** What `borderlineSmote` can report, one value per over-sampled class. */
export interface BorderlineSmoteChannels {
  readonly 'neighbourhood/class': RealSteps
  readonly 'neighbourhood/danger': TensorSteps<'int32'>
}

/** The fit channels of `borderlineSmote`. */
export const BORDERLINE_SMOTE_FIT: ChannelTable<BorderlineSmoteChannels> = {
  'neighbourhood/class': real('the class being over-sampled'),
  'neighbourhood/danger': int32('the rows of the class on the border, which synthetic rows start from', 'danger'),
}

/** What `adasyn` can report, one value per over-sampled class. */
export interface AdasynChannels {
  readonly 'neighbourhood/class': RealSteps
  readonly 'neighbourhood/rows': TensorSteps<'int32'>
  readonly 'neighbourhood/synthetic': TensorSteps<'int32'>
}

/** The fit channels of `adasyn`. */
export const ADASYN_FIT: ChannelTable<AdasynChannels> = {
  'neighbourhood/class': real('the class being over-sampled'),
  'neighbourhood/rows': int32('the rows of the class', 'members'),
  'neighbourhood/synthetic': int32(
    'synthetic rows made from each, more where neighbours are of other classes',
    'members',
  ),
}

/** What `nearMiss` can report, one value per under-sampled class. */
export interface NearMissChannels {
  readonly 'distance/class': RealSteps
  readonly 'distance/candidates': TensorSteps<'int32'>
  readonly 'distance/score': TensorSteps<'float64'>
}

/** The fit channels of `nearMiss`. */
export const NEAR_MISS_FIT: ChannelTable<NearMissChannels> = {
  'distance/class': real('the class being under-sampled'),
  'distance/candidates': int32('the rows of the class that may be kept', 'candidates'),
  'distance/score': float64('the summed distance to the minority neighbours of each candidate', 'candidates'),
}

/** What a repeated editing under-sampler can report, one value per pass. */
export interface EditingPassChannels {
  readonly 'pass/rows': TensorSteps<'int32'>
}

/** The fit channels of `repeatedEditedNearestNeighbours` and `allKnn`. */
export const EDITING_PASS_FIT: ChannelTable<EditingPassChannels> = {
  'pass/rows': int32('the rows still in after the pass', 'rows'),
}

/** What `oneSidedSelection` can report. */
export interface CondensingChannels {
  readonly 'cleaning/condensed': Tensor<'int32'>
}

/** The fit channels of `oneSidedSelection`. */
export const CONDENSING_FIT: ChannelTable<CondensingChannels> = {
  'cleaning/condensed': onceChannel(
    'the rows kept by condensing, before the Tomek links are removed',
    valueTypes.int32(['rows']),
  ),
}

/** What `neighbourhoodCleaningRule` can report. */
export interface NeighbourhoodCleaningChannels {
  readonly 'cleaning/edited': Tensor<'int32'>
  readonly 'cleaning/neighbours': Tensor<'int32'>
}

/** The fit channels of `neighbourhoodCleaningRule`. */
export const NEIGHBOURHOOD_CLEANING_FIT: ChannelTable<NeighbourhoodCleaningChannels> = {
  'cleaning/edited': onceChannel('the rows removed by editing', valueTypes.int32(['edited'])),
  'cleaning/neighbours': onceChannel(
    'the rows removed as neighbours of a misclassified minority row',
    valueTypes.int32(['neighbours']),
  ),
}

/** What `instanceHardnessThreshold` can report. */
export interface InstanceHardnessChannels {
  readonly 'hardness/probability': Tensor<'float64'>
}

/** The fit channels of `instanceHardnessThreshold`. */
export const INSTANCE_HARDNESS_FIT: ChannelTable<InstanceHardnessChannels> = {
  'hardness/probability': onceChannel(
    'the out-of-fold probability of each row’s own class',
    valueTypes.float64(['rows']),
  ),
}

/** What `svmSmote` can report, one value per over-sampled class. */
export interface SvmSmoteChannels {
  readonly 'svm/class': RealSteps
  readonly 'svm/danger': TensorSteps<'int32'>
  readonly 'svm/safe': TensorSteps<'int32'>
}

/** The fit channels of `svmSmote`. */
export const SVM_SMOTE_FIT: ChannelTable<SvmSmoteChannels> = {
  'svm/class': real('the class being over-sampled'),
  'svm/danger': int32('the support vectors among neighbours of other classes, interpolated towards', 'danger'),
  'svm/safe': int32('the support vectors among neighbours of their class, extrapolated from', 'safe'),
}

/** What `kMeansSmote` can report, one value per over-sampled class. */
export interface KMeansSmoteChannels {
  readonly 'cluster/class': RealSteps
  readonly 'cluster/assignment': TensorSteps<'int32'>
  /** The clusters holding enough of the class to draw from; the two after are per used cluster. */
  readonly 'cluster/used': TensorSteps<'int32'>
  readonly 'cluster/sparsity': TensorSteps<'float64'>
  readonly 'cluster/synthetic': TensorSteps<'int32'>
}

/** The fit channels of `kMeansSmote`. */
export const KMEANS_SMOTE_FIT: ChannelTable<KMeansSmoteChannels> = {
  'cluster/class': real('the class being over-sampled'),
  'cluster/assignment': int32('the cluster of each row', 'rows'),
  'cluster/used': int32('the clusters holding enough of the class to draw from', 'used'),
  'cluster/sparsity': float64('the sparsity of each used cluster', 'used'),
  'cluster/synthetic': int32('synthetic rows drawn in each used cluster', 'used'),
}
