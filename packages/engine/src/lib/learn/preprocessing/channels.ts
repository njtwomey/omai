/**
 * What the preprocessing transformers can report: the value each computes on the way to its answer (a centred value, a
 * row's norm, the index of a category, the entries that were missing), and for the iterative imputer the change of each
 * round. A value that keeps a missing input missing is a record, which a saved tape holds with its NaN. The interfaces
 * give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the preprocessing transformers.
 */

import type { Tensor } from '../../tensor/index.ts'
import { type ChannelTable, onceChannel, type RealSteps, stepChannels, valueTypes } from '../../trace/index.ts'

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

/** The predict channels of `oneHotEncoder`, `ordinalEncoder` and `targetEncoder`. */
export const CATEGORY_CODE_PREDICT: ChannelTable<CategoryCodePredictChannels> = {
  'query/codes': onceChannel('the category of each value, -1 if unseen', valueTypes.int32(['queries', 'features'])),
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
