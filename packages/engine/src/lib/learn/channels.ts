/**
 * What the estimators of `learn` can report: while fitting, the elimination and search of the feature-selection
 * wrappers; for a query, what lies behind the answer. The interfaces give the type each channel is read as, and the
 * tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the learning estimators.
 */

import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const { integer, real, int32 } = stepChannels

/** What every recursive elimination reports. */
export interface EliminationChannels {
  /** The features still in. */
  readonly 'solver/nFeatures': CountSteps
}

/** What a fit of `rfe` can report, one value per round of elimination. */
export interface RfeFitChannels extends EliminationChannels {
  readonly 'rfe/remaining': CountSteps
  readonly 'rfe/dropped': CountSteps
  readonly 'rfe/ranking': TensorSteps<'int32'>
}

/** The fit channels of `rfe`. */
export const RFE_FIT: ChannelTable<RfeFitChannels> = {
  'solver/nFeatures': integer('features remaining'),
  'rfe/remaining': integer('features still in after the round'),
  'rfe/dropped': integer('features dropped in the round'),
  'rfe/ranking': int32('1 for kept features, else the rounds survived plus one', 'features'),
}

/** What a fit of `rfecv` can report: one value per fold, then those of the count it chooses. */
export interface RfecvFitChannels extends EliminationChannels {
  readonly 'rfecv/fold': CountSteps
  readonly 'rfecv/best': CountSteps
  readonly 'rfecv/remaining': CountSteps
}

/** The fit channels of `rfecv`. */
export const RFECV_FIT: ChannelTable<RfecvFitChannels> = {
  'solver/nFeatures': integer('the feature count chosen'),
  'rfecv/fold': integer('the fold whose elimination path was just scored (from 0)'),
  'rfecv/best': integer('the feature count with the best total score, once all folds are done'),
  'rfecv/remaining': integer('features kept by the final elimination'),
}

/** What a fit of `sequentialFeatureSelector` can report, one value per feature added or removed. */
export interface SequentialFitChannels {
  readonly score: RealSteps
}

/** The fit channels of `sequentialFeatureSelector`. */
export const SEQUENTIAL_FIT: ChannelTable<SequentialFitChannels> = {
  score: real('the best mean CV score of the step', 'higher'),
}

/** What lies behind the answer of a wrapper that selects features for a model. */
export interface SelectedPredictChannels {
  /** The columns of each query that the final model is asked about, `values` `[queries, kept]`. */
  readonly 'query/selected': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `rfe` and `rfecv`. */
export const SELECTED_PREDICT: ChannelTable<SelectedPredictChannels> = {
  'query/selected': onceChannel(
    'the columns of each query that the final model is asked about',
    valueTypes.record({ values: valueTypes.float64(['queries', 'kept']) }),
  ),
}
