/**
 * What the random survival forest can report: while fitting, the size of each tree as it is grown; for a query, the leaf
 * each row reaches in each tree and each tree's mortality, whose mean is the forest's. The interfaces give the type each
 * channel is read as, and the tables beside them are what the estimator declares.
 *
 * @index structure The typed channels of the random survival forest.
 */

import type { Tensor } from '../tensor/index.ts'
import { type ChannelTable, type CountSteps, onceChannel, stepChannels, valueTypes } from '../trace/index.ts'

const { integer } = stepChannels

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
