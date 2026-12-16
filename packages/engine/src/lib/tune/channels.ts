/**
 * What the search estimators can report: while fitting, the cross-validated score of every candidate (a step each, in
 * the order of `cvResults`); for a query, which candidate answers. The interfaces give the type each channel is read as,
 * and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the search estimators.
 */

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

const { real, integer, float64 } = stepChannels

/** What a fit of a search can report; a step is one candidate. */
export interface SearchFitChannels {
  readonly 'search/score': RealSteps
  readonly 'search/std': RealSteps
  readonly 'search/foldScores': TensorSteps
  readonly 'search/iter': CountSteps
  readonly 'search/resource': CountSteps
}

const HALVING = 'in a successive-halving search'

/** The fit channels of the search estimators. */
export const SEARCH_FIT: ChannelTable<SearchFitChannels> = {
  'search/score': real('the mean cross-validated score of the candidate (NaN for a failed one)'),
  'search/std': real('the spread of the score over the folds'),
  'search/foldScores': float64('the score on each fold', 'folds'),
  'search/iter': onlyWhen(HALVING, integer('the halving iteration of the candidate')),
  'search/resource': onlyWhen(HALVING, integer('the resource the candidate was evaluated with')),
}

/** What lies behind an answer of a search. */
export interface SearchPredictChannels {
  /** The row of `cvResults` whose configuration, refitted on all the data, gives the answer. */
  readonly 'query/candidate': number
}

/** The predict channels of the search estimators. */
export const SEARCH_PREDICT: ChannelTable<SearchPredictChannels> = {
  'query/candidate': onceChannel(
    'the candidate whose refitted model answers (a row of cvResults)',
    valueTypes.integer(),
  ),
}
