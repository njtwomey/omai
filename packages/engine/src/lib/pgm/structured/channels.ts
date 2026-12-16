/**
 * What the conditional random fields can report: while fitting, what the solver records at every step; for a query, the
 * scores, marginals and partition functions behind the labelling. The interfaces give the type each channel is read as,
 * and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the conditional random fields.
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

const { real, integer, float64 } = stepChannels

/** What a fit of a linear-chain CRF can report; a solver writes the ones it has. */
export interface CrfFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/gradient': RealSteps
  readonly 'solver/loss': RealSteps
  readonly 'solver/sequenceError': RealSteps
  readonly 'solver/nonzeros': CountSteps
  readonly 'solver/mistakes': CountSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `crf`. */
export const CRF_FIT: ChannelTable<CrfFitChannels> = {
  'solver/objective': real('the penalised objective at the weights', 'lower'),
  'solver/gradient': real('the largest entry of the gradient', 'lower'),
  'solver/loss': real('the data term of the objective', 'lower'),
  'solver/sequenceError': real('the fraction of training sequences not decoded exactly right', 'lower'),
  'solver/nonzeros': integer('the weights away from zero'),
  'solver/mistakes': integer('updates made in the last epoch of an online solver (-1 before the first, -2 otherwise)'),
  'solver/weights': float64('the CRF weights: state, transition, bigram', 'parameters'),
}

/** What the two queries of a CRF share: where each input's rows start, and the marginals of the labels. */
export interface MarginalPredictChannels {
  /** Where each sequence's (or graph's) rows start, and the total `[inputs + 1]`. */
  readonly 'query/offsets': Tensor<'int32'>
  /** The marginal probability of every label at every token (or node) `[rows, labels]`. */
  readonly 'query/marginals': Tensor<'float64'>
  /** The log of the partition function of each input `[inputs]`. */
  readonly 'query/logPartition': Tensor<'float64'>
}

/** What lies behind a linear-chain CRF's labelling. */
export interface CrfPredictChannels extends MarginalPredictChannels {
  /** The state score of every label at every token `[rows, labels]`. */
  readonly 'query/stateScores': Tensor<'float64'>
  /** The unnormalised score of the predicted labelling of each sequence `[inputs]`. */
  readonly 'query/pathScore': Tensor<'float64'>
}

const offsets = onceChannel('where each input’s rows start, and the total', valueTypes.int32(['inputs + 1']))
const marginals = onceChannel('the marginal of every label', valueTypes.float64(['rows', 'labels']))
const logPartition = onceChannel('the log partition function of each input', valueTypes.float64(['inputs']))

/** The predict channels of `crf`. */
export const CRF_PREDICT: ChannelTable<CrfPredictChannels> = {
  'query/offsets': offsets,
  'query/stateScores': onceChannel('the state score of every label', valueTypes.float64(['rows', 'labels'])),
  'query/marginals': marginals,
  'query/logPartition': logPartition,
  'query/pathScore': onceChannel('the score of the predicted labelling', valueTypes.float64(['inputs'])),
}

/** What lies behind a graph CRF's labelling; with loopy belief propagation the marginals are approximate. */
export interface GraphCrfPredictChannels extends MarginalPredictChannels {
  /** Whether the marginals and the partition function of each graph are exact `[inputs]`. */
  readonly 'query/exact': Tensor<'bool'>
}

/** The predict channels of `graphCrfEstimator`. */
export const GRAPH_CRF_PREDICT: ChannelTable<GraphCrfPredictChannels> = {
  'query/offsets': offsets,
  'query/marginals': marginals,
  'query/logPartition': logPartition,
  'query/exact': onceChannel('whether each graph’s inference is exact', valueTypes.bool(['inputs'])),
}

/** The answers of a CRF's query over sequences or graphs. */
export interface CrfAnswers {
  /** The most probable labelling of each input, what `predict` returns. */
  readonly predicted: string[][]
  /** The probability of every label at every position of each input, what `predictMarginals` returns. */
  readonly marginals: Record<string, number>[][]
}
