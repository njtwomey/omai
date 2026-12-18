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
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../../trace/index.ts'

const { real, integer, float64 } = stepChannels

/** What `structuredTrainAlgorithm` writes. */
export interface StructuredTrainChannels {
  readonly objective: RealSteps
  readonly gradient: RealSteps
  readonly loss: RealSteps
  readonly error: RealSteps
  readonly nonzeros: CountSteps
  readonly mistakes: CountSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of `structuredTrainAlgorithm`, for `observedRun`; its schema is derived from them. `gradNorm` and
 * `step` are the smooth solvers' own.
 *
 * @example
 * ```ts
 * import { structuredTrainChannels } from 'omai-engine/pgm/structured'
 * Object.keys(structuredTrainChannels).length // => 9
 * ```
 */
export const structuredTrainChannels: ChannelTable<StructuredTrainChannels> = {
  objective: real('the penalised negative conditional log-likelihood', 'lower', 'objective'),
  gradient: real('the largest gradient entry (pseudo-gradient for OWL-QN)', 'lower', 'stationarity'),
  loss: real('the mean task loss of decoding the training examples', 'lower'),
  error: real('the fraction of training examples not decoded exactly right', 'lower'),
  nonzeros: integer('the weights away from zero', 'lower'),
  mistakes: integer('updates made in the last epoch of an online solver (-1 before the first, -2 otherwise)'),
  gradNorm: real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
    'stationarity',
  ),
  step: real('the length of the last step', undefined, 'step'),
  weights: withRole('param', float64('the model weights, in the oracle layout', 'weights')),
}

/** What `crfTrainAlgorithm` writes: the structured training's channels, with the error counted over sequences. */
export interface CrfTrainChannels extends Omit<StructuredTrainChannels, 'error'> {
  readonly sequenceError: RealSteps
}

const { objective, gradient, loss, error: _error, ...counts } = structuredTrainChannels

/**
 * The channels of `crfTrainAlgorithm`, for `observedRun`; its schema is derived from them.
 *
 * @example
 * ```ts
 * import { crfTrainChannels } from 'omai-engine/pgm/structured'
 * Object.keys(crfTrainChannels).length // => 9
 * ```
 */
export const crfTrainChannels: ChannelTable<CrfTrainChannels> = {
  objective,
  gradient,
  loss,
  sequenceError: real('the fraction of training sequences not decoded exactly right', 'lower'),
  ...counts,
  weights: withRole('param', float64('the CRF weights: state, transition, bigram', 'weights')),
}

/** What a fit of a linear-chain CRF can report: its training's channels; a solver writes the ones it has. */
export interface CrfFitChannels extends PrefixedChannels<'solver', CrfTrainChannels> {}

/** The fit channels of `crf`. */
export const CRF_FIT: ChannelTable<CrfFitChannels> = prefixChannels('solver', crfTrainChannels)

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
