/**
 * What the embeddings can report: while fitting, what the layout records at every step (the typed form of the paths of its
 * contract); for a query, the neighbourhood that places a new row, or for a map the distance to every node. The interfaces
 * give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the embeddings.
 */

import type {
  DirectValue,
  NoChannels,
  ObservableDirectEstimator,
  ObservableEstimator,
  TransformerAnswers,
} from '../learn/index.ts'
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
import type { EmbeddingParams, EmbeddingVerbs } from './_support.ts'

const { real, integer, float64 } = stepChannels

/** An embedding fitted in one call, on the observable base: `H` its hyperparameters. */
export type EmbeddingModel<H extends object> = ObservableDirectEstimator<
  H,
  DirectValue<EmbeddingParams, EmbeddingVerbs>,
  TransformerAnswers,
  NoChannels,
  EmbeddingPredictChannels
>

/** An embedding fitted step by step, on the observable base: `S` its state and `F` its fit channels. */
export type EmbeddingSolver<H extends object, S, F> = ObservableEstimator<
  H,
  S,
  EmbeddingParams,
  EmbeddingVerbs,
  never,
  TransformerAnswers,
  F,
  EmbeddingPredictChannels
>

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

const embedding = float64('the embedding of the training rows', 'rows', 'components')

/** What a fit by multidimensional scaling can report. */
export interface MdsFitChannels {
  readonly 'solver/stress': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/embedding': TensorSteps
}

/** The fit channels of `mds`. */
export const MDS_FIT: ChannelTable<MdsFitChannels> = {
  'solver/stress': real('the stress of the configuration', 'lower'),
  'solver/change': onlyWhen('a SMACOF variant', real('the fall of the stress as a fraction of its scale', 'lower')),
  'solver/embedding': embedding,
}

/** What a fit by PaCMAP can report. */
export interface PacmapFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/phase': CountSteps
  readonly 'solver/embedding': TensorSteps
}

/** The fit channels of `pacmap`. */
export const PACMAP_FIT: ChannelTable<PacmapFitChannels> = {
  'solver/loss': real('the weighted pair loss at the iterate', 'lower'),
  'solver/gradNorm': real('the norm of the gradient at the iterate', 'lower'),
  'solver/phase': integer('the phase of the weight schedule, 1 to 3'),
  'solver/embedding': embedding,
}

/** What a fit by TriMap can report. */
export interface TrimapFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/violations': CountSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/lr': RealSteps
  readonly 'solver/embedding': TensorSteps
}

/** The fit channels of `trimap`. */
export const TRIMAP_FIT: ChannelTable<TrimapFitChannels> = {
  'solver/loss': real('the weighted triplet loss', 'lower'),
  'solver/violations': integer('the triplets whose embedded order is wrong'),
  'solver/gradNorm': real('the norm of the gradient', 'lower'),
  'solver/lr': real('the step size'),
  'solver/embedding': embedding,
}

/** What a fit by t-SNE can report. */
export interface TsneFitChannels {
  readonly 'solver/kl': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/embedding': TensorSteps
  /** The calibrated bandwidth of each row's Gaussian, written once as the run ends. */
  readonly 'solver/bandwidth': Tensor<'float64'>
}

/** The fit channels of `tsne`. */
export const TSNE_FIT: ChannelTable<TsneFitChannels> = {
  'solver/kl': real('the KL divergence between the data and embedding affinities', 'lower'),
  'solver/gradNorm': real('the norm of the gain-scaled gradient', 'lower'),
  'solver/embedding': embedding,
  'solver/bandwidth': onceChannel(
    "each row's bandwidth sigma, found so that its neighbours have the perplexity asked for",
    valueTypes.float64(['rows']),
  ),
}

/** What a fit by UMAP can report. */
export interface UmapFitChannels {
  readonly 'solver/crossEntropy': RealSteps
  readonly 'solver/embedding': TensorSteps
  /** The scale of each row's memberships, written once as the run ends. */
  readonly 'solver/sigma': Tensor<'float64'>
  /** The distance to each row's nearest neighbour, taken off before the scale, written once as the run ends. */
  readonly 'solver/rho': Tensor<'float64'>
}

/** The fit channels of `umap`. */
export const UMAP_FIT: ChannelTable<UmapFitChannels> = {
  'solver/crossEntropy': real('the fuzzy cross-entropy between the graph and the embedding', 'lower'),
  'solver/embedding': embedding,
  'solver/sigma': onceChannel(
    "each row's sigma, found so that its memberships sum to log2 of the neighbours",
    valueTypes.float64(['rows']),
  ),
  'solver/rho': onceChannel("the distance to each row's nearest neighbour", valueTypes.float64(['rows'])),
}

/** What a fit of a self-organising map can report. */
export interface SomFitChannels {
  readonly 'solver/quantisationError': RealSteps
  readonly 'solver/weights': TensorSteps
  readonly 'solver/embedding': TensorSteps
}

/** The fit channels of `selfOrganisingMap`. */
export const SOM_FIT: ChannelTable<SomFitChannels> = {
  'solver/quantisationError': real('the mean distance of the rows to their best-matching units', 'lower'),
  'solver/weights': float64('the prototype vectors in grid order', 'units', 'features'),
  'solver/embedding': float64('the grid position of each row’s best-matching unit', 'rows', 'coordinates'),
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/** The neighbourhood that places the rows of a query among the training rows. */
export interface EmbeddingPredictChannels {
  /** The nearest training rows of each query `[queries, neighbours]`, nearest first. */
  readonly 'query/neighbours': Tensor<'int32'>
  /** Their distances `[queries, neighbours]`. */
  readonly 'query/distances': Tensor<'float64'>
  /** The weight of each neighbour's embedding in the query's `[queries, neighbours]`; the rows sum to one. */
  readonly 'query/weights': Tensor<'float64'>
}

/** The predict channels of the embeddings. */
export const EMBEDDING_PREDICT: ChannelTable<EmbeddingPredictChannels> = {
  'query/neighbours': onceChannel(
    'the nearest training rows of each query',
    valueTypes.int32(['queries', 'neighbours']),
  ),
  'query/distances': onceChannel('their distances', valueTypes.float64(['queries', 'neighbours'])),
  'query/weights': onceChannel(
    'the weight of each neighbour’s embedding in the query’s',
    valueTypes.float64(['queries', 'neighbours']),
  ),
}

/** The answers of a self-organising map's query. */
export interface SomAnswers {
  /** The best-matching unit of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** Its grid position `[queries, 2]`, what `transform` returns. */
  readonly transformed: Tensor
}

/** What lies behind the best-matching unit of a query. */
export interface SomPredictChannels {
  /** The distance of each query to every node `[queries, units]`. */
  readonly 'query/distances': Tensor<'float64'>
}

/** The predict channels of `selfOrganisingMap`. */
export const SOM_PREDICT: ChannelTable<SomPredictChannels> = {
  'query/distances': onceChannel('the distance of each query to every node', valueTypes.float64(['queries', 'units'])),
}
