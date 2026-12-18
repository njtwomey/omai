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
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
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

/** What `smacofAlgorithm` writes. */
export interface SmacofChannels {
  readonly stress: RealSteps
  readonly change: RealSteps
  readonly embedding: TensorSteps<'float64'>
}

/**
 * The channels of `smacofAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { smacofChannels } from 'omai-engine/manifold'
 * Object.keys(smacofChannels) // => ['stress', 'change', 'embedding']
 * ```
 */
export const smacofChannels: ChannelTable<SmacofChannels> = {
  stress: stepChannels.real(
    'raw stress, half the sum of squared differences of distances and disparities',
    'lower',
    'objective',
  ),
  change: stepChannels.real('the fall of the stress in the step, as a fraction of its scale', 'lower', 'change'),
  embedding: withRole('state', stepChannels.float64('the configuration', 'n', 'k')),
}

/** What `pacmapAlgorithm` writes. */
export interface PacmapChannels {
  readonly loss: RealSteps
  readonly gradNorm: RealSteps
  readonly phase: CountSteps
  readonly embedding: TensorSteps<'float64'>
}

/**
 * The channels of `pacmapAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pacmapChannels } from 'omai-engine/manifold'
 * Object.keys(pacmapChannels) // => ['loss', 'gradNorm', 'phase', 'embedding']
 * ```
 */
export const pacmapChannels: ChannelTable<PacmapChannels> = {
  loss: stepChannels.real(
    'the weighted pair loss at the iterate (the weights change with the phase)',
    'lower',
    'objective',
  ),
  gradNorm: stepChannels.real('the norm of the gradient at the iterate', 'lower', 'stationarity'),
  phase: stepChannels.integer('the phase of the weight schedule, 1 to 3'),
  embedding: withRole('state', stepChannels.float64('the embedding', 'n', 'k')),
}

/** What `trimapAlgorithm` writes. */
export interface TrimapChannels {
  readonly loss: RealSteps
  readonly violations: RealSteps
  readonly gradNorm: RealSteps
  readonly lr: RealSteps
  readonly embedding: TensorSteps<'float64'>
}

/**
 * The channels of `trimapAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { trimapChannels } from 'omai-engine/manifold'
 * Object.keys(trimapChannels) // => ['loss', 'violations', 'gradNorm', 'lr', 'embedding']
 * ```
 */
export const trimapChannels: ChannelTable<TrimapChannels> = {
  loss: stepChannels.real('the weighted triplet loss', 'lower', 'objective'),
  violations: stepChannels.real('triplets whose embedded order is wrong', 'lower'),
  gradNorm: stepChannels.real('the norm of the gradient', 'lower', 'stationarity'),
  lr: stepChannels.real('the step size'),
  embedding: withRole('state', stepChannels.float64('the embedding', 'n', 'k')),
}

/** What `tsneAlgorithm` writes. */
export interface TsneChannels {
  readonly kl: RealSteps
  readonly gradNorm: RealSteps
  readonly embedding: TensorSteps<'float64'>
}

/**
 * The channels of `tsneAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { tsneChannels } from 'omai-engine/manifold'
 * Object.keys(tsneChannels) // => ['kl', 'gradNorm', 'embedding']
 * ```
 */
export const tsneChannels: ChannelTable<TsneChannels> = {
  kl: stepChannels.real('the KL divergence between the data and embedding affinities', 'lower', 'objective'),
  gradNorm: stepChannels.real('the norm of the gain-scaled gradient', 'lower', 'stationarity'),
  embedding: withRole('state', stepChannels.float64('the embedding', 'n', 'k')),
}

/** What `umapAlgorithm` writes. */
export interface UmapChannels {
  readonly crossEntropy: RealSteps
  readonly embedding: TensorSteps<'float64'>
}

/**
 * The channels of `umapAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { umapChannels } from 'omai-engine/manifold'
 * Object.keys(umapChannels) // => ['crossEntropy', 'embedding']
 * ```
 */
export const umapChannels: ChannelTable<UmapChannels> = {
  crossEntropy: stepChannels.real('the fuzzy cross-entropy between the graph and the embedding', 'lower', 'objective'),
  embedding: withRole('state', stepChannels.float64('the embedding', 'n', 'k')),
}

/** What `somAlgorithm` writes. */
export interface SomChannels {
  readonly quantisationError: RealSteps
  readonly weights: TensorSteps<'float64'>
  readonly embedding: TensorSteps<'int32'>
}

/**
 * The channels of `somAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { somChannels } from 'omai-engine/manifold'
 * Object.keys(somChannels) // => ['quantisationError', 'weights', 'embedding']
 * ```
 */
export const somChannels: ChannelTable<SomChannels> = {
  quantisationError: stepChannels.real(
    'the mean distance of the rows to their best-matching units',
    'lower',
    'objective',
  ),
  weights: withRole('state', stepChannels.float64('the prototype vectors in grid order', 'units', 'd')),
  embedding: withRole(
    'state',
    stepChannel('the grid position of each row’s best-matching unit', valueTypes.int32(['n', 2])),
  ),
}

/** What a fit by multidimensional scaling can report. */
export interface MdsFitChannels extends PrefixedChannels<'solver', SmacofChannels> {}

/** The fit channels of `mds`. */
export const MDS_FIT: ChannelTable<MdsFitChannels> = {
  ...prefixChannels('solver', smacofChannels),
  'solver/change': onlyWhen('a SMACOF variant', smacofChannels.change),
}

/** What a fit by PaCMAP can report. */
export interface PacmapFitChannels extends PrefixedChannels<'solver', PacmapChannels> {}

/** The fit channels of `pacmap`. */
export const PACMAP_FIT: ChannelTable<PacmapFitChannels> = {
  ...prefixChannels('solver', pacmapChannels),
}

/** What a fit by TriMap can report. */
export interface TrimapFitChannels extends PrefixedChannels<'solver', TrimapChannels> {}

/** The fit channels of `trimap`. */
export const TRIMAP_FIT: ChannelTable<TrimapFitChannels> = {
  ...prefixChannels('solver', trimapChannels),
}

/** What a fit by t-SNE can report. */
export interface TsneFitChannels extends PrefixedChannels<'solver', TsneChannels> {
  /** The calibrated bandwidth of each row's Gaussian, written once as the run ends. */
  readonly 'solver/bandwidth': Tensor<'float64'>
}

/** The fit channels of `tsne`. */
export const TSNE_FIT: ChannelTable<TsneFitChannels> = {
  'solver/bandwidth': onceChannel(
    "each row's bandwidth sigma, found so that its neighbours have the perplexity asked for",
    valueTypes.float64(['rows']),
  ),
  ...prefixChannels('solver', tsneChannels),
}

/** What a fit by UMAP can report. */
export interface UmapFitChannels extends PrefixedChannels<'solver', UmapChannels> {
  /** The scale of each row's memberships, written once as the run ends. */
  readonly 'solver/sigma': Tensor<'float64'>
  /** The distance to each row's nearest neighbour, taken off before the scale, written once as the run ends. */
  readonly 'solver/rho': Tensor<'float64'>
}

/** The fit channels of `umap`. */
export const UMAP_FIT: ChannelTable<UmapFitChannels> = {
  'solver/sigma': onceChannel(
    "each row's sigma, found so that its memberships sum to log2 of the neighbours",
    valueTypes.float64(['rows']),
  ),
  'solver/rho': onceChannel("the distance to each row's nearest neighbour", valueTypes.float64(['rows'])),
  ...prefixChannels('solver', umapChannels),
}

/** What a fit of a self-organising map can report. */
export interface SomFitChannels extends PrefixedChannels<'solver', SomChannels> {}

/** The fit channels of `selfOrganisingMap`. */
export const SOM_FIT: ChannelTable<SomFitChannels> = {
  ...prefixChannels('solver', somChannels),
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
