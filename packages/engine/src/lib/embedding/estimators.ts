/**
 * The node embeddings as estimators with typed observables: node2vec and DeepWalk on a graph given by its adjacency
 * matrix, and the Poincare embedding of a hierarchy given by its related pairs. A fitted embedding answers for node
 * ids: `transform` reads their vectors. The trainings are `node2vecEmbedding` and `poincareEmbedding`.
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import {
  type Chain,
  type LearnData,
  NO_CHANNELS,
  type NoChannels,
  type SteppedEstimator,
  type SteppedLoop,
  steppedEstimator,
  type TransformerAnswers,
  timedSteps,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { fromAdjacency } from '../graph/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike, take, toArray, toFlat } from '../tensor/index.ts'
import {
  type ChannelTable,
  type Contract,
  derived,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  type Tracer,
  type TraceTarget,
  tee,
} from '../trace/index.ts'
import { type Node2VecEmbedding, type Node2VecEmbeddingOptions, node2vecTraining } from './graph-embedding.ts'
import {
  type PoincareEmbeddingOptions,
  type PoincareState,
  poincareAlgorithm,
  poincareEmbedding,
} from './hyperbolic.ts'
import { word2vecSgdChannels } from './word2vec.ts'

/** The hyperparameters of {@link node2vec}. */
export interface Node2vecHyper extends Omit<Node2VecEmbeddingOptions, keyof TraceTarget> {
  /** Read the adjacency matrix as a directed graph (default false). */
  readonly directed?: boolean
  /** The seed of the walks and the training, when a fit is given no key (default 0). */
  readonly seed?: number
}

/** What a fit of node2vec records: the skip-gram solver's quantities at every step. */
export interface Node2vecFitChannels {
  /** The loss of the step's pairs. */
  readonly 'solver/loss': RealSteps
  /** The learning rate of the step. */
  readonly 'solver/lr': RealSteps
  /** The largest change of a weight in the step. */
  readonly 'solver/change': RealSteps
}

const NODE2VEC_FIT: ChannelTable<Node2vecFitChannels> = {
  'solver/loss': word2vecSgdChannels.loss,
  'solver/lr': word2vecSgdChannels.lr,
  'solver/change': word2vecSgdChannels.change,
}

/** The learnt parameters of a node2vec embedding. */
export type Node2vecParams = {
  /** The node vectors, one row per node `[n][d]`. */
  readonly embedding: number[][]
  /** The context vectors `[n][d]`. */
  readonly contexts: number[][]
  /** The skip-gram loss at the end. */
  readonly loss: number
}

/** The learnt parameters of a hyperbolic embedding. */
export type HyperbolicEmbeddingParams = {
  /** The points `[n][d]` (`[n][d + 1]` on the hyperboloid). */
  readonly embedding: number[][]
  /** The mean loss per pair of each epoch. */
  readonly loss: number[]
}

/** The verbs of a fitted node embedding. */
export interface NodeEmbeddingVerbs {
  /** The vectors of the given node ids `[queries, d]`. */
  readonly transform: (nodes: TensorLike) => Tensor
}

/** A node embedding with observables: `H` its hyperparameters, `P` its parameters and `F` what its fit records. */
export type NodeEmbeddingEstimator<
  H extends object,
  P extends Node2vecParams | HyperbolicEmbeddingParams,
  F,
> = SteppedEstimator<H, P, NodeEmbeddingVerbs, TransformerAnswers, F, NoChannels>

// The rows of an embedding at node ids.
const lookup = (embedding: readonly (readonly number[])[], nodes: TensorLike): Tensor => {
  const ids = Int32Array.from(toFlat(asTensor(nodes)))
  if (ids.some((i) => i < 0 || i >= embedding.length))
    throw new OmaiError('value', `node embedding: a node id is outside [0, ${embedding.length})`)
  return take(asTensor(embedding), fromStorage(ids, [ids.length], 'int32'), 0) as Tensor
}

// The rows of the training "data" are a graph or pairs, not nodes to look up: the embedding of a step is the table.
const tableContract = <S>(loop: SteppedLoop<S, Node2vecParams | HyperbolicEmbeddingParams>): Contract<S, string> => ({
  'model/embedding': derived<S>({
    description: 'the vector of every node at this step [nodes, dimensions]',
    compute: (s) => loop.params(s).embedding,
  }),
})

// A query reads rows of the table: there is nothing between the ids and the vectors to report.
const reading =
  (p: { readonly embedding: readonly (readonly number[])[] }): Chain<TransformerAnswers, NoChannels> =>
  (x, step) => ({ answers: { transformed: step('transformed', () => lookup(p.embedding, x)) }, channels: {} })

/**
 * node2vec and DeepWalk as an estimator: the rows of `x` are the adjacency matrix of a graph; biased walks from every
 * node are fed to the skip-gram trainer ({@link node2vecEmbedding}). It records the trainer's loss, rate and largest
 * change at every step.
 *
 * @param hyper - The walks, window, dimension, negatives and epochs, whether the graph is directed, and the seed.
 * @returns The estimator.
 * @concept node-embeddings
 * @index estimator node2vec and DeepWalk node vectors from a graph's adjacency matrix.
 * @example
 * ```ts
 * import { node2vec } from 'omai-engine/embedding'
 * const ring = [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
 * node2vec({ dimension: 3, walksPerNode: 2, length: 6, window: 2 }).fit({ x: ring }).transform([0, 2]).shape // => [2, 3]
 * ```
 */
export function node2vec(
  hyper: Node2vecHyper = {},
): NodeEmbeddingEstimator<Node2vecHyper, Node2vecParams, Node2vecFitChannels> {
  checkOptions('embedding/node2vec', hyper, {
    directed: 'boolean',
    seed: 'number',
    epochs: 'number',
    window: 'number',
    q: 'number',
    weighted: 'boolean',
    dimension: 'number',
    negatives: 'number',
    p: 'number',
    walksPerNode: 'number',
    length: 'number',
  })
  return steppedEstimator<
    Node2vecHyper,
    Node2vecParams,
    NodeEmbeddingVerbs,
    TransformerAnswers,
    Node2vecFitChannels,
    NoChannels,
    unknown
  >(
    {
      name: 'embedding/node2vec',
      kind: 'transformer',
      defaults: hyper,
      channels: { fit: NODE2VEC_FIT, predict: NO_CHANNELS },
      fit: (data, h, options, report) => {
        const graph = fromAdjacency(data.x, { directed: h.directed ?? false })
        const heard: Tracer = {
          enabled: true,
          emit: (event) => {
            if (event.type !== 'metric') return
            const at = report.at(event.step)
            if (event.name === 'loss') at('solver/loss', () => event.value)
            else if (event.name === 'lr') at('solver/lr', () => event.value)
            else if (event.name === 'change') at('solver/change', () => event.value)
          },
        }
        // The run is heard for the report and kept under the fit's own run.
        const tracer = options.parent === undefined ? heard : tee(heard, options.parent.adopt('node2vec'))
        // As `node2vecEmbedding` runs it, with the steps timed.
        const training = node2vecTraining(
          graph,
          h,
          resolveKey({ key: options.key, seed: h.seed, ctx: options.ctx }, 'node2vec'),
        )
        const { state } = runAlgorithm(timedSteps(training.algorithm, report.span), {
          tracer,
          key: training.key,
          maxSteps: training.maxSteps,
        })
        return node2vecParams(training.embedding(state))
      },
      chain: reading,
      verbs: (_p, _h, chain) => ({ transform: (nodes) => chain(nodes).answers.transformed() }),
    },
    {
      quantities: { 'solver/loss': 'objective', 'solver/change': 'change' },
      contract: tableContract,
      open: (data, h, options) => {
        const graph = fromAdjacency(data.x, { directed: h.directed ?? false })
        const training = node2vecTraining(
          graph,
          h,
          resolveKey({ key: options.key, seed: h.seed, ctx: options.ctx }, 'node2vec'),
        )
        return {
          algorithm: training.algorithm,
          params: (s) => node2vecParams(training.embedding(s)),
          observe: (s) => {
            const metrics = training.algorithm.observe?.(s, 0).metrics ?? {}
            return {
              'solver/loss': metrics['loss'],
              'solver/lr': metrics['lr'],
              'solver/change': metrics['change'],
            }
          },
          key: training.key,
          maxSteps: training.maxSteps,
        }
      },
    },
    hyper,
  )
}

const node2vecParams = (fitted: Node2VecEmbedding): Node2vecParams => ({
  embedding: toArray(fitted.vectors as Tensor) as number[][],
  contexts: toArray(fitted.contexts as Tensor) as number[][],
  loss: fitted.loss,
})

/** The hyperparameters of {@link hyperbolicEmbedding}. */
export interface HyperbolicEmbeddingHyper extends Omit<PoincareEmbeddingOptions, keyof TraceTarget> {
  /** The number of nodes (default one more than the largest id among the pairs). */
  readonly nodes?: number
  /** The seed of the start, the order and the negatives, when a fit is given no key (default 0). */
  readonly seed?: number
}

/** What a fit of a hyperbolic embedding records at every epoch. */
export interface HyperbolicFitChannels {
  /** The mean loss per pair of the epoch. */
  readonly 'solver/loss': RealSteps
  /** The points after the epoch. */
  readonly 'solver/embedding': TensorSteps
}

const HYPERBOLIC_FIT: ChannelTable<HyperbolicFitChannels> = {
  'solver/loss': stepChannels.real('the mean loss per pair of the epoch', 'lower'),
  'solver/embedding': stepChannels.float64('the points after the epoch', 'nodes', 'dimensions'),
}

/**
 * Poincare embeddings as an estimator: the rows of `x` are the related pairs `[u, v]` of a relation, such as the
 * is-a pairs of a taxonomy, fitted by Riemannian SGD ({@link poincareEmbedding}) in the ball, on the hyperboloid or in
 * flat space. It records the loss and the points at every epoch.
 *
 * @param hyper - The options of {@link poincareEmbedding}, the number of nodes and the seed.
 * @returns The estimator.
 * @throws OmaiError with code `shape` unless `x` is a matrix of pairs.
 * @concept hyperbolic-geometry
 * @index estimator Poincare or Lorentz embedding of a hierarchy from its related pairs.
 * @example
 * ```ts
 * import { hyperbolicEmbedding } from 'omai-engine/embedding'
 * const isA = [[1, 0], [2, 0], [3, 1], [4, 1]]
 * const fitted = hyperbolicEmbedding({ dimension: 2, epochs: 3, rate: 0.1, negatives: 2 }).fit({ x: isA })
 * fitted.transform([0, 4]).shape // => [2, 2]
 * ```
 */
export function hyperbolicEmbedding(
  hyper: HyperbolicEmbeddingHyper,
): NodeEmbeddingEstimator<HyperbolicEmbeddingHyper, HyperbolicEmbeddingParams, HyperbolicFitChannels> {
  checkOptions('embedding/hyperbolic', hyper, {
    nodes: 'number',
    seed: 'number',
    epochs: 'number',
    batchSize: 'number',
    rate: 'number',
    geometry: ['euclidean', 'poincare', 'lorentz'],
    dimension: 'number',
    negatives: 'number',
    burnIn: 'number',
    burnInFactor: 'number',
    curvature: 'number',
  })
  return steppedEstimator<
    HyperbolicEmbeddingHyper,
    HyperbolicEmbeddingParams,
    NodeEmbeddingVerbs,
    TransformerAnswers,
    HyperbolicFitChannels,
    NoChannels,
    PoincareState
  >(
    {
      name: 'embedding/hyperbolic',
      kind: 'transformer',
      defaults: hyper,
      channels: { fit: HYPERBOLIC_FIT, predict: NO_CHANNELS },
      fit: (data, h, options, report) => {
        const { pairs, nodes } = relation(data, h)
        const fitted = poincareEmbedding(
          pairs,
          nodes,
          { ...h, ...(options.parent === undefined ? {} : { parent: options.parent }) },
          resolveKey({ key: options.key, seed: h.seed, ctx: options.ctx }, 'hyperbolicEmbedding'),
          (epoch, points, loss) => {
            if (epoch === 0) return
            const at = report.at(epoch)
            at('solver/loss', () => loss)
            at('solver/embedding', () => points as Tensor<'float64'>)
          },
          report.span,
        )
        return { embedding: toArray(fitted.embedding as Tensor) as number[][], loss: fitted.loss }
      },
      chain: reading,
      verbs: (_p, _h, chain) => ({ transform: (ids) => chain(ids).answers.transformed() }),
    },
    {
      quantities: { 'solver/loss': 'objective' },
      contract: tableContract,
      open: (data, h, options) => {
        const { pairs, nodes } = relation(data, h)
        const algorithm = poincareAlgorithm(
          pairs,
          nodes,
          h,
          resolveKey({ key: options.key, seed: h.seed, ctx: options.ctx }, 'hyperbolicEmbedding'),
        )
        return {
          algorithm,
          params: (s) => ({ embedding: toArray(s.embedding as Tensor) as number[][], loss: [...s.loss] }),
          observe: (s) =>
            s.epoch === 0
              ? {}
              : { 'solver/loss': s.loss[s.epoch - 1], 'solver/embedding': s.embedding as Tensor<'float64'> },
          maxSteps: h.epochs,
        }
      },
    },
    hyper,
  )
}

// The related pairs of the data and the number of nodes they are over.
function relation(data: LearnData, h: HyperbolicEmbeddingHyper): { pairs: [number, number][]; nodes: number } {
  const x = asTensor(data.x)
  if (x.shape.length !== 2 || x.shape[1] !== 2)
    throw new OmaiError('shape', 'hyperbolicEmbedding: x must hold the related pairs, [m, 2]')
  const pairs = toArray(x as Tensor) as [number, number][]
  return { pairs, nodes: h.nodes ?? pairs.reduce((largest, [u, v]) => Math.max(largest, u, v), -1) + 1 }
}
