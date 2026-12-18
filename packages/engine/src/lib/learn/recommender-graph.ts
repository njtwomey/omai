/**
 * LightGCN (He et al. 2020), the recommender on the graph of who took what: every user and item has a vector, each
 * layer replaces a node's vector by the degree-weighted sum of its neighbours' with no weights and no activation, a
 * node is described by the mean of all layers, and the score of an item for a user is the dot product. The vectors at
 * layer 0 are the only thing learnt, by Bayesian personalised ranking (`lightGcnAlgorithm`, `lightGcnRecommender`).
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import { bpr } from '../losses/index.ts'
import { gcnNorm } from '../nn/index.ts'
import { fromCoo, spmm } from '../numerics/sparse/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  greater,
  item,
  matmul,
  mean,
  mul,
  reshape,
  square,
  stack,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { indices, logOf, noRows, pairsTaken, userOf, verbsOf } from './_recommender.ts'
import {
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from './bases/observable.ts'
import type { LearnData } from './estimator.ts'
import type { RecommenderVerbs } from './recommender.ts'

/** Who took what: pair `k` says that user `rows[k]` took item `cols[k]`. */
export interface UserItemPairs {
  readonly users: number
  readonly items: number
  readonly rows: readonly number[]
  readonly cols: readonly number[]
}

/** Training triples of Bayesian personalised ranking: a user, an item they took and one they did not. */
export interface RankingTriples {
  readonly users: TensorLike
  readonly positive: TensorLike
  readonly negative: TensorLike
}

/** The bipartite graph of the pairs, both ways, with the symmetric weights `1 / sqrt(deg_u deg_i)`. */
function smoothing(pairs: UserItemPairs): (h: Value) => Value {
  const items = pairs.cols.map((j) => pairs.users + j)
  const source = [...pairs.rows, ...items]
  const target = [...items, ...pairs.rows]
  const nodes = pairs.users + pairs.items
  const norm = gcnNorm(asTensor([source, target], 'int32'), nodes, { addSelfLoops: false })
  // Row = receiving node, column = sending node, so a layer is one sparse product.
  const adjacency = fromCoo(target, source, norm.weight, [nodes, nodes])
  return (h) => spmm(adjacency, h)
}

const layersOf = (embeddings: Value, smooth: (h: Value) => Value, layers: number): Value => {
  const all: Value[] = [embeddings]
  for (let k = 0; k < layers; k++) all.push(smooth(all[k] as Value))
  return stack(all, 0)
}

/**
 * The vectors of every node after each layer of LightGCN: layer 0 is what was given, and layer `k + 1` gives each
 * node `sum_{m in N(n)} e_m / sqrt(deg_n deg_m)` of layer `k`. A node with no pair is 0 after layer 0.
 *
 * @param embeddings - `[users + items, rank]`, users first.
 * @param pairs - Who took what.
 * @param layers - The number of layers.
 * @returns `[layers + 1, users + items, rank]`, differentiable in the embeddings.
 * @index function LightGCN propagation over the user-item graph.
 * @example
 * ```ts
 * import { lightGcnPropagate } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * // One user who took one item: they swap vectors.
 * const out = lightGcnPropagate([[1], [3]], { users: 1, items: 1, rows: [0], cols: [0] }, 1)
 * toArray(out) // => [[[1], [3]], [[3], [1]]]
 * ```
 */
export function lightGcnPropagate(embeddings: TensorLike, pairs: UserItemPairs, layers: number): Value {
  const e = asTensor(embeddings, 'float64') as Value
  if (e.shape.length !== 2 || e.shape[0] !== pairs.users + pairs.items)
    throw new OmaiError('shape', `lightGcnPropagate: embeddings must be [${pairs.users + pairs.items}, rank]`)
  return layersOf(e, smoothing(pairs), layers)
}

/** The loss of a batch of triples and what it was made from. */
export interface LightGcnLoss {
  /** The mean ranking loss plus the penalty. */
  readonly loss: Value
  /** `[layers + 1, nodes, rank]`. */
  readonly layers: Value
  /** The score of each triple's taken item and of its other item `[triples]`. */
  readonly positive: Value
  readonly negative: Value
}

function lossOf(
  embeddings: Value,
  smooth: (h: Value) => Value,
  users: number,
  triples: RankingTriples,
  layers: number,
  lambda: number,
): LightGcnLoss {
  const all = layersOf(embeddings, smooth, layers)
  const final = mean(all, 0)
  const u = triples.users
  const i = add(users, triples.positive)
  const j = add(users, triples.negative)
  const eu = take(final, u, 0)
  const positive = sum(mul(eu, take(final, i, 0)), 1)
  const negative = sum(mul(eu, take(final, j, 0)), 1)
  const count = positive.shape[0] ?? 1
  // The penalty is on the learnt vectors of the batch, at layer 0.
  const own = (at: TensorLike): Value => sum(square(take(embeddings, at, 0)))
  const penalty = add(add(own(u), own(i)), own(j))
  return { loss: add(bpr(positive, negative), mul(lambda / (2 * count), penalty)), layers: all, positive, negative }
}

/**
 * The training loss of LightGCN on a batch of triples: `mean(softplus(s_neg - s_pos))` with the scores taken from the
 * layer-averaged vectors, plus `lambda / (2 triples)` times the squared layer-0 vectors of the batch.
 *
 * @param embeddings - The layer-0 vectors `[users + items, rank]`.
 * @param pairs - Who took what.
 * @param triples - Users, the items they took and items they did not.
 * @param options - The number of layers (default 3) and the penalty (default 1e-4).
 * @returns The loss, the layers and both scores of each triple.
 * @example
 * ```ts
 * import { lightGcnLoss } from 'omai-engine/learn'
 * import { item } from 'omai-engine/tensor'
 * const pairs = { users: 1, items: 2, rows: [0], cols: [0] }
 * const triples = { users: [0], positive: [0], negative: [1] }
 * item(lightGcnLoss([[0], [0], [0]], pairs, triples).loss) === Math.LN2 // => true
 * ```
 */
export function lightGcnLoss(
  embeddings: TensorLike,
  pairs: UserItemPairs,
  triples: RankingTriples,
  options: { readonly layers?: number; readonly lambda?: number } = {},
): LightGcnLoss {
  const e = asTensor(embeddings, 'float64') as Value
  return lossOf(e, smoothing(pairs), pairs.users, triples, options.layers ?? 3, options.lambda ?? 1e-4)
}

/** Options of {@link lightGcnAlgorithm}. */
export interface LightGcnOptions {
  /** The length of each vector (default 32). */
  readonly rank?: number
  /** The number of propagation layers (default 3; 0 is plain factorisation by ranking). */
  readonly layers?: number
  /** The penalty on the layer-0 vectors (default 1e-4). */
  readonly lambda?: number
  /** The step size (default 0.01). */
  readonly learningRate?: number
  /** The `optimisers` option (default Adam). */
  readonly optimiser?: SpaceValue
  /** The standard deviation of the Gaussian start (default 0.1). */
  readonly initScale?: number
}

/** The state of {@link lightGcnAlgorithm}. */
export interface LightGcnState {
  /** The learnt layer-0 vectors `[users + items, rank]`. */
  readonly embeddings: Tensor<'float64'>
  readonly memory: unknown
  /** `[layers + 1, users + items, rank]` of these embeddings. */
  readonly layers: Tensor<'float64'>
  /** The loss on the last batch, at these embeddings. */
  readonly objective: number
  /** The share of the last batch whose taken item scores above the other. */
  readonly auc: number
}

/** What {@link lightGcnAlgorithm} writes. */
export interface LightGcnChannels {
  readonly objective: RealSteps
  readonly auc: RealSteps
  readonly userFactors: TensorSteps<'float64'>
  readonly itemFactors: TensorSteps<'float64'>
  readonly layers: TensorSteps<'float64'>
}

/**
 * The channels of {@link lightGcnAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lightGcnChannels } from 'omai-engine/learn'
 * Object.keys(lightGcnChannels) // => ['objective', 'auc', 'userFactors', 'itemFactors', 'layers']
 * ```
 */
export const lightGcnChannels: ChannelTable<LightGcnChannels> = {
  objective: stepChannels.real('the ranking loss plus the penalty on the batch', 'lower'),
  auc: stepChannels.real('the share of the batch with the taken item scored higher', 'higher'),
  userFactors: stepChannels.float64('the layer-averaged user vectors', 'users', 'rank'),
  itemFactors: stepChannels.float64('the layer-averaged item vectors', 'items', 'rank'),
  layers: stepChannels.float64('every node after each layer, users first', 'layers', 'nodes', 'rank'),
}

/**
 * Train LightGCN: one step draws for every pair an item its user did not take, and moves the layer-0 vectors down the
 * gradient of the ranking loss through all the layers.
 *
 * @param pairs - Who took what, each pair once.
 * @param options - Vectors, layers, penalty and optimiser.
 * @returns The algorithm.
 * @throws OmaiError with code `value` when no user has an item they did not take.
 * @index algorithm LightGCN graph recommender trained by ranking.
 * @example
 * ```ts
 * import { lightGcnAlgorithm } from 'omai-engine/learn'
 * lightGcnAlgorithm({ users: 2, items: 2, rows: [0, 1], cols: [0, 1] }, { rank: 4 }).name // => 'light-gcn'
 * ```
 */
export function lightGcnAlgorithm(
  pairs: UserItemPairs,
  options: LightGcnOptions = {},
): Algorithm<LightGcnState, keyof LightGcnChannels> {
  const rank = options.rank ?? 32
  const layers = options.layers ?? 3
  const lambda = options.lambda ?? 1e-4
  const nodes = pairs.users + pairs.items
  const scale = options.initScale ?? 0.1
  const option = completeOption(optimisers, options.optimiser ?? { kind: 'adam' })
  const tx: GradientTransformation = optimisers.make(option)(options.learningRate ?? 0.01)
  const smooth = smoothing(pairs)
  // The items each user has no pair with, from which the other item of a triple is drawn.
  const have = Array.from({ length: pairs.users }, () => new Set<number>())
  for (const [k, u] of pairs.rows.entries()) have[u]?.add(pairs.cols[k] ?? 0)
  const everyItem = Array.from(toFlat(arange(0, pairs.items)))
  const unseen = have.map((set) => everyItem.filter((j) => !set.has(j)))
  const usable = pairs.rows.map((_, k) => k).filter((k) => (unseen[pairs.rows[k] ?? 0]?.length ?? 0) > 0)
  if (usable.length === 0) throw new OmaiError('value', 'lightGcn: no user has an item they did not take')
  const users = indices(usable.map((k) => pairs.rows[k] ?? 0))
  const positive = indices(usable.map((k) => pairs.cols[k] ?? 0))
  const draw = (key: Key): RankingTriples => {
    const u = toFlat(uniform(key, [usable.length]))
    const negative = usable.map((k, t) => {
      const pool = unseen[pairs.rows[k] ?? 0] as number[]
      return pool[Math.floor((u[t] ?? 0) * pool.length)] as number
    })
    return { users, positive, negative: indices(negative) }
  }
  const measure = (embeddings: Tensor<'float64'>, triples: RankingTriples) => {
    const at = lossOf(embeddings, smooth, pairs.users, triples, layers, lambda)
    return {
      layers: at.layers as Tensor<'float64'>,
      objective: item(at.loss as Tensor),
      auc: item(mean(where(greater(at.positive, at.negative), 1, 0)) as Tensor),
    }
  }
  const final = (s: LightGcnState): Tensor<'float64'> => mean(s.layers, 0) as Tensor<'float64'>
  return {
    name: 'light-gcn',
    config: { rank, layers, lambda, users: pairs.users, items: pairs.items } as Json,
    schema: channels({
      metrics: {
        objective: { description: lightGcnChannels.objective.description, quantity: 'objective', direction: 'lower' },
        auc: { description: lightGcnChannels.auc.description, direction: 'higher' },
      },
      tensors: {
        userFactors: {
          role: 'state',
          description: lightGcnChannels.userFactors.description,
          shape: [pairs.users, rank],
        },
        itemFactors: {
          role: 'state',
          description: lightGcnChannels.itemFactors.description,
          shape: [pairs.items, rank],
        },
        layers: { role: 'state', description: lightGcnChannels.layers.description, shape: [layers + 1, nodes, rank] },
      },
    }),
    init: (key) => {
      const embeddings = mul(normal(foldIn(key, 0), [nodes, rank]), scale) as Tensor<'float64'>
      return { embeddings, memory: tx.init({ embeddings }), ...measure(embeddings, draw(foldIn(key, 1))) }
    },
    step: (s, ctx) => {
      const triples = draw(ctx.key)
      const gradient = valueAndGrad(
        (p: { embeddings: Value }) => lossOf(p.embeddings, smooth, pairs.users, triples, layers, lambda).loss,
      )({ embeddings: s.embeddings }).grad
      const update = tx.update(gradient, s.memory as never, { embeddings: s.embeddings })
      const next = applyUpdates({ embeddings: s.embeddings }, update.updates) as { embeddings: Tensor<'float64'> }
      return { embeddings: next.embeddings, memory: update.state, ...measure(next.embeddings, triples) }
    },
    done: (s) => divergedIfNotFinite(s.objective),
    observe: (s): ObservationOf<LightGcnChannels> => {
      const all = reshape(final(s), [nodes, rank])
      return {
        metrics: { objective: s.objective, auc: s.auc },
        tensors: {
          userFactors: { role: 'state' as const, value: take(all, arange(0, pairs.users), 0) as Tensor },
          itemFactors: { role: 'state' as const, value: take(all, arange(pairs.users, nodes), 0) as Tensor },
          layers: { role: 'state' as const, value: s.layers },
        },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as LightGcnState,
  }
}

/** The hyperparameters of {@link lightGcnRecommender}. */
export interface LightGcnHyper {
  /** The length of each vector (default 32). */
  readonly rank: number
  /** The number of propagation layers (default 3). */
  readonly layers: number
  /** The penalty on the layer-0 vectors (default 1e-4). */
  readonly lambda: number
  /** The step size (default 0.01). */
  readonly learningRate: number
  /** Steps, each over every pair once (default 100). */
  readonly epochs: number
  /** The `optimisers` option (default Adam). */
  readonly optimiser: SpaceValue
}

/** The fitted parameters of {@link lightGcnRecommender}. */
export type LightGcnParams = {
  readonly nItems: number
  readonly history: number[][]
  readonly rank: number
  /** The layer-averaged user vectors `[users, rank]`, flat. */
  readonly userFactors: number[]
  /** The layer-averaged item vectors `[items, rank]`, flat. */
  readonly itemFactors: number[]
}

/** The type of {@link lightGcnRecommender}. */
export type LightGcnRecommender = ObservableEstimator<
  LightGcnHyper,
  LightGcnState,
  LightGcnParams,
  RecommenderVerbs,
  string,
  NoAnswers,
  LightGcnChannels,
  NoChannels
>

/**
 * LightGCN as a recommender. `session` steps through the training; the loss, the share of triples ranked rightly, the
 * vectors and every layer of the propagation can be recorded (`lightGcnChannels`).
 *
 * @param hyper - The vectors, layers, penalty, step size, steps and optimiser.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator LightGCN recommender on the user-item graph.
 * @example
 * ```ts
 * import { lightGcnRecommender } from 'omai-engine/learn'
 * const x = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2], [3, 3], [4, 2]]
 * const fitted = lightGcnRecommender({ rank: 4, layers: 1 }).fit({ x })
 * fitted.recommend(2, 1).items // => [1]
 * ```
 */
export function lightGcnRecommender(hyper: Partial<LightGcnHyper> = {}): LightGcnRecommender {
  const defaults: LightGcnHyper = {
    rank: 32,
    layers: 3,
    lambda: 1e-4,
    learningRate: 0.01,
    epochs: 100,
    optimiser: { kind: 'adam' },
  }
  const complete = (h: Partial<LightGcnHyper>): LightGcnHyper => ({
    ...defaults,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? defaults.optimiser),
  })
  const pairsOf = (data: LearnData): { pairs: UserItemPairs; history: number[][] } => {
    const log = logOf(data, 'lightGcnRecommender')
    const taken = pairsTaken(log)
    return {
      pairs: { users: log.history.length, items: log.nItems, rows: taken.users, cols: taken.items },
      history: log.history,
    }
  }
  return observable<
    LightGcnHyper,
    LightGcnState,
    LightGcnParams,
    RecommenderVerbs,
    string,
    NoAnswers,
    LightGcnChannels,
    NoChannels
  >(
    {
      name: 'learn/light-gcn-recommender',
      kind: 'other',
      channels: { fit: lightGcnChannels, predict: NO_CHANNELS },
      defaults,
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          rank: int(1, 512, { default: h.rank, label: 'vector length' }),
          layers: int(0, 16, { default: h.layers, label: 'layers' }),
          lambda: real(0, 10, { default: h.lambda, label: 'penalty' }),
          learningRate: real(1e-5, 1, { default: h.learningRate, log: true, label: 'step size' }),
          epochs: int(1, 10_000, { default: h.epochs, label: 'steps' }),
          optimiser: optimisers.space,
        }),
      algorithm: (data, h) => lightGcnAlgorithm(pairsOf(data).pairs, h),
      maxSteps: (h) => h.epochs,
      params: (s, data, h) => {
        const { pairs, history } = pairsOf(data)
        const all = mean(s.layers, 0) as Tensor<'float64'>
        const flat = toFlat(all)
        return {
          nItems: pairs.items,
          history,
          rank: h.rank,
          userFactors: Array.from(flat.slice(0, pairs.users * h.rank)),
          itemFactors: Array.from(flat.slice(pairs.users * h.rank)),
        }
      },
      chain: () => noRows,
      verbs: lightGcnVerbs,
      records: () => [],
    },
    complete(hyper),
  )
}

function lightGcnVerbs(p: LightGcnParams): RecommenderVerbs {
  const users = reshape(asTensor(p.userFactors, 'float64'), [p.history.length, p.rank])
  const items = reshape(asTensor(p.itemFactors, 'float64'), [p.nItems, p.rank])
  return verbsOf(p, 'lightGcnRecommender', (user) => {
    userOf(p, user, 'lightGcnRecommender')
    return matmul(items, reshape(take(users, indices([user]), 0), [p.rank])) as Tensor<'float64'>
  })
}
