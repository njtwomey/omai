/**
 * Mixture-of-experts layers: a router sends each token to a few of many feed-forward experts, so capacity grows without
 * the cost of running every expert. The routing rules (dense softmax, top-k with an optional capacity, noisy top-k,
 * Switch, expert choice, the soft mixture of Puigcerver et al. and hash routing), the auxiliary load-balancing, router
 * z- and importance losses, and the `MixtureOfExperts` layer (with shared experts) that returns its output with the
 * routing and losses.
 */

import { OmaiError } from '../../base/index.ts'
import { zLoss } from '../../losses/index.ts'
import { foldIn, type Key, normal, randint } from '../../random/index.ts'
import {
  add,
  argsort,
  asTensor,
  concat,
  div,
  fromStorage,
  full,
  isValue,
  matmul,
  mean,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  scatterAdd,
  sliceAxis,
  softmax,
  square,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
  type Value,
  variance,
} from '../../tensor/index.ts'
import { softplus } from '../functional/activations.ts'
import { Composite, ModuleList } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { type ApplyContext, initKey, isTraining, type Module, type Params } from '../module/module.ts'
import { FeedForward, GatedFeedForward } from './transformer.ts'

const fl = (x: TensorLike): Value => promoteFloat(x)[0] as Value

/** A routing decision for T tokens and E experts. */
export interface Routing {
  /** Combine weights `[T, E]`, zero where a token is not sent to an expert. */
  readonly weights: Value
  /** The router's probabilities `[T, E]` (softmax of the logits). */
  readonly probs: Value
  /** 1 where a token is dispatched to an expert, `[T, E]` (concrete). */
  readonly dispatch: Tensor
  /**
   * 1 where the router asked for the pair, `[T, E]` (concrete), before any capacity limit: the same as `dispatch` unless
   * an expert was full, so the requests that were dropped are `requested - dispatch`.
   */
  readonly requested: Tensor
}

const dispatchOf = (rows: readonly (readonly number[])[], t: number, e: number): Tensor => {
  const d = new Float64Array(t * e)
  for (const [i, experts] of rows.entries()) for (const j of experts) d[i * e + j] = 1
  return fromStorage(d, [t, e], 'float64')
}

/** The k largest entries of each row of a concrete matrix. */
const topRows = (scores: Tensor, k: number): number[][] => {
  const [t = 0, e = 0] = scores.shape
  const order = toFlat(argsort(scores, -1, true))
  return Array.from({ length: t }, (_, i) => order.slice(i * e, i * e + k))
}

/** How an expert that is full chooses among the tokens that asked for it: the first in token order, or the highest router probability. */
export type CapacityPriority = 'order' | 'score'

/**
 * The pairs of a request matrix `[T, E]` an expert keeps when it takes at most `capacity` tokens, chosen by token order
 * or by the router's probability (ties by token order). The matrices are small and concrete and the count per expert is
 * sequential, so this works on raw buffers.
 */
function capped(requested: Tensor, probs: Tensor, capacity: number, priority: CapacityPriority): Tensor {
  if (!Number.isInteger(capacity) || capacity < 0)
    throw new OmaiError('value', `routing: capacity must be a non-negative integer, got ${capacity}`)
  const [t = 0, e = 0] = requested.shape
  const asked = toFlat(requested)
  const p = toFlat(probs)
  const kept = new Float64Array(t * e)
  for (let j = 0; j < e; j++) {
    const tokens: number[] = []
    for (let i = 0; i < t; i++) if ((asked[i * e + j] ?? 0) > 0) tokens.push(i)
    if (priority === 'score') tokens.sort((a, b) => (p[b * e + j] ?? 0) - (p[a * e + j] ?? 0) || a - b)
    for (const i of tokens.slice(0, capacity)) kept[i * e + j] = 1
  }
  return fromStorage(kept, [t, e], 'float64')
}

/**
 * Dense softmax routing (soft mixtures): every token goes to every expert with its router probability.
 *
 * @param logits - Router logits `[T, E]`.
 * @returns The routing.
 * @concept mixture-of-experts
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.softmaxRouting([[0, 0]]).weights) // => [[0.5, 0.5]]
 * ```
 */
export function softmaxRouting(logits: TensorLike): Routing {
  const z = fl(logits)
  const probs = softmax(z, -1)
  const [t = 0, e = 0] = z.shape
  const all = fromStorage(new Float64Array(t * e).fill(1), [t, e], 'float64')
  return { weights: probs, probs, dispatch: all, requested: all }
}

/**
 * Top-k routing (GShard, Mixtral): each token goes to its k most probable experts, with the probabilities renormalised
 * over those k (the softmax of the kept logits). With a `capacity`, an expert takes at most that many of the tokens that
 * chose it (the first in token order, or those with the highest router probability): `dispatch` marks the pairs kept,
 * `requested` the pairs asked for, and a dropped pair has weight zero while the others keep theirs (the token passes the
 * expert by through the residual connection, and the weights are not renormalised over what was kept).
 *
 * @param logits - Router logits `[T, E]`.
 * @param k - Experts per token.
 * @param options - `normalise` (default true) the requested weights to sum to one; `capacity` (tokens per expert, no limit by
 *   default) and `priority` (`'order'`, the default, or `'score'`) for which tokens a full expert keeps.
 * @returns The routing.
 * @throws OmaiError with code `value` for a `k` outside [1, E] or a capacity that is not a non-negative integer.
 * @concept mixture-of-experts
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.topKRouting([[2, 0, 1]], 1).weights) // => [[1, 0, 0]]
 * // Both tokens choose expert 0, which takes one: the second is dropped.
 * toArray(blocks.topKRouting([[2, 0], [1, 0]], 1, { capacity: 1 }).dispatch) // => [[1, 0], [0, 0]]
 * ```
 */
export function topKRouting(
  logits: TensorLike,
  k: number,
  options: { readonly normalise?: boolean; readonly capacity?: number; readonly priority?: CapacityPriority } = {},
): Routing {
  const z = fl(logits)
  const [t = 0, e = 0] = z.shape
  if (k < 1 || k > e) throw new OmaiError('value', `topKRouting: k must be in [1, ${e}]`)
  const probs = softmax(z, -1)
  const requested = dispatchOf(topRows(primalOf(z), k), t, e)
  let weights = mul(probs, requested)
  // The requested probabilities are positive, so each row sum is too.
  if (options.normalise ?? true) weights = div(weights, sum(weights, -1, true))
  if (options.capacity === undefined) return { weights, probs, dispatch: requested, requested }
  const dispatch = capped(requested, primalOf(probs), options.capacity, options.priority ?? 'order')
  return { weights: mul(weights, dispatch), probs, dispatch, requested }
}

/**
 * Noisy top-k gating (Shazeer et al. 2017): in training, add Gaussian noise with a learnt, input-dependent scale
 * softplus(noise logits) to the logits before choosing the top k, which spreads the load.
 *
 * @param logits - Router logits `[T, E]`.
 * @param noiseLogits - `[T, E]`, the noise scale before the softplus.
 * @param k - Experts per token.
 * @param options - The key (needed in training) and the training flag.
 * @returns The routing (the noisy logits decide and weight).
 * @reference Shazeer et al. (2017), Outrageously large neural networks: the sparsely-gated mixture-of-experts layer.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * blocks.noisyTopKRouting([[2, 0, 1]], [[0, 0, 0]], 2, { training: false }).dispatch.shape // => [1, 3]
 * ```
 */
export function noisyTopKRouting(
  logits: TensorLike,
  noiseLogits: TensorLike,
  k: number,
  options: {
    readonly key?: Key
    readonly training?: boolean
    readonly capacity?: number
    readonly priority?: CapacityPriority
  } = {},
): Routing {
  const z = fl(logits)
  const limit = {
    ...(options.capacity === undefined ? {} : { capacity: options.capacity }),
    ...(options.priority === undefined ? {} : { priority: options.priority }),
  }
  if (options.training === false) return topKRouting(z, k, limit)
  if (options.key === undefined) throw new OmaiError('value', 'noisyTopKRouting: training needs a key')
  const noisy = add(z, mul(normal(options.key, z.shape), softplus(fl(noiseLogits))))
  return topKRouting(noisy, k, limit)
}

/**
 * Switch routing (Fedus et al. 2022): each token goes to its most probable expert, weighted by that probability; an
 * expert takes at most capacity = ceil(capacityFactor T / E) tokens, the rest are dropped (they pass through the
 * residual connection of the surrounding block).
 *
 * @param logits - Router logits `[T, E]`.
 * @param capacityFactor - Capacity slack (default 1.25).
 * @returns The routing.
 * @reference Fedus, Zoph and Shazeer (2022), Switch transformers.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.switchRouting([[1, 0], [1, 0], [1, 0]], 0.5).dispatch) // => [[1, 0], [0, 0], [0, 0]]
 * ```
 */
export function switchRouting(logits: TensorLike, capacityFactor = 1.25): Routing {
  const z = fl(logits)
  const [t = 0, e = 0] = z.shape
  const probs = softmax(z, -1)
  const capacity = Math.ceil((capacityFactor * t) / e)
  const used = new Array<number>(e).fill(0)
  const first = topRows(primalOf(z), 1)
  const rows = first.map(([j = 0]) => {
    if ((used[j] ?? 0) >= capacity) return []
    used[j] = (used[j] ?? 0) + 1
    return [j]
  })
  const dispatch = dispatchOf(rows, t, e)
  return { weights: mul(probs, dispatch), probs, dispatch, requested: dispatchOf(first, t, e) }
}

/**
 * Expert-choice routing (Zhou et al. 2022): each expert picks the `capacity` tokens with the highest affinity to it,
 * so every expert is fully loaded and a token may go to any number of experts.
 *
 * @param logits - Router logits `[T, E]`.
 * @param capacity - Tokens per expert (default ceil(T / E)).
 * @returns The routing (weights are the token-to-expert softmax at the chosen pairs).
 * @reference Zhou et al. (2022), Mixture-of-experts with expert choice routing.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.expertChoiceRouting([[3, 0], [2, 1], [0, 3]], 1).dispatch) // => [[1, 0], [0, 0], [0, 1]]
 * ```
 */
export function expertChoiceRouting(logits: TensorLike, capacity?: number): Routing {
  const z = fl(logits)
  const [t = 0, e = 0] = z.shape
  const c = Math.min(t, capacity ?? Math.ceil(t / e))
  const probs = softmax(z, -1)
  const p = toFlat(primalOf(probs))
  const d = new Float64Array(t * e)
  for (let j = 0; j < e; j++) {
    const order = Array.from({ length: t }, (_, i) => i).sort(
      (a, b) => (p[b * e + j] ?? 0) - (p[a * e + j] ?? 0) || a - b,
    )
    for (const i of order.slice(0, c)) d[i * e + j] = 1
  }
  const dispatch = fromStorage(d, [t, e], 'float64')
  return { weights: mul(probs, dispatch), probs, dispatch, requested: dispatch }
}

/** The dispatch and combine weights of a soft mixture of experts. */
export interface SoftRouting {
  /** `[T, E p]`: a softmax over the tokens, so each slot is a convex combination of the tokens. */
  readonly dispatch: Value
  /** `[T, E p]`: a softmax over the slots, so each output token is a convex combination of the slot outputs. */
  readonly combine: Value
  readonly numExperts: number
  readonly slotsPerExpert: number
}

/**
 * Soft mixture-of-experts routing (Puigcerver et al. 2024): the router scores every (token, slot) pair, `p` slots to
 * each expert. Each slot's input is a weighted average of all the tokens (the dispatch weights, a softmax over the tokens
 * for each slot), each expert processes its slots, and each output token is a weighted average of all the slot outputs
 * (the combine weights, a softmax over the slots for each token). Nothing is discrete, so there are no dropped tokens and
 * the whole layer is differentiable.
 *
 * @param logits - Router logits `[T, E p]`, one per token and slot (slot `j` belongs to expert `floor(j / p)`).
 * @param slotsPerExpert - Slots per expert, `p`.
 * @returns The dispatch and combine weights.
 * @throws OmaiError with code `value` unless `p` is a positive integer dividing the number of columns.
 * @concept mixture-of-experts
 * @reference Puigcerver et al. (2024), From sparse to soft mixtures of experts.
 * @index function Soft mixture-of-experts routing: dispatch and combine weights over tokens and slots.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // Two tokens, one slot: the slot averages both tokens with weights 0.5, and each token reads the one slot.
 * const soft = blocks.softMixtureRouting([[0], [0]], 1)
 * toArray(soft.dispatch) // => [[0.5], [0.5]]
 * toArray(soft.combine) // => [[1], [1]]
 * ```
 */
export function softMixtureRouting(logits: TensorLike, slotsPerExpert: number): SoftRouting {
  const z = fl(logits)
  const columns = z.shape[1] ?? 0
  if (!Number.isInteger(slotsPerExpert) || slotsPerExpert < 1 || columns % slotsPerExpert !== 0)
    throw new OmaiError(
      'value',
      `softMixtureRouting: ${slotsPerExpert} slots per expert do not divide ${columns} columns`,
    )
  return {
    dispatch: softmax(z, 0),
    combine: softmax(z, -1),
    numExperts: columns / slotsPerExpert,
    slotsPerExpert,
  }
}

/**
 * Hash routing (Roller et al. 2021): token id `ids[t]` goes to expert `table[ids[t]]`, a fixed lookup with no router and
 * no parameters; with a `capacity` each expert keeps the first tokens that hash to it, in token order. The router
 * probabilities are the one-hot lookup, and the weight of a kept token is 1.
 *
 * @param ids - Token ids `[T]`.
 * @param table - The expert of every id `[V]`, integers in [0, E).
 * @param numExperts - The number of experts.
 * @param options - `capacity`: tokens per expert (no limit by default).
 * @returns The routing.
 * @throws OmaiError with code `value` for an id outside the table or a table entry outside [0, E).
 * @concept mixture-of-experts
 * @reference Roller et al. (2021), Hash layers for large sparse models.
 * @index function Hash routing: a fixed table sends each token id to one expert, no router.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.hashRouting([1, 0, 3], [1, 0, 1, 0], 2).dispatch) // => [[1, 0], [0, 1], [1, 0]]
 * ```
 */
export function hashRouting(
  ids: TensorLike,
  table: TensorLike,
  numExperts: number,
  options: { readonly capacity?: number } = {},
): Routing {
  const owner = toFlat(asTensor(table))
  for (const x of owner)
    if (!Number.isInteger(x) || x < 0 || x >= numExperts)
      throw new OmaiError('value', `hashRouting: table entry ${x} is not an expert in [0, ${numExperts})`)
  const tokens = toFlat(asTensor(ids))
  const rows = Array.from(tokens, (id) => {
    const expert = owner[id]
    if (expert === undefined)
      throw new OmaiError('value', `hashRouting: id ${id} is outside the table of ${owner.length}`)
    return [expert]
  })
  const requested = dispatchOf(rows, tokens.length, numExperts)
  const dispatch = options.capacity === undefined ? requested : capped(requested, requested, options.capacity, 'order')
  return { weights: dispatch, probs: requested, dispatch, requested }
}

/** How {@link hashTable} places the ids. */
export type HashTableOptions =
  | { readonly kind: 'random'; readonly key: Key }
  | { readonly kind: 'balanced'; readonly counts: TensorLike }

/**
 * A table for {@link hashRouting}: the expert of every token id. `'random'` draws each id's expert uniformly from the key.
 * `'balanced'` (Roller et al.) goes through the ids from the most frequent to the least (ties by id) and gives each to the
 * expert with the smallest total frequency so far (ties to the lowest expert), so the expected load is as even as the
 * frequencies allow.
 *
 * @param vocabSize - The number of ids, V.
 * @param numExperts - The number of experts, E.
 * @param options - The kind and its key or the id frequencies `[V]`.
 * @returns The table `[V]` of int32 experts.
 * @throws OmaiError with code `value` unless the counts have one entry per id.
 * @concept mixture-of-experts
 * @index function Hash table for hash routing: random, or balanced by token frequency.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toFlat } from 'omai-engine/tensor'
 * // Ids by frequency 10, 7, 7, 3, 2, 1 go to the lighter of two experts: loads 15 and 15.
 * toFlat(blocks.hashTable(6, 2, { kind: 'balanced', counts: [10, 1, 7, 7, 3, 2] })) // => [0, 1, 1, 1, 0, 0]
 * ```
 */
export function hashTable(vocabSize: number, numExperts: number, options: HashTableOptions): Tensor<'int32'> {
  if (options.kind === 'random') return randint(options.key, [vocabSize], 0, numExperts)
  const counts = toFlat(asTensor(options.counts))
  if (counts.length !== vocabSize)
    throw new OmaiError('value', `hashTable: ${counts.length} counts for ${vocabSize} ids`)
  const load = new Float64Array(numExperts)
  const table = new Int32Array(vocabSize)
  const order = Array.from(counts, (c, id) => [c, id] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1])
  for (const [c, id] of order) {
    let lightest = 0
    for (let j = 1; j < numExperts; j++) if ((load[j] ?? 0) < (load[lightest] ?? 0)) lightest = j
    table[id] = lightest
    load[lightest] = (load[lightest] ?? 0) + c
  }
  return fromStorage(table, [vocabSize], 'int32')
}

/**
 * The Switch Transformer's load-balancing loss: E sum_e f_e P_e, with f_e the fraction of tokens dispatched to expert
 * e and P_e its mean router probability; 1 when the load is uniform, larger when it is not.
 *
 * @param routing - A routing decision.
 * @returns The loss (differentiable in the router probabilities).
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { item } from 'omai-engine/tensor'
 * item(blocks.loadBalancingLoss(blocks.topKRouting([[1, 0], [0, 1]], 1))) // => 1
 * ```
 */
export function loadBalancingLoss(routing: Routing): Value {
  const e = routing.probs.shape[1] ?? 1
  const f = mean(routing.dispatch, 0)
  const total = sum(f)
  const fraction = mul(f, div(1, total))
  return mul(sum(mul(fraction, mean(routing.probs, 0))), e)
}

/**
 * The router z-loss of ST-MoE (Zoph et al. 2022): the mean squared log-partition of the router logits, which keeps
 * them small and the routing numerically stable.
 *
 * @param logits - Router logits `[T, E]`.
 * @returns The loss.
 * @reference Zoph et al. (2022), ST-MoE: designing stable and transferable sparse expert models.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { item } from 'omai-engine/tensor'
 * item(blocks.routerZLoss([[0, 0]])) // => 0.4804530139182014
 * ```
 */
export function routerZLoss(logits: TensorLike): Value {
  return zLoss(fl(logits))
}

/**
 * The importance loss of Shazeer et al. (2017): the squared coefficient of variation of each expert's total gate
 * weight over the batch.
 *
 * @param routing - A routing decision.
 * @returns The loss.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { item } from 'omai-engine/tensor'
 * item(blocks.importanceLoss(blocks.softmaxRouting([[0, 0]]))) // => 0
 * ```
 */
export function importanceLoss(routing: Routing): Value {
  const importance = sum(routing.weights, 0)
  return div(variance(importance), square(mean(importance)))
}

/** How a {@link MixtureOfExperts} routes. */
export type RoutingKind = 'softmax' | 'topk' | 'noisy-topk' | 'switch' | 'expert-choice' | 'soft' | 'hash'

/** Options of {@link MixtureOfExperts}. */
export interface MixtureOfExpertsOptions {
  /** Experts per token for top-k routing (default 2). */
  readonly k?: number
  readonly routing?: RoutingKind
  /** Switch routing's capacity factor (default 1.25), or expert-choice's tokens per expert. */
  readonly capacityFactor?: number
  /** For top-k, noisy top-k and hash routing: the most tokens an expert takes (default no limit). */
  readonly capacity?: number
  /** For a `capacity`: which tokens a full expert keeps, the first in token order (default) or the highest router probability. */
  readonly priority?: CapacityPriority
  /** For `routing: 'soft'`: slots per expert (default 1); the router scores every token against every slot. */
  readonly slotsPerExpert?: number
  /** For `routing: 'hash'`: the expert of every token id `[V]` (see {@link hashTable}); the layer is then given the ids with its input. */
  readonly hashTable?: TensorLike
  /** Experts that every token goes through, outside the router (DeepSeekMoE): their outputs are added with weight 1. */
  readonly sharedExperts?: number
  /** Expert hidden width (default 4 dim). */
  readonly hidden?: number
  /** Gated (SwiGLU) experts (default true). */
  readonly gated?: boolean
  /** Custom experts instead of feed-forward blocks. */
  readonly expert?: (i: number) => Module
  readonly key?: Key
}

/** The input of a {@link MixtureOfExperts} layer: the tokens, and for hash routing their ids. */
export type MixtureOfExpertsInput = Value | { readonly x: TensorLike; readonly ids?: TensorLike }

/** The output of a {@link MixtureOfExperts} layer: the output, the routing and its auxiliary losses. */
export interface MixtureOfExpertsOutput {
  readonly output: Value
  /** The routing; for a soft mixture the weight of every token on each expert's slots (rows sum to 1) and an all-ones dispatch. */
  readonly routing: Routing
  /** For a soft mixture, the dispatch and combine weights over tokens and slots. */
  readonly soft?: SoftRouting
  /** The load-balancing loss (add a small multiple to the training loss). */
  readonly balanceLoss: Value
  /** The router z-loss (zero without a router: hash routing). */
  readonly zLoss: Value
  /** Tokens dispatched to each expert (for a soft mixture, the slots it processes). */
  readonly load: readonly number[]
}

/**
 * A sparse mixture-of-experts layer (Shazeer et al. 2017; Switch, GShard, Mixtral): a linear router (`gate`) scores
 * the experts for each token, the routing chooses some, and each expert runs only on the tokens dispatched to it
 * (gathered, processed, and scattered back with their weights), so cost grows with k, not with the number of experts.
 * Returns the load-balancing and z losses for training. `capacity` limits the tokens an expert takes (the rest pass
 * through the residual connection); `routing: 'soft'` is the soft mixture, where the experts process weighted averages
 * of all tokens (slots) and nothing is dropped; `routing: 'hash'` sends each token id to a fixed expert with no router;
 * `sharedExperts` adds experts that every token goes through.
 *
 * @concept mixture-of-experts
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.MixtureOfExperts(8, 4, { k: 2 }).forward(zeros([2, 3, 8])).output.shape // => [2, 3, 8]
 * ```
 */
export class MixtureOfExperts extends Composite<MixtureOfExpertsInput, MixtureOfExpertsOutput> {
  readonly kind = 'MixtureOfExperts'
  readonly dim: number
  readonly numExperts: number
  readonly k: number
  readonly routing: RoutingKind
  readonly capacityFactor: number
  readonly capacity: number | undefined
  readonly priority: CapacityPriority
  readonly slotsPerExpert: number
  readonly sharedExperts: number
  private readonly table: Value | undefined

  constructor(dim: number, numExperts: number, options: MixtureOfExpertsOptions = {}) {
    const key = initKey('MixtureOfExperts', options.key)
    const routing = options.routing ?? 'topk'
    const hidden = options.hidden ?? 4 * dim
    const slots = options.slotsPerExpert ?? 1
    const shared = options.sharedExperts ?? 0
    if (routing === 'hash' && options.hashTable === undefined)
      throw new OmaiError('value', "MixtureOfExperts: routing 'hash' needs a hashTable")
    if (!Number.isInteger(slots) || slots < 1 || !Number.isInteger(shared) || shared < 0)
      throw new OmaiError(
        'value',
        'MixtureOfExperts: slotsPerExpert must be a positive and sharedExperts a non-negative integer',
      )
    const make =
      options.expert ??
      ((i: number): Module =>
        (options.gated ?? true)
          ? new GatedFeedForward(dim, hidden, { key: foldIn(foldIn(key, 2), i) })
          : new FeedForward(dim, hidden, { key: foldIn(foldIn(key, 2), i) }))
    super({
      ...(routing === 'hash'
        ? {}
        : {
            gate: new Linear(dim, numExperts * (routing === 'soft' ? slots : 1), { bias: false, key: foldIn(key, 0) }),
          }),
      ...(routing === 'noisy-topk' ? { noise: new Linear(dim, numExperts, { bias: false, key: foldIn(key, 1) }) } : {}),
      experts: new ModuleList(Array.from({ length: numExperts }, (_, i) => make(i))),
      // Shared experts take the keys after the routed ones, so the routed experts do not change with them.
      ...(shared === 0
        ? {}
        : { shared: new ModuleList(Array.from({ length: shared }, (_, i) => make(numExperts + i))) }),
    })
    this.dim = dim
    this.numExperts = numExperts
    this.k = options.k ?? 2
    this.routing = routing
    this.capacityFactor = options.capacityFactor ?? 1.25
    this.capacity = options.capacity
    this.priority = options.priority ?? 'order'
    this.slotsPerExpert = slots
    this.sharedExperts = shared
    this.table = options.hashTable === undefined ? undefined : asTensor(options.hashTable)
  }

  protected override prepare(x: unknown): unknown {
    return isValue(x) || Array.isArray(x) ? { x: asTensor(x as TensorLike) } : x
  }

  /** The routing of a token matrix `[T, D]` (and, for hash routing, their ids `[T]`). */
  route(params: Params, tokens: Value, ctx: ApplyContext = {}, ids?: TensorLike): Routing {
    const p = this.parts(params, ctx)
    const limit = {
      ...(this.capacity === undefined ? {} : { capacity: this.capacity }),
      priority: this.priority,
    }
    if (this.routing === 'hash') {
      if (ids === undefined || this.table === undefined)
        throw new OmaiError('value', "MixtureOfExperts: routing 'hash' needs the token ids with the input: { x, ids }")
      return hashRouting(
        ids,
        this.table,
        this.numExperts,
        this.capacity === undefined ? {} : { capacity: this.capacity },
      )
    }
    const logits = p.run<Value, Value>('gate', tokens)
    switch (this.routing) {
      case 'softmax':
        return softmaxRouting(logits)
      case 'switch':
        return switchRouting(logits, this.capacityFactor)
      case 'expert-choice':
        return expertChoiceRouting(logits, Math.ceil(((tokens.shape[0] ?? 0) / this.numExperts) * this.capacityFactor))
      case 'noisy-topk':
        return noisyTopKRouting(logits, p.run<Value, Value>('noise', tokens), this.k, {
          training: isTraining(ctx),
          ...(ctx.key === undefined ? {} : { key: foldIn(ctx.key, 7) }),
          ...limit,
        })
      case 'soft':
        throw new OmaiError('value', "MixtureOfExperts: routing 'soft' has no token routing; see softMixtureRouting")
      default:
        return topKRouting(logits, this.k, limit)
    }
  }

  apply(params: Params, input: MixtureOfExpertsInput, ctx: ApplyContext = {}): MixtureOfExpertsOutput {
    const inp = isValue(input) ? { x: input } : input
    const x = asTensor(inp.x)
    const shape = x.shape
    const tokens = reshape(x, [-1, this.dim])
    const t = tokens.shape[0] ?? 0
    const p = this.parts(params, ctx)
    const experts = this.part<ModuleList<Module>>('experts')
    const ep = (params['experts'] ?? {}) as Params
    const listCtx = p.context('experts')
    const run = (expert: Module, j: number, at: Params, rows: Value): Value =>
      expert.apply(at, rows, { ...listCtx, ...(listCtx.key === undefined ? {} : { key: foldIn(listCtx.key, j) }) })
    let out: Value | undefined
    let routing: Routing
    let soft: SoftRouting | undefined
    let load: number[] = []
    let logits: Value | undefined
    if (this.routing === 'soft') {
      // Slots are weighted averages of the tokens, the experts process their slots, each token reads all the slot outputs.
      logits = p.run<Value, Value>('gate', tokens)
      soft = softMixtureRouting(logits, this.slotsPerExpert)
      const slots = matmul(transpose(soft.dispatch), tokens)
      const processed = experts.modules.map((expert, j) =>
        run(
          expert,
          j,
          (ep[String(j)] ?? {}) as Params,
          sliceAxis(slots, 0, j * this.slotsPerExpert, (j + 1) * this.slotsPerExpert),
        ),
      )
      out = matmul(soft.combine, concat(processed, 0))
      const share = sum(reshape(soft.combine, [t, this.numExperts, this.slotsPerExpert]), -1)
      const all = fromStorage(new Float64Array(t * this.numExperts).fill(1), [t, this.numExperts], 'float64')
      routing = { weights: share, probs: share, dispatch: all, requested: all }
      load = experts.modules.map(() => this.slotsPerExpert)
    } else {
      routing = this.route(params, tokens, ctx, inp.ids)
      const d = toFlat(routing.dispatch)
      for (const [j, expert] of experts.modules.entries()) {
        const rows: number[] = []
        for (let i = 0; i < t; i++) if ((d[i * this.numExperts + j] ?? 0) > 0) rows.push(i)
        load.push(rows.length)
        if (rows.length === 0) continue
        const idx = fromStorage(Int32Array.from(rows), [rows.length], 'int32')
        const y = run(expert, j, (ep[String(j)] ?? {}) as Params, take(tokens, idx, 0))
        const w = reshape(take(take(routing.weights, [j], 1), idx, 0), [rows.length, 1])
        const scatterIdx = fromStorage(
          Int32Array.from(rows.flatMap((r) => new Array<number>(this.dim).fill(r))),
          [rows.length, this.dim],
          'int32',
        )
        const placed = scatterAdd([t, this.dim], scatterIdx, mul(y, w), 0)
        out = out === undefined ? placed : add(out, placed)
      }
      logits = this.routing === 'hash' ? undefined : p.run<Value, Value>('gate', tokens)
    }
    if (this.sharedExperts > 0) {
      const list = this.part<ModuleList<Module>>('shared')
      const sp = (params['shared'] ?? {}) as Params
      const sharedCtx = p.context('shared')
      for (const [j, expert] of list.modules.entries()) {
        const y = expert.apply((sp[String(j)] ?? {}) as Params, tokens, {
          ...sharedCtx,
          ...(sharedCtx.key === undefined ? {} : { key: foldIn(sharedCtx.key, j) }),
        })
        out = out === undefined ? y : add(out, y)
      }
    }
    p.done()
    return {
      output: reshape(out ?? mul(tokens, 0), shape),
      routing,
      ...(soft === undefined ? {} : { soft }),
      balanceLoss: loadBalancingLoss(routing),
      zLoss: logits === undefined ? full([], 0) : routerZLoss(logits),
      load,
    }
  }

  outputShape(s: readonly number[]): number[] {
    return [...s]
  }

  override extraRepr(): string {
    return `dim=${this.dim}, experts=${this.numExperts}, routing=${this.routing}${this.routing.includes('topk') ? `, k=${this.k}` : ''}${this.routing === 'soft' ? `, slots=${this.slotsPerExpert}` : ''}${this.sharedExperts > 0 ? `, shared=${this.sharedExperts}` : ''}`
  }
}
