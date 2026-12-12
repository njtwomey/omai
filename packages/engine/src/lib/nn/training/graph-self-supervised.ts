/**
 * Self-supervised objectives for graph encoders, next to `dgiLoss` in the losses: GRACE (two corrupted views of the graph,
 * node embeddings of the same node attracted and all others repelled, within and across views), GraphMAE (hide a set of
 * nodes behind a learned token, encode, hide them again and reconstruct their features by a scaled cosine error) and BGRL
 * (a predictor on the online encoder matches a slowly moving target encoder, with no negatives). Each is a function of closures
 * over the encoder, so it composes with `fit`; the views come from `dropEdge` and `maskFeatures` of the functional graph layers.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  add,
  asTensor,
  cast,
  concat,
  diagonal,
  div,
  eye,
  logsumexp,
  matmul,
  maximum,
  mean,
  mul,
  norm,
  pow,
  promoteFloat,
  reshape,
  stopGradient,
  sub,
  sum,
  type TensorLike,
  transpose,
  type Value,
  where,
} from '../../tensor/index.ts'
import { dropEdge, maskFeatures } from '../functional/graph.ts'

/** Maps node features `[N, F]` and an edge index `[2, E]` to node embeddings `[N, D]`. */
export type GraphEncoder = (x: Value, edgeIndex: Value) => Value

/** The two views of a graph: how many edges to drop and how many feature columns to mask (a pair gives one value per view). */
export interface GraphViewOptions {
  /** The probability of dropping an edge, one number or one per view (default 0.2 and 0.4). */
  readonly edgeDrop?: number | readonly [number, number]
  /** The probability of masking a feature column, one number or one per view (default 0.3 and 0.4). */
  readonly featureMask?: number | readonly [number, number]
  /** An edge and its reverse share one draw (default false). */
  readonly undirected?: boolean
}

const pairOf = (
  v: number | readonly [number, number] | undefined,
  fallback: readonly [number, number],
): readonly [number, number] => (v === undefined ? fallback : typeof v === 'number' ? [v, v] : v)

/** One corrupted view of a graph: its features and edges, drawn from the key. */
function view(
  key: Key,
  x: Value,
  edgeIndex: Value,
  edgeDrop: number,
  featureMask: number,
  undirected: boolean,
): { x: Value; edges: Value } {
  return {
    x: maskFeatures(foldIn(key, 0), x, featureMask).x,
    edges: dropEdge(foldIn(key, 1), edgeIndex, edgeDrop, { undirected }).edgeIndex,
  }
}

const unit = (z: Value): Value => div(z, maximum(norm(z, 2, -1, true), 1e-12))

/** Options of {@link graceLoss}. */
export interface GraceOptions extends GraphViewOptions {
  /** The temperature of the similarities (default 0.5). */
  readonly temperature?: number
}

/**
 * The GRACE loss (Zhu et al. 2020): two views of the graph, each with edges dropped and feature columns masked, go through
 * the encoder and a projection head; for node i the embedding in one view is attracted to the same node in the other view and
 * repelled from every other node of both views, with cosine similarities over a temperature,
 * `l(u_i, v_i) = -log exp(s(u_i, v_i) / T) / (exp(s(u_i, v_i) / T) + sum_{k != i} exp(s(u_i, v_k) / T) + sum_{k != i} exp(s(u_i, u_k) / T))`,
 * averaged over the nodes and the two directions. The view of one side is drawn from `foldIn(key, 0)` and `foldIn(key, 1)`.
 *
 * @param encode - The encoder.
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - Edges `[2, E]`.
 * @param head - The projection head on node embeddings `[N, D]`.
 * @param options - Edge drop and feature mask probabilities per view, and the temperature.
 * @param key - The key of the views.
 * @returns The scalar loss, differentiable in whatever the closures read.
 * @throws OmaiError with code `value` for a non-positive temperature.
 * @concept self-supervised-learning
 * @index function GRACE loss: two corrupted views, positives across views, negatives within and across.
 * @example
 * ```ts
 * import { graceLoss } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * // With no corruption and an identity encoder the two views agree; the loss is above its floor only through the negatives.
 * const loss = graceLoss((x) => x, [[1, 0], [0, 1], [-1, 0]], [[0, 1], [1, 2]], (h) => h, { edgeDrop: 0, featureMask: 0 }, key(0))
 * item(loss) > 0 // => true
 * ```
 */
export function graceLoss(
  encode: GraphEncoder,
  x: TensorLike,
  edgeIndex: TensorLike,
  head: (h: Value) => Value,
  options: GraceOptions,
  key: Key,
): Value {
  const temperature = options.temperature ?? 0.5
  if (!(temperature > 0)) throw new OmaiError('value', 'graceLoss: the temperature must be positive')
  const [features] = promoteFloat(x) as [Value]
  const edges = asTensor(edgeIndex)
  const drops = pairOf(options.edgeDrop, [0.2, 0.4])
  const masks = pairOf(options.featureMask, [0.3, 0.4])
  const [v1, v2] = [0, 1].map((i) =>
    view(foldIn(key, i), features, edges, drops[i] as number, masks[i] as number, options.undirected ?? false),
  ) as [{ x: Value; edges: Value }, { x: Value; edges: Value }]
  const z1 = unit(head(encode(v1.x, v1.edges)))
  const z2 = unit(head(encode(v2.x, v2.edges)))
  const n = z1.shape[0] ?? 0
  const self = eye(n)
  const oneWay = (a: Value, b: Value): Value => {
    const across = mul(matmul(a, transpose(b)), 1 / temperature)
    const within = where(self, -1e30, mul(matmul(a, transpose(a)), 1 / temperature))
    return sub(logsumexp(concat([across, within], 1), 1), diagonal(across))
  }
  return mul(add(mean(oneWay(z1, z2)), mean(oneWay(z2, z1))), 0.5)
}

/** Options of {@link graphMaeLoss}. */
export interface GraphMaeOptions {
  /** The share of nodes whose features are hidden (default 0.5). */
  readonly maskRate?: number
  /** The exponent of the scaled cosine error (default 2; 1 is the plain cosine distance). */
  readonly gamma?: number
  /** Zero the embeddings of the hidden nodes before decoding, so the decoder reconstructs them from their neighbours (default true). */
  readonly remask?: boolean
}

/**
 * The GraphMAE loss (Hou et al. 2022): a share of the nodes have their features replaced by a learned token, the encoder
 * reads the masked graph, the embeddings of the hidden nodes are zeroed (re-masking), a decoder over the graph reconstructs
 * the features, and the loss is the mean over the hidden nodes of the scaled cosine error `(1 - cos(x_i, x^_i))^gamma`. The hidden
 * nodes are those of `maskFeatures(foldIn(key, 0), x, maskRate, { mode: 'rows', token })`.
 *
 * @param encode - The encoder.
 * @param decode - The decoder, from embeddings `[N, D]` and the edge index to features `[N, F]`.
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - Edges `[2, E]`.
 * @param token - The learned replacement row `[F]`.
 * @param options - Mask rate, gamma and re-masking.
 * @param key - The key of the mask.
 * @returns The scalar loss (0 when no node is hidden).
 * @throws OmaiError with code `value` for a rate outside [0, 1] or a gamma below 1.
 * @concept self-supervised-learning
 * @index function GraphMAE loss: scaled cosine error of masked node features.
 * @example
 * ```ts
 * import { graphMaeLoss } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * const x = [[1, 0], [0, 1], [1, 1], [-1, 1]]
 * // A decoder that returns the true features reconstructs them with no error.
 * item(graphMaeLoss((h) => h, () => x, x, [[0, 1], [1, 2]], [0, 0], { maskRate: 0.5 }, key(0))) < 1e-12 // => true
 * ```
 */
export function graphMaeLoss(
  encode: GraphEncoder,
  decode: (h: Value, edgeIndex: Value) => Value,
  x: TensorLike,
  edgeIndex: TensorLike,
  token: TensorLike,
  options: GraphMaeOptions,
  key: Key,
): Value {
  const rate = options.maskRate ?? 0.5
  const gamma = options.gamma ?? 2
  if (!(rate >= 0 && rate <= 1)) throw new OmaiError('value', `graphMaeLoss: maskRate must be in [0, 1], got ${rate}`)
  if (!(gamma >= 1)) throw new OmaiError('value', `graphMaeLoss: gamma must be at least 1, got ${gamma}`)
  const [features] = promoteFloat(x) as [Value]
  const edges = asTensor(edgeIndex)
  const n = features.shape[0] ?? 0
  const { x: masked, mask } = maskFeatures(foldIn(key, 0), features, rate, { mode: 'rows', token })
  const hidden = reshape(cast(mask, 'float64'), [n, 1])
  let h = encode(masked, edges)
  if (options.remask ?? true) h = mul(h, sub(1, hidden))
  const rebuilt = decode(h, edges)
  const cosine = sum(mul(unit(features), unit(rebuilt)), -1, true)
  const error = pow(sub(1, cosine), gamma)
  return div(sum(mul(error, hidden)), maximum(sum(hidden), 1))
}

/** Options of {@link bgrlLoss}. */
export type BgrlOptions = GraphViewOptions

/**
 * The BGRL loss (Thakoor et al. 2021): two corrupted views of the graph; the online encoder and a predictor map each view's
 * nodes, the target encoder (a slow moving average of the online one, held outside: see {@link emaUpdate}) maps the other
 * view's, and the loss is minus the mean cosine similarity between the prediction of one view and the target of the other, summed
 * over the two directions. There are no negatives, and the target side carries no gradient.
 *
 * @param online - The online encoder.
 * @param predictor - The predictor on the online embeddings.
 * @param target - The target encoder (its parameters are the moving average, read by the closure).
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - Edges `[2, E]`.
 * @param options - Edge drop and feature mask probabilities per view.
 * @param key - The key of the views.
 * @returns The scalar loss, between -2 and 2.
 * @concept self-supervised-learning
 * @index function BGRL loss: predictor of the online encoder against an EMA target, no negatives.
 * @example
 * ```ts
 * import { bgrlLoss } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * // Identical encoders and predictor on identical views: each prediction is its own target, so the loss is -2.
 * item(bgrlLoss((x) => x, (h) => h, (x) => x, [[1, 0], [0, 1], [1, 1]], [[0, 1], [1, 2]], { edgeDrop: 0, featureMask: 0 }, key(0))) // => -2
 * ```
 */
export function bgrlLoss(
  online: GraphEncoder,
  predictor: (h: Value) => Value,
  target: GraphEncoder,
  x: TensorLike,
  edgeIndex: TensorLike,
  options: BgrlOptions,
  key: Key,
): Value {
  const [features] = promoteFloat(x) as [Value]
  const edges = asTensor(edgeIndex)
  const drops = pairOf(options.edgeDrop, [0.2, 0.4])
  const masks = pairOf(options.featureMask, [0.3, 0.4])
  const [v1, v2] = [0, 1].map((i) =>
    view(foldIn(key, i), features, edges, drops[i] as number, masks[i] as number, options.undirected ?? false),
  ) as [{ x: Value; edges: Value }, { x: Value; edges: Value }]
  const q1 = unit(predictor(online(v1.x, v1.edges)))
  const q2 = unit(predictor(online(v2.x, v2.edges)))
  const t1 = stopGradient(unit(target(v1.x, v1.edges)))
  const t2 = stopGradient(unit(target(v2.x, v2.edges)))
  const agreement = (q: Value, t: Value): Value => mean(sum(mul(q, t), -1))
  return mul(add(agreement(q1, t2), agreement(q2, t1)), -1)
}
