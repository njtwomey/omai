/**
 * Graph neural network layers as functions, PyTorch Geometric style: edge lists and message passing (each node
 * aggregates messages from its neighbours), edge softmax, self loops and GCN normalisation, the GCN, graph attention
 * (GAT and GATv2), GraphSAGE and GIN convolutions, PairNorm and DropEdge against oversmoothing, and graph pooling:
 * global, top-k, attention and DiffPool.
 */

import { OmaiError } from '../../base/index.ts'
import { type Key, permutation, uniform } from '../../random/index.ts'
import {
  add,
  argsort,
  asTensor,
  cast,
  concat,
  div,
  exp,
  expandDims,
  fromStorage,
  less,
  logicalNot,
  logSoftmax,
  matmul,
  max,
  mean,
  mul,
  ones,
  pow,
  primalOf,
  promoteFloat,
  reshape,
  segmentSum,
  sqrt,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  tanh,
  toFlat,
  toVector,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { leakyRelu } from './activations.ts'

const fl = (x: TensorLike): Value => promoteFloat(x)[0] as Value

/** An edge list: sources (row 0 of an edge index) and targets (row 1); messages flow from source to target. */
export interface Edges {
  readonly source: readonly number[]
  readonly target: readonly number[]
}

/**
 * Read an edge index `[2, E]` (PyTorch Geometric's layout: row 0 the source j, row 1 the target i of each edge j -> i).
 *
 * @param edgeIndex - `[2, E]` integers.
 * @returns The sources and targets.
 * @throws OmaiError with code `shape` for another shape.
 * @example
 * ```ts
 * import { edgeList } from 'omai-engine/nn'
 * edgeList([[0, 1], [1, 2]]).target // => [1, 2]
 * ```
 */
export function edgeList(edgeIndex: TensorLike): Edges {
  const e = asTensor(edgeIndex, 'int32')
  if (e.shape.length !== 2 || e.shape[0] !== 2) throw new OmaiError('shape', 'edgeList: edge index must be [2, E]')
  const flat = toFlat(primalOf(e))
  const m = e.shape[1] ?? 0
  return { source: flat.slice(0, m), target: flat.slice(m) }
}

const indexTensor = (xs: readonly number[]): Tensor<'int32'> => fromStorage(Int32Array.from(xs), [xs.length], 'int32')

/** How messages arriving at a node are combined. */
export type Aggregation = 'sum' | 'mean' | 'max'

/**
 * Aggregate per-edge messages at their target nodes: sum, mean or max over the incoming edges (zeros for a node with
 * none). Differentiable in the messages.
 *
 * @param messages - `[E, ...]`.
 * @param target - The target node of each edge.
 * @param numNodes - The number of nodes.
 * @param reduce - `sum` (default), `mean` or `max`.
 * @returns `[numNodes, ...]`.
 * @example
 * ```ts
 * import { aggregate } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(aggregate([[1], [3], [5]], [0, 0, 2], 3, 'mean')) // => [[2], [0], [5]]
 * ```
 */
export function aggregate(
  messages: TensorLike,
  target: readonly number[],
  numNodes: number,
  reduce: Aggregation = 'sum',
): Value {
  const m = fl(messages)
  const rest = m.shape.slice(1)
  if (target.length === 0) return zeros([numNodes, ...rest])
  if (reduce === 'max') {
    const rows: Value[] = []
    for (let i = 0; i < numNodes; i++) {
      const incoming = target.flatMap((t, e) => (t === i ? [e] : []))
      rows.push(incoming.length === 0 ? zeros([1, ...rest]) : max(take(m, indexTensor(incoming), 0), 0, true))
    }
    return concat(rows, 0)
  }
  const total = segmentSum(m, indexTensor(target), numNodes)
  if (reduce === 'sum') return total
  const counts = new Float64Array(numNodes)
  for (const t of target) counts[t] = (counts[t] ?? 0) + 1
  const shape = [numNodes, ...rest.map(() => 1)]
  return div(
    total,
    fromStorage(
      Float64Array.from(counts, (c) => Math.max(c, 1)),
      shape,
      'float64',
    ),
  )
}

/** Options of {@link messagePassing}. */
export interface MessagePassingOptions {
  readonly aggregate?: Aggregation
  /**
   * The message of each edge from the source and target features (default: the source features), for example an edge
   * network or an attention-weighted value.
   */
  readonly message?: (source: Value, target: Value, edges: Edges) => Value
  /** Multiply each message by a weight `[E]`. */
  readonly edgeWeight?: TensorLike
  /** The number of nodes (default: the rows of x). */
  readonly numNodes?: number
}

/**
 * General message passing (Gilmer et al. 2017; PyTorch Geometric's MessagePassing): gather the features of each edge's
 * source and target, form a message, weight it, and aggregate the messages at the targets.
 *
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - `[2, E]` (source, target).
 * @param options - Aggregation, message function, edge weights and node count.
 * @returns The aggregated messages `[N, F']`.
 * @concept graph-neural-networks
 * @reference Gilmer, Schoenholz, Riley, Vinyals and Dahl (2017), Neural message passing for quantum chemistry.
 * @example
 * ```ts
 * import { messagePassing } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(messagePassing([[1], [2], [4]], [[0, 1, 2], [1, 2, 0]])) // => [[4], [1], [2]]
 * ```
 */
export function messagePassing(x: TensorLike, edgeIndex: TensorLike, options: MessagePassingOptions = {}): Value {
  const xv = fl(x)
  const edges = edgeList(edgeIndex)
  const n = options.numNodes ?? xv.shape[0] ?? 0
  const src = take(xv, indexTensor(edges.source), 0)
  let msg = options.message === undefined ? src : options.message(src, take(xv, indexTensor(edges.target), 0), edges)
  if (options.edgeWeight !== undefined) {
    const w = fl(options.edgeWeight)
    msg = mul(msg, reshape(w, [-1, ...msg.shape.slice(1).map(() => 1)]))
  }
  return aggregate(msg, edges.target, n, options.aggregate ?? 'sum')
}

/**
 * Softmax of edge scores over the incoming edges of each target node (the attention normalisation of GAT and graph
 * transformers). Shifted by each group's maximum, so stable; differentiable in the scores.
 *
 * @param scores - `[E, ...]` (for example `[E, heads]`).
 * @param target - The target node of each edge.
 * @param numNodes - The number of nodes.
 * @returns Weights `[E, ...]` summing to one over each node's incoming edges.
 * @example
 * ```ts
 * import { edgeSoftmax } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(edgeSoftmax([0, 0, 3], [1, 1, 0], 2)) // => [0.5, 0.5, 1]
 * ```
 */
export function edgeSoftmax(scores: TensorLike, target: TensorLike, numNodes: number): Value {
  const targetFlat = toVector(target, 'edgeSoftmax')
  const s = fl(scores)
  const rest = s.shape.slice(1)
  const width = rest.reduce((a, b) => a * b, 1)
  // The per-node maximum is a constant shift (softmax is invariant to it), taken from the concrete scores.
  const values = toFlat(primalOf(s))
  const top = new Float64Array(numNodes * width).fill(Number.NEGATIVE_INFINITY)
  for (const [e, t] of targetFlat.entries()) {
    for (let k = 0; k < width; k++) top[t * width + k] = Math.max(top[t * width + k] ?? 0, values[e * width + k] ?? 0)
  }
  const shift = take(
    fromStorage(
      top.map((v) => (Number.isFinite(v) ? v : 0)),
      [numNodes, ...rest],
      'float64',
    ),
    indexTensor(targetFlat),
    0,
  )
  const e = exp(sub(s, shift))
  const total = take(segmentSum(e, indexTensor(targetFlat), numNodes), indexTensor(targetFlat), 0)
  return div(e, total)
}

/**
 * Add a self loop i -> i for every node that has none (PyTorch Geometric's add_remaining_self_loops), with a fill
 * weight when edges are weighted.
 *
 * @param edgeIndex - `[2, E]`.
 * @param numNodes - The number of nodes.
 * @param edgeWeight - Weights `[E]` (optional).
 * @param fill - The new loops' weight (default 1).
 * @returns The extended edge index and weights.
 * @example
 * ```ts
 * import { addSelfLoops } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(addSelfLoops([[0], [1]], 2).edgeIndex) // => [[0, 0, 1], [1, 0, 1]]
 * ```
 */
export function addSelfLoops(
  edgeIndex: TensorLike,
  numNodes: number,
  edgeWeight?: TensorLike,
  fill = 1,
): { readonly edgeIndex: Tensor<'int32'>; readonly edgeWeight: Value } {
  const { source, target } = edgeList(edgeIndex)
  const has = new Set(source.flatMap((s, e) => (s === target[e] ? [s] : [])))
  const loops = Array.from({ length: numNodes }, (_, i) => i).filter((i) => !has.has(i))
  const src = [...source, ...loops]
  const dst = [...target, ...loops]
  const w =
    edgeWeight === undefined
      ? fromStorage(new Float64Array(source.length).fill(1), [source.length], 'float64')
      : fl(edgeWeight)
  return {
    edgeIndex: fromStorage(Int32Array.from([...src, ...dst]), [2, src.length], 'int32'),
    edgeWeight: concat([w, fromStorage(new Float64Array(loops.length).fill(fill), [loops.length], 'float64')], 0),
  }
}

/**
 * The symmetric GCN normalisation of edge weights (PyTorch Geometric's gcn_norm): with degrees counted at the targets
 * (self loops included), w_ji / sqrt(deg_j deg_i).
 *
 * @param edgeIndex - `[2, E]`.
 * @param numNodes - The number of nodes.
 * @param options - Edge weights and whether to add self loops (default true).
 * @returns The (extended) edge index and normalised weights.
 * @example
 * ```ts
 * import { gcnNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(gcnNorm([[0, 1], [1, 0]], 2).weight) // => [0.5, 0.5, 0.5, 0.5]
 * ```
 */
export function gcnNorm(
  edgeIndex: TensorLike,
  numNodes: number,
  options: { readonly edgeWeight?: TensorLike; readonly addSelfLoops?: boolean } = {},
): { readonly edgeIndex: Tensor<'int32'>; readonly weight: Value } {
  const looped =
    options.addSelfLoops === false
      ? {
          edgeIndex: asTensor(edgeIndex, 'int32') as Tensor<'int32'>,
          edgeWeight:
            options.edgeWeight === undefined
              ? fromStorage(
                  new Float64Array(edgeList(edgeIndex).source.length).fill(1),
                  [edgeList(edgeIndex).source.length],
                  'float64',
                )
              : fl(options.edgeWeight),
        }
      : addSelfLoops(edgeIndex, numNodes, options.edgeWeight)
  const { source, target } = edgeList(looped.edgeIndex)
  const deg = segmentSum(looped.edgeWeight, indexTensor(target), numNodes)
  const inv = pow(
    add(
      deg,
      fromStorage(
        Float64Array.from(toFlat(primalOf(deg)), (d) => (d === 0 ? 1 : 0)),
        [numNodes],
        'float64',
      ),
    ),
    -0.5,
  )
  const weight = mul(mul(take(inv, indexTensor(source), 0), looped.edgeWeight), take(inv, indexTensor(target), 0))
  return { edgeIndex: looped.edgeIndex, weight }
}

/** Options of {@link gcnConv}. */
export interface GcnOptions {
  readonly bias?: TensorLike
  readonly edgeWeight?: TensorLike
  readonly addSelfLoops?: boolean
  /** Apply the symmetric normalisation (default true). */
  readonly normalize?: boolean
}

/**
 * Graph convolution (Kipf and Welling 2017; PyTorch Geometric's GCNConv): X' = D^{-1/2} (A + I) D^{-1/2} X W^T + b,
 * in message-passing form.
 *
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - `[2, E]`.
 * @param weight - `[F', F]`.
 * @param options - Bias, edge weights, self loops and normalisation.
 * @returns `[N, F']`.
 * @concept graph-neural-networks
 * @reference Kipf and Welling (2017), Semi-supervised classification with graph convolutional networks.
 * @example
 * ```ts
 * import { gcnConv } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(gcnConv([[1], [3]], [[0, 1], [1, 0]], [[1]])) // => [[2], [2]]
 * ```
 */
export function gcnConv(x: TensorLike, edgeIndex: TensorLike, weight: TensorLike, options: GcnOptions = {}): Value {
  const xv = fl(x)
  const n = xv.shape[0] ?? 0
  const h = matmul(xv, swapaxes(fl(weight), 0, 1))
  let out: Value
  if (options.normalize === false) {
    const looped =
      options.addSelfLoops === false
        ? { edgeIndex, edgeWeight: options.edgeWeight }
        : addSelfLoops(edgeIndex, n, options.edgeWeight)
    out = messagePassing(h, looped.edgeIndex, looped.edgeWeight === undefined ? {} : { edgeWeight: looped.edgeWeight })
  } else {
    const norm = gcnNorm(edgeIndex, n, {
      ...(options.edgeWeight === undefined ? {} : { edgeWeight: options.edgeWeight }),
      ...(options.addSelfLoops === undefined ? {} : { addSelfLoops: options.addSelfLoops }),
    })
    out = messagePassing(h, norm.edgeIndex, { edgeWeight: norm.weight })
  }
  return options.bias === undefined ? out : add(out, fl(options.bias))
}

/** The weights of {@link gatConv} (PyTorch Geometric's GATConv names). */
export interface GatParams {
  /** The shared projection `[heads C, F]`. */
  readonly weight: TensorLike
  /** Source and target attention vectors `[heads, C]`. */
  readonly attSrc: TensorLike
  readonly attDst: TensorLike
  /** `[heads C]` when concatenating, `[C]` when averaging. */
  readonly bias?: TensorLike
}

/**
 * The weights of the GATv2 variant of {@link gatConv} (PyTorch Geometric's GATv2Conv names).
 *
 * @example
 * ```ts
 * import { gatConv, type Gatv2Params } from 'omai-engine/nn'
 * const params: Gatv2Params = { weight: [[1]], weightDst: [[2]], att: [[1]] }
 * gatConv([[1], [3]], [[0, 1], [1, 0]], params, { variant: 'v2' }).output.shape // => [2, 1]
 * ```
 */
export interface Gatv2Params {
  /** The projection of the neighbours (sources) `[heads C, F]` (`lin_l`). */
  readonly weight: TensorLike
  /** The projection of the node itself (target) `[heads C, F]` (`lin_r`; default `weight`, PyG's `share_weights`). */
  readonly weightDst?: TensorLike
  /** The biases of the two projections `[heads C]` (`lin_l.bias`, `lin_r.bias`). */
  readonly biasSrc?: TensorLike
  readonly biasDst?: TensorLike
  /** The attention vector `[heads, C]`, applied after the nonlinearity (`att`). */
  readonly att: TensorLike
  /** `[heads C]` when concatenating, `[C]` when averaging. */
  readonly bias?: TensorLike
}

/** Options of {@link gatConv}. */
export interface GatOptions {
  readonly heads?: number
  /** Concatenate the heads (default true) or average them. */
  readonly concat?: boolean
  readonly negativeSlope?: number
  readonly addSelfLoops?: boolean
}

/**
 * What {@link gatConv} returns: the output, the attention weights `[E', heads]` and the edge index they belong to.
 *
 * @example
 * ```ts
 * import { gatConv } from 'omai-engine/nn'
 * gatConv([[1], [3]], [[0, 1], [1, 0]], { weight: [[1]], attSrc: [[0]], attDst: [[0]] }).attention.shape // => [4, 1]
 * ```
 */
export interface GatResult {
  readonly output: Value
  readonly attention: Value
  readonly edgeIndex: Tensor<'int32'>
}

/**
 * Graph attention (Velickovic et al. 2018; PyTorch Geometric's GATConv): per head, alpha_ij = softmax over i's
 * incoming edges of LeakyReLU(a_src . W x_j + a_dst . W x_i), and x'_i = sum_j alpha_ij W x_j; heads concatenated or
 * averaged. Existing self loops are replaced by one per node, as PyTorch Geometric does.
 *
 * With `variant: 'v2'` it is GATv2 (Brody, Alon and Yahav 2022; PyTorch Geometric's GATv2Conv), whose attention is
 * dynamic: alpha_ij = softmax over i's incoming edges of a . LeakyReLU(W_src x_j + W_dst x_i), the nonlinearity
 * applied before the attention vector, so the ranking of neighbours can depend on the node that attends; the message is
 * W_src x_j.
 *
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - `[2, E]`.
 * @param params - Projection, attention vectors and bias (GATv2: the two projections, their biases and `att`).
 * @param options - Heads (1), concat (true), negative slope (0.2), self loops (true) and the variant (`gat`).
 * @returns The output `[N, heads C]` (or `[N, C]`), the attention weights `[E', heads]` and the edge index used.
 * @concept graph-neural-networks
 * @reference Velickovic et al. (2018), Graph attention networks.
 * @reference Brody, Alon and Yahav (2022), How attentive are graph attention networks?
 * @example
 * ```ts
 * import { gatConv } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(gatConv([[1], [3]], [[0, 1], [1, 0]], { weight: [[1]], attSrc: [[0]], attDst: [[0]] }).output) // => [[2], [2]]
 * toArray(gatConv([[1], [3]], [[0, 1], [1, 0]], { weight: [[1]], att: [[0]] }, { variant: 'v2' }).output) // => [[2], [2]]
 * ```
 */
export function gatConv(
  x: TensorLike,
  edgeIndex: TensorLike,
  params: GatParams,
  options?: GatOptions & { readonly variant?: 'gat' },
): GatResult
export function gatConv(
  x: TensorLike,
  edgeIndex: TensorLike,
  params: Gatv2Params,
  options: GatOptions & { readonly variant: 'v2' },
): GatResult
export function gatConv(
  x: TensorLike,
  edgeIndex: TensorLike,
  params: GatParams | Gatv2Params,
  options: GatOptions & { readonly variant?: 'gat' | 'v2' } = {},
): GatResult {
  const xv = fl(x)
  const n = xv.shape[0] ?? 0
  const heads = options.heads ?? 1
  const w = fl(params.weight)
  const c = (w.shape[0] ?? 0) / heads
  let edges = edgeList(edgeIndex)
  if (options.addSelfLoops !== false) {
    const keep = edges.source.flatMap((s, e) => (s === edges.target[e] ? [] : [e]))
    const loops = Array.from({ length: n }, (_, i) => i)
    edges = {
      source: [...keep.map((e) => edges.source[e] ?? 0), ...loops],
      target: [...keep.map((e) => edges.target[e] ?? 0), ...loops],
    }
  }
  const src = indexTensor(edges.source)
  const dst = indexTensor(edges.target)
  const slope = options.negativeSlope ?? 0.2
  const project = (weight: TensorLike, bias: TensorLike | undefined): Value => {
    const h = matmul(xv, swapaxes(fl(weight), 0, 1))
    return reshape(bias === undefined ? h : add(h, fl(bias)), [n, heads, c])
  }
  let h: Value
  let scores: Value
  if (options.variant === 'v2') {
    const p = params as Gatv2Params
    h = project(p.weight, p.biasSrc)
    const hDst = p.weightDst === undefined && p.biasDst === undefined ? h : project(p.weightDst ?? p.weight, p.biasDst)
    const e = leakyRelu(add(take(h, src, 0), take(hDst, dst, 0)), slope) // [E, H, C]
    scores = sum(mul(e, fl(p.att)), 2) // [E, H]
  } else {
    const p = params as GatParams
    h = project(p.weight, undefined)
    const aSrc = sum(mul(h, fl(p.attSrc)), 2) // [N, H]
    const aDst = sum(mul(h, fl(p.attDst)), 2)
    scores = leakyRelu(add(take(aSrc, src, 0), take(aDst, dst, 0)), slope)
  }
  const alpha = edgeSoftmax(scores, edges.target, n) // [E, H]
  const msg = mul(take(h, src, 0), expandDims(alpha, 2)) // [E, H, C]
  const agg = aggregate(msg, edges.target, n, 'sum')
  let out = options.concat === false ? mean(agg, 1) : reshape(agg, [n, heads * c])
  if (params.bias !== undefined) out = add(out, fl(params.bias))
  return {
    output: out,
    attention: alpha,
    edgeIndex: fromStorage(Int32Array.from([...edges.source, ...edges.target]), [2, edges.source.length], 'int32'),
  }
}

/** The weights of {@link sageConv} (PyTorch Geometric's SAGEConv: `lin_l` on neighbours with a bias, `lin_r` on the root). */
export interface SageParams {
  /** `[F', F]` applied to the aggregated neighbours. */
  readonly weightNeighbour: TensorLike
  readonly biasNeighbour?: TensorLike
  /** `[F', F]` applied to the node itself (omit for no root weight). */
  readonly weightRoot?: TensorLike
}

/**
 * GraphSAGE convolution (Hamilton et al. 2017): x'_i = W_l agg_{j -> i} x_j + b + W_r x_i, with mean, max or sum
 * aggregation and optional L2 normalisation of the output.
 *
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - `[2, E]`.
 * @param params - Neighbour and root weights.
 * @param options - Aggregation (default mean) and normalize (default false).
 * @returns `[N, F']`.
 * @concept graph-neural-networks
 * @reference Hamilton, Ying and Leskovec (2017), Inductive representation learning on large graphs.
 * @example
 * ```ts
 * import { sageConv } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(sageConv([[1], [3]], [[0], [1]], { weightNeighbour: [[1]], weightRoot: [[1]] })) // => [[1], [4]]
 * ```
 */
export function sageConv(
  x: TensorLike,
  edgeIndex: TensorLike,
  params: SageParams,
  options: { readonly aggregate?: Aggregation; readonly normalize?: boolean } = {},
): Value {
  const xv = fl(x)
  const agg = messagePassing(xv, edgeIndex, { aggregate: options.aggregate ?? 'mean' })
  let out = matmul(agg, swapaxes(fl(params.weightNeighbour), 0, 1))
  if (params.biasNeighbour !== undefined) out = add(out, fl(params.biasNeighbour))
  if (params.weightRoot !== undefined) out = add(out, matmul(xv, swapaxes(fl(params.weightRoot), 0, 1)))
  if (options.normalize === true) {
    const len = pow(add(sum(mul(out, out), 1, true), 1e-24), 0.5)
    out = div(out, len)
  }
  return out
}

/**
 * Graph isomorphism network convolution (Xu et al. 2019): x'_i = MLP((1 + eps) x_i + sum_{j -> i} x_j), as expressive
 * as the Weisfeiler-Lehman test with an injective MLP.
 *
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - `[2, E]`.
 * @param mlp - The update network.
 * @param eps - The self weight (default 0; may be a trainable value).
 * @returns `mlp` of the combined features.
 * @concept graph-neural-networks
 * @reference Xu, Hu, Leskovec and Jegelka (2019), How powerful are graph neural networks?
 * @example
 * ```ts
 * import { ginConv } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(ginConv([[1], [3]], [[0], [1]], (h) => h)) // => [[1], [4]]
 * ```
 */
export function ginConv(x: TensorLike, edgeIndex: TensorLike, mlp: (h: Value) => Value, eps: TensorLike = 0): Value {
  const xv = fl(x)
  return mlp(add(mul(xv, add(fl(eps), 1)), messagePassing(xv, edgeIndex)))
}

/**
 * Pool node features into one vector per graph of a batch (PyTorch Geometric's global_add/mean/max_pool): sum, mean
 * or max over the nodes with the same batch index.
 *
 * @param x - Node features `[N, F]`.
 * @param batch - The graph of each node `[N]` (default: one graph).
 * @param reduce - `sum`, `mean` (default) or `max`.
 * @param numGraphs - The number of graphs (default: the largest index plus one).
 * @returns `[numGraphs, F]`.
 * @example
 * ```ts
 * import { globalPool } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(globalPool([[1], [3], [5]], [0, 0, 1], 'sum')) // => [[4], [5]]
 * ```
 */
export function globalPool(x: TensorLike, batch?: TensorLike, reduce: Aggregation = 'mean', numGraphs?: number): Value {
  const xv = fl(x)
  const n = xv.shape[0] ?? 0
  const b = batch === undefined ? new Array<number>(n).fill(0) : toFlat(asTensor(batch, 'int32'))
  let g = numGraphs ?? 0
  if (numGraphs === undefined) for (const v of b) g = Math.max(g, v + 1)
  return aggregate(xv, b, g, reduce)
}

/**
 * A value a node, laid out as a padded tensor a graph (PyTorch Geometric's to_dense_batch, given the places): row `k`,
 * column `i` holds the node at place `i` of graph `k`, and zeros where there is no node. Differentiable.
 *
 * @param x - Node values `[N, ...]`.
 * @param index - Where each node goes, its graph times `places` plus its place `[N]` (`batchGraphs(...).index`).
 * @param numGraphs - The number of graphs.
 * @param places - The number of node places a graph.
 * @returns `[numGraphs, places, ...]`.
 * @example
 * ```ts
 * import { toDenseBatch } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // Two graphs of up to two nodes: one node, then two.
 * toArray(toDenseBatch([5, 6, 7], [0, 2, 3], 2, 2)) // => [[5, 0], [6, 7]]
 * ```
 */
export function toDenseBatch(x: TensorLike, index: TensorLike, numGraphs: number, places: number): Value {
  const xv = fl(x)
  const flat = segmentSum(xv, asTensor(index, 'int32'), numGraphs * places)
  return reshape(flat, [numGraphs, places, ...xv.shape.slice(1)])
}

/**
 * What {@link attentionPool} makes.
 *
 * @example
 * ```ts
 * import { attentionPool } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(attentionPool([[2], [4]], [0, 0], [0, 0]).weights) // => [0.5, 0.5]
 * ```
 */
export interface AttentionPoolResult {
  /** One vector a graph `[g, F]`. */
  readonly x: Value
  /** The attention of each node `[N]`, summing to one over each graph's nodes. */
  readonly weights: Value
}

/**
 * Attention pooling (Li et al. 2016; PyTorch Geometric's AttentionalAggregation): a score per node, made a weight by
 * the softmax over the nodes of its graph, and the weighted sum of the node features. Unlike a mean it learns which
 * nodes matter, and the weights say which; differentiable in the features and the scores.
 *
 * @param x - Node features `[N, F]`.
 * @param scores - A score per node `[N]`.
 * @param batch - The graph of each node `[N]`.
 * @param numGraphs - The number of graphs (default: the largest index plus one).
 * @returns The graphs' vectors and the nodes' weights.
 * @concept graph-neural-networks
 * @reference Li, Tarlow, Brockschmidt and Zemel (2016), Gated graph sequence neural networks.
 * @index function Attention pooling of node vectors, with each node's weight.
 * @example
 * ```ts
 * import { attentionPool } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // A node with a much higher score takes nearly all the weight of its graph.
 * toArray(attentionPool([[1], [5], [7]], [0, 100, 0], [0, 0, 1]).x) // => [[5], [7]]
 * ```
 */
export function attentionPool(
  x: TensorLike,
  scores: TensorLike,
  batch: TensorLike,
  numGraphs?: number,
): AttentionPoolResult {
  const xv = fl(x)
  const b = toFlat(asTensor(batch, 'int32'))
  const g = numGraphs ?? b.reduce((m, v) => Math.max(m, v + 1), 0)
  const weights = edgeSoftmax(scores, b, g)
  return { x: segmentSum(mul(xv, expandDims(weights, 1)), asTensor(batch, 'int32'), g), weights }
}

/**
 * What {@link diffPool} makes.
 *
 * @example
 * ```ts
 * import { diffPool } from 'omai-engine/nn'
 * diffPool([[[1], [2]]], [[[0, 1], [1, 0]]], [[[0], [0]]]).x.shape // => [1, 1, 1]
 * ```
 */
export interface DiffPoolResult {
  /** The clusters' features `[g, k, F]`: each the assignment-weighted sum of its nodes'. */
  readonly x: Value
  /** The coarse graphs' adjacency `S^T A S` `[g, k, k]`: how strongly the clusters are joined. */
  readonly adjacency: Value
  /** The soft assignment `S` of nodes to clusters `[g, n, k]`, rows summing to one (zero for padding). */
  readonly assignment: Value
  /** The root mean square of the entries of `A - S S^T`, over the graphs: small when joined nodes share a cluster. */
  readonly linkLoss: Value
  /** The mean entropy of a node's assignment: small when each node picks one cluster. */
  readonly entropyLoss: Value
}

/**
 * DiffPool (Ying et al. 2018; PyTorch Geometric's dense_diff_pool): pool a graph into a smaller graph. Each node is
 * softly assigned to `k` clusters by the softmax of its scores (a second graph network gives them), the clusters'
 * features are `S^T X` and their adjacency `S^T A S`. The link and entropy losses are added to the objective, so
 * that the assignment follows the edges and is near a partition.
 *
 * The coarse features, adjacency, assignment and entropy loss are PyTorch Geometric's (the entropy averaged over the
 * nodes there are, not over padded places). The link loss is not: PyTorch Geometric divides one norm over the whole
 * padded batch by its number of entries, which shrinks as the batch grows until it no longer holds the clusters apart;
 * here each graph's norm is divided by its number of nodes, and the graphs are averaged.
 *
 * @param x - Node features `[g, n, F]`, padded.
 * @param adjacency - The adjacency matrices `[g, n, n]`.
 * @param scores - Cluster scores of every node `[g, n, k]`.
 * @param present - 1 where a place holds a node `[g, n]` (default: every place).
 * @returns The coarse graphs, the assignment and the two losses.
 * @concept graph-neural-networks
 * @reference Ying et al. (2018), Hierarchical graph representation learning with differentiable pooling.
 * @index function DiffPool: a learnt soft clustering of a graph into a smaller graph.
 * @example
 * ```ts
 * import { diffPool } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // Two joined pairs, each pair scored into its own cluster.
 * const a = [[[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]]
 * const s = [[[50, 0], [50, 0], [0, 50], [0, 50]]]
 * toArray(diffPool([[[1], [2], [3], [4]]], a, s).x) // => [[[3], [7]]]
 * toArray(diffPool([[[1], [2], [3], [4]]], a, s).adjacency) // => [[[2, 0], [0, 2]]]
 * ```
 */
export function diffPool(
  x: TensorLike,
  adjacency: TensorLike,
  scores: TensorLike,
  present?: TensorLike,
): DiffPoolResult {
  const xv = fl(x)
  const a = fl(adjacency)
  const s = fl(scores)
  const [g = 0, n = 0] = s.shape
  if (s.shape.length !== 3 || xv.shape[0] !== g || xv.shape[1] !== n || a.shape[1] !== n || a.shape[2] !== n)
    throw new OmaiError('shape', 'diffPool: needs features [g, n, F], adjacency [g, n, n] and scores [g, n, k]')
  const there = present === undefined ? ones([g, n]) : (fl(present) as Tensor)
  const mask = expandDims(there, 2)
  const logp = logSoftmax(s, -1)
  const assignment = mul(exp(logp), mask)
  const across = swapaxes(assignment, 1, 2)
  const nodes = sum(there)
  const sizes = sum(there, 1)
  const link = sub(mul(a, mul(mask, swapaxes(mask, 1, 2))), matmul(assignment, across))
  return {
    x: matmul(across, mul(xv, mask)),
    adjacency: matmul(matmul(across, a), assignment),
    assignment,
    // The 1e-24 keeps the gradient of the root finite when the clustering is exact.
    linkLoss: mean(div(sqrt(add(sum(sum(mul(link, link), 2), 1), 1e-24)), sizes)),
    entropyLoss: div(sum(mul(mul(assignment, logp), -1)), nodes),
  }
}

/**
 * Options of {@link pairNorm}.
 *
 * @example
 * ```ts
 * import { pairNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(pairNorm([[1, 0], [3, 0]], { individually: true, eps: 0 })) // => [[-1, 0], [1, 0]]
 * ```
 */
export interface PairNormOptions {
  /** The scale s (default 1): the root mean squared row norm after PN, every row norm after PN-SI. */
  readonly scale?: number
  /** Scale each node by its own norm (PN-SI) instead of the graph's root mean squared norm (PN; default false). */
  readonly individually?: boolean
  readonly eps?: number
  /** The graph of each node `[N]` (default one graph): centring and scaling are per graph. */
  readonly batch?: TensorLike
}

/**
 * PairNorm (Zhao and Akoglu 2020; PyTorch Geometric's PairNorm), against oversmoothing in deep graph networks: centre
 * the node features of each graph, x_c = x - mean(x), then rescale so the total pairwise squared distance stays fixed:
 * PN divides by sqrt(eps + mean_i |x_c,i|^2), PN-SI (`individually`) by eps + |x_c,i| row by row; both times `scale`.
 *
 * @param x - Node features `[N, F]`.
 * @param options - Scale (1), PN-SI (false), eps (1e-5) and the batch vector.
 * @returns `[N, F]`, differentiable.
 * @concept graph-neural-networks
 * @reference Zhao and Akoglu (2020), PairNorm: tackling oversmoothing in GNNs.
 * @example
 * ```ts
 * import { pairNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(pairNorm([[1], [3]], { eps: 0 })) // => [[-1], [1]]
 * ```
 */
export function pairNorm(x: TensorLike, options: PairNormOptions = {}): Value {
  const xv = fl(x)
  const scale = options.scale ?? 1
  const eps = options.eps ?? 1e-5
  const batch = options.batch === undefined ? undefined : asTensor(options.batch, 'int32')
  const perGraph = (v: Value): Value =>
    batch === undefined ? mean(v, 0, true) : take(globalPool(v, batch, 'mean'), batch, 0)
  const centred = sub(xv, perGraph(xv))
  const squared = sum(mul(centred, centred), 1, true)
  const norm = options.individually === true ? add(sqrt(squared), eps) : sqrt(add(perGraph(squared), eps))
  return mul(div(centred, norm), scale)
}

/**
 * What {@link dropEdge} keeps.
 *
 * @example
 * ```ts
 * import { dropEdge } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(dropEdge(key(0), [[0, 1], [1, 0]], 1).mask) // => [0, 0]
 * ```
 */
export interface DropEdgeResult {
  /** The kept edges `[2, E']`, in their order. */
  readonly edgeIndex: Tensor<'int32'>
  /** Which of the input edges were kept `[E]`. */
  readonly mask: Tensor<'bool'>
  /** The kept edges' weights, when weights were given. */
  readonly edgeWeight?: Value
}

/**
 * DropEdge (Rong et al. 2020; PyTorch Geometric's dropout_edge): drop each edge with probability `p` for one training
 * step, a regulariser that also slows oversmoothing. With `undirected` an edge and its reverse share one draw, so the
 * graph stays symmetric. Outside training (`training: false`) every edge is kept.
 *
 * @param key - The key of the draws.
 * @param edgeIndex - `[2, E]`.
 * @param p - The probability of dropping an edge, in [0, 1].
 * @param options - Undirected pairs (default false), edge weights to filter alongside, and the training flag (default true).
 * @returns The kept edge index, the mask over the input edges and the kept weights.
 * @throws OmaiError with code `value` when p is outside [0, 1].
 * @concept graph-neural-networks
 * @reference Rong, Huang, Xu and Huang (2020), DropEdge: towards deep graph convolutional networks on node classification.
 * @example
 * ```ts
 * import { dropEdge } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * dropEdge(key(0), [[0, 1, 2], [1, 2, 0]], 0).edgeIndex.shape // => [2, 3]
 * ```
 */
export function dropEdge(
  key: Key,
  edgeIndex: TensorLike,
  p: number,
  options: { readonly undirected?: boolean; readonly edgeWeight?: TensorLike; readonly training?: boolean } = {},
): DropEdgeResult {
  if (!(p >= 0 && p <= 1)) throw new OmaiError('value', `dropEdge: p must be in [0, 1], got ${p}`)
  const edges = edgeList(edgeIndex)
  const count = edges.source.length
  const draws = toFlat(uniform(key, [count]))
  // An undirected pair takes the draw of its first edge in the list.
  const first = new Map<string, number>()
  const keep = edges.source.map((s, e) => {
    if (options.training === false) return true
    const t = edges.target[e] ?? 0
    const pair = options.undirected === true ? `${Math.min(s, t)},${Math.max(s, t)}` : String(e)
    const at = first.get(pair) ?? e
    first.set(pair, at)
    return (draws[at] ?? 0) >= p
  })
  const kept = keep.flatMap((k, e) => (k ? [e] : []))
  return {
    edgeIndex: fromStorage(
      Int32Array.from([...kept.map((e) => edges.source[e] ?? 0), ...kept.map((e) => edges.target[e] ?? 0)]),
      [2, kept.length],
      'int32',
    ),
    mask: fromStorage(
      Uint8Array.from(keep, (k) => (k ? 1 : 0)),
      [count],
      'bool',
    ),
    ...(options.edgeWeight === undefined ? {} : { edgeWeight: take(fl(options.edgeWeight), indexTensor(kept), 0) }),
  }
}

/** Result of {@link maskFeatures}. */
export interface MaskFeaturesResult {
  /** The features with the masked entries replaced, `[N, F]`. */
  readonly x: Value
  /** `columns`: which of the `F` feature columns were masked `[F]`; `rows`: which of the `N` nodes were masked `[N]`. */
  readonly mask: Value
}

/** Options of {@link maskFeatures}. */
export interface MaskFeaturesOptions {
  /**
   * `columns` (default, GRACE): each feature column is zeroed with probability `p`, for every node. `rows` (GraphMAE): exactly
   * `round(p N)` nodes, drawn without replacement, have their whole feature row replaced.
   */
  readonly mode?: 'columns' | 'rows'
  /** In `rows` mode, the row put in place of a masked node's features `[F]` (a learned [MASK] token; default zeros). */
  readonly token?: TensorLike
}

/**
 * Mask node features for self-supervised graph learning: GRACE zeroes whole feature columns at random (the same columns
 * for every node), GraphMAE hides a set of nodes and puts a learned token in their place. The draws come from the key, so a
 * view is reproducible.
 *
 * @param key - The key of the draws.
 * @param x - Node features `[N, F]`.
 * @param p - The share masked, in [0, 1].
 * @param options - The mode and, for rows, the replacement token.
 * @returns The masked features and the mask.
 * @throws OmaiError with code `value` when p is outside [0, 1], `shape` when the token is not a row of F entries.
 * @concept graph-neural-networks
 * @reference Zhu et al. (2020), Deep graph contrastive representation learning; Hou et al. (2022), GraphMAE.
 * @index function Mask node features by columns (GRACE) or by nodes with a token (GraphMAE).
 * @example
 * ```ts
 * import { maskFeatures } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * // p = 1 masks every column; p = 0 masks none.
 * toArray(maskFeatures(key(0), [[1, 2], [3, 4]], 1).x) // => [[0, 0], [0, 0]]
 * toArray(maskFeatures(key(0), [[1, 2], [3, 4]], 0).x) // => [[1, 2], [3, 4]]
 * ```
 */
export function maskFeatures(
  key: Key,
  x: TensorLike,
  p: number,
  options: MaskFeaturesOptions = {},
): MaskFeaturesResult {
  if (!(p >= 0 && p <= 1)) throw new OmaiError('value', `maskFeatures: p must be in [0, 1], got ${p}`)
  const features = fl(x)
  const [n = 0, f = 0] = features.shape
  const mode = options.mode ?? 'columns'
  if (mode === 'columns') {
    const hidden = less(uniform(key, [f]), p)
    return { x: mul(features, reshape(cast(logicalNot(hidden), 'float64'), [1, f])), mask: hidden }
  }
  const count = Math.round(p * n)
  const order = permutation(key, n)
  const hidden = less(scatterRank(order), count)
  const token = options.token === undefined ? zeros([f]) : fl(options.token)
  if (token.shape.length !== 1 || token.shape[0] !== f)
    throw new OmaiError('shape', `maskFeatures: the token must have ${f} entries, got [${token.shape.join(', ')}]`)
  return { x: where(reshape(hidden, [n, 1]), reshape(token, [1, f]), features), mask: hidden }
}

/** The position of each node in a permutation `order` (the inverse permutation), so the first `count` of the order are the ones below `count`. */
function scatterRank(order: Tensor<'int32'>): Tensor<'int32'> {
  return argsort(order, -1, false) as Tensor<'int32'>
}

/** Result of {@link topKPool}. */
export interface TopKPoolResult {
  /** The kept nodes' features, gated by their scores, `[N', F]`. */
  readonly x: Value
  /** The edges among the kept nodes, renumbered, `[2, E']`. */
  readonly edgeIndex: Tensor<'int32'>
  /** The graph of each kept node. */
  readonly batch: readonly number[]
  /** The original index of each kept node. */
  readonly perm: readonly number[]
  /** All nodes' scores tanh(x p / |p|) `[N]`. */
  readonly score: Value
}

/**
 * Top-k graph pooling (Gao and Ji 2019; PyTorch Geometric's TopKPooling): score each node by projecting its features
 * on a learnt vector, keep the ceil(ratio n) best nodes of each graph, gate their features by tanh of the score (so
 * the projection gets gradients) and keep the edges between kept nodes.
 *
 * @param x - Node features `[N, F]`.
 * @param edgeIndex - `[2, E]`.
 * @param weight - The projection `[F]`.
 * @param options - `ratio` (default 0.5) and the `batch` vector (default one graph).
 * @returns The pooled graph.
 * @reference Gao and Ji (2019), Graph U-Nets.
 * @example
 * ```ts
 * import { topKPool } from 'omai-engine/nn'
 * topKPool([[1], [3], [2], [0]], [[0, 1, 2], [1, 2, 3]], [1]).perm // => [1, 2]
 * ```
 */
export function topKPool(
  x: TensorLike,
  edgeIndex: TensorLike,
  weight: TensorLike,
  options: { readonly ratio?: number; readonly batch?: readonly number[] } = {},
): TopKPoolResult {
  const xv = fl(x)
  const w = reshape(fl(weight), [-1, 1])
  const n = xv.shape[0] ?? 0
  const len = sqrt(sum(mul(w, w)))
  const score = reshape(tanh(div(matmul(xv, w), len)), [n])
  const s = toFlat(primalOf(score))
  const batch = options.batch ?? new Array<number>(n).fill(0)
  const ratio = options.ratio ?? 0.5
  const graphs = new Map<number, number[]>()
  for (let i = 0; i < n; i++) graphs.set(batch[i] ?? 0, [...(graphs.get(batch[i] ?? 0) ?? []), i])
  const perm: number[] = []
  for (const g of [...graphs.keys()].sort((a, b) => a - b)) {
    const nodes = [...(graphs.get(g) ?? [])].sort((a, b) => (s[b] ?? 0) - (s[a] ?? 0) || a - b)
    for (const v of nodes.slice(0, Math.ceil(ratio * nodes.length))) perm.push(v)
  }
  const index = new Map(perm.map((v, i) => [v, i]))
  const { source, target } = edgeList(edgeIndex)
  const kept: [number, number][] = []
  for (const [e, a] of source.entries()) {
    const ia = index.get(a)
    const ib = index.get(target[e] ?? -1)
    if (ia !== undefined && ib !== undefined) kept.push([ia, ib])
  }
  const idx = indexTensor(perm)
  return {
    x: mul(take(xv, idx, 0), expandDims(take(score, idx, 0), 1)),
    edgeIndex: fromStorage(
      Int32Array.from([...kept.map((k) => k[0]), ...kept.map((k) => k[1])]),
      [2, kept.length],
      'int32',
    ),
    batch: perm.map((v) => batch[v] ?? 0),
    perm,
    score,
  }
}
