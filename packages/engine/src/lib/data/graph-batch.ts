/**
 * Several graphs as one dataset and as one graph. `stackGraphs` lays graphs of different sizes out as one tensor, a row
 * a graph, which is what a graph-level estimator takes as `x` (so that rows are graphs, and splitting and cross
 * validation work on them as on any table). `batchGraphs` turns such a tensor into the disjoint union of its graphs
 * (PyTorch Geometric's `Batch`), on which a graph network runs once for all of them.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  arange,
  asTensor,
  bincount,
  concat,
  expandDims,
  floorDiv,
  isTensor,
  less,
  mul,
  nonzero,
  notEqual,
  ones,
  reshape,
  searchsorted,
  segmentSum,
  sliceAxis,
  stack,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
} from '../tensor/index.ts'
import type { GraphRecord } from './schema/graph.ts'

/** Options of {@link stackGraphs}. */
export interface StackGraphsOptions {
  /** The number of node places of every graph (default: the size of the largest graph). */
  readonly nodes?: number
}

/**
 * Graphs as one tensor `[g, n, n + 1 + f]`, padded to `n` node places. Row `i` of graph `k` holds the node's row of the
 * adjacency matrix (the edge weight, or 1, from node `i` to node `j` in column `j`; an undirected edge in both), then 1
 * when the node exists and 0 for padding, then the node's `f` features. Every graph must have features of the same
 * width, or none.
 *
 * @param graphs - The graphs, as `graphRecord` makes them (`GraphData.graphs`).
 * @param options - The number of node places.
 * @returns The stacked tensor, what `graphClassifier` and `graphRegressor` take as `x`.
 * @throws OmaiError with code `value` for no graphs, too few places, or features of different widths.
 * @concept graph-neural-networks
 * @index function Stack graphs of different sizes into one tensor, a row a graph.
 * @example
 * ```ts
 * import { graphRecord, stackGraphs } from 'omai-engine/data'
 * // A single edge and a path of three nodes, three node places each.
 * stackGraphs([graphRecord([[0, 1]]), graphRecord([[0, 1], [1, 2]])]).shape // => [2, 3, 4]
 * ```
 */
export function stackGraphs(graphs: readonly GraphRecord[], options: StackGraphsOptions = {}): Tensor<'float64'> {
  if (graphs.length === 0) throw new OmaiError('value', 'stackGraphs: needs at least one graph')
  const largest = graphs.reduce((m, g) => Math.max(m, g.nNodes), 0)
  const n = options.nodes ?? largest
  if (n < largest) throw new OmaiError('value', `stackGraphs: a graph has ${largest} nodes and there are ${n} places`)
  const f = graphs[0]?.nodeFeatures?.shape[1] ?? 0
  if (graphs.some((g) => (g.nodeFeatures?.shape[1] ?? 0) !== f))
    throw new OmaiError('value', 'stackGraphs: every graph must have node features of the same width, or none')
  const width = n + 1 + f
  const at: Tensor[] = []
  const values: Tensor[] = []
  const put = (flat: TensorLike, value: TensorLike): void => {
    at.push(asTensor(flat, 'int32') as Tensor)
    values.push(asTensor(value, 'float64') as Tensor)
  }
  for (const [k, g] of graphs.entries()) {
    const start = k * n * width
    const m = g.edges.shape[0] ?? 0
    const nodeStart = add(mul(arange(0, g.nNodes, 1, { dtype: 'int32' }), width), start)
    put(add(nodeStart, n), ones([g.nNodes]))
    if (f > 0) {
      const columns = add(expandDims(nodeStart, 1), arange(n + 1, width, 1, { dtype: 'int32' }))
      put(reshape(columns, [-1]), reshape(g.nodeFeatures as Tensor, [-1]))
    }
    if (m === 0) continue
    const source = reshape(sliceAxis(g.edges, 1, 0, 1), [m])
    const target = reshape(sliceAxis(g.edges, 1, 1, 2), [m])
    const weight = (g.edgeWeights ?? ones([m])) as Tensor
    put(add(add(mul(source, width), target), start), weight)
    if (g.directed) continue
    // The reverse of every edge but a self loop, which is one entry of the matrix already.
    const [other] = nonzero(notEqual(source, target)) as [Tensor]
    if ((other.shape[0] ?? 0) === 0) continue
    const back = add(mul(take(target, other, 0), width), take(source, other, 0))
    put(add(back, start), take(weight, other, 0))
  }
  const out = segmentSum(concat(values, 0), concat(at, 0), graphs.length * n * width)
  return reshape(out, [graphs.length, n, width]) as Tensor<'float64'>
}

/** The disjoint union of several graphs: their nodes numbered one after another, with no edge between two graphs. */
export interface GraphBatch {
  /** Edges `[2, E]` (source, target) in the numbering of the union; an undirected edge appears in both directions. */
  readonly edgeIndex: Tensor<'int32'>
  /** The weight of each edge `[E]`. */
  readonly edgeWeight: Tensor<'float64'>
  /** The graph of each node `[N]`. */
  readonly batch: Tensor<'int32'>
  /** Where each node sits in the padded layout, graph times places plus node `[N]`. */
  readonly index: Tensor<'int32'>
  /** Node features `[N, f]`, when the graphs have any. */
  readonly features?: Tensor<'float64'>
  /** The number of nodes of each graph `[g]`. */
  readonly counts: Tensor<'int32'>
  /** The number of graphs. */
  readonly numGraphs: number
  /** The number of node places of each graph in the padded layout. */
  readonly places: number
  /** The adjacency matrices `[g, places, places]`, padding rows and columns zero. */
  readonly adjacency: Tensor<'float64'>
  /** 1 where a place holds a node, 0 for padding `[g, places]`. */
  readonly present: Tensor<'float64'>
}

/**
 * The graphs of a stacked tensor as one graph. `x` is what {@link stackGraphs} makes, `[g, n, n + 1 + f]`, or plain
 * adjacency matrices `[g, n, n]` of graphs that all have `n` nodes and no features.
 *
 * @param x - The stacked graphs.
 * @returns The disjoint union, with the graph of every node and the padded adjacency beside it.
 * @throws OmaiError with code `shape` for another shape, and `value` for an edge to a padding place.
 * @concept graph-neural-networks
 * @index function Batch graphs as their disjoint union, with the graph of every node.
 * @example
 * ```ts
 * import { batchGraphs, graphRecord, stackGraphs } from 'omai-engine/data'
 * import { toArray } from 'omai-engine/tensor'
 * const b = batchGraphs(stackGraphs([graphRecord([[0, 1]]), graphRecord([[0, 1], [1, 2]])]))
 * toArray(b.batch) // => [0, 0, 1, 1, 1]
 * toArray(b.edgeIndex) // => [[0, 1, 2, 3, 3, 4], [1, 0, 3, 2, 4, 3]]
 * ```
 */
export function batchGraphs(x: TensorLike): GraphBatch {
  const t = asTensor(x, 'float64') as Tensor<'float64'>
  if (!isTensor(t)) throw new OmaiError('value', 'batchGraphs: expected concrete data')
  const [g = 0, n = 0, width = 0] = t.shape
  if (t.shape.length !== 3 || g === 0 || (width !== n && width < n + 1))
    throw new OmaiError(
      'shape',
      `batchGraphs: expected graphs [g, n, n] or [g, n, n + 1 + features], got [${t.shape.join(', ')}]`,
    )
  const adjacency = sliceAxis(t, 2, 0, n) as Tensor<'float64'>
  const present = (width === n ? ones([g, n]) : reshape(sliceAxis(t, 2, n, n + 1), [g, n])) as Tensor<'float64'>
  const [index] = nonzero(reshape(present, [-1])) as [Tensor<'int32'>]
  const batch = asTensor(floorDiv(index, n), 'int32') as Tensor<'int32'>
  const counts = asTensor(bincount(batch, g), 'int32') as Tensor<'int32'>
  const [graphOf, from, to] = nonzero(adjacency) as [Tensor<'int32'>, Tensor<'int32'>, Tensor<'int32'>]
  const source = add(mul(graphOf, n), from) as Tensor<'int32'>
  const target = add(mul(graphOf, n), to) as Tensor<'int32'>
  const there = reshape(present, [-1])
  const edges = source.shape[0] ?? 0
  if (edges > 0 && toFlat(less(mul(take(there, source, 0), take(there, target, 0)), 0.5)).some(Boolean))
    throw new OmaiError('value', 'batchGraphs: an edge goes to a padding place')
  const edgeIndex = stack([searchsorted(index, source), searchsorted(index, target)], 0) as Tensor<'int32'>
  const weightAt = add(mul(graphOf, n * n), add(mul(from, n), to))
  const edgeWeight = take(reshape(adjacency, [-1]), weightAt, 0) as Tensor<'float64'>
  const f = width === n ? 0 : width - n - 1
  const features =
    f === 0 ? undefined : (take(reshape(sliceAxis(t, 2, n + 1, width), [g * n, f]), index, 0) as Tensor<'float64'>)
  return {
    edgeIndex,
    edgeWeight,
    batch,
    index,
    ...(features === undefined ? {} : { features }),
    counts,
    numGraphs: g,
    places: n,
    adjacency,
    present,
  }
}
