/**
 * Link prediction on undirected graphs: the classic neighbourhood scores of a node pair (common neighbours, Jaccard,
 * Adamic-Adar, resource allocation and preferential attachment, as NetworkX's `link_prediction` functions) and the
 * split of a graph's edges into a training graph and held-out positive and negative pairs, the setting in which link
 * predictors (scores or graph autoencoders) are evaluated.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key, permutation, randint } from '../random/index.ts'
import { neighbourSets } from './_neighbours.ts'
import { type Graph, graph, hasEdge, type NodeId, nodeIndex } from './graph.ts'

/** The neighbourhood scores of {@link linkPredictionScores}. */
export type LinkScore =
  | 'common-neighbours'
  | 'jaccard'
  | 'adamic-adar'
  | 'resource-allocation'
  | 'preferential-attachment'

/**
 * Neighbourhood scores of node pairs for link prediction (Liben-Nowell and Kleinberg 2007; NetworkX's
 * `common_neighbors`, `jaccard_coefficient`, `adamic_adar_index`, `resource_allocation_index` and
 * `preferential_attachment`): with `N(u)` the neighbours of u (self-loops ignored), the count `|N(u) ∩ N(v)|`, the
 * Jaccard ratio `|N(u) ∩ N(v)| / |N(u) ∪ N(v)|` (0 for an empty union), `sum 1 / log |N(w)|` and `sum 1 / |N(w)|` over the
 * common neighbours w, and `|N(u)| |N(v)|`.
 *
 * @param g - An undirected graph.
 * @param pairs - The node pairs to score (default every pair that is not an edge, as NetworkX's `non_edges`).
 * @param options - The score (default common neighbours).
 * @returns One score per pair, and the pairs (as node indices) in the same order.
 * @throws OmaiError with code `value` for a directed graph or an unknown node.
 * @concept link-prediction
 * @index function Link prediction scores: common neighbours, Jaccard, Adamic-Adar and more.
 * @example
 * ```ts
 * import { graph, linkPredictionScores } from 'omai-engine/graph'
 * // A square 0 - 1 - 2 - 3 - 0: the diagonals share two neighbours.
 * const square = graph([[0, 1], [1, 2], [2, 3], [3, 0]])
 * linkPredictionScores(square).scores // => [2, 2]
 * linkPredictionScores(square, [[0, 2]], { kind: 'jaccard' }).scores // => [1]
 * ```
 */
export function linkPredictionScores(
  g: Graph,
  pairs?: readonly (readonly [NodeId, NodeId])[],
  options: { readonly kind?: LinkScore } = {},
): { readonly scores: number[]; readonly pairs: [number, number][] } {
  if (g.directed) throw new OmaiError('value', 'linkPredictionScores: the graph must be undirected')
  const kind = options.kind ?? 'common-neighbours'
  const nb = neighbourSets(g)
  const which: [number, number][] =
    pairs === undefined
      ? Array.from({ length: g.n }, (_, u) => u).flatMap((u) =>
          Array.from({ length: g.n - u - 1 }, (_, j) => u + 1 + j)
            .filter((v) => !hasEdge(g, u, v))
            .map((v): [number, number] => [u, v]),
        )
      : pairs.map(([u, v]): [number, number] => [nodeIndex(g, u), nodeIndex(g, v)])
  const scores = which.map(([u, v]) => {
    const a = nb[u] ?? new Set<number>()
    const b = nb[v] ?? new Set<number>()
    const common = [...a].filter((w) => b.has(w))
    switch (kind) {
      case 'common-neighbours':
        return common.length
      case 'jaccard': {
        const union = new Set([...a, ...b]).size
        return union === 0 ? 0 : common.length / union
      }
      case 'adamic-adar':
        return common.reduce((s, w) => s + 1 / Math.log(nb[w]?.size ?? 1), 0)
      case 'resource-allocation':
        return common.reduce((s, w) => s + 1 / (nb[w]?.size ?? 1), 0)
      case 'preferential-attachment':
        return a.size * b.size
      default:
        throw new OmaiError('value', `linkPredictionScores: unknown score '${String(kind)}'`)
    }
  })
  return { scores, pairs: which }
}

/** The split of {@link splitEdges}. */
export interface EdgeSplit {
  /** The graph without the held-out edges (same nodes). */
  readonly train: Graph
  /** The held-out edges, as node index pairs `[u, v]` with `u < v`. */
  readonly testPositive: [number, number][]
  /** As many node pairs that are not edges of the whole graph, drawn uniformly. */
  readonly testNegative: [number, number][]
}

/**
 * Split the edges of an undirected graph for link prediction (as PyTorch Geometric's `RandomLinkSplit` with one test
 * part): a share of the edges is held out as positives and removed from the training graph, and as many negatives are
 * drawn uniformly from the pairs that are not edges of the whole graph (without repeats). Weights and nodes are kept.
 *
 * @param key - The random key.
 * @param g - An undirected graph.
 * @param testFraction - The share of edges held out (rounded down; default 0.1).
 * @returns The training graph and the held-out positive and negative pairs.
 * @throws OmaiError with code `value` for a directed graph, a fraction outside [0, 1), or too few non-edges.
 * @concept link-prediction
 * @example
 * ```ts
 * import { cycleGraph, splitEdges } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * const split = splitEdges(key(0), cycleGraph(10), 0.2)
 * [split.train.edges.length, split.testPositive.length, split.testNegative.length] // => [8, 2, 2]
 * ```
 */
export function splitEdges(key: Key, g: Graph, testFraction = 0.1): EdgeSplit {
  if (g.directed) throw new OmaiError('value', 'splitEdges: the graph must be undirected')
  if (!(testFraction >= 0 && testFraction < 1))
    throw new OmaiError('value', 'splitEdges: testFraction must be in [0, 1)')
  const m = g.edges.length
  const nTest = Math.floor(testFraction * m)
  const order = permutation(foldIn(key, 0), m).data
  const held = new Set(Array.from(order.subarray(0, nTest)))
  const testPositive = Array.from(held, (e): [number, number] => {
    const edge = g.edges[e] as { readonly source: number; readonly target: number }
    return [Math.min(edge.source, edge.target), Math.max(edge.source, edge.target)]
  }).sort((p, q) => p[0] - q[0] || p[1] - q[1])
  const kept = g.edges.flatMap((e, i): [number, number, number][] =>
    held.has(i) ? [] : [[e.source, e.target, e.weight]],
  )
  const train = graph(kept, { nodes: [...g.labels] })
  const free = (g.n * (g.n - 1)) / 2 - g.edges.filter((e) => e.source !== e.target).length
  if (free < nTest) throw new OmaiError('value', `splitEdges: ${nTest} negatives asked for, ${free} non-edges exist`)
  const seen = new Set<number>()
  const testNegative: [number, number][] = []
  for (let round = 0; testNegative.length < nTest; round++) {
    const draws = randint(foldIn(foldIn(key, 1), round), [2 * nTest + 8], 0, g.n).data
    for (let t = 0; t + 1 < draws.length && testNegative.length < nTest; t += 2) {
      const u = Math.min(draws[t] ?? 0, draws[t + 1] ?? 0)
      const v = Math.max(draws[t] ?? 0, draws[t + 1] ?? 0)
      const code = u * g.n + v
      if (u === v || seen.has(code) || hasEdge(g, u, v)) continue
      seen.add(code)
      testNegative.push([u, v])
    }
  }
  return { train, testPositive, testNegative }
}
