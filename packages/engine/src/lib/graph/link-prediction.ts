/**
 * Link prediction on undirected graphs: the classic neighbourhood scores of a node pair (common neighbours, Jaccard,
 * Adamic-Adar, resource allocation and preferential attachment, as NetworkX's `link_prediction` functions) and the
 * split of a graph's edges into a training graph and held-out positive and negative pairs, the setting in which link
 * predictors (scores or graph autoencoders) are evaluated.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key, permutation, randint } from '../random/index.ts'
import { asTensor, concat, ones, reshape, segmentSum, type Tensor, zeros } from '../tensor/index.ts'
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
        return common.reduce((s, w) => s + degreeWeight(kind, nb[w]?.size ?? 1), 0)
      case 'resource-allocation':
        return common.reduce((s, w) => s + degreeWeight(kind, nb[w]?.size ?? 1), 0)
      case 'preferential-attachment':
        return a.size * b.size
      default:
        throw new OmaiError('value', `linkPredictionScores: unknown score '${String(kind)}'`)
    }
  })
  return { scores, pairs: which }
}

/** The term a common neighbour `w` adds to the two scores that weigh a neighbour by its degree. */
const degreeWeight = (kind: 'adamic-adar' | 'resource-allocation', degree: number): number =>
  kind === 'adamic-adar' ? 1 / Math.log(degree) : 1 / degree

/**
 * What each node contributes to the score of a pair: for the four scores of common neighbours, the term of every common
 * neighbour (1, `1 / |N(u) ∪ N(v)|`, `1 / log |N(w)|` or `1 / |N(w)|`), so that a row sums to the score of
 * {@link linkPredictionScores} and shows which neighbours it rests on. Preferential attachment is the product of the two
 * degrees and has no such terms: its rows are zero.
 *
 * @param g - An undirected graph.
 * @param pairs - The node pairs.
 * @param options - The score (default common neighbours).
 * @returns The terms `[pairs, nodes]`.
 * @throws OmaiError with code `value` for a directed graph or an unknown node.
 * @concept link-prediction
 * @index function What each node adds to a neighbourhood link score.
 * @example
 * ```ts
 * import { graph, linkScoreTerms } from 'omai-engine/graph'
 * const square = graph([[0, 1], [1, 2], [2, 3], [3, 0]])
 * linkScoreTerms(square, [[0, 2]]) // => [[0, 1, 0, 1]]
 * ```
 */
export function linkScoreTerms(
  g: Graph,
  pairs: readonly (readonly [NodeId, NodeId])[],
  options: { readonly kind?: LinkScore } = {},
): Tensor<'float64'> {
  if (g.directed) throw new OmaiError('value', 'linkScoreTerms: the graph must be undirected')
  const kind = options.kind ?? 'common-neighbours'
  const nb = neighbourSets(g)
  const at: number[] = []
  const terms: number[] = []
  for (const [row, [from, to]] of pairs.entries()) {
    if (kind === 'preferential-attachment') break
    const a = nb[nodeIndex(g, from)] ?? new Set<number>()
    const b = nb[nodeIndex(g, to)] ?? new Set<number>()
    const union = kind === 'jaccard' ? new Set([...a, ...b]).size : 0
    for (const w of a) {
      if (!b.has(w)) continue
      at.push(row * g.n + w)
      terms.push(
        kind === 'common-neighbours' ? 1 : kind === 'jaccard' ? 1 / union : degreeWeight(kind, nb[w]?.size ?? 1),
      )
    }
  }
  const sums = segmentSum(asTensor(terms, 'float64'), asTensor(at, 'int32'), pairs.length * g.n)
  return reshape(sums, [pairs.length, g.n]) as Tensor<'float64'>
}

/** The split of {@link splitEdges}. */
export interface EdgeSplit {
  /** The graph without the held-out edges (same nodes). */
  readonly train: Graph
  /** The held-out edges, as node index pairs `[u, v]` with `u < v`. */
  readonly testPositive: [number, number][]
  /** As many node pairs that are not edges of the whole graph, drawn uniformly. */
  readonly testNegative: [number, number][]
  /** A second held-out part, to choose settings on (empty unless asked for). */
  readonly validationPositive: [number, number][]
  /** As many non-edges for it, none of them among the test negatives. */
  readonly validationNegative: [number, number][]
}

/**
 * Split the edges of an undirected graph for link prediction (as PyTorch Geometric's `RandomLinkSplit`): shares of the
 * edges are held out as positives and removed from the training graph, and as many negatives are drawn uniformly from
 * the pairs that are not edges of the whole graph (without repeats, and none shared between the validation and test
 * parts). A predictor is fitted or scored on `train` alone, so nothing it is judged on was seen. Weights and nodes are
 * kept. The test part is the same whether or not a validation part is asked for.
 *
 * @param key - The random key.
 * @param g - An undirected graph.
 * @param testFraction - The share of edges held out for testing (rounded down; default 0.1).
 * @param validationFraction - The share held out for validation (rounded down; default 0).
 * @returns The training graph and the held-out positive and negative pairs.
 * @throws OmaiError with code `value` for a directed graph, fractions outside [0, 1) or summing to 1 or more, or too
 *   few non-edges.
 * @concept link-prediction
 * @index function Leak-free edge split for link prediction, with sampled negatives.
 * @example
 * ```ts
 * import { cycleGraph, splitEdges } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * const split = splitEdges(key(0), cycleGraph(10), 0.2)
 * [split.train.edges.length, split.testPositive.length, split.testNegative.length] // => [8, 2, 2]
 * splitEdges(key(0), cycleGraph(10), 0.2, 0.1).train.edges.length // => 7
 * ```
 */
export function splitEdges(key: Key, g: Graph, testFraction = 0.1, validationFraction = 0): EdgeSplit {
  if (g.directed) throw new OmaiError('value', 'splitEdges: the graph must be undirected')
  if (!(testFraction >= 0 && validationFraction >= 0 && testFraction + validationFraction < 1))
    throw new OmaiError('value', 'splitEdges: the fractions must be in [0, 1) and sum to less than 1')
  const m = g.edges.length
  const nTest = Math.floor(testFraction * m)
  const nValidation = Math.floor(validationFraction * m)
  const order = permutation(foldIn(key, 0), m).data
  const pairsOf = (ids: Iterable<number>): [number, number][] =>
    Array.from(ids, (e): [number, number] => {
      const edge = g.edges[e] as { readonly source: number; readonly target: number }
      return [Math.min(edge.source, edge.target), Math.max(edge.source, edge.target)]
    }).sort((p, q) => p[0] - q[0] || p[1] - q[1])
  const tested = order.subarray(0, nTest)
  const validated = order.subarray(nTest, nTest + nValidation)
  const held = new Set([...tested, ...validated])
  const kept = g.edges.flatMap((e, i): [number, number, number][] =>
    held.has(i) ? [] : [[e.source, e.target, e.weight]],
  )
  const train = graph(kept, { nodes: [...g.labels] })
  const nNegative = nTest + nValidation
  const free = (g.n * (g.n - 1)) / 2 - g.edges.filter((e) => e.source !== e.target).length
  if (free < nNegative)
    throw new OmaiError('value', `splitEdges: ${nNegative} negatives asked for, ${free} non-edges exist`)
  const seen = new Set<number>()
  const negatives: [number, number][] = []
  // The size of a round comes from the test part alone, so that asking for a validation part does not change it.
  for (let round = 0; negatives.length < nNegative; round++) {
    const draws = randint(foldIn(foldIn(key, 1), round), [2 * nTest + 8], 0, g.n).data
    for (let t = 0; t + 1 < draws.length && negatives.length < nNegative; t += 2) {
      const u = Math.min(draws[t] ?? 0, draws[t + 1] ?? 0)
      const v = Math.max(draws[t] ?? 0, draws[t + 1] ?? 0)
      const code = u * g.n + v
      if (u === v || seen.has(code) || hasEdge(g, u, v)) continue
      seen.add(code)
      negatives.push([u, v])
    }
  }
  return {
    train,
    testPositive: pairsOf(tested),
    testNegative: negatives.slice(0, nTest),
    validationPositive: pairsOf(validated),
    validationNegative: negatives.slice(nTest),
  }
}

/** Node pairs with whether each is an edge: what a link predictor's `score` takes. */
export interface LinkExamples {
  /** The pairs `[m, 2]`, the edges first. */
  readonly x: Tensor<'int32'>
  /** 1 for an edge, 0 for a pair that is not `[m]`. */
  readonly y: Tensor<'float64'>
}

/**
 * The pairs of a split as one dataset: the positive pairs with target 1, then the negative pairs with target 0.
 *
 * @param positive - Node index pairs that are edges.
 * @param negative - Node index pairs that are not.
 * @returns `x` `[m, 2]` and `y` `[m]`.
 * @concept link-prediction
 * @index function Held-out edges and non-edges as pairs and 0/1 targets.
 * @example
 * ```ts
 * import { linkExamples } from 'omai-engine/graph'
 * linkExamples([[0, 1]], [[0, 2], [1, 3]]).y // => [1, 0, 0]
 * ```
 */
export function linkExamples(
  positive: readonly (readonly [number, number])[],
  negative: readonly (readonly [number, number])[],
): LinkExamples {
  const pairs = [...positive, ...negative]
  return {
    x: reshape(asTensor(pairs.flat(), 'int32') as Tensor, [pairs.length, 2]) as Tensor<'int32'>,
    y: concat([ones([positive.length]), zeros([negative.length])], 0) as Tensor<'float64'>,
  }
}
