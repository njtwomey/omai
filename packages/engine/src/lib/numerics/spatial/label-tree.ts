/**
 * A label tree for extreme multilabel classification (Parabel's partition, Prabhu et al.): the labels, each a vector, are
 * split recursively into two halves of equal size by 2-means, so that a query reaches the few labels near it by beam
 * search, scoring a handful of nodes and one leaf's worth of labels instead of every label.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  arange,
  argsort,
  div,
  matmul,
  mean,
  norm,
  primalOf,
  promoteFloat,
  stack,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  topk,
  type Value,
} from '../../tensor/index.ts'
import { cdist } from '../geometry/index.ts'
import { kmeansCodebook } from './quantisation.ts'

/** One node of a {@link LabelTree}. */
export interface LabelTreeNode {
  /** Position in {@link LabelTree.nodes} (the root is 0, a node comes before its descendants). */
  readonly id: number
  readonly depth: number
  /** The two children, or null in a leaf. */
  readonly children: readonly [number, number] | null
  /** Every label at or below the node, in the order the splits left them. */
  readonly labels: readonly number[]
  /** The mean of the label vectors below, scaled to unit length `[d]`. */
  readonly centre: Tensor
}

/** A balanced binary tree over label vectors. */
export interface LabelTree {
  /** The nodes, the root first. */
  readonly nodes: readonly LabelTreeNode[]
  /** The label vectors the tree was built over `[L, d]`. */
  readonly vectors: Tensor
  /** The centres of all the nodes, one row each `[nodes, d]`: row i is `nodes[i].centre`. */
  readonly centres: Tensor
  readonly leafSize: number
}

/** The options of {@link labelTree}. */
export interface LabelTreeOptions {
  /** The most labels a leaf holds (default 100). */
  readonly leafSize?: number
  /** The key the 2-means seeding draws from (a node folds in its own id). */
  readonly key: Key
  /** Lloyd iterations per split (default 50). */
  readonly maxIterations?: number
}

/** The mean of the rows scaled to unit length (the mean itself when it is zero). */
function unitMean(rows: Tensor): Tensor {
  const m = primalOf(mean(rows, 0))
  const length = toFlat(norm(m))[0] ?? 0
  return length === 0 ? m : primalOf(div(m, length))
}

/**
 * A balanced binary tree over label vectors (the label partition of Parabel): a node with more than `leafSize` labels is
 * split by 2-means ({@link kmeansCodebook}) on its label vectors, the labels are ordered by how much nearer they are to
 * the first centre than to the second, and cut at the median, so the two halves differ in size by at most one and the
 * depth is the ceiling of `log2(L / leafSize)`. Every label is in exactly one leaf.
 *
 * @param labelVectors - One vector per label `[L, d]` (for example the mean of the instances that carry it).
 * @param options - The `leafSize` and the `key`.
 * @returns The tree.
 * @throws OmaiError with code `value` when `leafSize` is below 1, and `shape` unless the vectors are `[L, d]` with `L >= 1`.
 * @reference Y. Prabhu, A. Kag, S. Harsola, R. Agrawal and M. Varma, Parabel: partitioned label trees for extreme
 * classification with application to dynamic search advertising, WWW (2018).
 * @index function Balanced 2-means tree over label vectors for extreme classification.
 * @example
 * ```ts
 * import { labelTree } from 'omai-engine/numerics/spatial'
 * import { key } from 'omai-engine/random'
 * const tree = labelTree([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], { leafSize: 2, key: key(0) })
 * tree.nodes.length // => 3
 * tree.nodes.filter((node) => node.children === null).map((node) => [...node.labels].sort()).sort() // => [[0, 1], [2, 3]]
 * ```
 */
export function labelTree(labelVectors: TensorLike, options: LabelTreeOptions): LabelTree {
  const { leafSize = 100, maxIterations = 50 } = options
  if (!Number.isInteger(leafSize) || leafSize < 1)
    throw new OmaiError('value', `labelTree: leafSize must be a positive integer, got ${leafSize}`)
  const vectors = primalOf(promoteFloat(labelVectors)[0] as Value)
  if (vectors.shape.length !== 2 || (vectors.shape[0] ?? 0) < 1)
    throw new OmaiError('shape', 'labelTree: the label vectors must be [L, d] with L >= 1')
  const nodes: LabelTreeNode[] = []
  const build = (labels: readonly number[], depth: number): number => {
    const id = nodes.length
    const rows = primalOf(take(vectors, labels, 0))
    const centre = unitMean(rows)
    nodes.push({ id, depth, children: null, labels, centre })
    if (labels.length <= leafSize) return id
    const { centroids } = kmeansCodebook(rows, 2, { key: foldIn(options.key, id), maxIterations })
    // Nearer the first centre is a smaller gap; the median of the gaps splits the labels in halves.
    const gap = matmul(cdist(rows, centroids), tensor([1, -1]))
    const sorted = Array.from(toFlat(argsort(gap)), (i) => labels[i] ?? 0)
    const half = Math.ceil(sorted.length / 2)
    const left = build(sorted.slice(0, half), depth + 1)
    const right = build(sorted.slice(half), depth + 1)
    nodes[id] = { id, depth, children: [left, right], labels, centre }
    return id
  }
  build(Array.from(toFlat(arange(vectors.shape[0] ?? 0)), Number), 0)
  return { nodes, vectors, centres: primalOf(stack(nodes.map((node) => node.centre))), leafSize }
}

/** What a beam search asks a custom score about: a node (when choosing which to keep) or a label (in the final leaves). */
export type BeamTarget =
  | { readonly kind: 'node'; readonly node: number }
  | { readonly kind: 'label'; readonly label: number }

/** The options of {@link beamSearch}. */
export interface BeamSearchOptions {
  /** How many nodes to keep at each level. */
  readonly beam: number
  /** How many labels to return. */
  readonly k: number
  /**
   * The score of a node or a label, larger is better (default the inner product of the query with the node's centre or the
   * label's vector, which suits unit vectors; a classifier's score takes the same place).
   */
  readonly score?: (target: BeamTarget) => number
}

/** The result of {@link beamSearch}. */
export interface BeamResult {
  /** The best labels found, best first (fewer than `k` when the leaves reached hold fewer). */
  readonly top: number[]
  /** How many scores were computed: one per child of an expanded node, plus one per label of the leaves reached. */
  readonly scored: number
  /** The leaves reached (node ids). */
  readonly leaves: number[]
}

/**
 * Beam search down a {@link LabelTree}: from the root, each internal node of the beam is replaced by its two children,
 * all scored, and the `beam` best nodes of the level (leaves already reached compete too) are kept; when the beam holds
 * only leaves, the labels in them are scored and the `k` best returned. With `beam` at least the number of leaves the
 * search scores every label and returns the exact top k; a small beam scores about `2 * depth * beam` nodes and
 * `beam * leafSize` labels.
 *
 * @param tree - The tree.
 * @param query - The query vector `[d]`.
 * @param options - `beam`, `k` and optionally a `score` of nodes and labels.
 * @returns The top labels, the number of scores computed and the leaves reached.
 * @throws OmaiError with code `value` when `beam` or `k` is below 1 or a score is not a number, and `shape` when the query
 *   does not match the vectors.
 * @index function Beam search over a label tree: top labels from few scores.
 * @example
 * ```ts
 * import { beamSearch, labelTree } from 'omai-engine/numerics/spatial'
 * import { key } from 'omai-engine/random'
 * const tree = labelTree([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], { leafSize: 2, key: key(0) })
 * const found = beamSearch(tree, [1, 0], { beam: 1, k: 2 })
 * found.top // => [0, 1]
 * found.scored // => 4
 * ```
 */
export function beamSearch(tree: LabelTree, query: TensorLike, options: BeamSearchOptions): BeamResult {
  const { beam, k, score } = options
  if (!Number.isInteger(beam) || beam < 1)
    throw new OmaiError('value', `beamSearch: beam must be a positive integer, got ${beam}`)
  if (!Number.isInteger(k) || k < 1) throw new OmaiError('value', `beamSearch: k must be a positive integer, got ${k}`)
  const q = primalOf(promoteFloat(query)[0] as Value)
  if (q.shape.length !== 1 || q.shape[0] !== tree.vectors.shape[1])
    throw new OmaiError('shape', `beamSearch: the query must be a vector of length ${tree.vectors.shape[1]}`)
  let scored = 0
  /** Scores of the targets, by the custom score or by the inner product of the query with `rows`. */
  const scores = (targets: readonly BeamTarget[], rows: () => Tensor): number[] => {
    scored += targets.length
    const values =
      score === undefined ? Array.from(toFlat(matmul(rows(), q)), Number) : targets.map((target) => score(target))
    if (values.some((v) => Number.isNaN(v))) throw new OmaiError('value', 'beamSearch: a score is not a number')
    return values
  }
  let frontier: { readonly node: number; readonly score: number }[] = [{ node: 0, score: 0 }]
  const childrenOf = (node: number): readonly [number, number] | null => tree.nodes[node]?.children ?? null
  while (frontier.some((f) => childrenOf(f.node) !== null)) {
    const opened = frontier.flatMap((f) => childrenOf(f.node) ?? [])
    const values = scores(
      opened.map((node) => ({ kind: 'node', node })),
      () => primalOf(take(tree.centres, opened, 0)),
    )
    let next = 0
    const level = frontier.flatMap((f) => {
      const children = childrenOf(f.node)
      if (children === null) return [f]
      return children.map((node) => ({ node, score: values[next++] ?? Number.NEGATIVE_INFINITY }))
    })
    // A stable sort: nodes that tie keep their order in the level.
    frontier = level.sort((a, b) => b.score - a.score).slice(0, beam)
  }
  const candidates = frontier.flatMap((f) => tree.nodes[f.node]?.labels ?? [])
  const labelScores = scores(
    candidates.map((label) => ({ kind: 'label', label })),
    () => primalOf(take(tree.vectors, candidates, 0)),
  )
  const best = toFlat(topk(tensor(labelScores), Math.min(k, candidates.length)).indices)
  return {
    top: Array.from(best, (i) => candidates[i] ?? 0),
    scored,
    leaves: frontier.map((f) => f.node),
  }
}
