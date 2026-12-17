/**
 * Pruning decision trees. Minimal cost-complexity pruning as in scikit-learn: the weakest link (the internal node whose
 * subtree buys the least impurity per leaf) is cut, step by step, as an algorithm whose trace is the pruning path of
 * effective alphas; `pruneTree` stops at a given alpha and `costComplexityPath` runs to the root. Reduced-error pruning
 * (Quinlan 1987) replaces a subtree by a leaf bottom-up whenever that does not raise the error on held-out rows, again
 * one node per step.
 */

import { OmaiError } from '../base/index.ts'
import { type PruningPath, pruningPath } from '../exposition/index.ts'
import type { LearnData } from '../learn/estimator.ts'
import { codesFor, matrixView, sampleWeightsOf, targetVector } from '../learn/validation.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TraceTarget,
  traceTarget,
  valueTypes,
} from '../trace/index.ts'
import { type FittedTree, isLeaf, routesLeft } from './tree.ts'

/** The state of {@link weakestLinkAlgorithm}: the subtree so far and the path walked. */
export interface PruneState {
  /** Per node: 1 when it is a leaf of the current subtree (an original leaf or a pruned node). */
  readonly leaf: readonly number[]
  /** Per node: 1 while it is part of the current subtree. */
  readonly inSubtree: readonly number[]
  /** Per node: 1 while it is an internal node of the current subtree. */
  readonly candidate: readonly number[]
  /** The summed leaf risk below each node, and its leaf count. */
  readonly rBranch: readonly number[]
  readonly nLeaves: readonly number[]
  /** The path: effective alphas, total leaf impurity and leaf counts, from the full tree. */
  readonly alphas: readonly number[]
  readonly impurities: readonly number[]
  readonly leaves: readonly number[]
  /** The node pruned last (-1 before the first step). */
  readonly pruned: number
}

/** Parents of the nodes of a tree (-1 for the root). */
function parentsOf(tree: FittedTree): Int32Array {
  const parent = new Int32Array(tree.feature.length).fill(-1)
  for (let i = 0; i < tree.feature.length; i++)
    if (!isLeaf(tree, i)) {
      parent[tree.left[i] ?? 0] = i
      parent[tree.right[i] ?? 0] = i
    }
  return parent
}

/**
 * The paths the pruning algorithms log: the cost-complexity parameter, the leaves and the training error after each step, and the `prune/pruned` event with the node that was collapsed.
 *
 * @example
 * ```ts
 * import type { PrunePath } from 'omai-engine/trees'
 * const path: PrunePath = 'prune/alpha'
 * path // => 'prune/alpha'
 * ```
 */
export type PrunePath = 'prune/alpha' | 'prune/leaves' | 'prune/trainError' | 'prune/pruned'

/** The state of a pruning while it is changed in place. */
type Working = { -readonly [K in keyof PruneState]: PruneState[K] extends readonly number[] ? number[] : PruneState[K] }

/**
 * The candidates of a pruning with their effective alphas, the smallest alpha first and, among equal alphas, the lowest
 * node: the link a scan of the nodes in order finds (the first of the smallest). Entries are not removed when a node's
 * alpha changes or the node is cut; a new entry is added for the new alpha, and an entry that no longer matches its
 * node in the state is dropped when it reaches the top.
 */
class LinkHeap {
  private alphas: Float64Array = new Float64Array(64)
  private nodes: Int32Array = new Int32Array(64)
  size = 0
  /** The state the entries are current for. */
  owner: PruneState | undefined = undefined

  private before(i: number, j: number): boolean {
    const a = this.alphas[i] ?? 0
    const b = this.alphas[j] ?? 0
    return a < b || (a === b && (this.nodes[i] ?? 0) < (this.nodes[j] ?? 0))
  }

  private swap(i: number, j: number): void {
    const a = this.alphas[i] ?? 0
    const node = this.nodes[i] ?? 0
    this.alphas[i] = this.alphas[j] ?? 0
    this.nodes[i] = this.nodes[j] ?? 0
    this.alphas[j] = a
    this.nodes[j] = node
  }

  push(alpha: number, node: number): void {
    if (this.size === this.alphas.length) {
      const alphas = new Float64Array(2 * this.size)
      const nodes = new Int32Array(2 * this.size)
      alphas.set(this.alphas)
      nodes.set(this.nodes)
      this.alphas = alphas
      this.nodes = nodes
    }
    let i = this.size++
    this.alphas[i] = alpha
    this.nodes[i] = node
    while (i > 0) {
      const up = (i - 1) >> 1
      if (!this.before(i, up)) break
      this.swap(i, up)
      i = up
    }
  }

  /** The alpha and node on top, once the heap is not empty. */
  top(): { readonly alpha: number; readonly node: number } {
    return { alpha: this.alphas[0] ?? 0, node: this.nodes[0] ?? 0 }
  }

  pop(): void {
    this.size--
    if (this.size === 0) return
    this.alphas[0] = this.alphas[this.size] ?? 0
    this.nodes[0] = this.nodes[this.size] ?? 0
    let i = 0
    for (;;) {
      const l = 2 * i + 1
      const r = l + 1
      let m = i
      if (l < this.size && this.before(l, m)) m = l
      if (r < this.size && this.before(r, m)) m = r
      if (m === i) return
      this.swap(i, m)
      i = m
    }
  }
}

/** What a pruning of one tree needs besides its state: the risk of each node, the parents and the heap of candidates. */
interface Pruning {
  readonly n: number
  /** The risk of each node if it were a leaf: its weight times its impurity over the total weight. */
  readonly rNode: Float64Array
  readonly parent: Int32Array
  readonly heap: LinkHeap
}

function pruningOf(tree: FittedTree): Pruning {
  const n = tree.feature.length
  const total = tree.weightedNSamples[0] ?? 1
  const rNode = Float64Array.from(
    { length: n },
    (_, i) => ((tree.weightedNSamples[i] ?? 0) * (tree.impurity[i] ?? 0)) / total,
  )
  return { n, rNode, parent: parentsOf(tree), heap: new LinkHeap() }
}

/** The effective alpha of an internal node of the subtree: its risk less its subtree's, per leaf cut. */
function alphaOf(p: Pruning, s: PruneState, i: number): number {
  return ((p.rNode[i] ?? 0) - (s.rBranch[i] ?? 0)) / ((s.nLeaves[i] ?? 0) - 1)
}

/** Put a candidate on the heap, if a scan could choose it (an alpha that is not NaN and below the largest number). */
function offer(p: Pruning, s: PruneState, i: number): void {
  const alpha = alphaOf(p, s, i)
  if (alpha < Number.MAX_VALUE) p.heap.push(alpha, i)
}

/**
 * The weakest link of a state: the candidate with the smallest effective alpha, the lowest node among equals, or node 0
 * with the largest number when no candidate has an alpha a scan could choose. The heap is built from the state when
 * it is not the one the heap is current for.
 */
function weakest(p: Pruning, s: PruneState): { readonly alpha: number; readonly node: number } {
  const heap = p.heap
  if (heap.owner !== s) {
    heap.size = 0
    for (let i = 0; i < p.n; i++) if (s.candidate[i]) offer(p, s, i)
    heap.owner = s
  }
  while (heap.size > 0) {
    const { alpha, node } = heap.top()
    if (s.candidate[node] && alphaOf(p, s, node) === alpha) return { alpha, node }
    heap.pop()
  }
  return { alpha: Number.MAX_VALUE, node: 0 }
}

/** The state before the first cut. */
function startOf(tree: FittedTree, p: Pruning): Working {
  const n = p.n
  const leaf = Array.from({ length: n }, (_, i) => (isLeaf(tree, i) ? 1 : 0))
  const rBranch = new Array<number>(n).fill(0)
  const nLeaves = new Array<number>(n).fill(0)
  for (let l = 0; l < n; l++) {
    if (!leaf[l]) continue
    rBranch[l] = p.rNode[l] ?? 0
    let node = l
    while (node !== 0) {
      const q = p.parent[node] ?? 0
      rBranch[q] = (rBranch[q] ?? 0) + (p.rNode[l] ?? 0)
      nLeaves[q] = (nLeaves[q] ?? 0) + 1
      node = q
    }
  }
  return {
    leaf,
    inSubtree: new Array<number>(n).fill(1),
    candidate: leaf.map((v) => (v ? 0 : 1)),
    rBranch,
    nLeaves,
    alphas: [0],
    impurities: [rBranch[0] ?? 0],
    leaves: [nLeaves[0] || 1],
    pruned: -1,
  }
}

/**
 * Cut the subtree below a node into a leaf, changing the state in place: the nodes below leave the subtree, and the
 * leaves cut and the risk gained are taken off every ancestor, whose new alphas go on the heap. The heap, current for the
 * state the arrays were copied from, is then current for this one.
 */
function cut(tree: FittedTree, p: Pruning, w: Working, pruned: number): void {
  const stack = [pruned]
  while (stack.length > 0) {
    const node = stack.pop() ?? 0
    if (!w.inSubtree[node]) continue
    w.candidate[node] = 0
    w.leaf[node] = 0
    w.inSubtree[node] = 0
    if (!isLeaf(tree, node)) stack.push(tree.left[node] ?? 0, tree.right[node] ?? 0)
  }
  w.leaf[pruned] = 1
  w.inSubtree[pruned] = 1
  const removed = (w.nLeaves[pruned] ?? 0) - 1
  w.nLeaves[pruned] = 0
  const diff = (p.rNode[pruned] ?? 0) - (w.rBranch[pruned] ?? 0)
  w.rBranch[pruned] = p.rNode[pruned] ?? 0
  let node = p.parent[pruned] ?? -1
  while (node !== -1) {
    w.nLeaves[node] = (w.nLeaves[node] ?? 0) - removed
    w.rBranch[node] = (w.rBranch[node] ?? 0) + diff
    offer(p, w, node)
    node = p.parent[node] ?? -1
  }
  p.heap.owner = w
}

/**
 * The state a pruning ends in, run in place: the same steps as {@link weakestLinkAlgorithm}, without the copy of the
 * state each of its steps makes.
 */
function prunedState(tree: FittedTree, stopAlpha: number): Working {
  const p = pruningOf(tree)
  const s = startOf(tree, p)
  while (s.candidate[0] && !(weakest(p, s).alpha > stopAlpha)) {
    const { alpha, node } = weakest(p, s)
    cut(tree, p, s, node)
    s.alphas.push(alpha)
    s.impurities.push(s.rBranch[0] ?? 0)
    s.leaves.push(Math.max(s.nLeaves[0] ?? 0, 1))
    s.pruned = node
  }
  return s
}

/** The pruning up to `stopAlpha`: run as the algorithm when a tracer watches, in place when none does. */
function prunedBy(tree: FittedTree, stopAlpha: number, options: TraceTarget): PruneState {
  if (options.tracer === undefined && options.parent === undefined) return prunedState(tree, stopAlpha)
  return runAlgorithm(weakestLinkAlgorithm(tree, stopAlpha), {
    maxSteps: tree.feature.length + 1,
    ...traceTarget(options),
  }).state
}

/** One record of the `prune/pruned` channel. */
export type PrunedNode = { readonly node: number; readonly alpha?: number }

/** What {@link weakestLinkAlgorithm} writes. */
export interface WeakestLinkChannels {
  readonly 'prune/alpha': RealSteps
  readonly 'prune/leaves': CountSteps
  readonly 'prune/trainError': RealSteps
  readonly 'prune/pruned': Stepped<readonly PrunedNode[]>
}

/**
 * The channels of {@link weakestLinkAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { weakestLinkChannels } from 'omai-engine/trees'
 * Object.keys(weakestLinkChannels).length // => 4
 * ```
 */
export const weakestLinkChannels: ChannelTable<WeakestLinkChannels> = {
  'prune/alpha': stepChannels.real('the effective alpha of the link cut at this step'),
  'prune/leaves': stepChannels.integer('leaves of the pruned tree'),
  'prune/trainError': stepChannels.real('total weighted impurity of the leaves', 'lower'),
  'prune/pruned': stepChannel(
    'the node turned into a leaf',
    valueTypes.record({ node: valueTypes.integer(), alpha: valueTypes.optional(valueTypes.real()) }),
  ),
}

/**
 * Minimal cost-complexity pruning (scikit-learn's `_cost_complexity_prune`) as an algorithm: each step cuts the weakest
 * link, the internal node with the smallest effective alpha (its risk minus its subtree's, per leaf removed), and
 * records the alpha, the total leaf impurity and the leaf count of the pruned tree. It converges at the root. The weakest
 * link is taken from a heap ordered by alpha and then by node, which is the link a scan of the nodes in order finds.
 * Logs, when subscribed: `prune/alpha`, `prune/leaves`, `prune/trainError` (the total weighted leaf impurity) and the event
 * `prune/pruned` with the node cut.
 *
 * @param tree - The fully grown tree.
 * @param stopAlpha - Stop before cutting a link whose alpha exceeds this (default none: prune to the root).
 * @returns The algorithm.
 * @concept decision-trees
 * @index algorithm Cost-complexity pruning.
 * @example
 * ```ts
 * import { weakestLinkAlgorithm } from 'omai-engine/trees'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const tree = { task: 'regression' as const, classes: [], nFeatures: 1, feature: [0, -2, -2], threshold: [0.5, -2, -2], left: [1, -1, -1], right: [2, -1, -1], value: [[1], [0], [2]], impurity: [1, 0, 0], nSamples: [2, 1, 1], weightedNSamples: [2, 1, 1], missingLeft: [false, false, false], categories: [[], [], []] }
 * runAlgorithm(weakestLinkAlgorithm(tree), { maxSteps: 10 }).state.alphas // => [0, 1]
 * ```
 */
export function weakestLinkAlgorithm(
  tree: FittedTree,
  stopAlpha: number = Number.POSITIVE_INFINITY,
): Algorithm<PruneState, PrunePath> {
  const p = pruningOf(tree)
  return {
    name: 'costComplexityPruning',
    config: { stopAlpha: Number.isFinite(stopAlpha) ? stopAlpha : null },
    schema: channels({
      metrics: {
        'prune/alpha': { description: weakestLinkChannels['prune/alpha'].description },
        'prune/leaves': { description: weakestLinkChannels['prune/leaves'].description },
        'prune/trainError': { description: weakestLinkChannels['prune/trainError'].description, direction: 'lower' },
      },
      messages: {
        'prune/pruned': {
          description: weakestLinkChannels['prune/pruned'].description,
          payload: { node: 'number', alpha: 'number' },
        },
      },
    }),
    init: () => startOf(tree, p),
    step: (s, ctx) => {
      const { alpha, node: pruned } = weakest(p, s)
      const next: Working = {
        leaf: [...s.leaf],
        inSubtree: [...s.inSubtree],
        candidate: [...s.candidate],
        rBranch: [...s.rBranch],
        nLeaves: [...s.nLeaves],
        alphas: [...s.alphas],
        impurities: [...s.impurities],
        leaves: [...s.leaves],
        pruned,
      }
      cut(tree, p, next, pruned)
      const leaves = Math.max(next.nLeaves[0] ?? 0, 1)
      next.alphas.push(alpha)
      next.impurities.push(next.rBranch[0] ?? 0)
      next.leaves.push(leaves)
      if (ctx.wants('prune/alpha')) ctx.log('prune/alpha', alpha)
      if (ctx.wants('prune/leaves')) ctx.log('prune/leaves', leaves)
      if (ctx.wants('prune/trainError')) ctx.log('prune/trainError', next.rBranch[0] ?? 0)
      ctx.emit('prune/pruned', { node: pruned, alpha })
      return next
    },
    // The alpha asked for is a test; a tree cut back to its root has nothing left to prune.
    done: (s) => (!s.candidate[0] ? 'completed' : weakest(p, s).alpha > stopAlpha ? 'converged' : undefined),
    reason: (s) => (s.candidate[0] ? 'the weakest link costs more than the alpha asked for' : 'only the root is left'),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as PruneState,
  }
}

/**
 * The tree with some nodes turned into leaves, the nodes below them dropped and the rest renumbered in depth-first
 * order (the numbering scikit-learn gives a pruned tree).
 *
 * @param tree - The tree.
 * @param isLeafNow - Per node, whether it is a leaf now (truthy for original leaves and pruned nodes).
 * @returns The collapsed tree.
 * @example
 * ```ts
 * import { collapseTree, stumpTree } from 'omai-engine/trees'
 * collapseTree(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }), [1, 0, 0]).left // => [-1]
 * ```
 */
export function collapseTree(tree: FittedTree, isLeafNow: ArrayLike<number | boolean>): FittedTree {
  const keep: number[] = []
  const walk = (node: number): void => {
    keep.push(node)
    if (!isLeafNow[node] && !isLeaf(tree, node)) {
      walk(tree.left[node] ?? 0)
      walk(tree.right[node] ?? 0)
    }
  }
  walk(0)
  const index = new Map(keep.map((old, i) => [old, i]))
  const leafNow = (old: number): boolean => Boolean(isLeafNow[old]) || isLeaf(tree, old)
  return {
    ...tree,
    feature: keep.map((o) => (leafNow(o) ? -2 : (tree.feature[o] ?? -2))),
    threshold: keep.map((o) => (leafNow(o) ? -2 : (tree.threshold[o] ?? -2))),
    left: keep.map((o) => (leafNow(o) ? -1 : (index.get(tree.left[o] ?? -1) ?? -1))),
    right: keep.map((o) => (leafNow(o) ? -1 : (index.get(tree.right[o] ?? -1) ?? -1))),
    value: keep.map((o) => tree.value[o] ?? []),
    impurity: keep.map((o) => tree.impurity[o] ?? 0),
    nSamples: keep.map((o) => tree.nSamples[o] ?? 0),
    weightedNSamples: keep.map((o) => tree.weightedNSamples[o] ?? 0),
    missingLeft: keep.map((o) => (leafNow(o) ? false : tree.missingLeft[o] === true)),
    categories: keep.map((o) => (leafNow(o) ? [] : [...(tree.categories[o] ?? [])])),
    ...(tree.surrogates === undefined
      ? {}
      : { surrogates: keep.map((o) => (leafNow(o) ? [] : (tree.surrogates?.[o] ?? []).map((s) => ({ ...s })))) }),
  }
}

/**
 * The minimal cost-complexity pruning path (scikit-learn's `cost_complexity_pruning_path`): the effective alphas at
 * which weakest links are pruned, with the total leaf impurity (weighted by node weight over total weight) and the
 * number of leaves of each pruned tree, from the full tree to the root.
 *
 * @param tree - The fully grown tree.
 * @returns The path as an exposition record.
 * @example
 * ```ts
 * import { costComplexityPath, stumpTree } from 'omai-engine/trees'
 * costComplexityPath({ ...stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 2 }), impurity: [1, 0, 0] }).alphas // => [0, 1]
 * ```
 */
export function costComplexityPath(tree: FittedTree, options: TraceTarget = {}): PruningPath {
  const s = prunedBy(tree, Number.POSITIVE_INFINITY, options)
  return pruningPath({ alphas: [...s.alphas], impurities: [...s.impurities], leaves: [...s.leaves] })
}

/**
 * The subtree with the largest cost complexity no greater than alpha (scikit-learn's `ccp_alpha`): weakest links are
 * pruned while their effective alpha is at most alpha, and the remaining nodes are renumbered in depth-first order.
 *
 * @param tree - The tree.
 * @param alpha - The complexity parameter (0 returns the tree unchanged).
 * @returns The pruned tree.
 * @example
 * ```ts
 * import { pruneTree, stumpTree } from 'omai-engine/trees'
 * const t = { ...stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 2 }), impurity: [1, 0, 0] }
 * pruneTree(t, 0.5).left.length // => 3
 * pruneTree(t, 1).left.length // => 1
 * ```
 */
export function pruneTree(tree: FittedTree, alpha: number, options: TraceTarget = {}): FittedTree {
  if (!(alpha > 0)) return tree
  return collapseTree(tree, prunedBy(tree, alpha, options).leaf)
}

/** The state of {@link reducedErrorAlgorithm}. */
export interface ReducedErrorState {
  /** The next position in the bottom-up order. */
  readonly at: number
  /** Per node: 1 once it has been turned into a leaf. */
  readonly pruned: readonly number[]
  /** Per node, once visited: the least held-out error of the subtree rooted there. */
  readonly error: readonly number[]
}

/** What {@link reducedErrorAlgorithm} writes. */
export interface ReducedErrorChannels {
  readonly 'prune/leaves': CountSteps
  readonly 'prune/trainError': RealSteps
  readonly 'prune/pruned': Stepped<readonly PrunedNode[]>
}

/**
 * The channels of {@link reducedErrorAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { reducedErrorChannels } from 'omai-engine/trees'
 * Object.keys(reducedErrorChannels) // => ['prune/leaves', 'prune/trainError', 'prune/pruned']
 * ```
 */
export const reducedErrorChannels: ChannelTable<ReducedErrorChannels> = {
  'prune/leaves': stepChannels.integer('leaves of the tree pruned so far'),
  'prune/trainError': stepChannels.real('held-out error of the pruned tree', 'lower'),
  'prune/pruned': stepChannel(
    'the node turned into a leaf',
    valueTypes.record({ node: valueTypes.integer(), alpha: valueTypes.optional(valueTypes.real()) }),
  ),
}

/**
 * Reduced-error pruning (Quinlan 1987) as an algorithm over a held-out set: nodes are visited bottom-up, one per step;
 * an internal node becomes a leaf (predicting its training majority or mean) when that makes the held-out error no
 * larger than its children's combined error. Logs `prune/leaves`, `prune/trainError` (here the held-out error of the
 * tree so far) and the event `prune/pruned`.
 *
 * @param tree - The tree.
 * @param held - Held-out data with targets (and optional weights).
 * @returns The algorithm.
 * @concept decision-trees
 * @index algorithm Reduced-error pruning.
 * @example
 * ```ts
 * import { reducedErrorAlgorithm, stumpTree } from 'omai-engine/trees'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const t = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
 * // On held-out rows where the split does not help, the stump is pruned to its root.
 * runAlgorithm(reducedErrorAlgorithm(t, { x: [[0], [1]], y: [0.5, 0.5] }), { maxSteps: 5 }).state.pruned // => [1, 0, 0]
 * ```
 */
export function reducedErrorAlgorithm(
  tree: FittedTree,
  held: LearnData,
): Algorithm<ReducedErrorState, keyof ReducedErrorChannels> {
  if (held.y === undefined) throw new OmaiError('value', 'reducedErrorAlgorithm: held-out targets are needed')
  const m = matrixView(held.x, 'reducedErrorAlgorithm', { nFeatures: tree.nFeatures, allowNaN: true })
  const w = sampleWeightsOf(held.weights, m.n, 'reducedErrorAlgorithm')
  const y =
    tree.task === 'classification'
      ? Float64Array.from(codesFor(held.y, tree.classes, 'reducedErrorAlgorithm'))
      : targetVector(held.y, 'reducedErrorAlgorithm', m.n)
  const n = tree.feature.length
  // The held-out rows reaching each node, and the error if the node were a leaf.
  const reach: number[][] = Array.from({ length: n }, () => [])
  for (let i = 0; i < m.n; i++) {
    let node = 0
    reach[0]?.push(i)
    while (!isLeaf(tree, node)) {
      node = routesLeft(tree, node, m.data, i * m.d) ? (tree.left[node] ?? 0) : (tree.right[node] ?? 0)
      reach[node]?.push(i)
    }
  }
  const leafError = Float64Array.from({ length: n }, (_, node) => {
    const v = tree.value[node] ?? []
    let e = 0
    for (const i of reach[node] ?? []) {
      if (tree.task === 'classification') {
        let best = 0
        for (let c = 1; c < v.length; c++) if ((v[c] ?? 0) > (v[best] ?? 0)) best = c
        e += (y[i] ?? 0) === best ? 0 : (w[i] ?? 0)
      } else e += (w[i] ?? 0) * ((y[i] ?? 0) - (v[0] ?? 0)) ** 2
    }
    return e
  })
  const order: number[] = []
  const walk = (node: number): void => {
    if (!isLeaf(tree, node)) {
      walk(tree.left[node] ?? 0)
      walk(tree.right[node] ?? 0)
    }
    order.push(node)
  }
  walk(0)
  return {
    name: 'reducedErrorPruning',
    config: { nodes: n },
    schema: channels({
      metrics: {
        'prune/leaves': { description: reducedErrorChannels['prune/leaves'].description },
        'prune/trainError': { description: reducedErrorChannels['prune/trainError'].description, direction: 'lower' },
      },
      messages: {
        'prune/pruned': { description: reducedErrorChannels['prune/pruned'].description, payload: { node: 'number' } },
      },
    }),
    init: () => ({ at: 0, pruned: new Array<number>(n).fill(0), error: new Array<number>(n).fill(0) }),
    step: (s, ctx) => {
      const node = order[s.at] ?? 0
      const pruned = [...s.pruned]
      const error = [...s.error]
      if (isLeaf(tree, node)) error[node] = leafError[node] ?? 0
      else {
        const below = (s.error[tree.left[node] ?? 0] ?? 0) + (s.error[tree.right[node] ?? 0] ?? 0)
        if ((leafError[node] ?? 0) <= below) {
          pruned[node] = 1
          error[node] = leafError[node] ?? 0
          ctx.emit('prune/pruned', { node })
        } else error[node] = below
      }
      if (ctx.wants('prune/leaves') || ctx.wants('prune/trainError')) {
        const now = collapseTree(tree, pruned)
        if (ctx.wants('prune/leaves')) ctx.log('prune/leaves', now.left.filter((l) => l < 0).length)
      }
      // The error of the whole tree exists once the root, the last node, is decided.
      if (node === 0 && ctx.wants('prune/trainError')) ctx.log('prune/trainError', error[0] ?? 0)
      return { at: s.at + 1, pruned, error }
    },
    done: (s) => (s.at >= order.length ? 'completed' : undefined),
    reason: () => 'every node is decided',
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ReducedErrorState,
  }
}

/**
 * Reduced-error pruning: the tree with every subtree that does not help on held-out rows replaced by a leaf.
 *
 * @param tree - The tree.
 * @param held - Held-out data with targets.
 * @returns The pruned tree.
 * @example
 * ```ts
 * import { reducedErrorPrune, stumpTree } from 'omai-engine/trees'
 * const t = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
 * reducedErrorPrune(t, { x: [[0], [1]], y: [0.5, 0.5] }).left // => [-1]
 * reducedErrorPrune(t, { x: [[0], [1]], y: [0, 1] }).left // => [1, -1, -1]
 * ```
 */
export function reducedErrorPrune(tree: FittedTree, held: LearnData, options: TraceTarget = {}): FittedTree {
  const r = runAlgorithm(reducedErrorAlgorithm(tree, held), {
    maxSteps: tree.feature.length + 1,
    ...traceTarget(options),
  })
  return collapseTree(tree, r.state.pruned)
}
