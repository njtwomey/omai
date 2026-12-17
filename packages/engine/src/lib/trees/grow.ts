/**
 * Growing a decision tree as a stepped `Algorithm`: recursive binary splitting, one node decided per step, depth-first
 * (scikit-learn's DepthFirstTreeBuilder, node ids in preorder), breadth-first or best-first (the open leaf with the
 * largest weighted impurity decrease next, under a leaf limit, as scikit-learn's BestFirstTreeBuilder). Every node
 * keeps the rows that reach it and the best candidate splits evaluated there (five per feature unless `record`
 * says otherwise), so a view can show how the choice was made; the record keeps the rows only when asked. Limits:
 * depth, samples to split, samples and weight per leaf, leaf count and minimum impurity decrease; each split may look
 * at a random subset of the features (for forests), at categorical features by subsets of their codes and at missing
 * values. `growTree` runs it to completion; `treeOfState` and `treeRecordOf` turn a state, even a partial one, into a
 * `FittedTree` and an exposition record.
 */

import { OmaiError } from '../base/index.ts'
import { type SplitCandidate, type TreeNode, type TreeRecord, treeRecord } from '../exposition/index.ts'
import type { FitOptions, LearnData } from '../learn/estimator.ts'
import { encodeLabels, type MatrixView, matrixView, sampleWeightsOf, targetVector } from '../learn/validation.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import { fromStorage, tensor, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  channelSources,
  channelWriter,
  contractSchema,
  runAlgorithm,
  stateFromJson,
  stateToJson,
} from '../trace/index.ts'
import { deepest, MajorityScore, OrderedSum, SquaredScore } from './_running.ts'
import { type NodeBounds, TREE_CLASSIFIER_FIT, TREE_GROW, TREE_REGRESSOR_FIT } from './channels.ts'
import {
  allowedFeatures,
  type Bounds,
  boundedValue,
  childBounds,
  interactionGroups,
  monotonicOf,
  openGroups,
  UNBOUNDED,
} from './constraints.ts'
import {
  type Criterion,
  impurityOf,
  isClassificationCriterion,
  monotonicValue,
  type NodeOrders,
  nodeValue,
  type SplitProblem,
  type SplitSearch,
  searchSplits,
} from './criteria.ts'
import { type NodeScores, nodeSearch, searchTree } from './search.ts'
import type { FittedTree, Surrogate } from './tree.ts'

/** How many features a split may look at: all, a count, a fraction, or sqrt / log2 of the number of features. */
export type MaxFeatures = number | 'sqrt' | 'log2' | 'all'

/** The order nodes are grown in: depth-first, breadth-first, or best-first by impurity decrease. */
export type Growth = 'depth' | 'breadth' | 'best'

/** The growth options shared by every tree (scikit-learn's DecisionTree parameters). */
export interface GrowOptions {
  readonly criterion: Criterion
  readonly splitter: 'best' | 'random'
  /** The order of growth (default depth-first; always best-first when `maxLeafNodes` is set). */
  readonly growth?: Growth
  readonly maxDepth?: number
  readonly minSamplesSplit: number
  readonly minSamplesLeaf: number
  readonly minWeightFractionLeaf: number
  readonly maxFeatures: MaxFeatures
  /** Stop at this many leaves (grows best-first). */
  readonly maxLeafNodes?: number
  readonly minImpurityDecrease: number
  /**
   * Candidates kept per feature in the state and the record: the best few by impurity decrease (default 5), every one
   * ('all'), or none (0, the fastest).
   */
  readonly record?: number | 'all'
  /** Whether the record lists the training rows that reach each node (default false: only their number). */
  readonly recordRows?: boolean
  /**
   * How rows with a missing value are treated: `'direction'` (default) learns a side for them at every split;
   * `'surrogate'` is CART's rule, scoring each feature on the rows that have it and placing the rows that lack the
   * chosen one by surrogate splits on other features (see {@link surrogateSplits}).
   */
  readonly missing?: 'direction' | 'surrogate'
  /** The most surrogate splits kept per node with `missing: 'surrogate'` (default 5). */
  readonly maxSurrogates?: number
  /**
   * Monotonic constraints, one entry per feature (scikit-learn's `monotonic_cst`): 1 and the prediction may not fall as
   * the feature rises, -1 and it may not rise, 0 free. A classifier needs two classes and the constraint is on the
   * probability of the second; categorical features cannot be constrained.
   */
  readonly monotonic?: readonly number[]
  /**
   * Interaction constraints, groups of feature indices (scikit-learn's `interaction_cst`): the features split on along
   * one path all belong to one group. Features in no group form a group of their own.
   */
  readonly interactions?: readonly (readonly number[])[]
}

/**
 * Candidates kept per feature by default. The views show a node's best five (see {@link bestCandidates}); five per
 * feature keep at most 5 d candidates a node, where every candidate would be one per distinct value of every feature
 * (a tree of 1000 rows and 10 features: a record of 0.34 MB instead of 8 MB).
 */
const RECORDED = 5

/** The split a node decided on. */
export interface DecidedSplit {
  readonly feature: number
  readonly threshold: number
  readonly decrease: number
  readonly categories?: readonly number[]
  readonly missingLeft: boolean
  /** The surrogate splits of a tree grown with `missing: 'surrogate'`, best first. */
  readonly surrogates?: readonly Surrogate[]
}

/** A node of a tree in growth: born with its rows and statistics, searched when popped (or at birth, best-first). */
export interface GrownNode {
  /** The birth id (the final id is its rank in growth order, see {@link treeOfState}). */
  readonly id: number
  readonly parent: number
  readonly depth: number
  readonly isLeft: boolean
  readonly rows: Int32Array
  readonly weight: number
  readonly value: readonly number[]
  readonly impurity: number
  /** The candidate splits kept here (once the node has been searched; see `record`). */
  readonly candidates: readonly SplitCandidate[]
  /** The split chosen, once the node has been searched and is to be split. */
  readonly split?: DecidedSplit
  /** The rows each way of the split, until the node is popped and its children are born. */
  readonly found?: { readonly left: Int32Array; readonly right: Int32Array }
  /** Child ids, -1 while the node is a leaf. */
  readonly left: number
  readonly right: number
  /** The step at which the node was decided, -1 while it waits. */
  readonly order: number
  /** The key the node's search drew with (which features, which thresholds), so that the search can be run again. */
  readonly drawn?: Key
  /** With monotonic constraints: the bounds of the node's value, in the units of {@link monotonicValue}. */
  readonly bounds?: Bounds
  /** With monotonic constraints: the cuts the node's search refused. */
  readonly refused?: number
  /** With interaction constraints: the groups that hold every feature split on above the node. */
  readonly groups?: readonly number[]
}

/** The state of {@link growTreeAlgorithm}: the nodes so far and the ones waiting. */
export interface GrowState {
  readonly nodes: readonly GrownNode[]
  /** Ids waiting: a stack (depth-first), a queue (breadth-first) or a pool (best-first). */
  readonly open: readonly number[]
  /** Nodes decided so far. */
  readonly decided: number
}

/**
 * The paths {@link growTreeAlgorithm} logs: the node just decided, its candidate splits, the tree's size and impurity,
 * the training score (`eval/accuracy` for classification, `eval/r2` for regression), under constraints the node's
 * bounds, the cuts refused and the features it was allowed, and, once at the end of a session's run, the whole split
 * search (`tree/search`).
 *
 * @example
 * ```ts
 * import type { GrowPath } from 'omai-engine/trees'
 * const path: GrowPath = 'tree/split'
 * path // => 'tree/split'
 * ```
 */
export type GrowPath =
  | 'tree/split'
  | 'tree/candidates'
  | 'tree/leaves'
  | 'tree/depth'
  | 'tree/impurity'
  | 'tree/search'
  | 'tree/bounds'
  | 'tree/refused'
  | 'tree/allowed'
  | 'eval/accuracy'
  | 'eval/r2'

const EPSILON = Number.EPSILON

function featureCount(m: MaxFeatures, d: number): number {
  if (m === 'all') return d
  if (m === 'sqrt') return Math.max(1, Math.floor(Math.sqrt(d)))
  if (m === 'log2') return Math.max(1, Math.floor(Math.log2(d)))
  if (m > 0 && m < 1) return Math.max(1, Math.floor(m * d))
  return Math.min(d, Math.max(1, Math.floor(m)))
}

/** What a tree needs to know about its data to be assembled from a state. */
export interface TreeInfo {
  readonly task: 'classification' | 'regression'
  readonly classes: readonly number[]
  readonly nFeatures: number
}

function withoutFound(node: GrownNode): GrownNode {
  const { found: _found, ...rest } = node
  return rest
}

/**
 * The growth of a tree as an algorithm. Each step decides one node: depth-first and breadth-first pop the next waiting
 * node and search its splits (its children are born with their rows and statistics); best-first has searched every
 * node at birth and pops the one whose split decreases the impurity most. Logs, when subscribed: `tree/split` (a
 * message naming the node, its feature, threshold and decrease), `tree/candidates` (the candidate splits kept for the
 * node, as rows of feature, threshold, left and right impurity, decrease), `tree/leaves`, `tree/depth`,
 * `tree/impurity` (the weighted impurity of the leaves), and `eval/accuracy` (classification) or `eval/r2` on the
 * training rows. With monotonic constraints, also `tree/bounds` (the range the node's value had to lie in) and
 * `tree/refused` (the cuts they refused there); with interaction constraints, `tree/allowed` (the features the node
 * could split on). When a session watches `tree/search` from its start, every node also keeps the score of every valid
 * cut, and the tree of them is logged once as the run ends; otherwise nothing more is kept.
 *
 * @param problem - Data, criterion and leaf limits.
 * @param options - Growth options.
 * @param info - Task, classes and feature count (for the logs that need the leaves' predictions).
 * @returns The algorithm.
 * @concept decision-trees
 * @index algorithm Grow a decision tree node by node.
 * @example
 * ```ts
 * import { growTreeAlgorithm, treeOfState } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const problem = { x: matrixView([[0], [1], [2], [3]], 'demo'), y: Float64Array.of(0, 0, 1, 1), w: Float64Array.of(1, 1, 1, 1), k: 2, criterion: 'gini' as const, minSamplesLeaf: 1, minWeightLeaf: 0, totalWeight: 4 }
 * const options = { criterion: 'gini' as const, splitter: 'best' as const, minSamplesSplit: 2, minSamplesLeaf: 1, minWeightFractionLeaf: 0, maxFeatures: 'all' as const, minImpurityDecrease: 0 }
 * const info = { task: 'classification' as const, classes: [0, 1], nFeatures: 1 }
 * const run = runAlgorithm(growTreeAlgorithm(problem, options, info), { maxSteps: 100 })
 * treeOfState(run.state, info).threshold // => [1.5, -2, -2]
 * ```
 */
export function growTreeAlgorithm(
  problem: SplitProblem,
  options: GrowOptions,
  info: TreeInfo,
): Algorithm<GrowState, GrowPath> {
  const { x } = problem
  const nf = featureCount(options.maxFeatures, x.d)
  const maxDepth = options.maxDepth ?? Number.POSITIVE_INFINITY
  const growth: Growth = options.maxLeafNodes === undefined ? (options.growth ?? 'depth') : 'best'
  const maxLeaves = options.maxLeafNodes ?? Number.POSITIVE_INFINITY
  const all = Array.from({ length: x.d }, (_, j) => j)
  const featuresFor = (key: Key): number[] =>
    nf >= x.d && options.splitter === 'best' ? all : Array.from(toFlat(permutation(key, x.d)))
  const constrained = problem.monotonic !== undefined
  const groups = interactionGroups(options.interactions, x.d, 'growTree')
  const allowedAt = (node: GrownNode): number[] | undefined =>
    groups === undefined ? undefined : allowedFeatures(groups, node.groups ?? [])
  // The bounds of a classifier are kept on the first class's share; what is reported is on the second's probability.
  const reported = ([lower, upper]: Bounds): NodeBounds =>
    problem.k > 0 ? { lower: 1 - upper, upper: 1 - lower } : { lower, upper }
  const stopsHere = (rows: Int32Array, weight: number, depth: number, impurity: number): boolean =>
    depth >= maxDepth ||
    rows.length < options.minSamplesSplit ||
    rows.length < 2 * problem.minSamplesLeaf ||
    weight < 2 * problem.minWeightLeaf ||
    impurity <= EPSILON
  // With every feature searched at every node and the best splitter, a node's features are sorted once at the root and each
  // split keeps the order for the children that will be searched, which then do not sort their rows: the sorted rows wait
  // here, under the rows of the node they are for, until it is searched.
  const handDown = nf >= x.d && options.splitter === 'best'
  const handed = new WeakMap<Int32Array, NodeOrders>()
  const ranked = problem.criterion === 'friedman_mse' || problem.criterion === 'gain_ratio'
  // What the splitter reported while `tree/search` was watched, under each node's rows. It is beside the state and not in
  // it, so that a state is the same whatever is watched.
  const heard = new WeakMap<Int32Array, NodeScores>()
  // With `recording`, the scores of every cut of the features looked at come back too: the splitter reports them.
  const search = (node: GrownNode, key: Key, recording: boolean): SplitSearch & { readonly scores?: NodeScores } => {
    const { rows } = node
    const childDepth = node.depth + 1
    const allowed = allowedAt(node)
    const drawn = featuresFor(foldIn(key, 0))
    const order = allowed === undefined ? drawn : drawn.filter((j) => allowed.includes(j))
    const inherited = handDown ? handed.get(rows) : undefined
    // Look at nf features, continuing past them until a valid split is found (scikit-learn's rule).
    let result: SplitSearch = { candidates: [] }
    let record: ReturnType<typeof nodeSearch> | undefined
    const seen: number[] = []
    for (const j of order) {
      seen.push(j)
      if (seen.length < nf && seen.length < order.length) continue
      if (recording) record = nodeSearch(rows, x.d, ranked)
      result = searchSplits(problem, rows, seen, {
        ...(record === undefined ? {} : { cuts: record.sink }),
        splitter: options.splitter,
        key: foldIn(key, 1),
        record: options.record ?? RECORDED,
        ...(node.bounds === undefined ? {} : { bounds: node.bounds }),
        ...(options.missing === undefined ? {} : { missing: options.missing }),
        ...(options.maxSurrogates === undefined ? {} : { maxSurrogates: options.maxSurrogates }),
        ...(inherited === undefined ? {} : { orders: inherited }),
        ...(handDown
          ? {
              // A child that the limits stop at birth is not searched.
              inherit: (m: number) =>
                childDepth < maxDepth && m >= 2 && m >= options.minSamplesSplit && m >= 2 * problem.minSamplesLeaf,
            }
          : {}),
      })
      if (result.best !== undefined || seen.length >= order.length) break
    }
    return record === undefined ? result : { ...result, scores: record.scores() }
  }
  /** Search a node's splits: its candidates and, if it is to split, the split and the rows each way. */
  const decide = (node: GrownNode, key: Key, recording: boolean): GrownNode => {
    if (stopsHere(node.rows, node.weight, node.depth, node.impurity)) {
      handed.delete(node.rows)
      return node
    }
    const s = search(node, key, recording)
    handed.delete(node.rows)
    const b = s.best
    if (s.scores !== undefined) heard.set(node.rows, s.scores)
    const searched = { ...node, drawn: key, ...(s.refused === undefined ? {} : { refused: s.refused }) }
    if (b === undefined || b.decrease + EPSILON < options.minImpurityDecrease)
      return { ...searched, candidates: s.candidates }
    if (b.leftOrders !== undefined) handed.set(b.leftRows, b.leftOrders)
    if (b.rightOrders !== undefined) handed.set(b.rightRows, b.rightOrders)
    return {
      ...searched,
      candidates: s.candidates,
      split: {
        feature: b.feature,
        threshold: b.threshold,
        decrease: b.decrease,
        ...(b.categories === undefined ? {} : { categories: b.categories }),
        missingLeft: b.missingLeft,
        ...(b.surrogates === undefined ? {} : { surrogates: b.surrogates }),
      },
      found: { left: b.leftRows, right: b.rightRows },
    }
  }
  /** A node's value brought within its bounds (a classifier keeps counts: the share of the first class moves). */
  const valueWithin = (rows: Int32Array, weight: number, bounds: Bounds | undefined): number[] => {
    const value = nodeValue(problem, rows)
    if (bounds === undefined) return value
    if (problem.k === 0) return [boundedValue(value[0] ?? 0, bounds)]
    const share = (value[0] ?? 0) / weight
    const kept = boundedValue(share, bounds)
    return kept === share ? value : [weight * kept, weight * (1 - kept)]
  }
  /** What a node is born with under the constraints: the bounds of its value and the groups still open. */
  type Born = Pick<GrownNode, 'bounds' | 'groups'>
  const birth = (
    id: number,
    rows: Int32Array,
    parent: number,
    isLeft: boolean,
    depth: number,
    born: Born,
  ): GrownNode => {
    let weight = 0
    for (const r of rows) weight += problem.w[r] ?? 0
    return {
      ...born,
      id,
      parent,
      depth,
      isLeft,
      rows,
      weight,
      value: valueWithin(rows, weight, born.bounds),
      impurity: impurityOf(problem, rows),
      candidates: [],
      left: -1,
      right: -1,
      order: -1,
    }
  }
  const allRows = Int32Array.from({ length: x.n }, (_, i) => i)
  const isBest = growth === 'best'
  // The figures the logs take over the whole tree at every step (the weighted impurity of the leaves, and the accuracy or
  // R^2 of the leaves' predictions on the training rows), kept from step to step: see `_running.ts`.
  const impurityLog = new OrderedSum((n) => (n.weight / problem.totalWeight) * n.impurity)
  const scoreLog = info.task === 'classification' ? new MajorityScore() : new SquaredScore(problem.w, problem.y)
  return {
    name: 'growTree',
    config: { criterion: problem.criterion, splitter: options.splitter, growth },
    schema:
      info.task === 'classification'
        ? contractSchema(channelSources(TREE_CLASSIFIER_FIT))
        : contractSchema(channelSources(TREE_REGRESSOR_FIT)),
    init: (key, watching) => {
      const root = birth(0, allRows, -1, false, 0, {
        ...(constrained ? { bounds: UNBOUNDED } : {}),
        ...(groups === undefined ? {} : { groups: groups.map((_, g) => g) }),
      })
      if (!isBest) return { nodes: [root], open: [0], decided: 0 }
      const searched = decide(root, key, watching?.('tree/search') === true)
      return { nodes: [{ ...searched, order: 0 }], open: searched.split === undefined ? [] : [0], decided: 0 }
    },
    step: (s, ctx) => {
      const recording = ctx.wants('tree/search')
      const nodes = [...s.nodes]
      let open = [...s.open]
      let id: number
      let node: GrownNode
      if (isBest) {
        let pick = 0
        for (let i = 1; i < open.length; i++)
          if ((nodes[open[i] ?? 0]?.split?.decrease ?? -1) > (nodes[open[pick] ?? 0]?.split?.decrease ?? -1)) pick = i
        id = open.splice(pick, 1)[0] ?? 0
        node = nodes[id] as GrownNode
      } else {
        id = (growth === 'depth' ? open.pop() : open.shift()) ?? 0
        node = decide(nodes[id] as GrownNode, ctx.key, recording)
      }
      const split = node.split
      const found = node.found
      let decided: GrownNode = withoutFound({ ...node, order: isBest ? node.id : s.decided })
      if (split !== undefined && found !== undefined) {
        const kids: GrownNode[] = []
        const sides =
          node.bounds === undefined
            ? undefined
            : childBounds(
                node.bounds,
                (problem.k > 0 ? -1 : 1) * (problem.monotonic?.[split.feature] ?? 0),
                monotonicValue(problem, found.left),
                monotonicValue(problem, found.right),
              )
        const open_ = groups === undefined ? undefined : openGroups(groups, node.groups ?? [], split.feature)
        for (const [side, rows] of [
          [true, found.left],
          [false, found.right],
        ] as const) {
          const child = birth(nodes.length + kids.length, rows, id, side, node.depth + 1, {
            ...(sides === undefined ? {} : { bounds: side ? sides.left : sides.right }),
            ...(open_ === undefined ? {} : { groups: open_ }),
          })
          kids.push(isBest ? { ...decide(child, foldIn(ctx.key, side ? 1 : 2), recording), order: child.id } : child)
        }
        const [l, r] = kids as [GrownNode, GrownNode]
        decided = { ...decided, left: l.id, right: r.id }
        nodes.push(l, r)
        if (isBest) open.push(...kids.filter((k) => k.split !== undefined).map((k) => k.id))
        else if (growth === 'depth') open.push(r.id, l.id)
        else open.push(l.id, r.id)
      }
      nodes[id] = decided
      // Best-first stops at the leaf limit: the nodes still waiting stay leaves. Every split gave birth to two nodes, so a
      // tree of n nodes has (n - 1) / 2 internal nodes and (n + 1) / 2 leaves.
      if (isBest && (nodes.length - 1) / 2 >= maxLeaves - 1) open = []
      // Each value is built only when its path is watched and due.
      const write = channelWriter(ctx, TREE_GROW)
      write('tree/split', () => {
        const node_ = {
          node: isBest ? id : s.decided,
          depth: node.depth,
          samples: node.rows.length,
          impurity: node.impurity,
        }
        return split === undefined
          ? { ...node_, leaf: true }
          : {
              ...node_,
              leaf: false,
              feature: split.feature,
              threshold: split.threshold,
              decrease: split.decrease,
              left: decided.left,
              right: decided.right,
            }
      })
      if (node.candidates.length > 0)
        write('tree/candidates', () =>
          tensor(node.candidates.map((c) => [c.feature, c.threshold, c.impurityLeft, c.impurityRight, c.decrease])),
        )
      const { bounds, refused } = node
      if (bounds !== undefined) write('tree/bounds', () => reported(bounds))
      if (constrained) write('tree/refused', () => refused ?? 0)
      const allowed = allowedAt(node)
      if (allowed !== undefined)
        write('tree/allowed', () => fromStorage(Int32Array.from(allowed), [allowed.length], 'int32'))
      write('tree/leaves', () => (nodes.length + 1) / 2)
      write('tree/depth', () => deepest(s.nodes, nodes))
      write('tree/impurity', () => impurityLog.total(s.nodes, nodes, id))
      write(info.task === 'classification' ? 'eval/accuracy' : 'eval/r2', () => scoreLog.score(s.nodes, nodes, id))
      return { nodes, open, decided: s.decided + 1 }
    },
    conclude: (s, ctx) => {
      channelWriter(ctx, TREE_GROW)('tree/search', () =>
        searchTree(
          s.nodes.map((node) => {
            // A node that was decided and may split was searched. A run resumed from a checkpoint did not hear the nodes
            // decided before it, and searches them again with their keys.
            const searched = node.order >= 0 && !stopsHere(node.rows, node.weight, node.depth, node.impurity)
            if (!searched) return node
            const scores = heard.get(node.rows) ?? search(node, node.drawn as Key, true).scores
            return { ...node, search: scores as NodeScores }
          }),
          x.d,
        ),
      )
    },
    done: (s) => (s.open.length === 0 ? 'completed' : undefined),
    reason: () => 'no node is left to split',
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as GrowState,
  }
}

/** The growth order of a state's nodes: birth ids sorted by the step they were decided (waiting nodes last). */
function growthOrder(nodes: readonly GrownNode[]): number[] {
  const key = (i: number): number => {
    const o = nodes[i]?.order ?? -1
    return o < 0 ? Number.POSITIVE_INFINITY : o
  }
  return nodes
    .map((_, i) => i)
    .sort((a, b) => {
      const ka = key(a)
      const kb = key(b)
      return ka === kb ? a - b : ka < kb ? -1 : 1
    })
}

/**
 * The tree of a state, partial or complete: nodes are numbered in growth order (preorder for depth-first, creation
 * order for best-first) and nodes still waiting are leaves.
 *
 * @param state - A state of {@link growTreeAlgorithm}.
 * @param info - Task, classes and feature count.
 * @returns The tree.
 * @example
 * ```ts
 * import { treeOfState } from 'omai-engine/trees'
 * const root = { id: 0, parent: -1, depth: 0, isLeft: false, rows: Int32Array.of(0, 1), weight: 2, value: [1, 1], impurity: 0.5, candidates: [], left: -1, right: -1, order: -1 }
 * treeOfState({ nodes: [root], open: [0], decided: 0 }, { task: 'classification', classes: [0, 1], nFeatures: 1 }).left // => [-1]
 * ```
 */
export function treeOfState(state: GrowState, info: TreeInfo): FittedTree {
  const byFinal = growthOrder(state.nodes)
  const finalOf = new Map(byFinal.map((birthId, f) => [birthId, f]))
  const range = byFinal.map((birthId) => state.nodes[birthId] as GrownNode)
  const internal = (n: GrownNode): boolean => n.left >= 0 && n.split !== undefined
  return {
    task: info.task,
    classes: [...info.classes],
    nFeatures: info.nFeatures,
    feature: range.map((n) => (internal(n) ? (n.split?.feature ?? -2) : -2)),
    threshold: range.map((n) => (internal(n) ? (n.split?.threshold ?? -2) : -2)),
    left: range.map((n) => (internal(n) ? (finalOf.get(n.left) ?? -1) : -1)),
    right: range.map((n) => (internal(n) ? (finalOf.get(n.right) ?? -1) : -1)),
    value: range.map((n) => [...n.value]),
    impurity: range.map((n) => n.impurity),
    nSamples: range.map((n) => n.rows.length),
    weightedNSamples: range.map((n) => n.weight),
    missingLeft: range.map((n) => (internal(n) ? n.split?.missingLeft === true : false)),
    categories: range.map((n) => (internal(n) ? [...(n.split?.categories ?? [])] : [])),
    ...(range.some((n) => internal(n) && n.split?.surrogates !== undefined)
      ? { surrogates: range.map((n) => (internal(n) ? (n.split?.surrogates ?? []).map((s) => ({ ...s })) : [])) }
      : {}),
  }
}

/**
 * The exposition record of a state: every node in growth order with its number of rows (and the rows themselves when
 * asked), value, impurity, candidates and the split chosen. Nodes still waiting appear as leaves.
 *
 * @param state - A state of {@link growTreeAlgorithm}.
 * @param names - The criterion, feature names and class names.
 * @param keep - Whether to list each node's training rows (default false).
 * @returns The record.
 * @example
 * ```ts
 * import { treeRecordOf } from 'omai-engine/trees'
 * const root = { id: 0, parent: -1, depth: 0, isLeft: false, rows: Int32Array.of(0, 1), weight: 2, value: [1, 1], impurity: 0.5, candidates: [], left: -1, right: -1, order: -1 }
 * treeRecordOf({ nodes: [root], open: [0], decided: 0 }, { criterion: 'gini', features: ['x'] }).nodes.length // => 1
 * ```
 */
export function treeRecordOf(
  state: GrowState,
  names: { readonly criterion: string; readonly features: readonly string[]; readonly classes?: readonly string[] },
  keep: { readonly rows?: boolean } = {},
): TreeRecord {
  const byFinal = growthOrder(state.nodes)
  const finalOf = new Map(byFinal.map((birthId, f) => [birthId, f]))
  const nodes: TreeNode[] = byFinal.map((birthId, f) => {
    const n = state.nodes[birthId] as GrownNode
    const split = n.left >= 0 ? n.split : undefined
    return {
      id: f,
      parent: n.parent < 0 ? null : (finalOf.get(n.parent) ?? null),
      depth: n.depth,
      samples: n.rows.length,
      ...(keep.rows === true ? { rows: Array.from(n.rows) } : {}),
      value: [...n.value],
      impurity: n.impurity,
      candidates: n.candidates,
      order: f,
      ...(split === undefined
        ? {}
        : {
            split: {
              feature: split.feature,
              threshold: split.threshold,
              left: finalOf.get(n.left) ?? -1,
              right: finalOf.get(n.right) ?? -1,
              missingLeft: split.missingLeft,
              ...(split.surrogates === undefined ? {} : { surrogates: split.surrogates }),
              ...(split.categories === undefined ? {} : { categories: split.categories }),
            },
          }),
    }
  })
  return treeRecord({
    criterion: names.criterion,
    features: [...names.features],
    ...(names.classes === undefined ? {} : { classes: [...names.classes] }),
    nodes,
  })
}

/** The data of a tree: features (NaN allowed), targets (class codes or values), weights and classes. */
export interface TreeData {
  readonly x: MatrixView
  readonly y: Float64Array
  readonly w: Float64Array
  /** Class labels (empty for regression). */
  readonly classes: readonly number[]
}

/**
 * Prepare learning data for a tree: the features as a matrix (missing values allowed), class labels as codes or
 * targets as numbers, and the sample weights.
 *
 * @param data - The data.
 * @param classifier - Whether the targets are class labels.
 * @param who - The caller (for errors).
 * @returns The prepared data.
 * @example
 * ```ts
 * import { treeData } from 'omai-engine/trees'
 * treeData({ x: [[1], [2]], y: [5, 7] }, true, 'demo').classes // => [5, 7]
 * ```
 */
export function treeData(data: LearnData, classifier: boolean, who: string): TreeData {
  const x = matrixView(data.x, who, { allowNaN: true })
  const w = sampleWeightsOf(data.weights, x.n, who)
  if (data.y === undefined) throw new OmaiError('value', `${who}: needs targets y`)
  if (!classifier) return { x, y: targetVector(data.y, who, x.n), w, classes: [] }
  const { classes, codes } = encodeLabels(data.y, who, x.n)
  return { x, y: Float64Array.from(codes), w, classes }
}

/**
 * The split problem of prepared data and options.
 *
 * @param data - The prepared data.
 * @param options - Growth options (criterion and leaf limits).
 * @param categorical - Indices of the categorical features.
 * @returns The problem.
 * @throws OmaiError with code `value` when the criterion does not suit the task.
 * @example
 * ```ts
 * import { splitProblem, treeData } from 'omai-engine/trees'
 * const o = { criterion: 'gini' as const, splitter: 'best' as const, minSamplesSplit: 2, minSamplesLeaf: 1, minWeightFractionLeaf: 0, maxFeatures: 'all' as const, minImpurityDecrease: 0 }
 * splitProblem(treeData({ x: [[1], [2]], y: [0, 1] }, true, 'demo'), o).totalWeight // => 2
 * ```
 */
export function splitProblem(data: TreeData, options: GrowOptions, categorical: readonly number[] = []): SplitProblem {
  const total = data.w.reduce((a, b) => a + b, 0)
  const classification = data.classes.length > 0
  if (classification !== isClassificationCriterion(options.criterion))
    throw new OmaiError('value', `growTree: criterion ${options.criterion} does not suit this task`)
  const monotonic = monotonicOf(options.monotonic, {
    features: data.x.d,
    classes: data.classes.length,
    categorical,
    who: 'growTree',
  })
  return {
    ...(monotonic === undefined ? {} : { monotonic }),
    x: data.x,
    y: data.y,
    w: data.w,
    k: data.classes.length,
    criterion: options.criterion,
    minSamplesLeaf: options.minSamplesLeaf,
    minWeightLeaf: options.minWeightFractionLeaf * total,
    totalWeight: total,
    ...(categorical.length === 0
      ? {}
      : { categorical: Array.from({ length: data.x.d }, (_, j) => categorical.includes(j)) }),
  }
}

/** A grown tree: its arrays, the nodes of its record and the final state. */
export interface GrownTree {
  readonly tree: FittedTree
  readonly nodes: readonly TreeNode[]
  readonly state: GrowState
}

/**
 * Grow a tree on prepared data to completion (the entry point the ensembles use), running {@link growTreeAlgorithm}.
 *
 * @param data - Features, targets, weights and classes.
 * @param options - Growth options.
 * @param run - Key, tracing and the categorical features.
 * @returns The tree, the nodes of its record and the final state.
 * @example
 * ```ts
 * import { growTree, treeData } from 'omai-engine/trees'
 * const o = { criterion: 'squared_error' as const, splitter: 'best' as const, minSamplesSplit: 2, minSamplesLeaf: 1, minWeightFractionLeaf: 0, maxFeatures: 'all' as const, minImpurityDecrease: 0 }
 * growTree(treeData({ x: [[0], [1], [2], [3]], y: [0, 0, 5, 5] }, false, 'demo'), o).tree.threshold // => [1.5, -2, -2]
 * ```
 */
export function growTree(
  data: TreeData,
  options: GrowOptions,
  run: FitOptions & { readonly categorical?: readonly number[] } = {},
): GrownTree {
  const problem = splitProblem(data, options, run.categorical)
  const info: TreeInfo = {
    task: data.classes.length > 0 ? 'classification' : 'regression',
    classes: data.classes,
    nFeatures: data.x.d,
  }
  const r = runAlgorithm(growTreeAlgorithm(problem, options, info), {
    maxSteps: 4 * data.x.n + 10,
    ...(run.key === undefined ? {} : { key: run.key }),
    ...(run.parent !== undefined
      ? { parent: run.parent }
      : {
          ...(run.tracer === undefined ? {} : { tracer: run.tracer }),
          ...(run.policy === undefined ? {} : { policy: run.policy }),
        }),
  })
  const record = treeRecordOf(
    r.state,
    { criterion: options.criterion, features: [] },
    { rows: options.recordRows === true },
  )
  return { tree: treeOfState(r.state, info), nodes: record.nodes, state: r.state }
}

/**
 * The candidate splits of a record node, best first (for views that show the top few).
 *
 * @param node - A node of a tree record.
 * @param k - How many to keep (default 5).
 * @returns The candidates by decreasing impurity decrease.
 * @example
 * ```ts
 * import { bestCandidates } from 'omai-engine/trees'
 * const c = (decrease: number) => ({ feature: 0, threshold: decrease, impurityLeft: 0, impurityRight: 0, decrease })
 * bestCandidates({ id: 0, parent: null, depth: 0, samples: 0, value: [], impurity: 0, candidates: [c(1), c(3), c(2)], order: 0 }, 2).map((x) => x.decrease) // => [3, 2]
 * ```
 */
export function bestCandidates(node: TreeNode, k = 5): SplitCandidate[] {
  return [...node.candidates].sort((a, b) => b.decrease - a.decrease).slice(0, k)
}
