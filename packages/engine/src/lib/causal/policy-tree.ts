/**
 * Policy trees (Athey and Wager 2021, R's `policytree`): a shallow decision tree that says whom to treat. Given a score
 * of every unit under every action (the doubly robust scores of a study, see `doublyRobustScores`), the tree of a given
 * depth with the largest total score is found exactly, by searching every split of every covariate rather than growing
 * greedily. `policyTreeAlgorithm` searches one covariate of the root per step, so the value of each root split can be
 * watched; `policyTree` runs it to the end; `causalPolicyTree` is the estimator that takes a study
 * `{ x, treatment, outcome }`, cross-fits the nuisance models for the scores and learns the rule.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type FitOptions,
  type IterativeSessionOptions,
  type LearnData,
  type NoChannels,
  type ObservableFitOptions,
  type SteppedEstimator,
  steppedEstimator,
  timedSteps,
  type Verbs,
  type WrittenChoices,
} from '../learn/index.ts'
import { matrixView } from '../learn/validation.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { ranksOf } from '../stats/index.ts'
import {
  add,
  all,
  arange,
  argsort,
  asTensor,
  cast,
  concat,
  cumsum,
  div,
  floor,
  fromStorage,
  full,
  greaterEqual,
  isfinite,
  item,
  lessEqual,
  logicalNot,
  maximum,
  minimum,
  mul,
  ones,
  reshape,
  scatter,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  takeAlongAxis,
  tensor,
  toFlat,
  unique,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelChoices,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  onceChannel,
  type RealSteps,
  runAlgorithm,
  type StandardChannels,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  traceTarget,
  valueTypes,
} from '../trace/index.ts'
import type { CausalData } from './data.ts'
import { type EffectScores, effectScores, evaluatePolicy, type PolicyEvaluation } from './validation.ts'

/** The options of the policy-tree search. */
export interface PolicyTreeOptions {
  /** The depth of the tree: the number of questions asked before an action (default 2). */
  readonly depth?: number
  /** The least units on each side of a split (default 1). */
  readonly minLeaf?: number
  /**
   * How many split points to try per covariate, at its quantiles (default 0: every midpoint between adjacent values, the
   * exact search). The search takes time of order `(splits * covariates)^depth * units`.
   */
  readonly splits?: number
}

/** A node of a policy tree; a leaf has `feature` -1. */
export type PolicyNode = {
  readonly feature: number
  /** Units with `x[feature] <= threshold` go left. */
  readonly threshold: number
  readonly left: number
  readonly right: number
  /** The action with the largest mean score among the node's units (at a leaf, what the tree does). */
  readonly action: number
  /** The mean score of each action among the node's units. */
  readonly values: readonly number[]
  readonly n: number
}

/** A learnt rule of whom to treat. */
export interface PolicyTree {
  /** The nodes, the root first, each before its children. */
  readonly nodes: readonly PolicyNode[]
  /** The mean score per unit of the tree's actions on the rows it was learnt from (optimistic about new rows). */
  readonly value: number
  /** The action of each row. */
  readonly predict: (x: TensorLike) => Tensor<'float64'>
  /** The leaf each row reaches, as an index into `nodes`. */
  readonly apply: (x: TensorLike) => Tensor<'int32'>
}

/** The state of {@link policyTreeAlgorithm}. */
export type PolicyTreeState = {
  /** The next root covariate to search. */
  readonly next: number
  /** The best tree so far. */
  readonly nodes: readonly PolicyNode[]
  readonly value: number
  /** The root split points of the covariate just searched, and the value of the best tree below each. */
  readonly thresholds: readonly number[]
  readonly profile: readonly number[]
}

/** What the search for a policy tree can report. */
export interface PolicyTreeChannels {
  readonly feature: CountSteps
  readonly value: RealSteps
  readonly thresholds: TensorSteps
  readonly profile: TensorSteps
}

/**
 * The channels of {@link policyTreeAlgorithm}.
 *
 * @example
 * ```ts
 * import { policyTreeChannels } from 'omai-engine/causal'
 * Object.keys(policyTreeChannels) // => ['feature', 'value', 'thresholds', 'profile']
 * ```
 */
export const policyTreeChannels: ChannelTable<PolicyTreeChannels> = {
  feature: stepChannels.integer('the root covariate just searched (-1 before the first)'),
  value: stepChannels.real('the mean score per unit of the best tree so far', 'higher'),
  thresholds: stepChannels.float64('the root split points of that covariate', 'splits'),
  profile: stepChannels.float64('the value of the best tree below each of those root splits', 'splits'),
}

/** The covariates and scores read once, with each covariate's order and the splits it allows. */
interface Search {
  readonly n: number
  readonly p: number
  readonly k: number
  readonly x: Float64Array
  readonly s: Float64Array
  /** For each covariate, the units in increasing order of its value. */
  readonly order: readonly Int32Array[]
  /** For each covariate, each unit's rank among the distinct values. */
  readonly rank: readonly Int32Array[]
  /** For each covariate, `allowed[j]`: how many of the first `j` gaps between distinct values may be split at. */
  readonly allowed: readonly Int32Array[]
  /** For each covariate, the split point of each gap. */
  readonly gap: readonly Float64Array[]
  readonly depth: number
  readonly minLeaf: number
  readonly exact: boolean
}

function searchOf(x: TensorLike, scores: TensorLike, options: PolicyTreeOptions, who: string): Search {
  const m = matrixView(x, who)
  const s = asTensor(scores) as Tensor
  if (s.shape.length !== 2 || s.shape[0] !== m.n || (s.shape[1] ?? 0) < 2)
    throw new OmaiError('shape', `${who}: the scores are [${m.n}, actions] with at least two actions`)
  const depth = options.depth ?? 2
  const minLeaf = options.minLeaf ?? 1
  const splits = options.splits ?? 0
  if (!Number.isInteger(depth) || depth < 0) throw new OmaiError('value', `${who}: depth is an integer >= 0`)
  if (!(minLeaf >= 1)) throw new OmaiError('value', `${who}: minLeaf must be at least 1`)
  const values = cast(s, 'float64') as Tensor<'float64'>
  if (item(all(isfinite(values))) === 0) throw new OmaiError('value', `${who}: a score is not finite`)
  const { n, d: p } = m
  const covariates = fromStorage(m.data, [n, p], 'float64')
  const order: Int32Array[] = []
  const rank: Int32Array[] = []
  const allowed: Int32Array[] = []
  const gap: Float64Array[] = []
  for (let g = 0; g < p; g++) {
    const covariate = reshape(sliceAxis(covariates, 1, g, g + 1), [-1])
    // The units in increasing order of the covariate, ties in the order given.
    const sorted = argsort(covariate) as Tensor<'int32'>
    // The rank of each value among the distinct values, which are the ends of the gaps between them.
    const ranks = cast(sub(ranksOf(covariate, 'dense'), 1), 'int32') as Tensor<'int32'>
    const distinct = unique(covariate).values as Tensor<'float64'>
    const gaps = (distinct.shape[0] ?? 1) - 1
    // Every gap may be split at, or only the ones at the quantiles.
    const thinned = splits > 0 && splits < gaps
    let open = full([gaps], thinned ? 0 : 1, { dtype: 'int32' })
    if (thinned) {
      const quantile = cast(minimum(floor(div(mul(arange(1, splits + 1), n), splits + 1)), n - 1), 'int32')
      const gapOf = minimum(take(ranks, take(sorted, quantile)), gaps - 1)
      open = scatter(open, reshape(gapOf, [splits, 1]), ones([splits], { dtype: 'int32' })) as Tensor<'int32'>
    }
    order.push((sorted as Tensor<'int32'>).data)
    rank.push(ranks.data)
    allowed.push((concat([zeros([1], { dtype: 'int32' }), cumsum(open)]) as Tensor<'int32'>).data)
    gap.push(
      (div(add(sliceAxis(distinct, 0, 0, gaps), sliceAxis(distinct, 0, 1, gaps + 1)), 2) as Tensor<'float64'>).data,
    )
  }
  return {
    n,
    p,
    k: s.shape[1] as number,
    x: m.data,
    s: values.data,
    order,
    rank,
    allowed,
    gap,
    depth,
    minLeaf,
    exact: splits === 0,
  }
}

/** A tree under construction: a leaf, or a split with its two subtrees. */
interface Grown {
  readonly total: number
  readonly sums: Float64Array
  readonly n: number
  readonly split?: { readonly feature: number; readonly threshold: number; readonly left: Grown; readonly right: Grown }
}

const argmax = (v: ArrayLike<number>): number => {
  let best = 0
  for (let a = 1; a < v.length; a++) if ((v[a] as number) > (v[best] as number)) best = a
  return best
}

function leafOf(sums: Float64Array, n: number): Grown {
  return { total: sums[argmax(sums)] as number, sums, n }
}

// A split is taken only when it gains: a tie with the leaf keeps the simpler tree.
const gains = (value: number, over: number): boolean => value > over + 1e-12 * (1 + Math.abs(over))

/** The split point between two adjacent units of a node in a covariate, or NaN when none may be taken there. */
function between(s: Search, g: number, before: number, after: number): number {
  const rank = s.rank[g] as Int32Array
  const low = rank[before] as number
  const high = rank[after] as number
  if (high === low) return Number.NaN
  const allowed = s.allowed[g] as Int32Array
  if ((allowed[high] as number) === (allowed[low] as number)) return Number.NaN
  if (s.exact) return ((s.x[before * s.p + g] as number) + (s.x[after * s.p + g] as number)) / 2
  // The first allowed gap between them.
  let j = low
  while ((allowed[j + 1] as number) === (allowed[low] as number)) j++
  return (s.gap[g] as Float64Array)[j] as number
}

/**
 * Visit every split of the units of a node on covariate `g`, in increasing order of its split point, with the two sides'
 * membership, score sums and sizes.
 */
function splitsOf(
  s: Search,
  g: number,
  member: Uint8Array,
  n: number,
  visit: (threshold: number, left: Uint8Array, right: Uint8Array, below: Float64Array, nLeft: number) => void,
): void {
  const left = zeros([s.n], { dtype: 'bool' }).data as Uint8Array
  const right = Uint8Array.from(member)
  const below = zeros([s.k]).data as Float64Array
  let nLeft = 0
  let previous = -1
  for (const i of s.order[g] as Int32Array) {
    if (member[i] === 0) continue
    if (previous >= 0 && nLeft >= s.minLeaf && n - nLeft >= s.minLeaf) {
      const threshold = between(s, g, previous, i)
      if (!Number.isNaN(threshold)) visit(threshold, left, right, below, nLeft)
    }
    left[i] = 1
    right[i] = 0
    nLeft++
    for (let a = 0; a < s.k; a++) below[a] = (below[a] as number) + (s.s[i * s.k + a] as number)
    previous = i
  }
}

const minus = (a: Float64Array, b: Float64Array): Float64Array => Float64Array.from(a, (v, i) => v - (b[i] as number))

/**
 * The best single split of a node, or its leaf: one pass over each covariate with the score sums on each side, and no
 * copies until the winner is known. The deeper search spends nearly all its time here.
 */
function stump(s: Search, member: Uint8Array, sums: Float64Array, n: number): Grown {
  const { k } = s
  const kept = zeros([k]).data as Float64Array
  let total = sums[argmax(sums)] as number
  let feature = -1
  let threshold = 0
  let nKept = 0
  for (let g = 0; g < s.p; g++) {
    const below = zeros([k]).data as Float64Array
    let m = 0
    let previous = -1
    const order = s.order[g] as Int32Array
    for (let j = 0; j < order.length; j++) {
      const i = order[j] as number
      if (member[i] === 0) continue
      if (previous >= 0 && m >= s.minLeaf && n - m >= s.minLeaf) {
        let left = Number.NEGATIVE_INFINITY
        let right = Number.NEGATIVE_INFINITY
        for (let a = 0; a < k; a++) {
          const v = below[a] as number
          if (v > left) left = v
          if ((sums[a] as number) - v > right) right = (sums[a] as number) - v
        }
        if (gains(left + right, total)) {
          const at = between(s, g, previous, i)
          if (!Number.isNaN(at)) {
            total = left + right
            feature = g
            threshold = at
            nKept = m
            kept.set(below)
          }
        }
      }
      m++
      for (let a = 0; a < k; a++) below[a] = (below[a] as number) + (s.s[i * k + a] as number)
      previous = i
    }
  }
  if (feature < 0) return leafOf(sums, n)
  const split = { feature, threshold, left: leafOf(kept, nKept), right: leafOf(minus(sums, kept), n - nKept) }
  return { total, sums, n, split }
}

/** The best tree of a depth over the units of a node. */
function solve(s: Search, member: Uint8Array, sums: Float64Array, n: number, depth: number): Grown {
  if (depth === 0) return leafOf(sums, n)
  if (depth === 1) return stump(s, member, sums, n)
  let best = leafOf(sums, n)
  for (let g = 0; g < s.p; g++) {
    splitsOf(s, g, member, n, (threshold, left, right, below, nLeft) => {
      const l = solve(s, left, Float64Array.from(below), nLeft, depth - 1)
      const r = solve(s, right, minus(sums, below), n - nLeft, depth - 1)
      if (gains(l.total + r.total, best.total))
        best = { total: l.total + r.total, sums, n, split: { feature: g, threshold, left: l, right: r } }
    })
  }
  return best
}

/** The nodes of a grown tree, each before its children. */
function flatten(tree: Grown): PolicyNode[] {
  const nodes: PolicyNode[] = []
  const add = (t: Grown): number => {
    const at = nodes.length
    const values = Array.from(t.sums, (v) => v / t.n)
    const leaf = { feature: -1, threshold: 0, left: -1, right: -1, action: argmax(values), values, n: t.n }
    nodes.push(leaf)
    if (t.split !== undefined) {
      const left = add(t.split.left)
      const right = add(t.split.right)
      nodes[at] = { ...leaf, feature: t.split.feature, threshold: t.split.threshold, left, right }
    }
    return at
  }
  add(tree)
  return nodes
}

/** The leaf of each row of a matrix, found by moving every row one level down the tree at a time. */
function leaves(nodes: readonly PolicyNode[], x: TensorLike, p: number, who: string): Tensor<'int32'> {
  const m = matrixView(x, who)
  if (m.d !== p) throw new OmaiError('shape', `${who}: the tree was learnt on ${p} covariates, got ${m.d}`)
  const rows = fromStorage(m.data, [m.n, p], 'float64')
  const feature = tensor(
    nodes.map((nd) => nd.feature),
    { dtype: 'int32' },
  )
  const threshold = tensor(nodes.map((nd) => nd.threshold))
  const left = tensor(
    nodes.map((nd) => nd.left),
    { dtype: 'int32' },
  )
  const right = tensor(
    nodes.map((nd) => nd.right),
    { dtype: 'int32' },
  )
  let at = zeros([m.n], { dtype: 'int32' }) as Tensor<'int32'>
  for (;;) {
    const asked = take(feature, at)
    const inside = greaterEqual(asked, 0)
    if (item(all(logicalNot(inside))) === 1) return at
    const value = reshape(takeAlongAxis(rows, reshape(maximum(asked, 0), [m.n, 1]), 1), [-1])
    const next = where(lessEqual(value, take(threshold, at)), take(left, at), take(right, at))
    at = where(inside, next, at) as Tensor<'int32'>
  }
}

function treeOf(nodes: readonly PolicyNode[], value: number, p: number): PolicyTree {
  const apply = (x: TensorLike): Tensor<'int32'> => leaves(nodes, x, p, 'policyTree')
  return {
    nodes,
    value,
    apply,
    predict: (x) => take(tensor(nodes.map((nd) => nd.action)), apply(x)) as Tensor<'float64'>,
  }
}

/**
 * The exact policy-tree search as an algorithm: step `g` tries every split of covariate `g` at the root, each with the
 * best trees of one level less below it, and keeps the best tree so far. After every covariate the tree is the optimum.
 *
 * @param x - The covariates `[n, p]`.
 * @param scores - The score of each unit under each action `[n, actions]`; larger is better.
 * @param options - `depth`, `minLeaf` and `splits`.
 * @returns The algorithm.
 * @throws OmaiError with code `value` or `shape` for scores that do not match the covariates.
 * @index algorithm Exact policy-tree search, one root covariate per step.
 * @example
 * ```ts
 * import { policyTreeAlgorithm } from 'omai-engine/causal'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const scores = [[1, 0], [1, 0], [0, 1], [0, 1]]
 * const run = runAlgorithm(policyTreeAlgorithm([[1], [2], [3], [4]], scores, { depth: 1 }), { maxSteps: 5 })
 * run.state.value // => 1
 * run.state.profile // => [0.75, 1, 0.75]
 * ```
 */
export function policyTreeAlgorithm(
  x: TensorLike,
  scores: TensorLike,
  options: PolicyTreeOptions = {},
): Algorithm<PolicyTreeState, keyof PolicyTreeChannels> {
  const s = searchOf(x, scores, options, 'policyTreeAlgorithm')
  const everyone = ones([s.n], { dtype: 'bool' }).data
  const sums = (sum(fromStorage(s.s, [s.n, s.k], 'float64'), 0) as Tensor<'float64'>).data
  const features = s.depth === 0 ? 0 : s.p
  const floats = (v: readonly number[]): Tensor => tensor([...v])
  return {
    name: 'policy-tree',
    config: { depth: s.depth, minLeaf: s.minLeaf, splits: options.splits ?? 0, n: s.n, actions: s.k },
    schema: channels({
      metrics: {
        feature: { description: policyTreeChannels.feature.description },
        value: { description: policyTreeChannels.value.description, direction: 'higher' },
      },
      tensors: {
        thresholds: { role: 'state', description: policyTreeChannels.thresholds.description, shape: ['splits'] },
        profile: { role: 'state', description: policyTreeChannels.profile.description, shape: ['splits'] },
      },
    }),
    init: () => {
      const leaf = leafOf(sums, s.n)
      return { next: 0, nodes: flatten(leaf), value: leaf.total / s.n, thresholds: [], profile: [] }
    },
    step: (state) => {
      const g = state.next
      if (g >= features) return state
      const thresholds: number[] = []
      const profile: number[] = []
      let value = state.value
      let nodes = state.nodes
      splitsOf(s, g, everyone, s.n, (threshold, left, right, below, nLeft) => {
        const l = solve(s, left, Float64Array.from(below), nLeft, s.depth - 1)
        const r = solve(s, right, minus(sums, below), s.n - nLeft, s.depth - 1)
        const mean = (l.total + r.total) / s.n
        thresholds.push(threshold)
        profile.push(mean)
        if (gains(mean, value)) {
          value = mean
          nodes = flatten({
            total: l.total + r.total,
            sums,
            n: s.n,
            split: { feature: g, threshold, left: l, right: r },
          })
        }
      })
      return { next: g + 1, nodes, value, thresholds, profile }
    },
    done: (state) => (state.next >= features ? 'completed' : undefined),
    reason: () => `every split of all ${s.p} covariates searched`,
    observe: (state): ObservationOf<unknown> => ({
      metrics: { feature: state.next - 1, value: state.value },
      tensors: {
        thresholds: { role: 'state', value: floats(state.thresholds) },
        profile: { role: 'state', value: floats(state.profile) },
      },
    }),
    serialise: (state) => stateToJson(state),
    deserialise: (json) => stateFromJson(json) as PolicyTreeState,
  }
}

/**
 * The policy tree of a depth with the largest total score (R's `policytree::policy_tree`): an exact search, not a
 * greedy one. With doubly robust scores it learns whom to treat from a study.
 *
 * @param x - The covariates `[n, p]`.
 * @param scores - The score of each unit under each action `[n, actions]`; larger is better.
 * @param options - `depth`, `minLeaf`, `splits` and the tracing target.
 * @returns The tree.
 * @throws OmaiError with code `value` or `shape` for scores that do not match the covariates.
 * @reference S. Athey and S. Wager, Policy learning with observational data, Econometrica 89 (2021).
 * @index function Exact shallow tree saying which action each unit should get.
 * @example
 * ```ts
 * import { policyTree } from 'omai-engine/causal'
 * // Treating (action 1) pays off only for a large covariate.
 * const tree = policyTree([[1], [2], [3], [4]], [[1, 0], [1, 0], [0, 1], [0, 1]], { depth: 1 })
 * tree.nodes[0]?.threshold // => 2.5
 * Array.from(tree.predict([[0], [5]]).data) // => [0, 1]
 * ```
 */
export function policyTree(
  x: TensorLike,
  scores: TensorLike,
  options: PolicyTreeOptions & TraceTarget = {},
): PolicyTree {
  const algorithm = policyTreeAlgorithm(x, scores, options)
  const p = matrixView(x, 'policyTree').d
  const { state } = runAlgorithm(algorithm, { seed: 0, maxSteps: p + 1, ...traceTarget(options) })
  return treeOf(state.nodes, state.value, p)
}

/** The hyperparameters of {@link causalPolicyTree}. */
export interface PolicyHyper {
  readonly depth: number
  readonly minLeaf: number
  /** Split points per covariate (0: all, the exact search). */
  readonly splits: number
  /** Folds the nuisance models are cross-fitted over (default 5; 1 fits them on all rows). */
  readonly folds: number
  /** Propensities are clipped to `[clip, 1 - clip]` (default 0.01). */
  readonly clip: number
}

/** The fitted rule of {@link causalPolicyTree}: plain JSON. */
export type PolicyParams = {
  readonly nodes: PolicyNode[]
  /** The mean doubly robust score of the rule on the training rows (optimistic). */
  readonly value: number
  /** The mean score had nobody, and everybody, been treated. */
  readonly untreated: number
  readonly treated: number
  readonly features: number
}

/** What a fit of {@link causalPolicyTree} can report: the scores it learns from, and the search. */
export interface PolicyFitChannels {
  readonly 'search/feature': CountSteps
  readonly 'search/value': RealSteps
  readonly 'search/thresholds': TensorSteps
  readonly 'search/profile': TensorSteps
  readonly 'nuisance/scores': TensorSteps
  readonly 'nuisance/propensity': TensorSteps
}

/** What lies behind a prediction of {@link causalPolicyTree}. */
export interface PolicyPredictChannels {
  /** The leaf each query reaches `[queries]`. */
  readonly 'query/leaf': Tensor<'int32'>
  /** The mean score of treating less that of not treating, in that leaf `[queries]`. */
  readonly 'query/advantage': Tensor<'float64'>
}

const FIT_CHANNELS: ChannelTable<PolicyFitChannels> = {
  'search/feature': policyTreeChannels.feature,
  'search/value': policyTreeChannels.value,
  'search/thresholds': policyTreeChannels.thresholds,
  'search/profile': policyTreeChannels.profile,
  'nuisance/scores': stepChannels.float64(
    'the doubly robust score of each unit, untreated and treated',
    'rows',
    'arms',
  ),
  'nuisance/propensity': stepChannels.float64('the cross-fitted propensity score of each unit', 'rows'),
}

const PREDICT_CHANNELS: ChannelTable<PolicyPredictChannels> = {
  'query/leaf': onceChannel('the leaf each query reaches', valueTypes.int32(['queries'])),
  'query/advantage': onceChannel(
    'the estimated effect in the leaf each query reaches',
    valueTypes.float64(['queries']),
  ),
}

/** The data of {@link causalPolicyTree}: a study. */
export type PolicyData = CausalData

/** What a fitted policy offers. */
export interface PolicyVerbs extends Verbs {
  /** 1 for the queries the rule treats `[queries]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The estimated effect of treating, in the leaf each query reaches `[queries]`. */
  readonly advantage: (x: TensorLike) => Tensor
  /** The value of the rule on a study it was not learnt from, with its standard error. */
  readonly evaluate: (data: PolicyData) => PolicyEvaluation
  /** The same value as a number: the mean doubly robust score of the rule's actions. */
  readonly score: (data: LearnData) => number
  /** The rule as a tree. */
  readonly tree: PolicyTree
  readonly nFeaturesIn: number
}

/** The answers of a query of {@link causalPolicyTree}. */
export interface PolicyAnswers {
  readonly predicted: Tensor
  readonly advantage: Tensor
}

type Direct<FC, C> = SteppedEstimator<
  PolicyHyper,
  PolicyParams,
  PolicyVerbs,
  PolicyAnswers,
  PolicyFitChannels,
  PolicyPredictChannels,
  FC,
  C
>

/** The policy-tree estimator: `fit` learns a rule of whom to treat from a study. */
export interface PolicyEstimator<FC = NoChannels, C = NoChannels>
  extends Omit<Direct<FC, C>, 'fit' | 'with' | 'withObservables' | 'method' | 'session'> {
  /** The method of the fit on a study. */
  method(data: PolicyData): ReturnType<Direct<FC, C>['method']>
  /** A session of the search, one root covariate a step, with the rule so far at any reached step. */
  session(data: PolicyData, options?: IterativeSessionOptions): ReturnType<Direct<FC, C>['session']>
  /** Learn the rule. */
  fit(data: PolicyData, run?: ObservableFitOptions<PolicyFitChannels, never>): ReturnType<Direct<FC, C>['fit']>
  /** The same estimator with these channels switched on and every other off. */
  withObservables<
    const U extends ChannelChoices<PolicyFitChannels & StandardChannels> = NoChannels,
    const W extends ChannelChoices<PolicyPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, PolicyFitChannels & StandardChannels>
    readonly predict?: WrittenChoices<W, PolicyPredictChannels & StandardChannels>
  }): PolicyEstimator<U, W>
  with(changes: Readonly<Record<string, unknown>>): PolicyEstimator<FC, C>
}

const DEFAULTS: PolicyHyper = { depth: 2, minLeaf: 1, splits: 0, folds: 5, clip: 0.01 }

const keyOf = (options: FitOptions): Key => options.key ?? makeKey(0)

/** The study read, and its scores: what the search learns from. */
function studyOf(given: LearnData, h: PolicyHyper, options: FitOptions): { study: PolicyData; scored: EffectScores } {
  const study = given as unknown as PolicyData
  if (study.x === undefined || study.treatment === undefined || study.outcome === undefined)
    throw new OmaiError('value', 'causalPolicyTree: the data are a study { x, treatment, outcome }')
  return { study, scored: effectScores(study, { folds: h.folds, clip: h.clip, key: keyOf(options) }) }
}

function paramsOf(state: PolicyTreeState, scored: EffectScores, p: number): PolicyParams {
  const arms = toFlat(scored.arms)
  let untreated = 0
  let treated = 0
  for (let i = 0; i < arms.length; i += 2) {
    untreated += arms[i] as number
    treated += arms[i + 1] as number
  }
  const n = arms.length / 2
  return {
    nodes: [...state.nodes],
    value: state.value,
    untreated: untreated / n,
    treated: treated / n,
    features: p,
  }
}

/** What one state of the search has to report, by channel. */
function reportOf(state: PolicyTreeState, scored: EffectScores): Readonly<Record<string, number | Tensor | undefined>> {
  const floats = (v: readonly number[]): Tensor => tensor([...v])
  return {
    'search/feature': state.next - 1,
    'search/value': state.value,
    'search/thresholds': floats(state.thresholds),
    'search/profile': floats(state.profile),
    // The scores are the same throughout: they are reported once, before the search starts.
    'nuisance/scores': state.next === 0 ? scored.arms : undefined,
    'nuisance/propensity': state.next === 0 ? scored.propensity : undefined,
  }
}

function policyChain(params: PolicyParams): Chain<PolicyAnswers, PolicyPredictChannels> {
  const tree = treeOf(params.nodes, params.value, params.features)
  return (x, step) => {
    const leaf = step('leaf', () => tree.apply(x))
    const predicted = step('predicted', () => tree.predict(x))
    const advantage = step('advantage', () => {
      const values = Float64Array.from(toFlat(leaf()), (at) => {
        const node = params.nodes[at] as PolicyNode
        return (node.values[1] as number) - (node.values[0] as number)
      })
      return fromStorage(values, [values.length], 'float64') as Tensor<'float64'>
    })
    return { answers: { predicted, advantage }, channels: { 'query/leaf': leaf, 'query/advantage': advantage } }
  }
}

function policyEstimator(inner: Direct<NoChannels, NoChannels>): PolicyEstimator {
  return {
    ...inner,
    method: (data: PolicyData) => inner.method(data as unknown as LearnData),
    session: (data: PolicyData, options?: IterativeSessionOptions) =>
      inner.session(data as unknown as LearnData, options),
    fit: (data: PolicyData, run?: ObservableFitOptions<PolicyFitChannels, never>) =>
      inner.fit(data as unknown as LearnData, run),
    withObservables: (choices: object) =>
      policyEstimator(inner.withObservables(choices as never) as unknown as Direct<NoChannels, NoChannels>),
    with: (changes: Readonly<Record<string, unknown>>) =>
      policyEstimator(inner.with(changes) as unknown as Direct<NoChannels, NoChannels>),
  } as unknown as PolicyEstimator
}

/**
 * Learn whom to treat (econml's `DRPolicyTree`): the doubly robust score of each unit of a study under treatment and no
 * treatment, with the propensity and outcome models cross-fitted, then the exact policy tree of those scores. `predict`
 * says who to treat, `advantage` the estimated effect in their leaf, and `evaluate` what the rule is worth on a study
 * it was not learnt from, against treating nobody and everybody.
 *
 * @param hyper - `depth` (2), `minLeaf` (1), `splits` (0, every split), `folds` (5) and `clip` (0.01).
 * @returns The estimator.
 * @reference S. Athey and S. Wager, Policy learning with observational data, Econometrica 89 (2021).
 * @index estimator Learn from a study whom to treat, as a shallow tree.
 * @example
 * ```ts
 * import { causalPolicyTree } from 'omai-engine/causal'
 * import { arange, cast, greater, mod, mul, reshape, sin, where } from 'omai-engine/tensor'
 * const level = mod(arange(80), 8)
 * const x = reshape(level, [80, 1])
 * const treatment = cast(greater(sin(mul(arange(80), 3)), 0), 'float64')
 * // Treatment helps above 3.5 and harms below it.
 * const outcome = mul(treatment, where(greater(level, 3.5), 2, -2))
 * const rule = causalPolicyTree({ depth: 1, folds: 1 }).fit({ x, treatment, outcome })
 * Array.from(rule.predict([[1], [6]]).data) // => [0, 1]
 * ```
 */
export function causalPolicyTree(hyper: Partial<PolicyHyper> = {}): PolicyEstimator {
  const defaults = { ...DEFAULTS, ...hyper }
  const inner = steppedEstimator<
    PolicyHyper,
    PolicyParams,
    PolicyVerbs,
    PolicyAnswers,
    PolicyFitChannels,
    PolicyPredictChannels,
    PolicyTreeState
  >(
    {
      name: 'causal-policy-tree',
      kind: 'other',
      defaults,
      channels: { fit: FIT_CHANNELS, predict: PREDICT_CHANNELS },
      fit: (given, h, options, report) => {
        const { study, scored } = studyOf(given, h, options)
        const algorithm = policyTreeAlgorithm(study.x, scored.arms, h)
        const p = matrixView(study.x, 'causalPolicyTree').d
        let at = 0
        const record = (state: PolicyTreeState): PolicyTreeState => {
          const channel = report.at(at++)
          for (const [name, value] of Object.entries(reportOf(state, scored)))
            if (value !== undefined) channel(name as keyof PolicyFitChannels, () => value as never)
          return state
        }
        const { tracer, policy, parent } = options
        const { state } = runAlgorithm(
          timedSteps(
            {
              ...algorithm,
              init: (key, watching) => record(algorithm.init(key, watching)),
              step: (s, ctx) => record(algorithm.step(s, ctx)),
            },
            report.span,
          ),
          {
            key: keyOf(options),
            ...(tracer === undefined ? {} : { tracer }),
            ...(policy === undefined ? {} : { policy }),
            ...(parent === undefined ? {} : { parent }),
            maxSteps: p + 1,
          },
        )
        return paramsOf(state, scored, p)
      },
      chain: policyChain,
      verbs: (params, h, chain) => {
        const tree = treeOf(params.nodes, params.value, params.features)
        const evaluate = (data: PolicyData): PolicyEvaluation => {
          const { arms } = effectScores(data, { folds: h.folds, clip: h.clip })
          return evaluatePolicy(chain(data.x).answers.predicted(), arms)
        }
        return {
          tree,
          nFeaturesIn: params.features,
          predict: (x) => chain(x).answers.predicted(),
          advantage: (x) => chain(x).answers.advantage(),
          evaluate,
          score: (data) => evaluate(data as unknown as PolicyData).value.value,
        }
      },
    },
    {
      open: (given, h, options) => {
        const { study, scored } = studyOf(given, h, options)
        const p = matrixView(study.x, 'causalPolicyTree').d
        return {
          algorithm: policyTreeAlgorithm(study.x, scored.arms, h),
          params: (state) => paramsOf(state, scored, p),
          observe: (state) => reportOf(state, scored),
          key: keyOf(options),
          maxSteps: p + 1,
        }
      },
    },
    defaults,
  )
  return policyEstimator(inner)
}
