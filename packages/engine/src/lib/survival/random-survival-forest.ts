/**
 * The random survival forest of Ishwaran, Kogalur, Blackstone and Lauer (2008; `randomForestSRC`'s `rfsrc` for
 * right-censored data): every tree is grown on a bootstrap sample, each node searches a few random thresholds of a few
 * random features for the split that separates the survival of the two sides best (the log-rank statistic, or the
 * log-rank score statistic of Hothorn and Lausen), and each leaf keeps the Nelson-Aalen cumulative hazard of its
 * in-bag subjects. The forest's cumulative hazard for a subject is the average of its leaves' cumulative hazards, its
 * survival `exp(-H)`, and its mortality the sum of the cumulative hazard over the event times of the training sample.
 * Subjects left out of a tree's bootstrap give out-of-bag predictions with no held-out data, an out-of-bag concordance
 * and a permutation importance of every feature. The trees are grown one per step of an `Algorithm`.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type DirectValue,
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
import { bootstrapIndices, foldIn, type Key, key as makeKey, permutation, randint } from '../random/index.ts'
import { asTensor, bincount, fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelChoices,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  type StandardChannels,
  stateFromJson,
  stateToJson,
  stepChannels,
} from '../trace/index.ts'
import {
  SURVIVAL_FOREST_FIT,
  SURVIVAL_FOREST_PREDICT,
  type SurvivalForestFitChannels,
  type SurvivalForestPredictChannels,
} from './channels.ts'
import { concordanceIndex } from './concordance.ts'
import { survivalSample } from './data.ts'

/** How a node's split is chosen: the log-rank statistic, or the log-rank score statistic (Hothorn and Lausen 2003). */
export type SurvivalSplitRule = 'logrank' | 'logrank-score'

/** Hyperparameters of {@link randomSurvivalForest}. */
export interface SurvivalForestHyper {
  /** The number of trees (default 100). */
  readonly trees: number
  /** Features tried at each split (default the square root of the number of features, rounded up). */
  readonly mtry?: number
  /** The fewest subjects in a child (default 3). */
  readonly minLeaf: number
  /** Random thresholds tried per feature (default 10; 0: every distinct value). */
  readonly nsplit: number
  /** The deepest a tree grows (default unlimited). */
  readonly maxDepth?: number
  /** The split statistic (default `'logrank'`). */
  readonly splitRule: SurvivalSplitRule
}

/** One survival tree: its nodes in parallel arrays, root first, with `feature` -1 at a leaf. */
export type SurvivalTree = {
  readonly feature: readonly number[]
  readonly threshold: readonly number[]
  readonly left: readonly number[]
  readonly right: readonly number[]
  /** In-bag subjects in each node and events among them. */
  readonly size: readonly number[]
  readonly events: readonly number[]
  /** The split statistic of each internal node (0 at a leaf). */
  readonly statistic: readonly number[]
  /** The Nelson-Aalen estimate at a leaf: its event times and the cumulative hazard from each on (empty elsewhere). */
  readonly leafTime: readonly (readonly number[])[]
  readonly leafHazard: readonly (readonly number[])[]
  /** The leaf's cumulative hazard summed over the event times of the training sample. */
  readonly leafMortality: readonly number[]
}

/** The state of {@link survivalForestAlgorithm}: the trees so far and how often each subject is in each tree's bootstrap. */
export type SurvivalForestState = {
  readonly trees: readonly SurvivalTree[]
  readonly inBag: readonly (readonly number[])[]
}

/** The data of a forest, as {@link randomSurvivalForest} `fit` takes it. */
export interface SurvivalForestData {
  /** The covariates `[n, p]` (a vector is one covariate). */
  readonly x: TensorLike
  /** Observed times. */
  readonly time: TensorLike
  /** Event indicators (omitted: all events). */
  readonly event?: TensorLike
}

interface Prepared {
  readonly n: number
  readonly p: number
  /** Row-major covariates. */
  readonly x: Float64Array
  readonly time: Float64Array
  readonly event: Uint8Array
  /** The distinct event times of the sample, ascending. */
  readonly eventTimes: Float64Array
}

function prepare(data: SurvivalForestData, who: string): Prepared {
  const sample = survivalSample(data.time, data.event, who)
  const t = asTensor(data.x)
  const n = t.shape[0] ?? 0
  const p = t.shape.length === 1 ? 1 : (t.shape[1] ?? 0)
  if (n !== sample.n || p < 1) throw new OmaiError('shape', `${who}: ${n} covariate rows for ${sample.n} times`)
  const x = Float64Array.from(toFlat(t))
  const events = new Set<number>()
  for (let i = 0; i < n; i++) if (sample.event[i] === 1) events.add(sample.time[i] ?? 0)
  if (events.size === 0) throw new OmaiError('value', `${who}: needs at least one event`)
  return {
    n,
    p,
    x,
    time: sample.time,
    event: sample.event,
    eventTimes: Float64Array.from([...events].sort((a, b) => a - b)),
  }
}

/**
 * The absolute standardised log-rank statistic of the split `left` against the rest, for subjects in time order: at each
 * event time the observed events on the left minus their expected number given the risk sets, over the square root of
 * the hypergeometric variance. Written as one pass (not `logRankTest`, which sorts and allocates per call) because the
 * forest evaluates it for every candidate threshold of every node; the tests compare it with `logRankTest`.
 */
function logRankStatistic(time: Float64Array, event: Uint8Array, left: Uint8Array): number {
  const m = time.length
  let atRisk = m
  let atRiskLeft = 0
  for (let k = 0; k < m; k++) atRiskLeft += left[k] ?? 0
  let observed = 0
  let expected = 0
  let variance = 0
  let k = 0
  while (k < m) {
    const t = time[k] as number
    let d = 0
    let dLeft = 0
    let size = 0
    let sizeLeft = 0
    while (k < m && time[k] === t) {
      size++
      sizeLeft += left[k] ?? 0
      if (event[k] === 1) {
        d++
        dLeft += left[k] ?? 0
      }
      k++
    }
    if (d > 0) {
      const share = atRiskLeft / atRisk
      observed += dLeft
      expected += d * share
      if (atRisk > 1) variance += (d * share * (1 - share) * (atRisk - d)) / (atRisk - 1)
    }
    atRisk -= size
    atRiskLeft -= sizeLeft
  }
  return variance > 0 ? Math.abs(observed - expected) / Math.sqrt(variance) : 0
}

/** The log-rank scores of subjects in time order: the event indicator minus the Nelson-Aalen cumulative hazard at the time. */
function logRankScores(time: Float64Array, event: Uint8Array): Float64Array {
  const m = time.length
  const scores = new Float64Array(m)
  let hazard = 0
  let k = 0
  while (k < m) {
    const t = time[k] as number
    let end = k
    let d = 0
    while (end < m && time[end] === t) d += event[end++] ?? 0
    hazard += d / (m - k)
    for (let j = k; j < end; j++) scores[j] = (event[j] ?? 0) - hazard
    k = end
  }
  return scores
}

/** The absolute standardised statistic of the sum of the scores on the left, against their permutation distribution. */
function scoreStatistic(scores: Float64Array, mean: number, spread: number, left: Uint8Array): number {
  const m = scores.length
  let sum = 0
  let nLeft = 0
  for (let k = 0; k < m; k++)
    if (left[k] === 1) {
      sum += scores[k] ?? 0
      nLeft++
    }
  const nRight = m - nLeft
  const variance = (nLeft * nRight * spread) / (m * (m - 1))
  return variance > 0 ? Math.abs(sum - nLeft * mean) / Math.sqrt(variance) : 0
}

/** Grow one tree on the in-bag rows (repeats allowed), with the random choices drawn from `key`. */
function growSurvivalTree(prep: Prepared, rows: readonly number[], hyper: SurvivalForestHyper, key: Key): SurvivalTree {
  const { p, x, time, event, eventTimes } = prep
  const mtry = Math.min(p, hyper.mtry ?? Math.ceil(Math.sqrt(p)))
  const maxDepth = hyper.maxDepth ?? Number.POSITIVE_INFINITY
  const feature: number[] = []
  const threshold: number[] = []
  const left: number[] = []
  const right: number[] = []
  const size: number[] = []
  const events: number[] = []
  const statistic: number[] = []
  const leafTime: number[][] = []
  const leafHazard: number[][] = []
  const leafMortality: number[] = []
  const add = (rowsHere: readonly number[], eventsHere: number, times: number[], hazard: number[]): number => {
    const id = feature.length
    feature.push(-1)
    threshold.push(0)
    left.push(-1)
    right.push(-1)
    size.push(rowsHere.length)
    events.push(eventsHere)
    statistic.push(0)
    leafTime.push(times)
    leafHazard.push(hazard)
    // The cumulative hazard summed over the event times of the training sample (a step function against a sorted list).
    let mortality = 0
    let at = 0
    let level = 0
    for (const t of eventTimes) {
      while (at < times.length && (times[at] as number) <= t) level = hazard[at++] as number
      mortality += level
    }
    leafMortality.push(mortality)
    return id
  }
  const build = (rowsHere: readonly number[], depth: number, nodeKey: Key): number => {
    const order = Array.from(rowsHere).sort((a, b) => (time[a] as number) - (time[b] as number))
    const m = order.length
    const t = Float64Array.from(order, (i) => time[i] as number)
    const d = Uint8Array.from(order, (i) => event[i] as number)
    let eventsHere = 0
    for (let k = 0; k < m; k++) eventsHere += d[k] ?? 0
    // The leaf's Nelson-Aalen estimate.
    const times: number[] = []
    const hazard: number[] = []
    let h = 0
    for (let k = 0; k < m; ) {
      let end = k
      let dk = 0
      while (end < m && t[end] === t[k]) dk += d[end++] ?? 0
      if (dk > 0) {
        h += dk / (m - k)
        times.push(t[k] as number)
        hazard.push(h)
      }
      k = end
    }
    const id = add(rowsHere, eventsHere, times, hazard)
    if (m < 2 * hyper.minLeaf || eventsHere === 0 || depth >= maxDepth) return id
    const scores = hyper.splitRule === 'logrank-score' ? logRankScores(t, d) : undefined
    let mean = 0
    let spread = 0
    if (scores !== undefined) {
      for (const v of scores) mean += v / m
      for (const v of scores) spread += (v - mean) ** 2
    }
    const features = Array.from(toFlat(permutation(foldIn(nodeKey, 0), p))).slice(0, mtry)
    let best = { statistic: 0, feature: -1, threshold: 0 }
    const flags = new Uint8Array(m)
    for (const f of features) {
      const values = Float64Array.from(order, (i) => x[i * p + f] as number)
      let largest = Number.NEGATIVE_INFINITY
      for (const v of values) largest = Math.max(largest, v)
      const candidates = new Set<number>()
      if (hyper.nsplit > 0)
        for (const pick of toFlat(randint(foldIn(nodeKey, 1 + f), [hyper.nsplit], 0, m)))
          candidates.add(values[pick] as number)
      else for (const v of values) candidates.add(v)
      for (const cut of candidates) {
        if (cut >= largest) continue
        let nLeft = 0
        for (let k = 0; k < m; k++) {
          const goesLeft = (values[k] as number) <= cut ? 1 : 0
          flags[k] = goesLeft
          nLeft += goesLeft
        }
        if (nLeft < hyper.minLeaf || m - nLeft < hyper.minLeaf) continue
        const s = scores === undefined ? logRankStatistic(t, d, flags) : scoreStatistic(scores, mean, spread, flags)
        if (s > best.statistic) best = { statistic: s, feature: f, threshold: cut }
      }
    }
    if (best.feature < 0) return id
    const leftRows = rowsHere.filter((i) => (x[i * p + best.feature] as number) <= best.threshold)
    const rightRows = rowsHere.filter((i) => (x[i * p + best.feature] as number) > best.threshold)
    const l = build(leftRows, depth + 1, foldIn(nodeKey, 1 + p + 2 * id))
    const r = build(rightRows, depth + 1, foldIn(nodeKey, 2 + p + 2 * id))
    feature[id] = best.feature
    threshold[id] = best.threshold
    left[id] = l
    right[id] = r
    statistic[id] = best.statistic
    return id
  }
  build(rows, 0, key)
  return { feature, threshold, left, right, size, events, statistic, leafTime, leafHazard, leafMortality }
}

/** The leaf of a tree a row of covariates falls in. */
function leafOf(tree: SurvivalTree, row: ArrayLike<number>): number {
  let node = 0
  while ((tree.feature[node] as number) >= 0)
    node =
      (row[tree.feature[node] as number] as number) <= (tree.threshold[node] as number)
        ? (tree.left[node] as number)
        : (tree.right[node] as number)
  return node
}

/** The cumulative hazard of a leaf's step function at `t` (0 before its first event time). */
function stepAt(times: readonly number[], values: readonly number[], t: number): number {
  let lo = 0
  let hi = times.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if ((times[mid] as number) <= t) lo = mid + 1
    else hi = mid
  }
  return lo === 0 ? 0 : (values[lo - 1] as number)
}

/** What {@link survivalForestAlgorithm} writes. */
export interface SurvivalForestChannels {
  readonly trees: RealSteps
  readonly leaves: RealSteps
}

/**
 * The channels of {@link survivalForestAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { survivalForestChannels } from 'omai-engine/survival'
 * Object.keys(survivalForestChannels) // => ['trees', 'leaves']
 * ```
 */
export const survivalForestChannels: ChannelTable<SurvivalForestChannels> = {
  trees: stepChannels.real('the trees grown so far'),
  leaves: stepChannels.real('the leaves of the tree just grown'),
}

/**
 * The random survival forest as an algorithm that grows one tree per step: a bootstrap sample of the subjects, then the
 * tree on it. The state holds the trees so far and how many times each subject is in each tree's sample; the metrics
 * are the number of trees and the leaves of the last.
 *
 * @param data - The covariates, times and events.
 * @param hyper - The hyperparameters (defaults filled in).
 * @returns The algorithm.
 * @throws OmaiError with code `value` when there is no event, and `shape` when the lengths disagree.
 * @index algorithm Random survival forest, one tree per step.
 * @example
 * ```ts
 * import { survivalForestAlgorithm } from 'omai-engine/survival'
 * const x = [[1], [2], [3], [4], [5], [6]]
 * survivalForestAlgorithm({ x, time: [1, 2, 3, 4, 5, 6] }, { trees: 3, minLeaf: 1 }).name // => 'random-survival-forest'
 * ```
 */
export function survivalForestAlgorithm(
  data: SurvivalForestData,
  hyper: Partial<SurvivalForestHyper> = {},
): Algorithm<SurvivalForestState, keyof SurvivalForestChannels> {
  const h = survivalForestDefaults(hyper)
  const prep = prepare(data, 'survivalForestAlgorithm')
  return {
    name: 'random-survival-forest',
    config: { trees: h.trees, minLeaf: h.minLeaf, nsplit: h.nsplit, splitRule: h.splitRule },
    schema: channels({
      metrics: {
        trees: { description: survivalForestChannels.trees.description },
        leaves: { description: survivalForestChannels.leaves.description },
      },
    }),
    init: () => ({ trees: [], inBag: [] }),
    step: (s, ctx) => {
      const drawn = bootstrapIndices(foldIn(ctx.key, 0), prep.n)
      const sample = Array.from(drawn.data)
      const counts = toFlat(bincount(drawn, prep.n))
      const tree = growSurvivalTree(prep, sample, h, foldIn(ctx.key, 1))
      return { trees: [...s.trees, tree], inBag: [...s.inBag, counts] }
    },
    done: (s) => (s.trees.length >= h.trees ? 'completed' : undefined),
    reason: () => `all ${h.trees} trees grown`,
    observe: (s): ObservationOf<SurvivalForestChannels> => ({
      metrics: {
        trees: s.trees.length,
        leaves: s.trees.at(-1)?.feature.filter((f) => f < 0).length ?? 0,
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SurvivalForestState,
  }
}

function survivalForestDefaults(hyper: Partial<SurvivalForestHyper>): SurvivalForestHyper {
  const h = {
    trees: hyper.trees ?? 100,
    minLeaf: hyper.minLeaf ?? 3,
    nsplit: hyper.nsplit ?? 10,
    splitRule: hyper.splitRule ?? 'logrank',
    ...(hyper.mtry === undefined ? {} : { mtry: hyper.mtry }),
    ...(hyper.maxDepth === undefined ? {} : { maxDepth: hyper.maxDepth }),
  } satisfies SurvivalForestHyper
  if (!(h.trees >= 1 && Number.isInteger(h.trees)))
    throw new OmaiError('value', `randomSurvivalForest: trees must be a positive integer, got ${h.trees}`)
  if (!(h.minLeaf >= 1))
    throw new OmaiError('value', `randomSurvivalForest: minLeaf must be at least 1, got ${h.minLeaf}`)
  return h
}

/** A fitted random survival forest. */
export interface FittedSurvivalForest {
  /** The trees, and how often each subject was drawn into each tree's bootstrap sample. */
  readonly trees: readonly SurvivalTree[]
  readonly inBag: readonly (readonly number[])[]
  /** The distinct event times of the training sample, ascending: where mortality sums the cumulative hazard. */
  readonly eventTimes: readonly number[]
  /** The forest's cumulative hazard `H(t | x)` for each row of `x` at each time (default the training event times), `[m, times]`. */
  cumulativeHazard(x: TensorLike, times?: ArrayLike<number>): Tensor
  /** The survival function `exp(-H(t | x))`, `[m, times]`. */
  survival(x: TensorLike, times?: ArrayLike<number>): Tensor
  /** The mortality of each row: its cumulative hazard summed over the training event times (a risk score, higher is riskier), `[m]`. */
  mortality(x: TensorLike): Tensor
  /** The out-of-bag mortality of each training subject, from the trees whose bootstrap sample did not contain it (NaN when every tree did), `[n]`. */
  oobMortality(): Tensor
  /** Harrell's concordance of the out-of-bag mortality over the subjects that have one. */
  oobConcordance(): number
  /**
   * The permutation importance of each feature: the drop in the out-of-bag concordance when the feature's values are
   * permuted among the out-of-bag subjects of every tree (positive: the feature matters), `[p]`.
   */
  permutationImportance(options?: { readonly key?: Key; readonly repeats?: number }): Tensor
}

/** Rows of covariates to ask about, checked against the forest's. */
function rowsOf(x: TensorLike, p: number): { readonly m: number; readonly data: Float64Array } {
  const t = asTensor(x)
  const m = t.shape[0] ?? 0
  const d = t.shape.length === 1 ? 1 : (t.shape[1] ?? 0)
  if (d !== p) throw new OmaiError('shape', `randomSurvivalForest: expected ${p} features, got ${d}`)
  return { m, data: Float64Array.from(toFlat(t)) }
}

function fitted(prep: Prepared, state: SurvivalForestState): FittedSurvivalForest {
  const { n, p } = prep
  const curve = (x: TensorLike, times: ArrayLike<number>, transform: (h: number) => number): Tensor => {
    const { m, data } = rowsOf(x, p)
    const out = new Float64Array(m * times.length)
    for (let i = 0; i < m; i++) {
      const row = data.subarray(i * p, (i + 1) * p)
      for (const tree of state.trees) {
        const leaf = leafOf(tree, row)
        for (let j = 0; j < times.length; j++)
          out[i * times.length + j] =
            (out[i * times.length + j] ?? 0) +
            stepAt(tree.leafTime[leaf] as number[], tree.leafHazard[leaf] as number[], times[j] as number)
      }
      for (let j = 0; j < times.length; j++)
        out[i * times.length + j] = transform((out[i * times.length + j] ?? 0) / state.trees.length)
    }
    return fromStorage(out, [m, times.length], 'float64')
  }
  const oobMortalityOf = (column?: { readonly feature: number; readonly key: Key }): Float64Array => {
    const sum = new Float64Array(n)
    const count = new Float64Array(n)
    const row = new Float64Array(p)
    for (const [b, tree] of state.trees.entries()) {
      const out: number[] = []
      for (let i = 0; i < n; i++) if ((state.inBag[b]?.[i] ?? 0) === 0) out.push(i)
      const shuffled =
        column === undefined
          ? out
          : Array.from(toFlat(permutation(foldIn(column.key, b), out.length)), (q) => out[q] as number)
      for (const [q, i] of out.entries()) {
        for (let j = 0; j < p; j++) row[j] = prep.x[i * p + j] as number
        if (column !== undefined) row[column.feature] = prep.x[(shuffled[q] as number) * p + column.feature] as number
        sum[i] = (sum[i] ?? 0) + (tree.leafMortality[leafOf(tree, row)] as number)
        count[i] = (count[i] ?? 0) + 1
      }
    }
    return Float64Array.from(sum, (v, i) => ((count[i] ?? 0) > 0 ? v / (count[i] as number) : Number.NaN))
  }
  const concordanceOf = (risk: Float64Array): number => {
    const keep = Array.from(risk, (v) => Number.isFinite(v))
    return concordanceIndex(
      Array.from(prep.time).filter((_, i) => keep[i]),
      Array.from(prep.event).filter((_, i) => keep[i]),
      Array.from(risk).filter((_, i) => keep[i]),
    ).concordance
  }
  return {
    trees: state.trees,
    inBag: state.inBag,
    eventTimes: Array.from(prep.eventTimes),
    cumulativeHazard: (x, times = prep.eventTimes) => curve(x, times, (h) => h),
    survival: (x, times = prep.eventTimes) => curve(x, times, (h) => Math.exp(-h)),
    mortality: (x) => {
      const { m, data } = rowsOf(x, p)
      const out = new Float64Array(m)
      for (let i = 0; i < m; i++) {
        const row = data.subarray(i * p, (i + 1) * p)
        for (const tree of state.trees) out[i] = (out[i] ?? 0) + (tree.leafMortality[leafOf(tree, row)] as number)
        out[i] = (out[i] ?? 0) / state.trees.length
      }
      return fromStorage(out, [m], 'float64')
    },
    oobMortality: () => fromStorage(oobMortalityOf(), [n], 'float64'),
    oobConcordance: () => concordanceOf(oobMortalityOf()),
    permutationImportance: (options = {}) => {
      const key = options.key ?? makeKey(0)
      const repeats = options.repeats ?? 1
      const reference = oobMortalityOf()
      const drop = new Float64Array(p)
      for (let f = 0; f < p; f++) {
        for (let r = 0; r < repeats; r++) {
          const permuted = oobMortalityOf({ feature: f, key: foldIn(key, f * repeats + r) })
          // Compare on the subjects both have, so that a subject left out of every tree does not move the difference.
          const keep = Array.from(permuted, (v, i) => Number.isFinite(v) && Number.isFinite(reference[i] ?? Number.NaN))
          const c = (risk: Float64Array): number =>
            concordanceIndex(
              Array.from(prep.time).filter((_, i) => keep[i]),
              Array.from(prep.event).filter((_, i) => keep[i]),
              Array.from(risk).filter((_, i) => keep[i]),
            ).concordance
          drop[f] = (drop[f] ?? 0) + (c(reference) - c(permuted)) / repeats
        }
      }
      return fromStorage(drop, [p], 'float64')
    },
  }
}

/**
 * A fitted forest again from plain data: the sample it was grown on and its trees with their bootstrap counts (`trees`
 * and `inBag` of a fitted forest, which survive a structured clone or JSON). Grow in a worker, send the two back and
 * query the forest where the figure is.
 *
 * @param data - The sample the forest was grown on.
 * @param state - `trees` and `inBag` of the fitted forest.
 * @returns The fitted forest, with every verb.
 * @throws OmaiError with code `value` for a state without trees or grown on another number of subjects.
 * @index function Rebuild a fitted random survival forest from its trees.
 * @example
 * ```ts
 * import { randomSurvivalForest, survivalForestFromState } from 'omai-engine/survival'
 * const data = { x: [[1], [2], [3], [4], [5], [6], [7], [8]], time: [8, 7, 6, 5, 4, 3, 2, 1] }
 * const grown = randomSurvivalForest({ trees: 5, minLeaf: 1 }).fit(data)
 * const { trees, inBag } = grown
 * survivalForestFromState(data, { trees, inBag }).survival([[1]], [0]).shape // => [1, 1]
 * ```
 */
export function survivalForestFromState(data: SurvivalForestData, state: SurvivalForestState): FittedSurvivalForest {
  const prep = prepare(data, 'survivalForestFromState')
  if (state.trees.length === 0 || state.inBag.some((counts) => counts.length !== prep.n))
    throw new OmaiError('value', `survivalForestFromState: needs trees grown on these ${prep.n} subjects`)
  return fitted(prep, state)
}

/** The learnt parameters of the forest as plain data: the sample it was grown on and its trees. */
export type SurvivalForestParams = {
  /** The covariates, row-major `[n, features]`. */
  readonly x: readonly number[]
  readonly features: number
  readonly time: readonly number[]
  readonly event: readonly number[]
  readonly trees: readonly SurvivalTree[]
  readonly inBag: readonly (readonly number[])[]
}

/** The answers of the forest's query, each at the training event times where it is a curve. */
export interface SurvivalForestAnswers {
  /** The mortality of each query `[queries]`, what `mortality` returns. */
  readonly mortality: Tensor
  /** The survival curve of each query `[queries, times]`, what `survival` returns. */
  readonly survival: Tensor
  /** The cumulative hazard of each query `[queries, times]`, what `cumulativeHazard` returns. */
  readonly cumulativeHazard: Tensor
}

/** A fitted forest as the estimator returns it: the forest's verbs, its parameters and the tape of its fit. */
export type SurvivalForestValue = DirectValue<SurvivalForestParams, FittedSurvivalForest & Verbs>

type Direct<FC, C> = SteppedEstimator<
  SurvivalForestHyper,
  SurvivalForestParams,
  FittedSurvivalForest & Verbs,
  SurvivalForestAnswers,
  SurvivalForestFitChannels,
  SurvivalForestPredictChannels,
  FC,
  C
>

/** The random survival forest estimator: `fit` grows the trees and returns the fitted forest. */
export interface SurvivalForestEstimator<FC = NoChannels, C = NoChannels>
  extends Omit<Direct<FC, C>, 'fit' | 'with' | 'withObservables' | 'method' | 'session'> {
  readonly hyper: SurvivalForestHyper
  /** The forest as an algorithm, for a traced or stepped run. */
  algorithm(data: SurvivalForestData): Algorithm<SurvivalForestState>
  /** The method of the fit on a dataset. */
  method(data: SurvivalForestData): ReturnType<Direct<FC, C>['method']>
  /** A session of the fit, one tree a step, with the forest so far at any reached step. */
  session(data: SurvivalForestData, options?: IterativeSessionOptions): ReturnType<Direct<FC, C>['session']>
  /** Grow the forest. */
  fit(
    data: SurvivalForestData,
    run?: ObservableFitOptions<SurvivalForestFitChannels, never>,
  ): ReturnType<Direct<FC, C>['fit']>
  /** The same estimator with these channels switched on and every other off. */
  withObservables<
    const U extends ChannelChoices<SurvivalForestFitChannels & StandardChannels> = NoChannels,
    const W extends ChannelChoices<SurvivalForestPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, SurvivalForestFitChannels & StandardChannels>
    readonly predict?: WrittenChoices<W, SurvivalForestPredictChannels & StandardChannels>
  }): SurvivalForestEstimator<U, W>
  with(changes: Readonly<Record<string, unknown>>): SurvivalForestEstimator<FC, C>
}

/** The forest of some parameters, with the sample they hold. */
function forestOf(params: SurvivalForestParams): { readonly prep: Prepared; readonly forest: FittedSurvivalForest } {
  const { x, features, time, event, trees, inBag } = params
  const covariates = fromStorage(Float64Array.from(x), [time.length, features], 'float64')
  const prep = prepare({ x: covariates, time: [...time], event: [...event] }, 'randomSurvivalForest')
  return { prep, forest: fitted(prep, { trees, inBag }) }
}

function forestChain(params: SurvivalForestParams): Chain<SurvivalForestAnswers, SurvivalForestPredictChannels> {
  const { prep, forest } = forestOf(params)
  const trees = params.trees
  return (x, step) => {
    const leaves = step('leaves', () => {
      const { m, data } = rowsOf(x, prep.p)
      const out = new Int32Array(m * trees.length)
      for (let i = 0; i < m; i++) {
        const row = data.subarray(i * prep.p, (i + 1) * prep.p)
        for (const [b, tree] of trees.entries()) out[i * trees.length + b] = leafOf(tree, row)
      }
      return fromStorage(out, [m, trees.length], 'int32') as Tensor<'int32'>
    })
    return {
      answers: {
        mortality: step('mortality', () => forest.mortality(x)),
        survival: step('survival', () => forest.survival(x)),
        cumulativeHazard: step('cumulativeHazard', () => forest.cumulativeHazard(x)),
      },
      channels: {
        'query/leaves': leaves,
        'query/members': step('members', () => {
          const reached = leaves()
          const values = Float64Array.from(
            toFlat(reached),
            (leaf, k) => (trees[k % trees.length] as SurvivalTree).leafMortality[leaf] as number,
          )
          return fromStorage(values, [...reached.shape], 'float64') as Tensor<'float64'>
        }),
      },
    }
  }
}

function forestEstimator(inner: Direct<NoChannels, NoChannels>): SurvivalForestEstimator {
  return {
    ...inner,
    hyper: inner.hyper,
    algorithm: (data: SurvivalForestData) => survivalForestAlgorithm(data, inner.hyper),
    method: (data: SurvivalForestData) => inner.method(data as unknown as LearnData),
    session: (data: SurvivalForestData, options?: IterativeSessionOptions) =>
      inner.session(data as unknown as LearnData, options),
    fit: (data: SurvivalForestData, run?: ObservableFitOptions<SurvivalForestFitChannels, never>) =>
      inner.fit(data as unknown as LearnData, run),
    withObservables: (choices: object) =>
      forestEstimator(inner.withObservables(choices as never) as unknown as Direct<NoChannels, NoChannels>),
    with: (changes: Readonly<Record<string, unknown>>) =>
      forestEstimator(inner.with(changes) as unknown as Direct<NoChannels, NoChannels>),
  } as unknown as SurvivalForestEstimator
}

/**
 * A random survival forest (Ishwaran et al. 2008, `randomForestSRC`, scikit-survival's `RandomSurvivalForest`): trees
 * grown on bootstrap samples, each split the best of a few random thresholds of a few random features by the log-rank (or
 * log-rank score) statistic, each leaf a Nelson-Aalen cumulative hazard; the forest averages the leaves. The fitted forest
 * gives cumulative hazard and survival curves, the mortality risk score, the out-of-bag mortality and concordance, and the
 * permutation importance of the features.
 *
 * @param hyper - `trees` (100), `mtry` (square root of the features), `minLeaf` (3), `nsplit` (10), `maxDepth` and `splitRule`.
 * @returns The estimator.
 * @throws OmaiError with code `value` for a non-positive number of trees or leaf size.
 * @index estimator Random survival forest with log-rank splits, out-of-bag scores and permutation importance.
 * @example
 * ```ts
 * import { randomSurvivalForest } from 'omai-engine/survival'
 * const x = [[1], [2], [3], [4], [5], [6], [7], [8]]
 * const forest = randomSurvivalForest({ trees: 5, minLeaf: 1 }).fit({ x, time: [8, 7, 6, 5, 4, 3, 2, 1] })
 * forest.survival([[1]], [0]).shape // => [1, 1]
 * ```
 */
export function randomSurvivalForest(hyper: Partial<SurvivalForestHyper> = {}): SurvivalForestEstimator {
  const defaults = survivalForestDefaults(hyper)
  const inner = steppedEstimator<
    SurvivalForestHyper,
    SurvivalForestParams,
    FittedSurvivalForest & Verbs,
    SurvivalForestAnswers,
    SurvivalForestFitChannels,
    SurvivalForestPredictChannels,
    SurvivalForestState
  >(
    {
      name: 'random-survival-forest',
      kind: 'other',
      defaults,
      update: (h, changes) => survivalForestDefaults({ ...h, ...changes }),
      channels: { fit: SURVIVAL_FOREST_FIT, predict: SURVIVAL_FOREST_PREDICT },
      fit: (given, h, options, report) => {
        const data = given as unknown as SurvivalForestData
        const prep = prepare(data, 'randomSurvivalForest')
        const { tracer, policy, parent } = options
        const { state } = runAlgorithm(timedSteps(survivalForestAlgorithm(data, h), report.span), {
          key: forestKey(options),
          ...(tracer === undefined ? {} : { tracer }),
          ...(policy === undefined ? {} : { policy }),
          ...(parent === undefined ? {} : { parent }),
          maxSteps: h.trees,
        })
        for (const [i, tree] of state.trees.entries()) {
          const at = report.at(i)
          at('forest/trees', () => i + 1)
          at('forest/leaves', () => leavesOf(tree))
        }
        return paramsOfForest(prep, state)
      },
      chain: (params) => forestChain(params),
      verbs: (params) => forestOf(params).forest,
    },
    {
      open: (given, h, options) => {
        const data = given as unknown as SurvivalForestData
        const prep = prepare(data, 'randomSurvivalForest')
        return {
          algorithm: survivalForestAlgorithm(data, h),
          params: (state) => paramsOfForest(prep, state),
          observe: (state) => {
            const last = state.trees.at(-1)
            return last === undefined ? {} : { 'forest/trees': state.trees.length, 'forest/leaves': leavesOf(last) }
          },
          key: forestKey(options),
          maxSteps: h.trees,
        }
      },
    },
    defaults,
  )
  return forestEstimator(inner)
}

// The key a forest is grown under when a fit is given none.
const forestKey = (options: FitOptions): Key => options.key ?? makeKey(0)

const leavesOf = (tree: SurvivalTree): number => tree.feature.filter((f) => f < 0).length

const paramsOfForest = (prep: Prepared, state: SurvivalForestState): SurvivalForestParams => ({
  x: Array.from(prep.x),
  features: prep.p,
  time: Array.from(prep.time),
  event: Array.from(prep.event),
  trees: state.trees,
  inBag: state.inBag,
})
