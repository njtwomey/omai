/**
 * Split criteria and split search for decision trees: impurities for classification (Gini, entropy in bits, the same
 * as log loss) and regression (squared error, Friedman's improvement, absolute error, Poisson deviance), node values,
 * and `searchSplits`, which scores every threshold between consecutive sorted values (scikit-learn's best splitter) or
 * one random threshold per feature (the extra-trees splitter), splits categorical features by the best subset of codes
 * and sends missing values (NaN) to whichever side does better, or, as CART does, scores each feature on the rows that have
 * it and places the rows that lack it by surrogate splits. The candidates evaluated are kept for explanation
 * (every one, the best few per feature, or none).
 */

import { maxOf } from '../base/index.ts'
import type { MatrixView } from '../estimator/validation.ts'
import type { SplitCandidate } from '../exposition/index.ts'
import { weightedPercentile } from '../metrics/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type LeafBounds, UNBOUNDED } from './constraints.ts'
import { surrogateSplits } from './surrogate.ts'
import type { Surrogate } from './tree.ts'

/** Impurity criteria for classification (entropy and log loss are the same, in bits as scikit-learn). */
export type ClassificationCriterion = 'gini' | 'entropy' | 'log_loss'
/** Impurity criteria for regression. */
export type RegressionCriterion = 'squared_error' | 'friedman_mse' | 'absolute_error' | 'poisson'
/** Any split criterion; `gain_ratio` is C4.5's: entropy impurity, splits ranked by information gain over split info. */
export type Criterion = ClassificationCriterion | RegressionCriterion | 'gain_ratio'

/**
 * The criteria a classification tree takes, as an option table lists them (the gain ratio is C4.5's).
 *
 * @example
 * ```ts
 * import { CLASSIFICATION_CRITERIA } from 'omai-engine/trees'
 * CLASSIFICATION_CRITERIA.includes('gini') // => true
 * ```
 */
export const CLASSIFICATION_CRITERIA: readonly (ClassificationCriterion | 'gain_ratio')[] = [
  'gini',
  'entropy',
  'log_loss',
  'gain_ratio',
]

/**
 * The criteria a regression tree takes, as an option table lists them.
 *
 * @example
 * ```ts
 * import { REGRESSION_CRITERIA } from 'omai-engine/trees'
 * REGRESSION_CRITERIA.includes('gini') // => false
 * ```
 */
export const REGRESSION_CRITERIA: readonly RegressionCriterion[] = [
  'squared_error',
  'friedman_mse',
  'absolute_error',
  'poisson',
]

/** Whether a criterion is a classification criterion. */
const CLASSIFICATION: ReadonlySet<string> = new Set(['gini', 'entropy', 'log_loss', 'gain_ratio'])

/**
 * Whether a criterion is for classification (otherwise regression).
 *
 * @param criterion - The criterion.
 * @returns `true` for Gini, entropy, log loss and gain ratio.
 * @example
 * ```ts
 * import { isClassificationCriterion } from 'omai-engine/trees'
 * isClassificationCriterion('gini') // => true
 * isClassificationCriterion('poisson') // => false
 * ```
 */
export function isClassificationCriterion(criterion: Criterion): criterion is ClassificationCriterion | 'gain_ratio' {
  return CLASSIFICATION.has(criterion)
}

/** What a split search needs: the data, the criterion and the leaf-size limits. */
export interface SplitProblem {
  /** Features, NaN for missing values. */
  readonly x: MatrixView
  /** Class codes (classification) or targets (regression). */
  readonly y: Float64Array
  readonly w: Float64Array
  /** Number of classes (0 for regression). */
  readonly k: number
  readonly criterion: Criterion
  readonly minSamplesLeaf: number
  /** The minimum weight of a leaf. */
  readonly minWeightLeaf: number
  /** The total training weight (decreases are weighted by node weight / total). */
  readonly totalWeight: number
  /** Per feature: whether its values are category codes (default none). */
  readonly categorical?: readonly boolean[]
  /**
   * Per feature: 1 when the prediction may not fall as the feature rises, -1 when it may not rise, 0 when free (see
   * {@link monotonicOf}). A cut of a constrained feature is valid only when its children are ordered that way and both
   * lie within the node's bounds.
   */
  readonly monotonic?: readonly number[]
}

/** The best split found at a node, with the rows it sends each way. */
export interface ChosenSplit extends SplitCandidate {
  readonly leftRows: Int32Array
  readonly rightRows: Int32Array
  /** Where missing values go at this split. */
  readonly missingLeft: boolean
  /** With `missing: 'surrogate'`: the surrogate splits that place the rows missing the feature (see {@link surrogateSplits}). */
  readonly surrogates?: readonly Surrogate[]
  /** The sorted rows of each side, for the sides `SearchOptions.inherit` asked for. */
  readonly leftOrders?: NodeOrders
  readonly rightOrders?: NodeOrders
}

/**
 * What the splitter tells of the cuts it scores, for a caller that wants every one. The numbers are the splitter's own:
 * it calls `scored` from the place that ranks a cut, and not for a cut that the leaf limits refuse.
 */
export interface CutSink {
  /** The rows the next numeric cut is at: those holding the largest values that it sends left. */
  at(rows: ArrayLike<number>): void
  /**
   * A valid cut was scored: a split by the codes in `categories`, or else the numeric cut last placed by `at`. A cut is
   * scored twice when the node has missing values (on either side).
   */
  scored(feature: number, categories: readonly number[] | undefined, decrease: number, rank: number): void
}

/** The rows of `present` holding the largest value that is at most `bound`. */
function rowsAtLargest(present: ArrayLike<number>, value: (row: number) => number, bound: number): number[] {
  let largest = Number.NEGATIVE_INFINITY
  let rows: number[] = []
  for (let i = 0; i < present.length; i++) {
    const r = present[i] ?? 0
    const v = value(r)
    if (v > bound || v < largest) continue
    if (v > largest) {
      largest = v
      rows = []
    }
    rows.push(r)
  }
  return rows
}

/** A node's split search: the best split (if any valid one exists) and the candidates evaluated. */
export interface SplitSearch {
  readonly best?: ChosenSplit
  readonly candidates: readonly SplitCandidate[]
  /** With `monotonic` constraints: the cuts that would have been valid and were refused by them. */
  readonly refused?: number
}

const LOG2 = Math.log(2)
const FEATURE_THRESHOLD = 1e-7
/** The threshold of a split that sends every present value left and only missing values right. */
export const ALL_PRESENT: number = Number.MAX_VALUE

function classImpurity(counts: ArrayLike<number>, total: number, criterion: Criterion): number {
  if (total <= 0) return 0
  let s = 0
  if (criterion === 'gini') {
    for (let c = 0; c < counts.length; c++) s += ((counts[c] ?? 0) / total) ** 2
    return 1 - s
  }
  for (let c = 0; c < counts.length; c++) {
    const p = (counts[c] ?? 0) / total
    if (p > 0) s -= (p * Math.log(p)) / LOG2
  }
  return s
}

function weightedMedian(values: readonly number[], weights: readonly number[]): number {
  return weightedPercentile(values, weights, 50, true)
}

/** Running sufficient statistics of a set of rows. */
class Stats {
  readonly counts: Float64Array
  /** Whether to keep the sum of y log y (only the Poisson impurity reads it). */
  readonly poisson: boolean
  weight = 0
  n = 0
  sum = 0
  sum2 = 0
  sumYlogY = 0
  constructor(k: number, poisson: boolean) {
    this.counts = new Float64Array(Math.max(k, 0))
    this.poisson = poisson
  }
  add(problem: SplitProblem, r: number, sign: 1 | -1 = 1): void {
    const wi = (problem.w[r] ?? 0) * sign
    const v = problem.y[r] ?? 0
    this.weight += wi
    this.n += sign
    if (problem.k > 0) this.counts[v] = (this.counts[v] ?? 0) + wi
    else {
      this.sum += wi * v
      this.sum2 += wi * v * v
      if (this.poisson && v > 0) this.sumYlogY += wi * v * Math.log(v)
    }
  }
  merge(other: Stats, sign: 1 | -1 = 1): void {
    this.weight += sign * other.weight
    this.n += sign * other.n
    this.sum += sign * other.sum
    this.sum2 += sign * other.sum2
    this.sumYlogY += sign * other.sumYlogY
    for (let c = 0; c < this.counts.length; c++) this.counts[c] = (this.counts[c] ?? 0) + sign * (other.counts[c] ?? 0)
  }
  copy(): Stats {
    const s = new Stats(this.counts.length, this.poisson)
    s.merge(this)
    return s
  }
  /** Become the sum of two statistics with the same additions as `a.copy()` merged with `b`, without allocating. */
  setSum(a: Stats, b: Stats): void {
    this.weight = 0
    this.n = 0
    this.sum = 0
    this.sum2 = 0
    this.sumYlogY = 0
    this.counts.fill(0)
    this.merge(a)
    this.merge(b)
  }
  /** The impurity; `rows` is read only by the absolute error, which needs the rows themselves. */
  impurity(problem: SplitProblem, rows?: () => ArrayLike<number>): number {
    if (problem.k > 0) return classImpurity(this.counts, this.weight, problem.criterion)
    if (this.weight <= 0) return 0
    const mean = this.sum / this.weight
    if (problem.criterion === 'absolute_error') return absoluteImpurity(problem, rows?.() ?? [])
    if (problem.criterion === 'poisson') {
      if (mean <= 0) return Number.POSITIVE_INFINITY
      return Math.max((this.sumYlogY - this.sum * Math.log(mean)) / this.weight, 0)
    }
    return Math.max(this.sum2 / this.weight - mean * mean, 0)
  }
}

function absoluteImpurity(problem: SplitProblem, rows: ArrayLike<number>): number {
  const vs = Array.from(rows, (r) => problem.y[r] ?? 0)
  const ws = Array.from(rows, (r) => problem.w[r] ?? 0)
  const sw = ws.reduce((a, b) => a + b, 0)
  if (sw <= 0) return 0
  const med = weightedMedian(vs, ws)
  return vs.reduce((a, v, i) => a + (ws[i] ?? 0) * Math.abs(v - med), 0) / sw
}

function statsOf(problem: SplitProblem, rows: ArrayLike<number>): Stats {
  const s = new Stats(problem.k, problem.criterion === 'poisson')
  for (let i = 0; i < rows.length; i++) s.add(problem, rows[i] ?? 0)
  return s
}

/**
 * The impurity of a set of rows under a criterion: Gini or entropy (bits) of the weighted class proportions, the
 * weighted variance, the weighted mean absolute deviation from the weighted median, or the half Poisson deviance.
 *
 * @param problem - The data and criterion.
 * @param rows - The rows.
 * @returns The impurity.
 * @example
 * ```ts
 * import { impurityOf } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/estimator'
 * const p = { x: matrixView([[0], [1]], 'demo'), y: Float64Array.of(0, 1), w: Float64Array.of(1, 1), k: 2, criterion: 'gini' as const, minSamplesLeaf: 1, minWeightLeaf: 0, totalWeight: 2 }
 * impurityOf(p, [0, 1]) // => 0.5
 * ```
 */
export function impurityOf(problem: SplitProblem, rows: ArrayLike<number>): number {
  return statsOf(problem, rows).impurity(problem, () => rows)
}

/**
 * The value of a node: weighted class counts for classification, the weighted mean (the weighted median for absolute
 * error) for regression.
 *
 * @param problem - The data and criterion.
 * @param rows - The node's rows.
 * @returns The value.
 * @example
 * ```ts
 * import { nodeValue } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/estimator'
 * const p = { x: matrixView([[0], [1], [2]], 'demo'), y: Float64Array.of(1, 2, 6), w: Float64Array.of(1, 1, 1), k: 0, criterion: 'squared_error' as const, minSamplesLeaf: 1, minWeightLeaf: 0, totalWeight: 3 }
 * nodeValue(p, [0, 1, 2]) // => [3]
 * ```
 */
export function nodeValue(problem: SplitProblem, rows: ArrayLike<number>): number[] {
  const { y, w, k } = problem
  if (k > 0) {
    const counts = new Array<number>(k).fill(0)
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i] ?? 0
      counts[y[r] ?? 0] = (counts[y[r] ?? 0] ?? 0) + (w[r] ?? 0)
    }
    return counts
  }
  if (problem.criterion === 'absolute_error')
    return [
      weightedMedian(
        Array.from(rows, (r) => y[r] ?? 0),
        Array.from(rows, (r) => w[r] ?? 0),
      ),
    ]
  let sw = 0
  let s = 0
  for (let i = 0; i < rows.length; i++) {
    sw += w[rows[i] ?? 0] ?? 0
    s += (w[rows[i] ?? 0] ?? 0) * (y[rows[i] ?? 0] ?? 0)
  }
  return [sw > 0 ? s / sw : 0]
}

/** The value a monotonic constraint compares, from a set of rows' statistics (the rows are read for absolute error). */
function constrainedValue(problem: SplitProblem, stats: Stats, rows: () => ArrayLike<number>): number {
  if (problem.k > 0) return (stats.counts[0] ?? 0) / stats.weight
  if (problem.criterion !== 'absolute_error') return stats.sum / stats.weight
  const members = rows()
  return weightedMedian(
    Array.from(members, (r) => problem.y[r] ?? 0),
    Array.from(members, (r) => problem.w[r] ?? 0),
  )
}

/**
 * The value of a set of rows that monotonic constraints compare: the weighted mean (the weighted median for absolute
 * error) for regression, and for two classes the share of the **first** class, as scikit-learn does. A constraint on a
 * classifier is on the probability of the second class, so it applies to this value with its sign turned round.
 *
 * @param problem - The data and criterion.
 * @param rows - The rows.
 * @returns The value.
 * @example
 * ```ts
 * import { monotonicValue } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/estimator'
 * const p = { x: matrixView([[0], [1], [2], [3]], 'demo'), y: Float64Array.of(0, 1, 1, 1), w: Float64Array.of(1, 1, 1, 1), k: 2, criterion: 'gini' as const, minSamplesLeaf: 1, minWeightLeaf: 0, totalWeight: 4 }
 * monotonicValue(p, [0, 1, 2, 3]) // => 0.25
 * ```
 */
export function monotonicValue(problem: SplitProblem, rows: ArrayLike<number>): number {
  return constrainedValue(problem, statsOf(problem, rows), () => rows)
}

/**
 * Per feature, the rows of a node that have a value on it, by increasing value with ties in the rows' order: what the
 * best splitter needs of a feature at a node. A node's are those of its parent kept in order (see {@link SearchOptions}).
 */
export type NodeOrders = ReadonlyMap<number, Int32Array>

/** Options of {@link searchSplits}. */
export interface SearchOptions {
  /** 'best' sweeps every threshold; 'random' draws one threshold per feature (extra trees). */
  readonly splitter: 'best' | 'random'
  readonly key?: Key
  /**
   * Candidates kept per feature: every one ('all', the default here), the best few by impurity decrease (a number), or
   * none (0, the fastest).
   */
  readonly record?: number | 'all'
  /**
   * The sorted rows of this node handed down from its parent, which a feature that has one is not sorted again for
   * (the node's rows must be in increasing order, as a grown tree's are; they are ignored otherwise).
   */
  readonly orders?: NodeOrders
  /**
   * Whether to hand the sorted rows of the features searched down to a child of the split chosen, given the number of
   * rows the child has (default never): a child is given them by keeping each feature's order of the node, which costs
   * one pass over it, instead of sorting its own rows.
   */
  readonly inherit?: (rows: number) => boolean
  /**
   * What happens to rows with a missing value on a feature: `'direction'` (the default) tries them on each side of every
   * split and keeps the side that scores better, so each split learns a direction for them; `'surrogate'` is CART's rule:
   * a feature is scored on the rows that have it (the node's impurity and weight are theirs), and the rows that lack
   * the chosen feature are placed by its surrogate splits (see {@link surrogateSplits}), or by the larger side when no
   * surrogate has a value for them.
   */
  readonly missing?: 'direction' | 'surrogate'
  /** The most surrogate splits kept per node with `missing: 'surrogate'` (default 5). */
  readonly maxSurrogates?: number
  /** Told every valid cut and its score, for a caller that records the whole search. */
  readonly cuts?: CutSink
  /**
   * The bounds of the node's value under `monotonic` constraints, in the units of {@link monotonicValue} (default free).
   */
  readonly bounds?: LeafBounds
}

/**
 * Friedman's improvement in scikit-learn's proxy form (W_r S_l - W_l S_r)^2 / (W_l W_r) = W_l W_r (mean_l - mean_r)^2,
 * the score friedman_mse ranks splits by (computed without divisions first, so exact ties stay ties).
 */
function friedman(left: Stats, right: Stats): number {
  const diff = right.weight * left.sum - left.weight * right.sum
  return (diff * diff) / (left.weight * right.weight)
}

function splitInfo(left: Stats, right: Stats): number {
  const total = left.weight + right.weight
  let s = 0
  const pl = left.weight / total
  if (pl > 0) s -= (pl * Math.log(pl)) / LOG2
  const pr = right.weight / total
  if (pr > 0) s -= (pr * Math.log(pr)) / LOG2
  return s
}

/**
 * Per feature of a problem, sorted once: the rows with a value by increasing value (ties by row, the order a stable
 * sort of a node's ascending rows gives) and each row's rank in that order. A node then sorts its rows by their ranks,
 * integers with no comparator, and gets exactly the order a comparator sort of its own values would.
 */
interface FeatureOrder {
  readonly order: Int32Array
  readonly rank: Int32Array
}

/** What a problem's searches share: per feature, whether any value is missing and, once sorted, its order. */
interface ProblemIndex {
  readonly missing: Uint8Array
  readonly orders: (FeatureOrder | undefined)[]
  /** A scratch, all zero between uses: the side (1 left, 2 right) of each row while a node's orders are split. */
  readonly side: Uint8Array
}

/**
 * The index of every feature matrix searched, keyed by the matrix's storage, with its shape and a hash of its values:
 * problems over the same matrix (the stages of gradient boosting and of AdaBoost, whose members each read the matrix
 * into a view of their own) share one index while the shape and the values are unchanged.
 */
const BY_MATRIX = new WeakMap<
  Float64Array,
  { readonly n: number; readonly d: number; readonly hash: string; readonly index: ProblemIndex }
>()
const BY_PROBLEM = new WeakMap<SplitProblem, ProblemIndex>()

/**
 * A hash of the bits of a matrix's values, two 32-bit halves of FNV-1a over its words. Each step is a bijection of the
 * running hash, so a change to any one word always changes it; a change to several is missed with odds of 2^-64.
 */
function hashValues(data: Float64Array): string {
  const words = new Uint32Array(data.buffer, data.byteOffset, 2 * data.length)
  let a = 0x811c9dc5
  let b = 0x01000193
  for (let i = 0; i < words.length; i++) {
    const w = words[i] ?? 0
    a = Math.imul(a ^ w, 0x01000193) >>> 0
    b = Math.imul(b ^ w, 0x5bd1e995) >>> 0
  }
  return `${a}:${b}`
}

function indexOf(problem: SplitProblem): ProblemIndex {
  let index = BY_PROBLEM.get(problem)
  if (index !== undefined) return index
  const { x } = problem
  const hash = hashValues(x.data)
  const shared = BY_MATRIX.get(x.data)
  if (shared !== undefined && shared.n === x.n && shared.d === x.d && shared.hash === hash) index = shared.index
  else {
    const missing = new Uint8Array(x.d)
    for (let i = 0; i < x.n * x.d; i++) if (Number.isNaN(x.data[i] ?? 0)) missing[i % x.d] = 1
    index = { missing, orders: new Array<FeatureOrder | undefined>(x.d), side: new Uint8Array(x.n) }
    BY_MATRIX.set(x.data, { n: x.n, d: x.d, hash, index })
  }
  BY_PROBLEM.set(problem, index)
  return index
}

/** The comparator sort of rows by their values on feature j (stable, so ties keep the rows' order). */
function sortByValue(x: MatrixView, j: number, rows: ArrayLike<number>): Int32Array {
  return Int32Array.from(rows).sort((a, b) => (x.data[a * x.d + j] ?? 0) - (x.data[b * x.d + j] ?? 0))
}

/**
 * A node's rows with a value on feature j (`present`), by increasing value with ties in the rows' order: a comparator
 * sort of the node's own values, or, for rows in increasing order (as a grown tree's always are), the same order from
 * the feature's ranks, sorting integers with no comparator, and the feature's order itself at a node that holds every
 * row with a value (the root); or the order the node's parent kept, when it was handed down.
 */
function sortedPresent(
  problem: SplitProblem,
  index: ProblemIndex,
  j: number,
  present: ArrayLike<number>,
  inherited?: Int32Array,
): Int32Array {
  const { x } = problem
  for (let i = 1; i < present.length; i++)
    if ((present[i] ?? 0) <= (present[i - 1] ?? 0)) return sortByValue(x, j, present)
  // The order the parent kept: the node's present rows by value, ties in the rows' order, as the ranks would give it.
  if (inherited !== undefined && inherited.length === present.length) return inherited
  let feature = index.orders[j]
  if (feature === undefined) {
    // Sorting every row pays only when the node holds a fair share of them (the root does).
    if (present.length * 4 < x.n) return sortByValue(x, j, present)
    const withValue: number[] = []
    for (let r = 0; r < x.n; r++) if (!Number.isNaN(x.data[r * x.d + j] ?? 0)) withValue.push(r)
    const order = sortByValue(x, j, withValue)
    const rank = new Int32Array(x.n).fill(-1)
    for (let p = 0; p < order.length; p++) rank[order[p] ?? 0] = p
    feature = { order, rank }
    index.orders[j] = feature
  }
  if (present.length === feature.order.length) return feature.order
  const out = new Int32Array(present.length)
  for (let i = 0; i < present.length; i++) out[i] = feature.rank[present[i] ?? 0] ?? 0
  out.sort()
  for (let i = 0; i < out.length; i++) out[i] = feature.order[out[i] ?? 0] ?? 0
  return out
}

/**
 * The sorted rows of each feature at a node, kept in order for its two children: each child's rows with a value on the
 * feature, in the order they had (so by increasing value, ties in the rows' order), for the sides that are wanted.
 */
function splitOrders(
  index: ProblemIndex,
  sorted: ReadonlyMap<number, Int32Array>,
  leftRows: Int32Array,
  rightRows: Int32Array,
  wanted: (rows: number) => boolean,
): { readonly left?: NodeOrders; readonly right?: NodeOrders } {
  const wantLeft = wanted(leftRows.length)
  const wantRight = wanted(rightRows.length)
  if (!wantLeft && !wantRight) return {}
  const { side } = index
  for (let i = 0; i < leftRows.length; i++) side[leftRows[i] ?? 0] = 1
  for (let i = 0; i < rightRows.length; i++) side[rightRows[i] ?? 0] = 2
  const left = new Map<number, Int32Array>()
  const right = new Map<number, Int32Array>()
  for (const [j, rows] of sorted) {
    let nl = 0
    for (let i = 0; i < rows.length; i++) if (side[rows[i] ?? 0] === 1) nl++
    const l = new Int32Array(wantLeft ? nl : 0)
    const r = new Int32Array(wantRight ? rows.length - nl : 0)
    let a = 0
    let b = 0
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i] ?? 0
      if (side[row] === 1) {
        if (wantLeft) l[a++] = row
      } else if (wantRight) r[b++] = row
    }
    if (wantLeft) left.set(j, l)
    if (wantRight) right.set(j, r)
  }
  for (let i = 0; i < leftRows.length; i++) side[leftRows[i] ?? 0] = 0
  for (let i = 0; i < rightRows.length; i++) side[rightRows[i] ?? 0] = 0
  return { ...(wantLeft ? { left } : {}), ...(wantRight ? { right } : {}) }
}

/** Which side of a split also takes the rows with a missing value (for the absolute error's row lists). */
type MissingSide = 'none' | 'left' | 'right'

/**
 * The split search over one node: the node's totals, the best split so far (as numbers, so that a candidate object is
 * built only when it is kept or wins) and the candidates kept for the feature being searched.
 */
class NodeSearch {
  readonly problem: SplitProblem
  /** The node's impurity and weight: of all its rows, or, for a feature scored on the rows that have it, of those. */
  parent: number
  wNode: number
  readonly fullParent: number
  readonly fullWeight: number
  /** Only the absolute error reads the rows of each side. */
  readonly needRows: boolean
  /** Candidates kept per feature: -1 every one, otherwise at most this many (the best by decrease). */
  readonly limit: number
  /** A `record` that is neither 'all' nor a count (a fraction, a negative number): kept, then sorted and sliced. */
  readonly legacy: number | undefined
  readonly candidates: SplitCandidate[] = []
  readonly cuts: CutSink | undefined
  /** The bounds of the node's value, and how many cuts the monotonic constraints have refused. */
  readonly bounds: LeafBounds
  refused = 0
  /** The current feature's candidates kept so far (best first when limited). */
  kept: SplitCandidate[] = []
  /** The current feature's missing rows, their statistics and whether there are any. */
  missingRows: ArrayLike<number> = []
  miss: Stats
  hasMissing = false
  /** A scratch for a side plus the missing rows. */
  readonly plus: Stats
  hasBest = false
  bestScore = 0
  bestFeature = 0
  bestThreshold = 0
  bestCategories: readonly number[] | undefined = undefined
  bestMissingLeft: boolean | undefined = undefined
  bestLeft = 0
  bestRight = 0
  bestDecrease = 0

  constructor(
    problem: SplitProblem,
    all: Stats,
    parent: number,
    record: number | 'all' | undefined,
    cuts?: CutSink,
    bounds: LeafBounds = UNBOUNDED,
  ) {
    this.cuts = cuts
    this.bounds = bounds
    this.problem = problem
    this.parent = parent
    this.wNode = all.weight
    this.fullParent = parent
    this.fullWeight = all.weight
    this.needRows = problem.criterion === 'absolute_error'
    const poisson = problem.criterion === 'poisson'
    this.miss = new Stats(problem.k, poisson)
    this.plus = new Stats(problem.k, poisson)
    if (record === undefined || record === 'all') {
      this.limit = -1
      this.legacy = undefined
    } else if (Number.isInteger(record) && record >= 0) {
      this.limit = record
      this.legacy = undefined
    } else {
      this.limit = -1
      this.legacy = record
    }
  }

  /** Start a feature: its rows with a missing value. */
  startFeature(missing: ArrayLike<number>): void {
    this.parent = this.fullParent
    this.wNode = this.fullWeight
    this.missingRows = missing
    this.hasMissing = missing.length > 0
    this.miss = this.hasMissing ? statsOf(this.problem, missing) : this.miss
    this.kept = []
  }

  /**
   * Start a feature scored on the rows that have it alone (CART's rule for missing values): the rows' impurity and weight
   * are the node's for this feature, so a split's decrease is that of the present rows, scaled by their share of the node.
   */
  startPresent(present: ArrayLike<number>): void {
    this.missingRows = []
    this.hasMissing = false
    this.kept = []
    const stats = statsOf(this.problem, present)
    this.parent = stats.impurity(this.problem, () => present)
    this.wNode = stats.weight
  }

  /** End a feature: its kept candidates go to the record. */
  endFeature(): void {
    if (this.legacy !== undefined)
      this.candidates.push(...[...this.kept].sort((a, b) => b.decrease - a.decrease).slice(0, this.legacy))
    else if (this.limit !== 0) for (const v of this.kept) this.candidates.push(v)
  }

  /**
   * A split of the present rows, tried with the missing rows on each side in turn (right first) when there are any.
   * `leftRows` and `rightRows` are read only by the absolute error.
   */
  split(
    feature: number,
    threshold: number,
    categories: readonly number[] | undefined,
    left: Stats,
    right: Stats,
    leftRows?: () => ArrayLike<number>,
    rightRows?: () => ArrayLike<number>,
  ): void {
    if (!this.hasMissing) {
      this.consider(feature, threshold, categories, undefined, left, right, leftRows, rightRows, 'none')
      return
    }
    this.plus.setSum(right, this.miss)
    this.consider(feature, threshold, categories, false, left, this.plus, leftRows, rightRows, 'right')
    this.plus.setSum(left, this.miss)
    this.consider(feature, threshold, categories, true, this.plus, right, leftRows, rightRows, 'left')
  }

  /** Score a split; keep its candidate when the record wants it and remember it when it is the best so far. */
  consider(
    feature: number,
    threshold: number,
    categories: readonly number[] | undefined,
    missingLeft: boolean | undefined,
    left: Stats,
    right: Stats,
    leftRows: (() => ArrayLike<number>) | undefined,
    rightRows: (() => ArrayLike<number>) | undefined,
    withMissing: MissingSide,
  ): void {
    const { problem } = this
    if (left.n < problem.minSamplesLeaf || right.n < problem.minSamplesLeaf) return
    if (left.weight < problem.minWeightLeaf || right.weight < problem.minWeightLeaf) return
    if (left.weight <= 0 || right.weight <= 0) return
    if (problem.criterion === 'poisson' && (left.sum <= 1e-12 || right.sum <= 1e-12)) return
    const sign = problem.monotonic?.[feature] ?? 0
    if (sign !== 0) {
      // The rows of each side as the absolute error reads them: with the missing ones where they are sent.
      const side = (rows: (() => ArrayLike<number>) | undefined, takes: boolean): (() => ArrayLike<number>) => {
        const own = rows ?? (() => [])
        return takes ? () => [...Array.from(own()), ...Array.from(this.missingRows)] : own
      }
      const vl = constrainedValue(problem, left, side(leftRows, withMissing === 'left'))
      const vr = constrainedValue(problem, right, side(rightRows, withMissing === 'right'))
      const [lo, hi] = this.bounds
      // A classifier's value is the first class's share, and the constraint is on the second's: the order turns round.
      const order = problem.k > 0 ? -sign : sign
      if (vl < lo || vr < lo || vl > hi || vr > hi || (vl - vr) * order > 0) {
        this.refused++
        return
      }
    }
    let il: number
    let ir: number
    if (this.needRows) {
      const missing = this.missingRows
      const l = leftRows ?? (() => [])
      const r = rightRows ?? (() => [])
      il = left.impurity(problem, withMissing === 'left' ? () => [...Array.from(l()), ...Array.from(missing)] : l)
      ir = right.impurity(problem, withMissing === 'right' ? () => [...Array.from(r()), ...Array.from(missing)] : r)
    } else {
      il = left.impurity(problem)
      ir = right.impurity(problem)
    }
    const gain = this.parent - (left.weight / this.wNode) * il - (right.weight / this.wNode) * ir
    const decrease = (this.wNode / problem.totalWeight) * gain
    let score = decrease
    if (problem.criterion === 'friedman_mse') score = friedman(left, right)
    else if (problem.criterion === 'gain_ratio') {
      const info = splitInfo(left, right)
      if (!(info > 1e-12)) return
      score = gain / info
    }
    this.cuts?.scored(feature, categories, decrease, score)
    if (this.limit !== 0) this.keep(feature, threshold, categories, missingLeft, il, ir, decrease, score)
    if (!this.hasBest || score > this.bestScore) {
      this.hasBest = true
      this.bestScore = score
      this.bestFeature = feature
      this.bestThreshold = threshold
      this.bestCategories = categories
      this.bestMissingLeft = missingLeft
      this.bestLeft = il
      this.bestRight = ir
      this.bestDecrease = decrease
    }
  }

  /**
   * Keep a candidate: every one, or the best `limit` by decrease with ties in the order evaluated (what a stable sort
   * by decreasing decrease, then the first `limit`, gives).
   */
  keep(
    feature: number,
    threshold: number,
    categories: readonly number[] | undefined,
    missingLeft: boolean | undefined,
    il: number,
    ir: number,
    decrease: number,
    score: number,
  ): void {
    const kept = this.kept
    if (this.limit < 0) {
      kept.push(candidateOf(feature, threshold, categories, missingLeft, il, ir, decrease, score))
      return
    }
    // The first kept candidate this one beats (as the sort's comparator b.decrease - a.decrease sees it).
    let at = kept.length
    while (at > 0 && (kept[at - 1] as SplitCandidate).decrease - decrease < 0) at--
    if (at >= this.limit) return
    kept.splice(at, 0, candidateOf(feature, threshold, categories, missingLeft, il, ir, decrease, score))
    if (kept.length > this.limit) kept.pop()
  }

  /** The best split's candidate, if any split was valid. */
  best(): SplitCandidate | undefined {
    if (!this.hasBest) return undefined
    return candidateOf(
      this.bestFeature,
      this.bestThreshold,
      this.bestCategories,
      this.bestMissingLeft,
      this.bestLeft,
      this.bestRight,
      this.bestDecrease,
      this.bestScore,
    )
  }
}

/** A candidate, its fields in the order the record has always had them. */
function candidateOf(
  feature: number,
  threshold: number,
  categories: readonly number[] | undefined,
  missingLeft: boolean | undefined,
  impurityLeft: number,
  impurityRight: number,
  decrease: number,
  score: number,
): SplitCandidate {
  const base =
    categories === undefined
      ? missingLeft === undefined
        ? { feature, threshold }
        : { feature, threshold, missingLeft }
      : missingLeft === undefined
        ? { feature, threshold, categories }
        : { feature, threshold, categories, missingLeft }
  const candidate: SplitCandidate = { ...base, impurityLeft, impurityRight, decrease }
  return score === decrease ? candidate : { ...candidate, score }
}

/**
 * Search the splits of a node over some features: every midpoint between distinct sorted values (the best splitter,
 * scikit-learn's), or one uniform threshold per feature (the random splitter of extra trees); for a categorical
 * feature the best subset of its codes (categories ordered by their mean response, so that the optimal subset is a
 * prefix, or all subsets for few categories of a multiclass problem). Splits leaving fewer than `minSamplesLeaf` rows
 * or `minWeightLeaf` weight on a side are invalid. Rows with a missing value (NaN) are sent to the side that scores
 * better, and a split of the present values from the missing ones is also tried. Each valid candidate records the
 * children's impurities and the weighted impurity decrease (node weight / total weight times the decrease). Each
 * feature is sorted once per problem: a node orders its rows by their ranks in that order, or, when its parent handed
 * them down (`orders`, `inherit`), keeps the order its parent had.
 *
 * @param problem - The data, criterion and limits.
 * @param rows - The node's rows.
 * @param features - The features to search, in order (ties go to the first).
 * @param options - Splitter, key, how many candidates per feature to record, the sorted rows handed down from the node's
 *   parent (`orders`) or to its children (`inherit`), and how missing values are treated (`missing`, `maxSurrogates`).
 * @returns The best split and the candidates evaluated.
 * @example
 * ```ts
 * import { searchSplits } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/estimator'
 * const p = { x: matrixView([[0], [1], [2], [3]], 'demo'), y: Float64Array.of(0, 0, 1, 1), w: Float64Array.of(1, 1, 1, 1), k: 2, criterion: 'gini' as const, minSamplesLeaf: 1, minWeightLeaf: 0, totalWeight: 4 }
 * searchSplits(p, Int32Array.of(0, 1, 2, 3), [0], { splitter: 'best' }).best?.threshold // => 1.5
 * ```
 */
export function searchSplits(
  problem: SplitProblem,
  rows: Int32Array,
  features: readonly number[],
  options: SearchOptions,
): SplitSearch {
  const { x } = problem
  const surrogateMode = options.missing === 'surrogate'
  const index = indexOf(problem)
  const all = statsOf(problem, rows)
  const search = new NodeSearch(
    problem,
    all,
    all.impurity(problem, () => rows),
    options.record,
    options.cuts,
    options.bounds,
  )
  // The absolute error reads the rows of each side, for its impurity and for the medians a constraint compares.
  const { needRows } = search
  const poisson = problem.criterion === 'poisson'
  // The sorted rows of each feature searched, to be kept in order for the children.
  const handDown = options.inherit === undefined ? undefined : new Map<number, Int32Array>()
  for (const [fi, j] of features.entries()) {
    // A feature with no missing value anywhere has every row of the node present.
    let present: ArrayLike<number> = rows
    const missing: number[] = []
    if (index.missing[j] === 1) {
      const p: number[] = []
      for (const r of rows) (Number.isNaN(x.data[r * x.d + j] ?? 0) ? missing : p).push(r)
      present = p
    }
    if (surrogateMode && missing.length > 0) search.startPresent(present)
    else search.startFeature(missing)
    const value = (r: number): number => x.data[r * x.d + j] ?? 0
    if (present.length >= 2 && problem.categorical?.[j] === true) {
      searchCategorical(search, j, present, options, fi)
    } else if (present.length >= 2 && options.splitter === 'random') {
      let lo = Number.POSITIVE_INFINITY
      let hi = Number.NEGATIVE_INFINITY
      for (let i = 0; i < present.length; i++) {
        const v = value(present[i] ?? 0)
        lo = Math.min(lo, v)
        hi = Math.max(hi, v)
      }
      if (hi > lo + FEATURE_THRESHOLD) {
        const u = options.key === undefined ? 0.5 : (toFlat(uniform(foldIn(options.key, fi), []))[0] ?? 0.5)
        let threshold = lo + u * (hi - lo)
        if (threshold >= hi) threshold = lo
        const left = new Stats(problem.k, poisson)
        const right = new Stats(problem.k, poisson)
        const l: number[] = []
        const rr: number[] = []
        for (let i = 0; i < present.length; i++) {
          const r = present[i] ?? 0
          if (value(r) <= threshold) {
            left.add(problem, r)
            if (needRows) l.push(r)
          } else {
            right.add(problem, r)
            if (needRows) rr.push(r)
          }
        }
        options.cuts?.at(rowsAtLargest(present, value, threshold))
        search.split(
          j,
          threshold,
          undefined,
          left,
          right,
          () => l,
          () => rr,
        )
      }
    } else if (present.length >= 2) {
      const sorted = sortedPresent(problem, index, j, present, options.orders?.get(j))
      handDown?.set(j, sorted)
      const left = new Stats(problem.k, poisson)
      const right = statsOf(problem, sorted)
      let b = value(sorted[0] ?? 0)
      // Where the rows of the next cut start: they are those since the last one, equal up to the feature threshold.
      let start = 0
      for (let p = 1; p < sorted.length; p++) {
        const prev = sorted[p - 1] ?? 0
        left.add(problem, prev)
        right.add(problem, prev, -1)
        const a = b
        b = value(sorted[p] ?? 0)
        if (b <= a + FEATURE_THRESHOLD) continue
        let threshold = a / 2 + b / 2
        if (threshold === b || !Number.isFinite(threshold)) threshold = a
        if (options.cuts !== undefined) {
          options.cuts.at(sorted.subarray(start, p))
          start = p
        }
        if (needRows)
          search.split(
            j,
            threshold,
            undefined,
            left,
            right,
            () => sorted.subarray(0, p),
            () => sorted.subarray(p),
          )
        else search.split(j, threshold, undefined, left, right)
      }
    }
    // Every present value left, only the missing ones right.
    if (search.hasMissing && present.length > 0 && problem.categorical?.[j] !== true) {
      options.cuts?.at(rowsAtLargest(present, value, Number.POSITIVE_INFINITY))
      search.consider(
        j,
        ALL_PRESENT,
        undefined,
        false,
        statsOf(problem, present),
        search.miss,
        () => present,
        () => missing,
        'none',
      )
    }
    search.endFeature()
  }
  const { candidates } = search
  const refused = problem.monotonic === undefined ? {} : { refused: search.refused }
  const chosen = search.best()
  if (chosen === undefined) return { candidates, ...refused }
  let leftRows: Int32Array
  let rightRows: Int32Array
  let missingLeft: boolean
  let surrogates: readonly Surrogate[] | undefined
  if (surrogateMode) {
    const routed = routeBySurrogates(problem, rows, chosen, options.maxSurrogates ?? 5)
    ;({ leftRows, rightRows, missingLeft, surrogates } = routed)
  } else {
    ;({ leftRows, rightRows } = partitionRows(problem, rows, chosen, chosen.missingLeft === true))
    let noMissing = true
    if (index.missing[chosen.feature] === 1)
      for (let i = 0; i < rows.length; i++)
        if (Number.isNaN(x.data[(rows[i] ?? 0) * x.d + chosen.feature] ?? 0)) {
          noMissing = false
          break
        }
    // With no missing values seen, future ones follow the child with more samples (scikit-learn's rule).
    missingLeft = noMissing ? leftRows.length > rightRows.length : chosen.missingLeft === true
  }
  const kept =
    handDown === undefined || options.inherit === undefined || handDown.size === 0
      ? {}
      : splitOrders(index, handDown, leftRows, rightRows, options.inherit)
  return {
    best: {
      ...chosen,
      leftRows,
      rightRows,
      missingLeft,
      ...(surrogates === undefined ? {} : { surrogates }),
      ...(kept.left === undefined ? {} : { leftOrders: kept.left }),
      ...(kept.right === undefined ? {} : { rightOrders: kept.right }),
    },
    candidates,
    ...refused,
  }
}

/**
 * Send a node's rows left or right by its chosen split, CART's way: a row with a value on the split's feature goes by
 * the split, a row missing it goes by the first surrogate split whose feature it has, or else to the side that holds more
 * of the rows with the feature. The side with more of them (by weight, ties to the right) is the node's `missingLeft`.
 */
function routeBySurrogates(
  problem: SplitProblem,
  rows: Int32Array,
  split: { readonly feature: number; readonly threshold: number; readonly categories?: readonly number[] },
  maxSurrogates: number,
): {
  readonly leftRows: Int32Array
  readonly rightRows: Int32Array
  readonly missingLeft: boolean
  readonly surrogates: readonly Surrogate[]
} {
  const { x } = problem
  const surrogates = surrogateSplits(problem, rows, split, { maxSurrogates })
  const cats = split.categories ?? []
  const primary = (row: number): number => x.data[row * x.d + split.feature] ?? Number.NaN
  let [wl, wr] = [0, 0]
  for (const row of rows) {
    const v = primary(row)
    if (Number.isNaN(v)) continue
    const left = cats.length > 0 ? cats.includes(v) : v <= split.threshold
    if (left) wl += problem.w[row] ?? 0
    else wr += problem.w[row] ?? 0
  }
  const missingLeft = wl > wr
  const l = new Int32Array(rows.length)
  const r = new Int32Array(rows.length)
  let [nl, nr] = [0, 0]
  for (const row of rows) {
    const v = primary(row)
    let left: boolean
    if (!Number.isNaN(v)) left = cats.length > 0 ? cats.includes(v) : v <= split.threshold
    else {
      left = missingLeft
      for (const s of surrogates) {
        const u = x.data[row * x.d + s.feature] ?? Number.NaN
        if (Number.isNaN(u)) continue
        left = u <= s.threshold !== s.flip
        break
      }
    }
    if (left) l[nl++] = row
    else r[nr++] = row
  }
  return { leftRows: l.slice(0, nl), rightRows: r.slice(0, nr), missingLeft, surrogates }
}

/**
 * Send rows left or right by a split: a numeric split sends `x <= threshold` left, a categorical one the codes
 * listed in `categories`, and a missing value goes left when `missingLeft`.
 *
 * @param problem - The data.
 * @param rows - The rows to send.
 * @param split - The split's feature, threshold and categories.
 * @param missingLeft - Whether missing values go left.
 * @returns The rows each way.
 * @example
 * ```ts
 * import { partitionRows } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/estimator'
 * const p = { x: matrixView([[0], [1], [2]], 'demo'), y: Float64Array.of(0, 0, 1), w: Float64Array.of(1, 1, 1), k: 2, criterion: 'gini' as const, minSamplesLeaf: 1, minWeightLeaf: 0, totalWeight: 3 }
 * Array.from(partitionRows(p, Int32Array.of(0, 1, 2), { feature: 0, threshold: 1.5 }, false).leftRows) // => [0, 1]
 * ```
 */
export function partitionRows(
  problem: SplitProblem,
  rows: Int32Array,
  split: { readonly feature: number; readonly threshold: number; readonly categories?: readonly number[] },
  missingLeft: boolean,
): { readonly leftRows: Int32Array; readonly rightRows: Int32Array } {
  const { x } = problem
  const cats = split.categories ?? []
  const l = new Int32Array(rows.length)
  const r = new Int32Array(rows.length)
  let nl = 0
  let nr = 0
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i] ?? 0
    const v = x.data[row * x.d + split.feature] ?? 0
    const left = Number.isNaN(v) ? missingLeft : cats.length > 0 ? cats.includes(v) : v <= split.threshold
    if (left) l[nl++] = row
    else r[nr++] = row
  }
  return { leftRows: l.slice(0, nl), rightRows: r.slice(0, nr) }
}

/** Subsets of `0..m-1` that contain element 0 (so each partition is listed once), except the whole set. */
function subsetsOf(m: number): number[][] {
  const out: number[][] = []
  for (let mask = 0; mask < 2 ** (m - 1) - 1; mask++) {
    const s = [0]
    for (let b = 0; b < m - 1; b++) if (mask & (1 << b)) s.push(b + 1)
    out.push(s)
  }
  return out
}

function searchCategorical(
  search: NodeSearch,
  j: number,
  present: ArrayLike<number>,
  options: SearchOptions,
  fi: number,
): void {
  const { problem } = search
  const { x } = problem
  const byCode = new Map<number, number[]>()
  for (let i = 0; i < present.length; i++) {
    const r = present[i] ?? 0
    const c = x.data[r * x.d + j] ?? 0
    const list = byCode.get(c)
    if (list === undefined) byCode.set(c, [r])
    else list.push(r)
  }
  const codes = [...byCode.keys()].sort((a, b) => a - b)
  if (codes.length < 2) return
  const stats = codes.map((c) => statsOf(problem, byCode.get(c) ?? []))
  const rowsOf = (members: readonly number[]): number[] => members.flatMap((i) => byCode.get(codes[i] ?? 0) ?? [])
  const total = statsOf(problem, present)
  const emit = (leftIdx: readonly number[]): void => {
    const left = new Stats(problem.k, problem.criterion === 'poisson')
    for (const i of leftIdx) left.merge(stats[i] as Stats)
    const right = total.copy()
    right.merge(left, -1)
    const rightIdx = (): number[] => {
      const inLeft = new Set(leftIdx)
      return codes.map((_, i) => i).filter((i) => !inLeft.has(i))
    }
    search.split(
      j,
      -2,
      leftIdx.map((i) => codes[i] ?? 0).sort((a, b) => a - b),
      left,
      right,
      () => rowsOf(leftIdx),
      () => rowsOf(rightIdx()),
    )
  }
  if (options.splitter === 'random') {
    // A random non-trivial subset of the codes.
    const u = options.key === undefined ? [0.5] : Array.from(toFlat(uniform(foldIn(options.key, fi), [codes.length])))
    let left = codes.map((_, i) => i).filter((i) => (u[i] ?? 0.5) < 0.5)
    if (left.length === 0 || left.length === codes.length)
      left = [Math.min(codes.length - 1, Math.floor((u[0] ?? 0.5) * codes.length))]
    emit(left)
    return
  }
  if (problem.k > 2 && codes.length <= 10) {
    for (const s of subsetsOf(codes.length)) emit(s)
    return
  }
  // Order by the mean response (regression), the share of the last class (binary) or of the node's majority class.
  const majority = problem.k > 2 ? total.counts.indexOf(maxOf(total.counts)) : problem.k - 1
  const response = stats.map((s) =>
    problem.k > 0 ? (s.counts[majority] ?? 0) / (s.weight || 1) : s.sum / (s.weight || 1),
  )
  const order = codes.map((_, i) => i).sort((a, b) => (response[a] ?? 0) - (response[b] ?? 0))
  for (let p = 1; p < order.length; p++) emit(order.slice(0, p))
}
