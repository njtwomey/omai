/**
 * Histogram gradient boosting (LightGBM's idea; scikit-learn's `HistGradientBoostingRegressor` and
 * `HistGradientBoostingClassifier`): the features are binned once into at most 255 bins, each tree is grown leaf-wise
 * (the open leaf with the largest gain next, up to a leaf limit) from per-bin sums of gradients and hessians instead of
 * sorted values, a node's histogram is its parent's minus its sibling's (the subtraction trick, so only the smaller
 * child is scanned), and missing values get a bin of their own and are sent to whichever side gains more. Splits and
 * leaf values are second-order, gain G_L^2 / (H_L + l2) + G_R^2 / (H_R + l2) - G^2 / (H + l2) and -G / (H + l2).
 * Categorical features are split on as they are, by ordering their categories' gradients over hessians, and monotonic
 * and interaction constraints bound the splits. The boosting loop, losses and logs are those of gradient boosting; only
 * the tree grower is different. The bin edges and the rule for missing values are scikit-learn's: predictions on a feature
 * with more than `maxBins` distinct values, or with missing values among the training rows, differ from earlier versions.
 */

import { maxOf, OmaiError, quantileOf } from '../base/index.ts'
import { checkOptions, optionTable } from '../estimator/options.ts'
import { fromView, type MatrixView } from '../estimator/validation.ts'
import { any, arange, div, isnan, mul, toFlat } from '../tensor/index.ts'
import {
  allowedFeatures,
  boundedValue,
  childBounds,
  type LeafBounds,
  monotoneValues,
  openGroups,
  UNBOUNDED,
} from '../trees/constraints.ts'
import { ALL_PRESENT } from '../trees/criteria.ts'
import type { FittedTree } from '../trees/tree.ts'
import {
  type BoostEnv,
  type BoostingSettings,
  boostingEstimator,
  CLASSIFICATION_LOSSES,
  type ClassificationLoss,
  type GradientBoostingClassifierEstimator,
  type GradientBoostingEstimator,
  REGRESSION_LOSSES,
  type RegressionLoss,
  type StageGrower,
  type StageTree,
} from './_boosting.ts'

/** The features cut into bins: per feature the thresholds between bins, and the bin of every training value. */
export interface Binning {
  /** `edges[j]` are the thresholds of feature j, ascending; bin b holds values in (edges[b - 1], edges[b]]. */
  readonly edges: readonly (readonly number[])[]
  /** `codes[i * d + j]` is the bin of row i on feature j; missing values are in the bin after the last (`bins[j]`). */
  readonly codes: Uint16Array
  /** The bins of each feature, missing excluded. */
  readonly bins: readonly number[]
  /** Per categorical feature the codes seen, ascending (bin b is the b-th code); `null` for a numeric feature. */
  readonly categories: readonly (readonly number[] | null)[]
}

/**
 * The quantile of a sorted column by numpy's `averaged_inverted_cdf` method (the one scikit-learn bins with). The order
 * of the arithmetic is numpy's: when a rank falls on a whole number, a rounding decides between a value and a mean.
 */
function invertedCdfQuantile(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length
  const virtual = n * q - 1
  const lo = Math.floor(virtual)
  const gamma = virtual - lo > 0 ? 1 : 0.5
  const a = sorted[Math.min(Math.max(lo, 0), n - 1)] ?? 0
  const b = sorted[Math.min(Math.max(lo + 1, 0), n - 1)] ?? 0
  // numpy's interpolation from the upper value, as it takes it for a weight of a half or more.
  return b - (b - a) * (1 - gamma)
}

/**
 * Bin the features as scikit-learn's `_BinMapper`: a feature with at most `maxBins` distinct values gets a bin per value
 * (thresholds at the midpoints), otherwise thresholds at `maxBins - 1` evenly spaced percentiles (numpy's `averaged_inverted_cdf`); a value belongs to the first bin whose threshold it does not exceed, and a missing value to a last,
 * extra bin. A categorical feature gets one bin per code, in ascending order of the codes. The edges of a feature with more
 * than `maxBins` distinct values follow scikit-learn's, rounding included, so predictions on such features differ from
 * those of earlier versions.
 *
 * @param m - The features, NaN for missing.
 * @param maxBins - The most bins per feature, missing excluded (default 255).
 * @param categorical - Indices of the features whose values are category codes (default none).
 * @returns The thresholds and the binned data.
 * @throws OmaiError with code `value` when a categorical feature has more than `maxBins` codes.
 * @example
 * ```ts
 * import { binFeatures } from 'omai-engine/ensembles'
 * import { matrixView } from 'omai-engine/estimator'
 * const b = binFeatures(matrixView([[1], [2], [4], [Number.NaN]], 'demo', { allowNaN: true }), 255)
 * b.edges[0] // => [1.5, 3]
 * Array.from(b.codes) // => [0, 1, 2, 3]
 * binFeatures(matrixView([[7], [3], [7]], 'demo'), 255, [0]).categories[0] // => [3, 7]
 * ```
 */
export function binFeatures(m: MatrixView, maxBins = 255, categorical: readonly number[] = []): Binning {
  const edges: number[][] = []
  const bins: number[] = []
  const categories: (number[] | null)[] = []
  for (let j = 0; j < m.d; j++) {
    const column = Float64Array.from({ length: m.n }, (_, i) => m.data[i * m.d + j] ?? 0)
      .filter((v) => !Number.isNaN(v))
      .sort()
    const distinct = column.filter((v, i) => i === 0 || v !== column[i - 1])
    let cuts: number[]
    if (categorical.includes(j)) {
      if (distinct.length > maxBins)
        throw new OmaiError(
          'value',
          `histogram boosting: categorical feature ${j} has ${distinct.length} categories, more than maxBins ${maxBins}`,
        )
      edges.push([])
      categories.push(Array.from(distinct))
      bins.push(distinct.length)
      continue
    }
    if (distinct.length <= maxBins) {
      cuts = Array.from({ length: Math.max(0, distinct.length - 1) }, (_, i) => {
        return ((distinct[i] ?? 0) + (distinct[i + 1] ?? 0)) / 2
      })
    } else {
      // numpy's linspace of percentiles: the step first, then the multiple of it.
      const levels = toFlat(div(mul(arange(1, maxBins), 100 / maxBins), 100))
      cuts = [...new Set(levels.map((q) => invertedCdfQuantile(column, q)))].sort((a, b) => a - b)
    }
    edges.push(cuts)
    categories.push(null)
    bins.push(cuts.length + 1)
  }
  const codes = new Uint16Array(m.n * m.d)
  for (let j = 0; j < m.d; j++) {
    const cuts = edges[j] as number[]
    const known = categories[j]
    const binOf = known === null || known === undefined ? undefined : new Map(known.map((c, b) => [c, b]))
    for (let i = 0; i < m.n; i++) {
      const v = m.data[i * m.d + j] ?? 0
      if (Number.isNaN(v)) {
        codes[i * m.d + j] = bins[j] ?? 0
        continue
      }
      if (binOf !== undefined) {
        codes[i * m.d + j] = binOf.get(v) ?? 0
        continue
      }
      let lo = 0
      let hi = cuts.length
      while (lo < hi) {
        const mid = (lo + hi) >> 1
        if ((cuts[mid] ?? 0) < v) lo = mid + 1
        else hi = mid
      }
      codes[i * m.d + j] = lo
    }
  }
  return { edges, codes, bins, categories }
}

/**
 * The fewest rows (scaled by the node's mean hessian) a category needs to take part in the ordering of a split, and the
 * weight added to its hessian when the categories are ordered (LightGBM's `cat_smooth`, scikit-learn's value).
 */
const CATEGORY_SUPPORT = 10

interface BestSplit {
  readonly feature: number
  /** Split after this bin: bins up to it go left (a categorical split lists its bins in `left`). */
  readonly bin: number
  /** The bins a categorical split sends left, the missing bin among them when missing values go left. */
  readonly left?: ReadonlySet<number>
  readonly missingLeft: boolean
  readonly gain: number
  /** Under monotonic constraints: the two children's values, within the node's bounds. */
  readonly valueLeft?: number
  readonly valueRight?: number
}

/** What a node is born with under the constraints. */
interface Born {
  /** The bounds of its value, and of every value below it. */
  readonly bounds: LeafBounds
  /** The interaction groups that hold every feature split on above it. */
  readonly open: readonly number[]
  /** Under monotonic constraints: the value its gains are measured from (0 at the root, as scikit-learn). */
  readonly base: number
}

/**
 * A node of a stage's tree. Its rows are `order[start, end)` of the stage's row order, which every split partitions in
 * place (stably: each side keeps the order the rows had). Its histogram is one flat array, per feature and bin the
 * sums of gradient, hessian and count side by side; it is handed back to the pool once the node's children have theirs.
 */
interface HNode {
  readonly id: number
  readonly depth: number
  readonly start: number
  readonly end: number
  hist: Float64Array | undefined
  readonly g: number
  readonly h: number
  readonly born: Born
  readonly best: BestSplit | undefined
  left: number
  right: number
  split: BestSplit | undefined
  /** Whether a row of the node had a missing value on the split's feature. */
  missingSeen: boolean
  leftCount: number
  rightCount: number
}

/** The histogram grower for boosting: leaf-wise trees from binned data. */
function histogramGrower({ m, w, y, loss, h, monotonic, groups }: BoostEnv): StageGrower {
  const d = m.d
  const binning = binFeatures(m, h.maxBins ?? 255, h.categorical)
  const { edges, codes, categories } = binning
  const missingBin = (j: number): number => binning.bins[j] ?? 0
  const lambda = h.l2
  const minLeaf = h.minSamplesLeaf
  const minHessian = h.minHessian ?? 1e-3
  const maxLeaves = h.maxLeafNodes ?? 31
  const refit = h.loss === 'absolute_error' || h.loss === 'quantile' || h.loss === 'huber'
  // The quantile of the residuals a pinball loss asks each leaf for. Unweighted, scikit-learn's histogram booster
  // interpolates it (numpy's percentile); its exact booster, and the loss's own rule here, take an observed value.
  const unweighted = Array.from(w).every((v) => v === w[0])
  const level = h.loss === 'absolute_error' ? 0.5 : h.loss === 'quantile' ? h.alpha : undefined
  // Whether any training row lacks a feature's value: such a feature is scanned from both ends, and may split the rows
  // that have it from the rows that lack it (scikit-learn's rule).
  const lacks = toFlat(any(isnan(fromView(m)), 0))
  // Feature j's bins (its values' bins and the missing bin) start at bin offset[j] of a histogram; each bin holds three
  // sums, so its gradient sum is at 3 (offset[j] + b), its hessian sum next and its count after that.
  const offset = new Int32Array(d + 1)
  for (let j = 0; j < d; j++) offset[j + 1] = (offset[j] ?? 0) + missingBin(j) + 1
  const width = 3 * (offset[d] ?? 0)
  // Histograms freed by split nodes, reused by later nodes and stages.
  const pool: Float64Array[] = []
  const take = (): Float64Array => pool.pop() ?? new Float64Array(width)
  const within = (g: number, hs: number, bounds: LeafBounds): number =>
    boundedValue(-g / (hs + lambda || 1e-12), bounds)
  const allFeatures = toFlat(arange(d))
  return ({ c, bag, residual, column }) => {
    const hess = loss.hessian?.(column, c)
    // scikit-learn keeps gradients and hessians in single precision.
    const grad = Float64Array.from(residual, (r, i) => Math.fround(-r * (w[i] ?? 0)))
    const hessian = Float64Array.from(w, (wi, i) => Math.fround(wi * (hess?.[i] ?? 1)))
    // The stage's rows; each split partitions its node's stretch of them.
    const order = Int32Array.from(bag)
    const scratch = new Int32Array(order.length)
    let refused = 0
    // The sums of a node's rows, row by row (so each bin adds its rows in their order).
    const build = (start: number, end: number): Float64Array => {
      const hist = take()
      hist.fill(0)
      for (let i = start; i < end; i++) {
        const r = order[i] ?? 0
        const gr = grad[r] ?? 0
        const hr = hessian[r] ?? 0
        for (let j = 0; j < d; j++) {
          const at = 3 * ((offset[j] ?? 0) + (codes[r * d + j] ?? 0))
          hist[at] = (hist[at] ?? 0) + gr
          hist[at + 1] = (hist[at + 1] ?? 0) + hr
          hist[at + 2] = (hist[at + 2] ?? 0) + 1
        }
      }
      return hist
    }
    const bestSplit = (
      hist: Float64Array,
      total: { g: number; h: number; n: number },
      born: Born,
    ): BestSplit | undefined => {
      let best: BestSplit | undefined
      const current = (total.g * total.g) / (total.h + lambda)
      // Score a cut and keep it when it is the best so far. Under monotonic constraints the children's values are brought
      // within the node's bounds first, a cut that orders them the wrong way is refused, and the gain is that of the
      // bounded values.
      const consider = (j: number, gl: number, hl: number, cut: Omit<BestSplit, 'feature' | 'gain'>): void => {
        const gr = total.g - gl
        const hr = total.h - hl
        let gain: number
        let values: Pick<BestSplit, 'valueLeft' | 'valueRight'> = {}
        if (monotonic === undefined) gain = (gl * gl) / (hl + lambda) + (gr * gr) / (hr + lambda) - current
        else {
          const valueLeft = within(gl, hl, born.bounds)
          const valueRight = within(gr, hr, born.bounds)
          if ((monotonic[j] ?? 0) * (valueLeft - valueRight) > 0) {
            refused++
            return
          }
          gain = born.base * total.g - valueLeft * gl - valueRight * gr
          values = { valueLeft, valueRight }
        }
        if (best === undefined ? gain > -1 : gain > best.gain) best = { feature: j, gain, ...cut, ...values }
      }
      // The leaf limits of a cut with the given left side: 'left' too small yet, 'right' too small from here on.
      const small = (nl: number, hl: number): 'left' | 'right' | undefined => {
        if (nl < minLeaf || hl < minHessian) return 'left'
        if (total.n - nl < minLeaf || total.h - hl < minHessian) return 'right'
        return undefined
      }
      // Categories ordered by their gradient over hessian, then cut as if that order were the feature's: from both ends,
      // each as far as the middle (Fisher 1958; scikit-learn's and LightGBM's categorical splits). A category with too
      // few rows takes no part and goes right; the missing values are a category like the others.
      const categoricalSplit = (j: number): void => {
        const base = 3 * (offset[j] ?? 0)
        const support = total.n / total.h
        const used: { readonly bin: number; readonly key: number }[] = []
        for (let b = 0; b < missingBin(j) + (lacks[j] ?? 0); b++) {
          const hs = hist[base + 3 * b + 1] ?? 0
          if (hs * support >= CATEGORY_SUPPORT)
            used.push({ bin: b, key: (hist[base + 3 * b] ?? 0) / (hs + CATEGORY_SUPPORT) })
        }
        if (used.length <= 1) return
        used.sort((a, b) => a.key - b.key)
        for (const direction of [1, -1]) {
          const middle = Math.floor((used.length + 1) / 2) - (direction === 1 ? 0 : 1)
          const taken: number[] = []
          let gl = 0
          let hl = 0
          let nl = 0
          for (let i = 0; i < middle; i++) {
            const { bin } = used[direction === 1 ? i : used.length - 1 - i] as (typeof used)[number]
            taken.push(bin)
            gl += hist[base + 3 * bin] ?? 0
            hl += hist[base + 3 * bin + 1] ?? 0
            nl += hist[base + 3 * bin + 2] ?? 0
            const limit = small(nl, hl)
            if (limit === 'left') continue
            if (limit === 'right') break
            const left = new Set(taken)
            consider(j, gl, hl, { bin: 0, left, missingLeft: left.has(missingBin(j)) })
          }
        }
      }
      for (const j of groups === undefined ? allFeatures : allowedFeatures(groups, born.open)) {
        if (categories[j] !== null) {
          categoricalSplit(j)
          continue
        }
        const base = 3 * (offset[j] ?? 0)
        const real = missingBin(j) // bins 0 .. real - 1 hold values
        const both = lacks[j] === 1
        let gl = 0
        let hl = 0
        let nl = 0
        // Missing values go right: scan the bins left to right.
        for (let b = 0; b < real - 1 + (both ? 1 : 0); b++) {
          const at = base + 3 * b
          gl += hist[at] ?? 0
          hl += hist[at + 1] ?? 0
          nl += hist[at + 2] ?? 0
          const limit = small(nl, hl)
          if (limit === 'left') continue
          if (limit === 'right') break
          consider(j, gl, hl, { bin: b, missingLeft: false })
        }
        if (!both) continue
        // Missing values go left: scan from the right.
        let gr = 0
        let hr = 0
        let nr = 0
        for (let b = real - 1; b >= 1; b--) {
          const at = base + 3 * b
          gr += hist[at] ?? 0
          hr += hist[at + 1] ?? 0
          nr += hist[at + 2] ?? 0
          if (nr < minLeaf || hr < minHessian) continue
          const hl2 = total.h - hr
          if (total.n - nr < minLeaf || hl2 < minHessian) break
          consider(j, total.g - gr, hl2, { bin: b - 1, missingLeft: true })
        }
      }
      return best !== undefined && best.gain > 0 ? best : undefined
    }
    const make = (id: number, depth: number, start: number, end: number, hist: Float64Array, born: Born): HNode => {
      let g = 0
      let hh = 0
      for (let i = start; i < end; i++) {
        const r = order[i] ?? 0
        g += grad[r] ?? 0
        hh += hessian[r] ?? 0
      }
      const best = depth >= h.maxDepth ? undefined : bestSplit(hist, { g, h: hh, n: end - start }, born)
      return {
        id,
        depth,
        start,
        end,
        hist,
        g,
        h: hh,
        born,
        best,
        left: -1,
        right: -1,
        split: undefined,
        missingSeen: false,
        leftCount: 0,
        rightCount: 0,
      }
    }
    const root: Born = { bounds: UNBOUNDED, open: groups === undefined ? [] : groups.map((_, g) => g), base: 0 }
    const nodes: HNode[] = [make(0, 0, 0, order.length, build(0, order.length), root)]
    const open: number[] = nodes[0]?.best === undefined ? [] : [0]
    let leaves = 1
    while (open.length > 0 && leaves < maxLeaves) {
      let pick = 0
      for (let i = 1; i < open.length; i++)
        if ((nodes[open[i] ?? 0]?.best?.gain ?? 0) > (nodes[open[pick] ?? 0]?.best?.gain ?? 0)) pick = i
      const id = open.splice(pick, 1)[0] ?? 0
      const node = nodes[id] as HNode
      const split = node.best as BestSplit
      const parentHist = node.hist as Float64Array
      const miss = missingBin(split.feature)
      // A stable partition of the node's rows: the left ones stay in front, the right ones follow in their order.
      let mid = node.start
      let nRight = 0
      for (let i = node.start; i < node.end; i++) {
        const r = order[i] ?? 0
        if (goesLeft(split, codes[r * d + split.feature] ?? 0, miss)) order[mid++] = r
        else scratch[nRight++] = r
      }
      order.set(scratch.subarray(0, nRight), mid)
      const leftCount = mid - node.start
      const rightCount = node.end - mid
      // The histogram subtraction trick: scan the smaller child, subtract it from the parent for the other.
      const smallLeft = leftCount <= rightCount
      const smallHist = smallLeft ? build(node.start, mid) : build(mid, node.end)
      const bigHist = take()
      for (let i = 0; i < width; i++) bigHist[i] = (parentHist[i] ?? 0) - (smallHist[i] ?? 0)
      // What the children are born with: their values and bounds, and the groups still open below this split.
      const { valueLeft = 0, valueRight = 0 } = split
      const sides = childBounds(node.born.bounds, monotonic?.[split.feature] ?? 0, valueLeft, valueRight)
      const below = groups === undefined ? node.born.open : openGroups(groups, node.born.open, split.feature)
      const leftBorn: Born = { bounds: sides.left, open: below, base: valueLeft }
      const rightBorn: Born = { bounds: sides.right, open: below, base: valueRight }
      const left = make(nodes.length, node.depth + 1, node.start, mid, smallLeft ? smallHist : bigHist, leftBorn)
      const right = make(nodes.length + 1, node.depth + 1, mid, node.end, smallLeft ? bigHist : smallHist, rightBorn)
      node.split = split
      node.missingSeen = (parentHist[3 * ((offset[split.feature] ?? 0) + miss) + 2] ?? 0) > 0
      node.left = left.id
      node.right = right.id
      node.leftCount = leftCount
      node.rightCount = rightCount
      node.hist = undefined
      pool.push(parentHist)
      nodes.push(left, right)
      leaves++
      for (const k of [left, right]) if (k.best !== undefined) open.push(k.id)
    }
    // The stage is grown: every histogram still held goes back to the pool for the next stage.
    for (const node of nodes)
      if (node.hist !== undefined) {
        pool.push(node.hist)
        node.hist = undefined
      }
    // Leaves of every training row, walking the bins.
    const leafOf = new Int32Array(m.n)
    for (let r = 0; r < m.n; r++) {
      let id = 0
      for (;;) {
        const node = nodes[id] as HNode
        if (node.split === undefined) break
        const b = codes[r * d + node.split.feature] ?? 0
        id = goesLeft(node.split, b, missingBin(node.split.feature)) ? node.left : node.right
      }
      leafOf[r] = id
    }
    // The leaf values: the Newton step of each leaf within its bounds, or, for a loss that is not smooth, the loss's own
    // estimate of the leaf, which monotonic constraints then bring back into order.
    const estimate = (node: HNode): number => {
      if (refit) {
        const inNode = bag.filter((r) => under(nodes, node.id, leafOf[r] ?? 0))
        if (inNode.length > 0) {
          if (level === undefined || !unweighted) return loss.leaf(inNode, residual, column, c)
          return quantileOf(
            Array.from(inNode, (r) => (y[r] ?? 0) - (column[r] ?? 0)),
            level,
          )
        }
      }
      return -node.g / (node.h + lambda || 1e-12)
    }
    const estimates = nodes.map((node) => (node.split === undefined || monotonic !== undefined ? estimate(node) : 0))
    const feature = nodes.map((n) => n.split?.feature ?? -2)
    const lefts = nodes.map((n) => n.left)
    const rights = nodes.map((n) => n.right)
    let bounded: number[] = estimates
    if (monotonic !== undefined)
      bounded = refit
        ? monotoneValues({ feature, left: lefts, right: rights }, estimates, monotonic)
        : nodes.map((node, k) => boundedValue(estimates[k] ?? 0, node.born.bounds))
    const clipped = nodes.filter((node, k) => node.split === undefined && bounded[k] !== estimates[k]).length
    // An internal node keeps its Newton value (bounded, under constraints), which no prediction reads.
    const value = nodes.map((node, k) => [
      node.split === undefined || monotonic !== undefined ? (bounded[k] ?? 0) : -node.g / (node.h + lambda || 1e-12),
    ])
    const tree: FittedTree = {
      task: 'regression',
      classes: [],
      nFeatures: d,
      feature,
      threshold: nodes.map((n) => {
        if (n.split === undefined || n.split.left !== undefined) return -2
        return edges[n.split.feature]?.[n.split.bin] ?? ALL_PRESENT
      }),
      left: lefts,
      right: rights,
      value,
      impurity: nodes.map(() => 0),
      nSamples: nodes.map((n) => n.end - n.start),
      weightedNSamples: nodes.map((n) => n.end - n.start),
      // With no missing value seen at a split, future ones follow the child with more samples.
      missingLeft: nodes.map((n) => {
        if (n.split === undefined) return false
        return n.missingSeen ? n.split.missingLeft : n.leftCount > n.rightCount
      }),
      categories: nodes.map((n) => {
        const known = n.split === undefined ? null : categories[n.split.feature]
        if (known === null || known === undefined) return []
        return known.filter((_, b) => n.split?.left?.has(b) === true)
      }),
    }
    return {
      tree,
      leaves: leafOf,
      bins: maxOf(binning.bins),
      ...(monotonic === undefined ? {} : { refused, clipped }),
    } satisfies StageTree
  }
}

/** Whether a row in bin `b` of the split's feature goes left (`missing` is that feature's bin of missing values). */
function goesLeft(split: BestSplit, b: number, missing: number): boolean {
  if (split.left !== undefined) return split.left.has(b)
  return b === missing ? split.missingLeft : b <= split.bin
}

/** Whether leaf `leaf` is node `node` or lies under it. */
function under(nodes: readonly HNode[], node: number, leaf: number): boolean {
  if (node === leaf) return true
  const { left, right } = nodes[node] as HNode
  return left >= 0 && (under(nodes, left, leaf) || under(nodes, right, leaf))
}

/**
 * Hyperparameters of the histogram boosters: those of gradient boosting without the exact grower's knobs (no row
 * subsample, no features per split, no minimum split size or decrease, and the leaf values are the loss's: Newton's for
 * a smooth loss, the loss's own estimate otherwise), with the bins and the smallest hessian of a leaf. `alpha` (default
 * 0.5) is the regressor's.
 */
export type HistGradientBoostingHyper = Omit<
  BoostingSettings,
  'minSamplesSplit' | 'minImpurityDecrease' | 'subsample' | 'maxFeatures' | 'leaves' | 'sigma' | 'alpha'
> & { readonly alpha?: number }

/** A histogram booster. */
export type HistGradientBoostingEstimator = GradientBoostingEstimator<HistGradientBoostingHyper>
/** A histogram-boosting classifier: its queries answer `proba` as well. */
export type HistGradientBoostingClassifierEstimator = GradientBoostingClassifierEstimator<HistGradientBoostingHyper>

// The one normaliser of the histogram boosters: what the factory and `with` both apply.
const histDefaults =
  (regression: boolean, loss: RegressionLoss | ClassificationLoss) =>
  (hyper: Partial<HistGradientBoostingHyper>): HistGradientBoostingHyper => ({
    nEstimators: hyper.nEstimators ?? 100,
    learningRate: hyper.learningRate ?? 0.1,
    maxDepth: hyper.maxDepth ?? 1000,
    minSamplesLeaf: hyper.minSamplesLeaf ?? 20,
    maxLeafNodes: hyper.maxLeafNodes ?? 31,
    loss: hyper.loss ?? loss,
    ...(regression ? { alpha: hyper.alpha ?? 0.5 } : {}),
    l2: hyper.l2 ?? 0,
    validationFraction: hyper.validationFraction ?? 0,
    ...(hyper.nIterNoChange === undefined ? {} : { nIterNoChange: hyper.nIterNoChange }),
    tol: hyper.tol ?? 1e-7,
    maxBins: hyper.maxBins ?? 255,
    minHessian: hyper.minHessian ?? 1e-3,
    ...(hyper.monotonic === undefined ? {} : { monotonic: hyper.monotonic }),
    ...(hyper.interactions === undefined ? {} : { interactions: hyper.interactions }),
    categorical: hyper.categorical ?? [],
  })

// What a run of the histogram boosters reads: the exact grower's knobs at the values that leave them out.
const histSettings = (h: HistGradientBoostingHyper): BoostingSettings => ({
  ...h,
  minSamplesSplit: 2,
  minImpurityDecrease: 0,
  subsample: 1,
  maxFeatures: 'all',
  alpha: h.alpha ?? 0.5,
  // A loss that is not smooth has no Newton step: the grower takes the loss's own estimate of each leaf.
  leaves: ['absolute_error', 'quantile', 'huber'].includes(h.loss) ? 'friedman' : 'newton',
})

// One histogram booster: the option table derived from its defaults, and one normaliser for the factory and `with`.
function histBooster(
  name: string,
  regression: boolean,
  loss: RegressionLoss | ClassificationLoss,
  losses: readonly string[],
  hyper: Partial<HistGradientBoostingHyper>,
): HistGradientBoostingEstimator {
  const normalise = histDefaults(regression, loss)
  checkOptions(
    name,
    hyper,
    optionTable<Partial<HistGradientBoostingHyper>>(normalise({}), {
      loss: losses,
      nIterNoChange: 'number',
      monotonic: 'any',
      interactions: 'any',
    }),
  )
  return boostingEstimator({
    name,
    classifier: !regression,
    defaults: normalise(hyper),
    normalise,
    settings: histSettings,
    grower: histogramGrower,
  })
}

/**
 * Histogram gradient boosting for regression (sklearn.ensemble.HistGradientBoostingRegressor): features binned once,
 * leaf-wise trees from gradient histograms with the subtraction trick, missing values sent to the better side, losses
 * squared, absolute, quantile (`alpha`) and Poisson. A session adds one tree per step; the channels and probes are
 * those of {@link gradientBoostingRegressor} (`boost/trainLoss`, `eval/loss`, `boost/residuals`, `boost/stopped`, ...)
 * and `boost/bins`, the number of bins per feature.
 *
 * `monotonic`, `interactions` and `categorical` are as in {@link gradientBoostingRegressor} and as scikit-learn's
 * `monotonic_cst`, `interaction_cst` and `categorical_features`: a categorical split orders the categories by gradient
 * over hessian and cuts that order, categories with little weight go right, and a feature may have at most `maxBins`
 * codes. A pinball or absolute loss under monotonic constraints re-orders the leaf values it re-estimates, where
 * scikit-learn leaves them out of order.
 *
 * The bin edges follow scikit-learn's `_BinMapper`: a feature with more than `maxBins` distinct values is cut at `maxBins - 1`
 * percentiles by numpy's `averaged_inverted_cdf`, with numpy's own arithmetic, so predictions on such features differ from
 * those of earlier versions. Two other rules follow scikit-learn too: a feature that has missing values among the training
 * rows is scanned for a split with them on either side at every node (earlier versions did so only at nodes that held
 * missing values), and, with unweighted rows, an absolute or quantile loss sets each leaf to the interpolated percentile of
 * its residuals (earlier versions took an observed value).
 *
 * @param hyper - Iterations (default 100), learning rate (0.1), leaf limit (31), minimum leaf size (20), L2
 *   penalty, bins (255), loss, early stopping, and `monotonic`, `interactions` and `categorical`.
 * @returns The estimator.
 * @concept boosting
 * @index estimator Histogram gradient boosting for regression.
 * @example
 * ```ts
 * import { histGradientBoostingRegressor } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 60])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 1 : 3))
 * const fitted = histGradientBoostingRegressor({ nEstimators: 30, minSamplesLeaf: 5 }).fit({ x, y })
 * toFlat(fitted.predict([[0.2], [0.8]])).map(Math.round) // => [1, 3]
 * ```
 */
export function histGradientBoostingRegressor(
  hyper: Partial<HistGradientBoostingHyper & { readonly loss: RegressionLoss }> = {},
): HistGradientBoostingEstimator {
  return histBooster('hist-gradient-boosting-regressor', true, 'squared_error', REGRESSION_LOSSES, hyper)
}

/**
 * Histogram gradient boosting for classification (sklearn.ensemble.HistGradientBoostingClassifier): the logistic loss,
 * one tree per class per iteration for several classes.
 *
 * The bin edges and the rule for missing values are scikit-learn's, as in {@link histGradientBoostingRegressor}: predictions
 * on a feature with more than `maxBins` distinct values, or with missing values among the training rows, differ from those
 * of earlier versions.
 *
 * @param hyper - As {@link histGradientBoostingRegressor}.
 * @returns The estimator.
 * @concept boosting
 * @index estimator Histogram gradient boosting with leaf-wise growth.
 * @example
 * ```ts
 * import { histGradientBoostingClassifier } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 60 }, (_, i) => [i / 60])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 0 : 1))
 * toFlat(histGradientBoostingClassifier({ nEstimators: 20, minSamplesLeaf: 5 }).fit({ x, y }).predict([[0.1], [0.9]])) // => [0, 1]
 * ```
 */
export function histGradientBoostingClassifier(
  hyper: Partial<HistGradientBoostingHyper & { readonly loss: ClassificationLoss }> = {},
): HistGradientBoostingClassifierEstimator {
  return histBooster(
    'hist-gradient-boosting-classifier',
    false,
    'log_loss',
    CLASSIFICATION_LOSSES,
    hyper,
  ) as HistGradientBoostingClassifierEstimator
}
