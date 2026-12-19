/**
 * The second-order split search of XGBoost and LightGBM laid open: the gain of every threshold of one feature from the
 * gradients and Hessians of the loss (`newtonSplitScan`, scanning the sorted rows once), the per-bin sums of gradient,
 * Hessian and count that histogram boosting scans instead of rows (`gradientHistogram`, with the sibling's histogram as
 * the parent's minus the child's, `subtractHistogram`), and the best split of each feature from those sums, with
 * missing values sent to the side that gains more (`histogramSplits`). The gain of a split is
 * `1/2 [G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - G^2 / (H + lambda)] - gamma` and the best value of a leaf with sums
 * G and H is `-G / (H + lambda)`.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  argmax,
  argsort,
  bincount,
  cast,
  cumsum,
  div,
  equal,
  fromStorage,
  full,
  isnan,
  less,
  logicalOr,
  maskedSelect,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  slice,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import { lossSpec } from './_boosting.ts'
import type { Binning } from './histogram-boosting.ts'

const tensorOf = (x: TensorLike): Tensor => primalOf(promoteFloat(x)[0] as Value)

/** The penalties and limits of a second-order split. */
export interface NewtonOptions {
  /** The L2 penalty on leaf values, in the denominators (default 1). */
  readonly lambda?: number
  /** The price of a leaf, subtracted from a split's gain (default 0). */
  readonly gamma?: number
  /** The smallest Hessian sum a side may hold; a split with a lighter side has gain NaN (default 0). */
  readonly minChildWeight?: number
}

function checkNewton(o: NewtonOptions, who: string): { lambda: number; gamma: number; minChildWeight: number } {
  const { lambda = 1, gamma = 0, minChildWeight = 0 } = o
  if (!(lambda >= 0)) throw new OmaiError('value', `${who}: lambda must be at least 0, got ${lambda}`)
  if (!(minChildWeight >= 0))
    throw new OmaiError('value', `${who}: minChildWeight must be at least 0, got ${minChildWeight}`)
  if (!Number.isFinite(gamma)) throw new OmaiError('value', `${who}: gamma must be a number, got ${gamma}`)
  return { lambda, gamma, minChildWeight }
}

/**
 * The gain of splits whose left sides have sums `GL` and `HL` out of totals `G` and `H`, all at once:
 * `1/2 [GL^2 / (HL + lambda) + GR^2 / (HR + lambda) - G^2 / (H + lambda)] - gamma`, NaN where a side's Hessian sum is below
 * `minChildWeight`.
 */
function gainOf(
  GL: Tensor,
  HL: Tensor,
  G: number,
  H: number,
  o: { lambda: number; gamma: number; minChildWeight: number },
): Tensor {
  const GR = sub(G, GL)
  const HR = sub(H, HL)
  const split = add(div(square(GL), add(HL, o.lambda)), div(square(GR), add(HR, o.lambda)))
  const raw = sub(mul(sub(split, (G * G) / (H + o.lambda)), 0.5), o.gamma)
  const light = logicalOr(less(HL, o.minChildWeight), less(HR, o.minChildWeight))
  return primalOf(where(light, Number.NaN, raw))
}

/** The best entry of a gain vector that is not NaN, or undefined when every entry is. */
function bestOf(gain: Tensor): { readonly index: number; readonly gain: number } | undefined {
  if (gain.shape[0] === 0) return undefined
  const ranked = where(isnan(gain), Number.NEGATIVE_INFINITY, gain)
  const index = toFlat(argmax(ranked))[0] ?? 0
  const value = toFlat(gain)[index] ?? Number.NaN
  return Number.isNaN(value) ? undefined : { index, gain: value }
}

/** The sums of gradient and Hessian on one side of a split. */
export interface SideSums {
  readonly G: Tensor
  readonly H: Tensor
}

/** The sums of gradient and Hessian on the two sides of one split, as plain numbers. */
export interface SplitSums {
  readonly left: { readonly G: number; readonly H: number }
  readonly right: { readonly G: number; readonly H: number }
}

/**
 * The second-order gain of one split from the sums on its sides,
 * `1/2 [GL^2 / (HL + lambda) + GR^2 / (HR + lambda) - (GL + GR)^2 / (HL + HR + lambda)] - gamma`, as
 * {@link newtonSplitScan} computes it for every threshold at once. For a threshold that is not one of the scan's, sum the
 * rows on each side and call this.
 *
 * @param sums - `G` and `H` on the left and on the right.
 * @param options - `lambda` (default 1), `gamma` (default 0) and `minChildWeight` (default 0).
 * @returns The gain, NaN when a side's Hessian sum is below `minChildWeight`.
 * @throws OmaiError with code `value` for a negative `lambda` or `minChildWeight`.
 * @index function Second-order gain of one split from its side sums.
 * @example
 * ```ts
 * import { newtonGain } from 'omai-engine/ensembles'
 * newtonGain({ left: { G: -2, H: 2 }, right: { G: 2, H: 2 } }, { lambda: 0 }) // => 2
 * ```
 */
export function newtonGain(sums: SplitSums, options: NewtonOptions = {}): number {
  const o = checkNewton(options, 'newtonGain')
  const { left, right } = sums
  if (left.H < o.minChildWeight || right.H < o.minChildWeight) return Number.NaN
  const G = left.G + right.G
  const H = left.H + right.H
  const score = (g: number, h: number): number => (g * g) / (h + o.lambda)
  return 0.5 * (score(left.G, left.H) + score(right.G, right.H) - score(G, H)) - o.gamma
}

/**
 * The second-order value of a leaf, `-G / (H + lambda)`: the step that minimises the quadratic model of the loss over the
 * leaf's rows.
 *
 * @param G - The sum of the gradients in the leaf.
 * @param H - The sum of the Hessians.
 * @param lambda - The L2 penalty on leaf values (default 1).
 * @returns The leaf value, 0 when `H + lambda` is zero.
 * @index function Second-order leaf value from gradient and Hessian sums.
 * @example
 * ```ts
 * import { newtonLeaf } from 'omai-engine/ensembles'
 * newtonLeaf(-6, 2, 1) // => 2
 * ```
 */
export function newtonLeaf(G: number, H: number, lambda = 1): number {
  const d = H + lambda
  return d === 0 ? 0 : -G / d
}

/** The result of {@link newtonSplitScan}: one entry per threshold. */
export interface NewtonScan {
  /** The thresholds, midpoints between consecutive distinct values of the feature, ascending `[t]`. */
  readonly thresholds: Tensor
  /** The gain of each split `[t]`, NaN where a side's Hessian sum is below `minChildWeight`. */
  readonly gain: Tensor
  /** The sums over the rows going left (`x <= threshold`) and right. */
  readonly left: SideSums
  readonly right: SideSums
  /** The split of the largest gain (none when every gain is NaN or there is no threshold). */
  readonly best?: { readonly threshold: number; readonly gain: number }
}

/**
 * The second-order gain of every threshold of one feature, by a single pass over the rows sorted by the feature: the left
 * sums are running sums of the gradients and Hessians, the right sums the totals less those. Thresholds are the midpoints
 * between consecutive distinct values, as the exact split search of the tree growers uses.
 *
 * @param x - The feature, one value per row (no NaN).
 * @param g - The gradient of the loss at each row (for the squared loss, prediction minus target).
 * @param h - The Hessian of the loss at each row (1 for the squared loss).
 * @param options - `lambda` (default 1), `gamma` (default 0) and `minChildWeight` (default 0).
 * @returns The thresholds, their gains, the sums on each side, and the best split.
 * @throws OmaiError with code `shape` unless `x`, `g` and `h` are vectors of one length, and `value` for a NaN in `x` or a
 *   negative `lambda` or `minChildWeight`.
 * @reference T. Chen and C. Guestrin, XGBoost: a scalable tree boosting system, KDD (2016).
 * @index function Second-order gain of every threshold of one feature from gradients and Hessians.
 * @example
 * ```ts
 * import { newtonSplitScan } from 'omai-engine/ensembles'
 * import { toArray } from 'omai-engine/tensor'
 * const scan = newtonSplitScan([1, 2, 3, 4], [-1, -1, 1, 1], [1, 1, 1, 1], { lambda: 0 })
 * toArray(scan.thresholds) // => [1.5, 2.5, 3.5]
 * toArray(scan.gain).map((v) => Number(v.toFixed(4))) // => [0.6667, 2, 0.6667]
 * scan.best?.threshold // => 2.5
 * ```
 */
export function newtonSplitScan(x: TensorLike, g: TensorLike, h: TensorLike, options: NewtonOptions = {}): NewtonScan {
  const o = checkNewton(options, 'newtonSplitScan')
  const [xs, gs, hs] = [tensorOf(x), tensorOf(g), tensorOf(h)]
  const n = xs.shape[0] ?? 0
  if (xs.shape.length !== 1 || gs.shape.length !== 1 || hs.shape.length !== 1 || gs.shape[0] !== n || hs.shape[0] !== n)
    throw new OmaiError('shape', 'newtonSplitScan: x, g and h must be vectors of one length')
  if (toFlat(isnan(xs)).some((v) => v !== 0)) throw new OmaiError('value', 'newtonSplitScan: x has a NaN')
  const order = argsort(xs)
  const sorted = primalOf(take(xs, order))
  const GL = primalOf(cumsum(take(gs, order)))
  const HL = primalOf(cumsum(take(hs, order)))
  const G = toFlat(GL)[n - 1] ?? 0
  const H = toFlat(HL)[n - 1] ?? 0
  // A boundary sits after row k when the next value is larger: every row equal to x[k] is then on its left.
  const below = primalOf(slice(sorted, [0], [n - 1]))
  const above = primalOf(slice(sorted, [1], [n]))
  const boundary = less(below, above)
  const pick = (t: Value): Tensor => primalOf(maskedSelect(slice(t, [0], [n - 1]), boundary))
  const midpoint = div(add(below, above), 2)
  // Neighbouring doubles have a midpoint equal to the larger: then the lower one is the threshold.
  const thresholds = primalOf(maskedSelect(where(equal(midpoint, above), below, midpoint), boundary))
  const left = { G: pick(GL), H: pick(HL) }
  const right = { G: primalOf(sub(G, left.G)), H: primalOf(sub(H, left.H)) }
  const gain = n < 2 ? thresholds : gainOf(left.G, left.H, G, H, o)
  const found = bestOf(gain)
  return {
    thresholds,
    gain,
    left,
    right,
    ...(found === undefined
      ? {}
      : { best: { threshold: toFlat(thresholds)[found.index] ?? Number.NaN, gain: found.gain } }),
  }
}

/** Per feature, the sums of each bin of a {@link Binning}: the missing values' bin is the last. */
export interface GradientHistogram {
  /** The sum of the gradients of the rows in each bin, one `[bins]` tensor per feature. */
  readonly G: readonly Tensor[]
  /** The sum of the Hessians. */
  readonly H: readonly Tensor[]
  /** The number of rows. */
  readonly count: readonly Tensor[]
  /** The thresholds between the value bins of each feature (one fewer than the value bins), from the binning. */
  readonly edges: readonly (readonly number[])[]
}

/**
 * The per-bin sums of gradient, Hessian and row count that histogram boosting scans: for each feature one pass over the
 * rows adds each row's gradient and Hessian to its bin (the rows' bins come from {@link binFeatures}). The bins of a
 * feature are its value bins, in order, and a last bin for missing values. With `rows` only those rows count, which is
 * how a node's histogram is made.
 *
 * @param binning - The binned features, from `binFeatures`.
 * @param g - The gradient at each row `[n]`.
 * @param h - The Hessian at each row `[n]`.
 * @param options - `rows`: the rows to count (default all).
 * @returns The sums per feature and bin.
 * @throws OmaiError with code `shape` when `g` or `h` does not have one value per row of the binning, and `value` for a row
 *   outside it.
 * @index function Per-bin gradient, Hessian and count sums that histogram boosting scans.
 * @example
 * ```ts
 * import { binFeatures, gradientHistogram } from 'omai-engine/ensembles'
 * import { matrixView } from 'omai-engine/estimator'
 * import { toArray } from 'omai-engine/tensor'
 * const binning = binFeatures(matrixView([[1], [2], [2], [3], [Number.NaN]], 'demo', { allowNaN: true }))
 * const hist = gradientHistogram(binning, [1, 2, 3, 4, 5], [1, 1, 1, 1, 1])
 * toArray(hist.G[0] ?? []) // => [1, 5, 4, 5]
 * toArray(hist.count[0] ?? []) // => [1, 2, 1, 1]
 * ```
 */
export function gradientHistogram(
  binning: Binning,
  g: TensorLike,
  h: TensorLike,
  options: { readonly rows?: readonly number[] } = {},
): GradientHistogram {
  const d = binning.edges.length
  const n = d === 0 ? 0 : binning.codes.length / d
  const [gs, hs] = [tensorOf(g), tensorOf(h)]
  if (gs.shape.length !== 1 || hs.shape.length !== 1 || gs.shape[0] !== n || hs.shape[0] !== n)
    throw new OmaiError('shape', `gradientHistogram: g and h must have one value per row (${n})`)
  const codes = tensorOf(reshape(Float64Array.from(binning.codes), [n, d]))
  const chosen = options.rows
  if (chosen?.some((r) => !Number.isInteger(r) || r < 0 || r >= n))
    throw new OmaiError('value', `gradientHistogram: a row is outside 0..${n - 1}`)
  const rows = (t: Tensor): Value => (chosen === undefined ? t : take(t, chosen, 0))
  const [gr, hr] = [rows(gs), rows(hs)]
  const G: Tensor[] = []
  const H: Tensor[] = []
  const count: Tensor[] = []
  for (let j = 0; j < d; j++) {
    const bins = (binning.edges[j]?.length ?? 0) + 2
    const column = cast(rows(primalOf(take(codes, j, 1))), 'int32')
    G.push(primalOf(bincount(column, bins, gr)))
    H.push(primalOf(bincount(column, bins, hr)))
    count.push(primalOf(bincount(column, bins)))
  }
  return { G, H, count, edges: binning.edges }
}

/**
 * The histogram of a node's other child: the parent's minus this child's, bin by bin (LightGBM's subtraction trick, which
 * lets only the smaller child's rows be scanned).
 *
 * @param parent - The histogram of the node.
 * @param child - The histogram of one child, over the same binning.
 * @returns The histogram of the sibling.
 * @throws OmaiError with code `shape` when the two do not have the same features and bins.
 * @example
 * ```ts
 * import { binFeatures, gradientHistogram, subtractHistogram } from 'omai-engine/ensembles'
 * import { matrixView } from 'omai-engine/estimator'
 * import { toArray } from 'omai-engine/tensor'
 * const binning = binFeatures(matrixView([[1], [2], [3], [4]], 'demo'))
 * const all = gradientHistogram(binning, [1, 2, 3, 4], [1, 1, 1, 1])
 * const left = gradientHistogram(binning, [1, 2, 3, 4], [1, 1, 1, 1], { rows: [0, 1] })
 * toArray(subtractHistogram(all, left).G[0] ?? []) // => [0, 0, 3, 4, 0]
 * ```
 */
export function subtractHistogram(parent: GradientHistogram, child: GradientHistogram): GradientHistogram {
  if (parent.G.length !== child.G.length || parent.G.some((t, j) => t.shape[0] !== child.G[j]?.shape[0]))
    throw new OmaiError('shape', 'subtractHistogram: the histograms must have the same features and bins')
  const minus = (a: readonly Tensor[], b: readonly Tensor[]): Tensor[] => a.map((t, j) => primalOf(sub(t, b[j] ?? t)))
  return {
    G: minus(parent.G, child.G),
    H: minus(parent.H, child.H),
    count: minus(parent.count, child.count),
    edges: parent.edges,
  }
}

/** The options of {@link histogramSplits}. */
export interface HistogramSplitOptions extends NewtonOptions {
  /** The fewest rows a side may hold (default 1). */
  readonly minSamplesLeaf?: number
}

/** The best split of one feature of a histogram. */
export interface HistogramSplit {
  readonly feature: number
  /** Rows in bins up to this one go left. */
  readonly bin: number
  /** The edge after the bin: `x <= threshold` goes left. */
  readonly threshold: number
  readonly gain: number
  /** Whether the rows with a missing value go left (the side that gains more). */
  readonly missingLeft: boolean
  /** The gain after each value bin but the last, `[bins - 1]` (the better direction of the missing values; NaN where invalid). */
  readonly gains: Tensor
}

/**
 * The best split of each feature of a histogram, scanning bins instead of rows: for each boundary between value bins the
 * left sums are running sums of the bins, and the rows with a missing value are tried on each side, the better kept.
 * Features with no valid split (one bin, or every boundary leaving a side too light or too small) are left out. The
 * gain is the second-order gain of {@link newtonSplitScan}; with a bin for every distinct value it equals that scan's.
 *
 * @param hist - The histogram, from {@link gradientHistogram}.
 * @param options - `lambda` (default 1), `gamma` (default 0), `minChildWeight` (default 0) and `minSamplesLeaf` (default 1).
 * @returns One split per feature that has one, in feature order.
 * @index function Best second-order split of each feature from its gradient histogram.
 * @example
 * ```ts
 * import { binFeatures, gradientHistogram, histogramSplits } from 'omai-engine/ensembles'
 * import { matrixView } from 'omai-engine/estimator'
 * const x = [[1], [2], [3], [4]]
 * const hist = gradientHistogram(binFeatures(matrixView(x, 'demo')), [-1, -1, 1, 1], [1, 1, 1, 1])
 * const best = histogramSplits(hist, { lambda: 0 })[0]
 * best?.threshold // => 2.5
 * best?.gain // => 2
 * ```
 */
export function histogramSplits(hist: GradientHistogram, options: HistogramSplitOptions = {}): HistogramSplit[] {
  const o = checkNewton(options, 'histogramSplits')
  const minLeaf = options.minSamplesLeaf ?? 1
  const out: HistogramSplit[] = []
  hist.G.forEach((Gj, feature) => {
    const bins = Gj.shape[0] ?? 0
    // The value bins are all but the last; a boundary after bin b puts bins 0..b on the left.
    const values = bins - 1
    if (values < 2) return
    const part = (t: Tensor | undefined): Tensor => primalOf(slice(t ?? Gj, [0], [values]))
    const last = (t: Tensor | undefined): number => toFlat(t ?? Gj)[values] ?? 0
    const [Gv, Hv, Cv] = [part(Gj), part(hist.H[feature]), part(hist.count[feature])]
    const [Gm, Hm, Cm] = [last(Gj), last(hist.H[feature]), last(hist.count[feature])]
    const total = (v: Tensor, m: number): number => (toFlat(sum(v))[0] ?? 0) + m
    const [G, H, C] = [total(Gv, Gm), total(Hv, Hm), total(Cv, Cm)]
    const cut = (t: Tensor): Tensor => primalOf(slice(cumsum(t), [0], [values - 1]))
    const [GL, HL, CL] = [cut(Gv), cut(Hv), cut(Cv)]
    // Missing values to the right (they are in the totals but not in the running sums), or to the left.
    const side = (extraG: number, extraH: number, extraC: number): Tensor => {
      const gain = gainOf(primalOf(add(GL, extraG)), primalOf(add(HL, extraH)), G, H, o)
      const rows = primalOf(add(CL, extraC))
      const small = logicalOr(less(rows, minLeaf), less(sub(C, rows), minLeaf))
      return primalOf(where(small, Number.NaN, gain))
    }
    const right = side(0, 0, 0)
    const hasMissing = Cm > 0
    const left = hasMissing ? side(Gm, Hm, Cm) : right
    const gains = primalOf(where(isnan(right), left, where(isnan(left), right, where(less(right, left), left, right))))
    const found = bestOf(gains)
    if (found === undefined) return
    const missingLeft =
      hasMissing && (toFlat(left)[found.index] ?? Number.NaN) > (toFlat(right)[found.index] ?? Number.NaN)
    out.push({
      feature,
      bin: found.index,
      threshold: hist.edges[feature]?.[found.index] ?? Number.NaN,
      gain: found.gain,
      missingLeft,
      gains,
    })
  })
  return out
}

/** The losses with a Hessian: the squared, Poisson, logistic (binary or multiclass) and exponential losses. */
export type SecondOrderLoss = 'squared_error' | 'poisson' | 'log_loss' | 'exponential'

/**
 * The gradient and Hessian of a boosting loss at some raw predictions, row by row: what the second-order split search
 * and the Newton leaves of gradient boosting read, so a note needs no automatic differentiation for them. The losses are
 * those of the gradient-boosting estimators, with their conventions: `squared_error` is `(y - f)^2 / 2` (gradient
 * `f - y`, Hessian 1), `poisson` is `exp(f) - y f`, `log_loss` the cross-entropy of the logistic (binary: one raw
 * value, the log odds) or softmax (several classes: one raw value per class) probabilities, and `exponential` is
 * `exp(-s f)` for the sign `s = 2 y - 1`. The gradient and Hessian are multiplied by the row's weight, as the tree
 * growers do.
 *
 * @param loss - The loss.
 * @param y - The targets (class codes `0 .. classes - 1` for the classification losses).
 * @param raw - The raw predictions: `[n]`, or `[n, classes]` for a multiclass `log_loss`.
 * @param options - `sampleWeight` (default 1), `classes` (default 2, classification losses only), and `output`, the class
 *   whose gradient and Hessian to give for a multiclass loss (default 0).
 * @returns The gradient `g` and the Hessian `h`, each `[n]`.
 * @throws OmaiError with code `value` for a loss without a Hessian (absolute, quantile, Huber), an `output` outside the raw
 *   predictions or a class code out of range, and `shape` when `raw` does not have the length the loss needs.
 * @index function Per-row gradient and Hessian of a boosting loss at raw predictions.
 * @example
 * ```ts
 * import { lossDerivatives } from 'omai-engine/ensembles'
 * import { toArray } from 'omai-engine/tensor'
 * const { g, h } = lossDerivatives('log_loss', [0, 1], [0, 0])
 * toArray(g) // => [0.5, -0.5]
 * toArray(h) // => [0.25, 0.25]
 * ```
 */
export function lossDerivatives(
  loss: SecondOrderLoss,
  y: TensorLike,
  raw: TensorLike,
  options: { readonly sampleWeight?: TensorLike; readonly classes?: number; readonly output?: number } = {},
): { readonly g: Tensor; readonly h: Tensor } {
  if (!['squared_error', 'poisson', 'log_loss', 'exponential'].includes(loss))
    throw new OmaiError('value', `lossDerivatives: the ${loss} loss has no Hessian`)
  const classification = loss === 'log_loss' || loss === 'exponential'
  const classes = classification ? (options.classes ?? 2) : 0
  const k = classes > 2 ? classes : 1
  const ys = toFlat(tensorOf(y))
  const n = ys.length
  const f = Float64Array.from(toFlat(tensorOf(raw)))
  if (f.length !== n * k)
    throw new OmaiError('shape', `lossDerivatives: raw must have ${n * k} values, got ${f.length}`)
  if (classification && ys.some((v) => !Number.isInteger(v) || v < 0 || v >= classes))
    throw new OmaiError('value', `lossDerivatives: class codes must be integers in 0..${classes - 1}`)
  const output = options.output ?? 0
  if (!Number.isInteger(output) || output < 0 || output >= k)
    throw new OmaiError('value', `lossDerivatives: output must be an integer in 0..${k - 1}`)
  const w = options.sampleWeight === undefined ? full([n], 1) : tensorOf(options.sampleWeight)
  if (w.shape.length !== 1 || w.shape[0] !== n)
    throw new OmaiError('shape', `lossDerivatives: sampleWeight must have ${n} values`)
  const spec = lossSpec({ loss, alpha: 0.9 }, ys, toFlat(w), classes)
  const hessian = spec.hessian
  if (hessian === undefined) throw new OmaiError('value', `lossDerivatives: the ${loss} loss has no Hessian`)
  const column = (values: Float64Array): Tensor => tensorOf(fromStorage(values, [n], 'float64'))
  return {
    // The spec gives the negative gradient.
    g: primalOf(mul(column(spec.gradient(f, output)), mul(w, -1))),
    h: primalOf(mul(column(hessian(f, output)), w)),
  }
}
