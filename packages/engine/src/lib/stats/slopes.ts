/**
 * Line fits from medians of slopes: the Theil-Sen estimator, the median of the slopes of all pairs of points, with Sen's
 * confidence interval for the slope, and Siegel's repeated medians, which take for each point the median of its slopes
 * to the others and then the median of those, and tolerate up to half the points being outliers. Both follow
 * scipy.stats (`theilslopes`, `siegelslopes`).
 */

import { OmaiError } from '../base/index.ts'
import {
  asTensor,
  cast,
  div,
  greater,
  item,
  mul,
  notEqual,
  reshape,
  sliceAxis,
  sort,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import { normPpf } from './_util.ts'
import { median } from './quantiles.ts'

/** Round half to even, as numpy's `round`. */
function roundHalfEven(v: number): number {
  const f = Math.floor(v)
  const d = v - f
  return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 === 0 ? f : f + 1
}

/** The count of each distinct value. */
function repeats(values: ArrayLike<number>): number[] {
  const counts = new Map<number, number>()
  for (const v of Array.from(values)) counts.set(v, (counts.get(v) ?? 0) + 1)
  return [...counts.values()]
}

/** A pair of equal-length vectors as float tensors. */
function pair(name: string, x: TensorLike, y: TensorLike): { x: Value; y: Value; n: number } {
  const a = cast(reshape(asTensor(x), [-1]), 'float64')
  const b = cast(reshape(asTensor(y), [-1]), 'float64')
  const n = a.shape[0] ?? 0
  if (n !== b.shape[0]) throw new OmaiError('shape', `${name}: x and y must have the same length`)
  if (n < 2) throw new OmaiError('value', `${name}: needs at least 2 points`)
  return { x: a, y: b, n }
}

/** The median of the entries of `values` where `keep`, NaN when none. */
function maskedMedian(values: Value, keep: Value): number {
  const count = item(sum(cast(keep, 'float64')))
  if (count === 0) return Number.NaN
  return median(sliceAxis(sort(where(keep, values, Number.NaN)), 0, 0, count))
}

/** How the intercept of {@link theilslopes} is found. */
export type TheilIntercept = 'separate' | 'joint'

/** Options of {@link theilslopes}. */
export interface TheilslopesOptions {
  /** The confidence level of the slope's interval (default 0.95). */
  readonly alpha?: number
  /** `separate` (default): median(y) - slope median(x). `joint`: median(y - slope x). */
  readonly method?: TheilIntercept
}

/** The result of {@link theilslopes}. */
export interface Theilslopes {
  readonly slope: number
  readonly intercept: number
  /** The lower end of the slope's interval (Sen 1968). */
  readonly lowSlope: number
  /** The upper end of the slope's interval. */
  readonly highSlope: number
  /** The slopes of all pairs with different x, sorted. */
  readonly slopes: Tensor
}

/**
 * The Theil-Sen line (scipy.stats.theilslopes): the slope is the median of the slopes of all pairs of points with
 * different x, the intercept the median of y minus slope times the median of x (or the median of y minus slope x, with
 * `method: 'joint'`), and the slope's interval comes from the null distribution of Kendall's tau (Sen 1968, equation 2.6).
 * For one feature this is the median of the pairwise slopes, which is not the spatial median that a multivariate
 * Theil-Sen takes. Note the argument order, x then y; scipy takes y first.
 *
 * @param x - The abscissae.
 * @param y - The ordinates.
 * @param options - The confidence level and the intercept rule.
 * @returns The slope, intercept, interval ends and the sorted pairwise slopes.
 * @throws OmaiError with code `shape` for vectors of different lengths and `value` for fewer than two points, all x equal, or
 *   a level outside (0, 1).
 * @index function Theil-Sen line: median of pairwise slopes with Sen's interval.
 * @example
 * ```ts
 * import { theilslopes } from 'omai-engine/stats'
 * const fit = theilslopes([1, 2, 3, 4], [1, 3, 2, 5])
 * [fit.slope, fit.lowSlope, fit.highSlope] // => [1.1666666666666667, -1, 3]
 * ```
 */
export function theilslopes(x: TensorLike, y: TensorLike, options: TheilslopesOptions = {}): Theilslopes {
  const { x: xs, y: ys, n } = pair('theilslopes', x, y)
  const level = options.alpha ?? 0.95
  if (!(level > 0 && level < 1)) throw new OmaiError('value', `theilslopes: alpha must be in (0, 1), got ${level}`)
  const dx = sub(reshape(xs, [n, 1]), reshape(xs, [1, n]))
  const dy = sub(reshape(ys, [n, 1]), reshape(ys, [1, n]))
  const keep = greater(dx, 0)
  const ratio = reshape(where(keep, div(dy, where(keep, dx, 1)), Number.NaN), [-1])
  const pairs = item(sum(cast(keep, 'float64')))
  if (pairs === 0) throw new OmaiError('value', 'theilslopes: all x are equal, no slope can be estimated')
  const sorted = sliceAxis(sort(ratio), 0, 0, pairs)
  const slope = median(sorted)
  const intercept = options.method === 'joint' ? median(sub(ys, mul(xs, slope))) : median(ys) - slope * median(xs)
  // Sen (1968), equation 2.6: the variance of the number of concordant pairs, with corrections for ties.
  const alpha = level > 0.5 ? 1 - level : level
  const z = normPpf(alpha / 2)
  const ties = (counts: readonly number[]): number => counts.reduce((s, k) => s + k * (k - 1) * (2 * k + 5), 0)
  const sigma = Math.sqrt((n * (n - 1) * (2 * n + 5) - ties(repeats(toFlat(xs))) - ties(repeats(toFlat(ys)))) / 18)
  const values = toFlat(sorted)
  const upper = Math.min(roundHalfEven((pairs - z * sigma) / 2), pairs - 1)
  const lower = Math.max(roundHalfEven((pairs + z * sigma) / 2) - 1, 0)
  return {
    slope,
    intercept,
    lowSlope: values[lower] ?? Number.NaN,
    highSlope: values[upper] ?? Number.NaN,
    slopes: sorted as Tensor,
  }
}

/** How the intercept of {@link siegelslopes} is found. */
export type SiegelIntercept = 'hierarchical' | 'separate'

/**
 * Siegel's repeated medians line (scipy.stats.siegelslopes): the slope is the median over points of the median of each
 * point's slopes to the points with a different x. With `hierarchical` (default) the intercept is the median of y minus slope
 * x; with `separate` it is the median over points of the median of the intercepts of the lines through that point and each
 * other. The breakdown point is 50 percent. The argument order is x then y; scipy takes y first.
 *
 * @param x - The abscissae.
 * @param y - The ordinates.
 * @param options - The intercept rule.
 * @returns The slope and intercept.
 * @throws OmaiError with code `shape` for vectors of different lengths and `value` for fewer than two points or all x equal.
 * @index function Siegel repeated-medians line, tolerating up to half outliers.
 * @example
 * ```ts
 * import { siegelslopes } from 'omai-engine/stats'
 * // Four points on a line and one far outlier: the line is recovered exactly.
 * siegelslopes([0, 1, 2, 3, 4], [1, 3, 5, 7, 100]) // => { slope: 2, intercept: 1 }
 * ```
 */
export function siegelslopes(
  x: TensorLike,
  y: TensorLike,
  options: { readonly method?: SiegelIntercept } = {},
): { readonly slope: number; readonly intercept: number } {
  const { x: xs, y: ys, n } = pair('siegelslopes', x, y)
  const separate = options.method === 'separate'
  const xv = toFlat(xs)
  const yv = toFlat(ys)
  if (item(sum(cast(notEqual(xs, xv[0] as number), 'float64'))) === 0)
    throw new OmaiError('value', 'siegelslopes: all x are equal, no slope can be estimated')
  const slopes: number[] = []
  const intercepts: number[] = []
  for (let j = 0; j < n; j++) {
    const [xj, yj] = [xv[j] as number, yv[j] as number]
    const dx = sub(xj, xs)
    const keep = notEqual(dx, 0)
    const safe = where(keep, dx, 1)
    slopes.push(maskedMedian(div(sub(yj, ys), safe), keep))
    // The line through points i and j has intercept (y_i x_j - y_j x_i) / (x_j - x_i).
    if (separate) intercepts.push(maskedMedian(div(sub(mul(ys, xj), mul(xs, yj)), safe), keep))
  }
  const slope = median(slopes)
  return { slope, intercept: separate ? median(intercepts) : median(sub(ys, mul(xs, slope))) }
}
