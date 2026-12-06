/**
 * The expectile of a sample, the least-squares counterpart of the quantile (Newey and Powell 1987): the value m that
 * minimises the asymmetric squared loss `sum w |tau - 1(x < m)| (x - m)^2`. The balance condition is piecewise linear
 * and decreasing in m, so the answer is exact: sort, accumulate the weights and the weighted values, find the piece
 * that holds the root and solve it. Samples are handled along an axis with tensor operations, so a whole table of
 * expectiles (one per row, for instance) costs one pass.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  argsort,
  asTensor,
  cast,
  cumsum,
  div,
  greater,
  item,
  minimum,
  moveaxis,
  mul,
  onesLike,
  primalOf,
  reshape,
  squeeze,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
} from '../tensor/index.ts'

/** Options of {@link expectile}. */
export interface ExpectileOptions {
  /** Non-negative weights with the shape of the values (default all one). */
  readonly weights?: TensorLike
  /** The axis the expectile is taken along (default: over all the values, as one sample). */
  readonly axis?: number
}

/**
 * The tau-expectile of a (weighted) sample: the minimiser of `sum w |tau - 1(x < m)| (x - m)^2` over m (Newey and
 * Powell 1987). `tau = 0.5` is the weighted mean, and `tau` towards 1 (0) moves it towards the maximum (minimum).
 * It is found exactly by sorting, not by iterating, and many samples at once with `axis`. A NaN in a sample, or a
 * sample whose weights sum to zero, gives NaN.
 *
 * @param values - The sample (or a table of samples with `axis`).
 * @param tau - The asymmetry, strictly between 0 and 1.
 * @param options - `weights` (default one each) and the `axis` to reduce (default all values, flattened).
 * @returns The expectile (a number without `axis`, otherwise a tensor with that axis removed).
 * @throws OmaiError with code `value` for a tau outside (0, 1) or a negative weight, and `shape` for weights whose
 *   shape differs from the values' or an axis the values do not have.
 * @index function The tau-expectile of a weighted sample, exact, along an axis.
 * @example
 * ```ts
 * import { expectile } from 'omai-engine/stats'
 * expectile([1, 2, 3, 4], 0.5) // => 2.5
 * expectile([0, 10], 0.75) // => 7.5
 * expectile([1, 2, 3], 0.9, { weights: [1, 0, 1] }) // => 2.8
 * ```
 */
export function expectile(values: TensorLike, tau: number, options?: Omit<ExpectileOptions, 'axis'>): number
/**
 * The expectiles of the samples along an axis of a table (see the overload without an axis).
 *
 * @param values - The table.
 * @param tau - The asymmetry, strictly between 0 and 1.
 * @param options - `weights` and the `axis` to reduce.
 * @returns A tensor with that axis removed.
 */
export function expectile(
  values: TensorLike,
  tau: number,
  options: ExpectileOptions & { readonly axis: number },
): Tensor
export function expectile(values: TensorLike, tau: number, options: ExpectileOptions = {}): number | Tensor {
  if (!(tau > 0 && tau < 1))
    throw new OmaiError('value', `expectile: tau must lie strictly between 0 and 1, got ${tau}`)
  const x = cast(asTensor(values), 'float64')
  const rank = x.shape.length
  const flat = options.axis === undefined
  const w = options.weights === undefined ? onesLike(x) : cast(asTensor(options.weights), 'float64')
  if (w.shape.length !== rank || w.shape.some((n, i) => n !== x.shape[i]))
    throw new OmaiError(
      'shape',
      `expectile: weights ${JSON.stringify(w.shape)} do not match values ${JSON.stringify(x.shape)}`,
    )
  if (options.weights !== undefined && item(sum(cast(greater(0, w), 'float64'))) > 0)
    throw new OmaiError('value', 'expectile: weights must be non-negative')
  if (
    !flat &&
    !(Number.isInteger(options.axis) && (options.axis as number) >= -rank && (options.axis as number) < rank)
  )
    throw new OmaiError('shape', `expectile: axis ${options.axis} is not an axis of a ${rank}-dimensional input`)
  // The samples lie along the last axis from here on.
  const xs0 = flat ? reshape(x, [-1]) : moveaxis(x, options.axis as number, -1)
  const ws0 = flat ? reshape(w, [-1]) : moveaxis(w, options.axis as number, -1)
  const n = xs0.shape[xs0.shape.length - 1] ?? 0
  if (n === 0) return flat ? Number.NaN : primalOf(mul(sum(xs0, -1), Number.NaN))
  const order = argsort(xs0, -1)
  const xs = takeAlongAxis(xs0, order, -1)
  const ws = takeAlongAxis(ws0, order, -1)
  const wx = mul(ws, xs)
  // Weight and weighted value strictly below each sorted position, and over the whole sample.
  const below = sub(cumsum(ws, -1), ws)
  const belowX = sub(cumsum(wx, -1), wx)
  const total = sum(ws, -1, true)
  const totalX = sum(wx, -1, true)
  // The balance at m = x_i: tau * (value above - m * weight above) - (1 - tau) * (m * weight below - value below).
  const above = sub(total, below)
  const aboveX = sub(totalX, belowX)
  const balance = sub(mul(sub(aboveX, mul(xs, above)), tau), mul(sub(mul(xs, below), belowX), 1 - tau))
  // The balance falls as m rises: the root sits after the positions where it is still positive.
  const k = minimum(sum(cast(greater(balance, 0), 'float64'), -1, true), n - 1)
  const at = cast(k, 'int32')
  const wl = takeAlongAxis(below, at, -1)
  const wlx = takeAlongAxis(belowX, at, -1)
  const num = add(mul(sub(totalX, wlx), tau), mul(wlx, 1 - tau))
  const den = add(mul(sub(total, wl), tau), mul(wl, 1 - tau))
  const m = squeeze(div(num, den), -1)
  return flat ? item(m) : primalOf(m)
}
