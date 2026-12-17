/**
 * The expectile of a sample, the least-squares counterpart of the quantile (Newey and Powell 1987): the value m that
 * minimises the asymmetric squared loss `sum w |tau - 1(x < m)| (x - m)^2`. The balance condition is piecewise linear
 * and decreasing in m, so the answer is exact: sort, accumulate the weights and the weighted values, find the piece
 * that holds the root and solve it. Samples are handled along an axis, so a whole table of expectiles (one per row,
 * for instance) costs one pass over plain buffers, which is what keeps a call on a small sample down to microseconds.
 */

import { OmaiError } from '../base/index.ts'
import {
  asTensor,
  cast,
  fromStorage,
  moveaxis,
  mul,
  primalOf,
  reshape,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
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
 * sample whose weights sum to zero, gives NaN. An infinite value with a positive weight is the answer (the limit as the
 * value grows without bound); +Infinity and -Infinity together give NaN; a value of weight zero counts for nothing.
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
  const w = options.weights === undefined ? undefined : cast(asTensor(options.weights), 'float64')
  if (w !== undefined && (w.shape.length !== rank || w.shape.some((n, i) => n !== x.shape[i])))
    throw new OmaiError(
      'shape',
      `expectile: weights ${JSON.stringify(w.shape)} do not match values ${JSON.stringify(x.shape)}`,
    )
  if (
    !flat &&
    !(Number.isInteger(options.axis) && (options.axis as number) >= -rank && (options.axis as number) < rank)
  )
    throw new OmaiError('shape', `expectile: axis ${options.axis} is not an axis of a ${rank}-dimensional input`)
  // The samples lie along the last axis from here on.
  const xs = flat ? reshape(x, [-1]) : moveaxis(x, options.axis as number, -1)
  const ws = w === undefined ? undefined : flat ? reshape(w, [-1]) : moveaxis(w, options.axis as number, -1)
  const n = xs.shape[xs.shape.length - 1] ?? 0
  const rows = n === 0 ? 0 : xs.shape.slice(0, -1).reduce((a, b) => a * b, 1)
  if (n === 0) return flat ? Number.NaN : primalOf(mul(sum(xs, -1), Number.NaN))
  const out = expectileRows(toFlat(primalOf(xs)), ws === undefined ? undefined : toFlat(primalOf(ws)), rows, n, tau)
  return flat ? (out[0] ?? Number.NaN) : fromStorage(out, xs.shape.slice(0, -1), 'float64')
}

/**
 * The tau-expectile of each of `rows` samples of length `n` stored one after the other: sort the sample, then run along
 * it with the weight and the weighted value below each position until the balance
 * `tau (value above - m weight above) - (1 - tau) (m weight below - value below)` changes sign, and solve the piece.
 * It is a loop over plain buffers because on the small samples this is called with (a table of a few actions per state,
 * inside an iteration) the dozens of tensor operations of the same arithmetic cost far more than the arithmetic does.
 */
function expectileRows(
  x: readonly number[],
  weights: readonly number[] | undefined,
  rows: number,
  n: number,
  tau: number,
): Float64Array {
  const out = new Float64Array(rows)
  const order = new Int32Array(n)
  const cumW = new Float64Array(n)
  const cumX = new Float64Array(n)
  const sx = new Float64Array(n)
  const sw = new Float64Array(n)
  const row = new Float64Array(n)
  for (let r = 0; r < rows; r++) {
    const base = r * n
    // An infinite value with weight is the expectile (the limit as it grows without bound) and both infinities leave
    // none; one of weight zero counts for nothing, so it is read as 0. A NaN leaves none either.
    let up = false
    let down = false
    let nan = false
    for (let i = 0; i < n; i++) {
      const xi = x[base + i] as number
      const wi = weights === undefined ? 1 : (weights[base + i] as number)
      if (wi < 0) throw new OmaiError('value', 'expectile: weights must be non-negative')
      if (Number.isNaN(xi)) nan = true
      else if (wi > 0 && xi === Number.POSITIVE_INFINITY) up = true
      else if (wi > 0 && xi === Number.NEGATIVE_INFINITY) down = true
      row[i] = Number.isFinite(xi) ? xi : 0
    }
    if (nan || up || down) {
      out[r] = nan || (up && down) ? Number.NaN : up ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY
      continue
    }
    for (let i = 0; i < n; i++) order[i] = i
    // A stable insertion sort: the samples are short, and the order of equal values does not change the result.
    for (let i = 1; i < n; i++) {
      const oi = order[i] as number
      const xi = row[oi] as number
      let j = i - 1
      while (j >= 0 && (row[order[j] as number] as number) > xi) {
        order[j + 1] = order[j] as number
        j--
      }
      order[j + 1] = oi
    }
    let runW = 0
    let runX = 0
    for (let i = 0; i < n; i++) {
      const o = order[i] as number
      const wi = weights === undefined ? 1 : (weights[base + o] as number)
      const xi = row[o] as number
      sx[i] = xi
      sw[i] = wi
      runW += wi
      runX += wi * xi
      cumW[i] = runW
      cumX[i] = runX
    }
    const total = cumW[n - 1] as number
    const totalX = cumX[n - 1] as number
    // The balance at m = x_i falls as m rises: the root sits after the positions where it is still positive.
    let k = 0
    for (let i = 0; i < n; i++) {
      const below = (cumW[i] as number) - (sw[i] as number)
      const belowX = (cumX[i] as number) - (sw[i] as number) * (sx[i] as number)
      const m = sx[i] as number
      const balance = tau * (totalX - belowX - m * (total - below)) - (1 - tau) * (m * below - belowX)
      if (balance > 0) k++
    }
    k = Math.min(k, n - 1)
    const wl = (cumW[k] as number) - (sw[k] as number)
    const wlx = (cumX[k] as number) - (sw[k] as number) * (sx[k] as number)
    out[r] = (tau * (totalX - wlx) + (1 - tau) * wlx) / (tau * (total - wl) + (1 - tau) * wl)
  }
  return out
}
