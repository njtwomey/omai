/**
 * Soft-DTW (Cuturi and Blondel 2017): dynamic time warping with the minimum over alignments replaced by a soft minimum,
 * `-gamma log sum exp(-cost / gamma)`, so that the value is smooth in the series and its gradient is the expected
 * alignment, the weight every pair of samples has over all alignments. It can be minimised: barycentres and models
 * fitted through it use the library's solvers.
 */

import { customVjp } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import {
  asTensor,
  expandDims,
  fromStorage,
  mul,
  neg,
  primalOf,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'

/** Options of soft-DTW. */
export interface SoftDtwOptions {
  /** The smoothing `gamma > 0` (default 1): towards 0 the value tends to the squared DTW distance. */
  readonly gamma?: number
}

/** What soft-DTW says of a pair of series. */
export interface SoftDtwAlignment {
  /** The soft minimum of the total squared differences over all alignments (it may be negative). */
  readonly value: number
  /** `[n, m]`: how much of the alignments pass through each pair of samples; the gradient of the value in the costs. */
  readonly expected: Tensor<'float64'>
}

function gammaOf(options: SoftDtwOptions): number {
  const gamma = options.gamma ?? 1
  if (!(gamma > 0 && Number.isFinite(gamma)))
    throw new OmaiError('value', `softDtw: gamma must be positive, got ${gamma}`)
  return gamma
}

/** The soft minimum of three values. */
function softMin(a: number, b: number, c: number, gamma: number): number {
  const m = Math.min(a, b, c)
  if (m === Number.POSITIVE_INFINITY) return m
  return m - gamma * Math.log(Math.exp(-(a - m) / gamma) + Math.exp(-(b - m) / gamma) + Math.exp(-(c - m) / gamma))
}

/**
 * The table of soft minima of two series, row-major with one row and column of border, and the value and expected
 * alignment read from it by the backward pass. The table is filled one cell after the other, each from three that are
 * filled before it, as a loop over plain numbers: the same recursion over tensors, a diagonal at a time, takes 9 to 27
 * times as long for the forward pass alone, at 20 to 100 samples.
 */
export function softAlign(x: TensorLike, y: TensorLike, gamma: number): SoftDtwAlignment {
  const xs = toFlat(asTensor(x, 'float64'))
  const ys = toFlat(asTensor(y, 'float64'))
  const n = xs.length
  const m = ys.length
  const width = m + 2
  const R = new Float64Array((n + 2) * width).fill(Number.POSITIVE_INFINITY)
  R[0] = 0
  const cost = (i: number, j: number): number => ((xs[i - 1] ?? 0) - (ys[j - 1] ?? 0)) ** 2
  for (let i = 1; i <= n; i++)
    for (let j = 1; j <= m; j++)
      R[i * width + j] =
        cost(i, j) +
        softMin(R[(i - 1) * width + j - 1] ?? 0, R[(i - 1) * width + j] ?? 0, R[i * width + j - 1] ?? 0, gamma)
  const value = R[n * width + m] ?? 0
  // Backwards: a cell passes its weight to the three it came from, in the proportions of the soft minimum.
  const E = new Float64Array((n + 2) * width)
  E[n * width + m] = 1
  const share = (from: number, to: number, i: number, j: number): number => {
    const e = E[to] ?? 0
    if (e === 0) return 0
    const soft = (R[to] ?? 0) - cost(i, j)
    return e * Math.exp((soft - (R[from] ?? 0)) / gamma)
  }
  for (let i = n; i >= 1; i--)
    for (let j = m; j >= 1; j--) {
      const at = i * width + j
      if (i === n && j === m) continue
      let total = 0
      if (i < n && j < m) total += share(at, at + width + 1, i + 1, j + 1)
      if (i < n) total += share(at, at + width, i + 1, j)
      if (j < m) total += share(at, at + 1, i, j + 1)
      E[at] = total
    }
  const table = fromStorage(E, [n + 2, width], 'float64')
  return { value, expected: sliceAxis(sliceAxis(table, 0, 1, n + 1), 1, 1, m + 1) as Tensor<'float64'> }
}

/**
 * The gradients of the value in the two series: the expected alignment applied to the differences.
 *
 * @param x - A series `[n]`.
 * @param y - A series `[m]`.
 * @param expected - The expected alignment `[n, m]`.
 * @returns The gradients in `x` `[n]` and in `y` `[m]`.
 */
export function softDtwGradients(
  x: TensorLike,
  y: TensorLike,
  expected: TensorLike,
): { readonly x: Tensor<'float64'>; readonly y: Tensor<'float64'> } {
  const pairs = mul(mul(2, expected), sub(expandDims(x, 1), expandDims(y, 0)))
  return { x: sum(pairs, 1) as Tensor<'float64'>, y: neg(sum(pairs, 0)) as Tensor<'float64'> }
}

function primitive(gamma: number): (x: Value, y: Value) => Value {
  const run = customVjp({
    name: 'soft-dtw',
    forward: (x, y) => asTensor(softAlign(primalOf(x as Value), primalOf(y as Value), gamma).value, 'float64'),
    vjp: (g, [x, y]) => {
      const a = primalOf(x as Value)
      const b = primalOf(y as Value)
      const grads = softDtwGradients(a, b, softAlign(a, b, gamma).expected)
      return [mul(g, grads.x), mul(g, grads.y)]
    },
  })
  return (x, y) => run(x, y)
}

function univariate(x: TensorLike, who: string): Value {
  const v = asTensor(x, 'float64')
  if (v.shape.length !== 1 || (v.shape[0] ?? 0) === 0) throw new OmaiError('shape', `${who}: a series is [n]`)
  return v
}

/**
 * The soft-DTW value of two series: differentiable in both, so it can be a loss.
 *
 * @param x - A series `[n]`.
 * @param y - A series `[m]`.
 * @param options - The smoothing.
 * @returns The value, a scalar.
 * @index function Soft-DTW, a differentiable dynamic time warping loss.
 * @example
 * ```ts
 * import { softDtw } from 'omai-engine/timeseries'
 * import { item } from 'omai-engine/tensor'
 * // Towards gamma 0 it is the squared DTW distance, here 1. Two alignments cost that, and both are counted:
 * // the value is 1 - gamma log 2.
 * item(softDtw([0, 1, 2], [0, 2], { gamma: 0.001 })) // => 0.9993068528194401
 * ```
 */
export function softDtw(x: TensorLike, y: TensorLike, options: SoftDtwOptions = {}): Value {
  return primitive(gammaOf(options))(univariate(x, 'softDtw'), univariate(y, 'softDtw'))
}

/**
 * The soft-DTW value and the expected alignment of two series: which samples are matched with which, over all
 * alignments weighted by how cheap they are.
 *
 * @param x - A series `[n]`.
 * @param y - A series `[m]`.
 * @param options - The smoothing.
 * @returns The value and `expected[i][j]`.
 * @example
 * ```ts
 * import { softDtwAlignment } from 'omai-engine/timeseries'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(softDtwAlignment([0, 1], [0, 1], { gamma: 0.01 }).expected) // => [[1, 0], [0, 1]]
 * ```
 */
export function softDtwAlignment(x: TensorLike, y: TensorLike, options: SoftDtwOptions = {}): SoftDtwAlignment {
  return softAlign(
    primalOf(univariate(x, 'softDtwAlignment')),
    primalOf(univariate(y, 'softDtwAlignment')),
    gammaOf(options),
  )
}

/**
 * The soft-DTW divergence (Blondel, Mensch and Vert 2021): `sdtw(x, y) - (sdtw(x, x) + sdtw(y, y)) / 2`, which is not
 * negative and is zero when the series are equal, unlike soft-DTW itself.
 *
 * @param x - A series `[n]`.
 * @param y - A series `[m]`.
 * @param options - The smoothing.
 * @returns The divergence.
 * @example
 * ```ts
 * import { softDtwDivergence } from 'omai-engine/timeseries'
 * softDtwDivergence([0, 1, 2], [0, 1, 2]) // => 0
 * ```
 */
export function softDtwDivergence(x: TensorLike, y: TensorLike, options: SoftDtwOptions = {}): number {
  const a = primalOf(univariate(x, 'softDtwDivergence'))
  const b = primalOf(univariate(y, 'softDtwDivergence'))
  const gamma = gammaOf(options)
  return softAlign(a, b, gamma).value - (softAlign(a, a, gamma).value + softAlign(b, b, gamma).value) / 2
}
