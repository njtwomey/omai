/**
 * The Fourier regression basis of a periodic covariate, as a {@link SmoothBasis}: a constant, then a sine and a cosine
 * per harmonic, each harmonic penalised by the fourth power of its frequency, as its squared second derivative would.
 * The wavelet basis, which needs the wavelet transforms, is `waveletBasis` of `omai-engine/gam`.
 */

import { OmaiError } from '../../base/index.ts'
import {
  arange,
  asTensor,
  concat,
  cos,
  eye,
  item,
  max,
  min,
  mul,
  ones,
  pow,
  reshape,
  sin,
  stack,
  type Tensor,
  type TensorLike,
  zeros,
} from '../../tensor/index.ts'
import type { SmoothBasis } from './bases.ts'

/** A covariate as a float tensor `[n]`, with its lowest and highest values. */
function covariate(who: string, x: TensorLike): { readonly t: Tensor; readonly low: number; readonly high: number } {
  const given = asTensor(x, 'float64') as Tensor
  const t = reshape(given, [given.shape.reduce((a, b) => a * b, 1)]) as Tensor
  if (t.shape[0] === 0) throw new OmaiError('value', `${who}: needs at least 1 observation`)
  return { t, low: item(min(t)), high: item(max(t)) }
}

/** A diagonal penalty matrix. */
const diagonal = (values: Tensor): Tensor => mul(eye(values.shape[0] as number), values) as Tensor

/** Options of {@link fourierBasis}. */
export interface FourierBasisOptions {
  /** The period (default: the range of the data). */
  readonly period?: number
  /** How many sine and cosine pairs (default 5). */
  readonly harmonics?: number
  /** Whether the first column is the constant 1 (default true). */
  readonly intercept?: boolean
}

/**
 * The Fourier basis of a covariate with period P: columns `1, sin(2 pi k x / P), cos(2 pi k x / P)` for
 * `k = 1 .. harmonics`, with the penalty `diag((2 pi k / P)^4)` that leaves the constant free. Its derivatives are exact.
 *
 * @param x - The covariate `[n]`.
 * @param options - The period, the number of harmonics and whether to have the constant.
 * @returns The basis, `[n, 2 harmonics + 1]` with the constant.
 * @index function The Fourier regression basis of a periodic covariate, with its penalty.
 * @example
 * ```ts
 * import { fourierBasis } from 'omai-engine/stats/smoothing'
 * import { toFlat } from 'omai-engine/tensor'
 * const basis = fourierBasis([0, 0.25], { period: 1, harmonics: 1 })
 * toFlat(basis.X).map((v) => Math.round(v * 1e9) / 1e9) // => [1, 0, 1, 1, 1, 0]
 * ```
 */
export function fourierBasis(x: TensorLike, options: FourierBasisOptions = {}): SmoothBasis {
  const who = 'fourierBasis'
  const data = covariate(who, x)
  const period = options.period ?? data.high - data.low
  const harmonics = options.harmonics ?? 5
  const intercept = options.intercept ?? true
  if (!(period > 0 && Number.isFinite(period))) throw new OmaiError('value', `${who}: the period must be positive`)
  if (!(Number.isInteger(harmonics) && harmonics >= 1))
    throw new OmaiError('value', `${who}: harmonics must be a positive integer`)
  const omega = mul((2 * Math.PI) / period, arange(1, harmonics + 1, 1, { dtype: 'float64' })) as Tensor
  /** The columns from a sine part and a cosine part `[m, harmonics]`, interleaved, after the constant's column. */
  const columns = (sines: TensorLike, cosines: TensorLike, constant: number): Tensor => {
    const m = (asTensor(sines) as Tensor).shape[0] as number
    const pairs = reshape(stack([sines, cosines], 2), [m, 2 * harmonics])
    return (intercept ? concat([mul(ones([m, 1]), constant), pairs], 1) : pairs) as Tensor
  }
  const at = (values: TensorLike, order: 0 | 1 | 2): Tensor => {
    const t = covariate(who, values).t
    const angle = mul(reshape(t, [t.shape[0] as number, 1]), omega)
    const s = sin(angle)
    const c = cos(angle)
    if (order === 0) return columns(s, c, 1)
    if (order === 1) return columns(mul(omega, c), mul(-1, mul(omega, s)), 0)
    const squared = mul(omega, omega)
    return columns(mul(-1, mul(squared, s)), mul(-1, mul(squared, c)), 0)
  }
  const quartic = pow(omega, 4)
  const pairs = reshape(stack([quartic, quartic], 1), [2 * harmonics])
  const weights = (intercept ? concat([zeros([1]), pairs], 0) : pairs) as Tensor
  return {
    kind: 'fourier',
    X: at(data.t, 0),
    penalties: [diagonal(weights)],
    nullSpaceDimension: intercept ? 1 : 0,
    knots: zeros([0]) as Tensor,
    evaluate: (values) => at(values, 0),
    derivative: (values, order) => at(values, order),
  }
}
