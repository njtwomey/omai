/**
 * The wavelet basis of a covariate over an interval, as a `SmoothBasis`: the inverse discrete wavelet transform of unit
 * coefficient vectors on a dyadic grid, columns running from coarse to fine. Beside `fourierBasis` of
 * `omai-engine/stats/smoothing`.
 */

import { OmaiError } from '../base/index.ts'
import { type WaveletSpec, wavelet, waverec } from '../signal/index.ts'
import type { SmoothBasis } from '../stats/smoothing/index.ts'
import {
  add,
  arange,
  asTensor,
  clip,
  concat,
  div,
  eye,
  floor,
  item,
  max,
  min,
  mul,
  ones,
  reshape,
  slice,
  sub,
  type Tensor,
  type TensorLike,
  take,
  zeros,
} from '../tensor/index.ts'

/** A covariate as a float tensor `[n]`. */
const covariate = (x: TensorLike): Tensor => {
  const t = asTensor(x, 'float64') as Tensor
  return reshape(t, [t.shape.reduce((a, b) => a * b, 1)]) as Tensor
}

/** Options of {@link waveletBasis}. */
export interface WaveletBasisOptions {
  /** The wavelet (default `'haar'`). */
  readonly wavelet?: WaveletSpec
  /** How many levels of detail: the basis has `2^level` columns (default 4). */
  readonly level?: number
  /** The interval the dyadic grid covers (default: the range of the data). Points outside take the end cells. */
  readonly range?: readonly [number, number]
}

/**
 * The wavelet basis of a covariate over an interval: the constant scaling function, then the wavelets of each level from
 * the coarsest (1 column) to the finest (`2^(level - 1)`), periodic over the interval. Each column is the inverse
 * discrete wavelet transform of a unit coefficient vector, so for Haar it is exact on the `2^level` cells of the interval;
 * smoother wavelets are drawn on a grid 64 times finer. The penalty is `16^s` on the details of level s (the fourth power
 * of their frequency, as {@link fourierBasis}), with the constant free.
 *
 * @param x - The covariate `[n]`.
 * @param options - The wavelet, the number of levels and the interval.
 * @returns The basis, `[n, 2^level]`; its knots are the edges of the cells.
 * @index function The wavelet regression basis of a covariate, coarse to fine.
 * @example
 * ```ts
 * import { waveletBasis } from 'omai-engine/gam'
 * import { toFlat } from 'omai-engine/tensor'
 * const basis = waveletBasis([0.1, 0.9], { level: 1, range: [0, 1] })
 * toFlat(basis.X).map((v) => Math.round(v * 1e4) / 1e4) // => [0.7071, 0.7071, 0.7071, -0.7071]
 * ```
 */
export function waveletBasis(x: TensorLike, options: WaveletBasisOptions = {}): SmoothBasis {
  const who = 'waveletBasis'
  const t = covariate(x)
  if (t.shape[0] === 0) throw new OmaiError('value', `${who}: needs at least 1 observation`)
  const level = options.level ?? 4
  if (!(Number.isInteger(level) && level >= 1 && level <= 10))
    throw new OmaiError('value', `${who}: level must be an integer in 1..10`)
  const [low, high] = options.range ?? [item(min(t)), item(max(t))]
  if (!(high > low)) throw new OmaiError('value', `${who}: the range must have positive length`)
  const filters = wavelet(options.wavelet ?? 'haar')
  const k = 2 ** level
  // Haar's columns are constant over the cells; a smoother wavelet shows its shape on a finer grid.
  const finer = filters.name === 'haar' || filters.name === 'db1' ? 0 : 6
  const cells = k * 2 ** finer
  // Unit coefficients, one column each: the approximation, then the details from the coarsest level to the finest.
  const unit = eye(k) as Tensor
  const coefficients: Tensor[] = [slice(unit, [0, 0], [1, k]) as Tensor]
  for (let s = 0; s < level; s++) coefficients.push(slice(unit, [2 ** s, 0], [2 ** (s + 1), k]) as Tensor)
  for (let s = level; s < level + finer; s++) coefficients.push(zeros([2 ** s, k]) as Tensor)
  const table = mul(waverec(coefficients, filters, { mode: 'periodization', axis: 0 }), Math.sqrt(2 ** finer))
  const evaluate = (values: TensorLike): Tensor => {
    const cell = clip(floor(mul(div(sub(covariate(values), low), high - low), cells)), 0, cells - 1)
    return take(table, asTensor(cell as Tensor, 'int32'), 0) as Tensor
  }
  const details = coefficients.slice(1, level + 1).map((d, s) => mul(ones([d.shape[0] as number]), 16 ** s))
  const scales = concat([zeros([1]), ...details], 0) as Tensor
  return {
    kind: `wavelet:${filters.name}`,
    X: evaluate(t),
    penalties: [mul(eye(k), scales) as Tensor],
    nullSpaceDimension: 1,
    knots: add(low, mul(arange(0, k + 1, 1, { dtype: 'float64' }), (high - low) / k)) as Tensor,
    evaluate,
  }
}
