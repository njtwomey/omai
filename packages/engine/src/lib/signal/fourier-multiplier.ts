/**
 * The linear map between functions on a periodic grid that is diagonal in the Fourier basis: one complex multiplier for
 * each frequency. Fitting it to pairs of input and output functions is a least-squares problem that decouples by
 * frequency (each multiplier is a ratio of sums over the pairs), which is the closed form of the linear one-layer Fourier
 * neural operator, and applying it works on a grid of any length because the frequencies, not the points, carry the map.
 */

import { OmaiError } from '../base/index.ts'
import { irfft, rfft } from '../numerics/fourier/index.ts'
import {
  add,
  asFloat,
  asTensor,
  concat,
  div,
  mul,
  reshape,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  zeros,
} from '../tensor/index.ts'

/** A complex multiplier for each non-negative frequency k = 0, ..., H - 1 of a periodic grid. */
export interface FourierMultiplier {
  /** The real parts, `[H]`. */
  readonly re: Tensor
  /** The imaginary parts, `[H]`. */
  readonly im: Tensor
}

/** Options of {@link fitFourierMultiplier}. */
export interface FourierMultiplierOptions {
  /** Added to the energy of each frequency in the denominator, so a frequency the inputs never excite gets 0 (default 1e-12). */
  readonly ridge?: number
}

function functions(x: TensorLike, name: string): Tensor {
  const t = asFloat(asTensor(x)) as Tensor
  if (t.shape.length !== 2 || (t.shape[0] ?? 0) < 1 || (t.shape[1] ?? 0) < 2)
    throw new OmaiError(
      'shape',
      `${name}: expected functions [N, n] on a grid of at least two points, got [${t.shape.join(', ')}]`,
    )
  return t
}

/**
 * The least-squares Fourier multiplier from pairs of functions on a periodic grid: for each frequency k,
 * m_k = sum_i conj(A_ik) B_ik / (sum_i |A_ik|^2 + ridge) with A and B the real FFTs of the inputs and the outputs along the
 * grid. It is the minimiser of sum_i |m_k A_ik - B_ik|^2 + ridge |m_k|^2 separately for each k, so it recovers a
 * convolution (a linear map that commutes with shifts, like the heat semigroup) exactly from one input that excites every
 * frequency, and from noisy pairs it averages the noise over the pairs.
 *
 * @param inputs - Input functions `[N, n]`, one per row, on a uniform periodic grid of n points.
 * @param outputs - The outputs on the same grid, `[N, n]`.
 * @param options - The ridge.
 * @returns The multipliers for the frequencies 0 to floor(n / 2).
 * @throws OmaiError with code `shape` unless the inputs and outputs are matrices of the same shape, and `value` for a negative ridge.
 * @concept fourier-neural-operator
 * @index function Least-squares Fourier multiplier from input and output functions on a periodic grid.
 * @example
 * ```ts
 * import { applyFourierMultiplier, fitFourierMultiplier } from 'omai-engine/signal'
 * import { toFlat } from 'omai-engine/tensor'
 * // The map that shifts a function by one grid point: multiplier exp(-2 pi i k / 4).
 * const inputs = [[1, 2, 3, 5], [0, 1, 0, 4]]
 * const outputs = [[5, 1, 2, 3], [4, 0, 1, 0]]
 * const m = fitFourierMultiplier(inputs, outputs)
 * toFlat(applyFourierMultiplier(m, [[1, 0, 0, 0]])) // => [0, 1, 0, 0]
 * ```
 */
export function fitFourierMultiplier(
  inputs: TensorLike,
  outputs: TensorLike,
  options: FourierMultiplierOptions = {},
): FourierMultiplier {
  const a = functions(inputs, 'fitFourierMultiplier')
  const b = functions(outputs, 'fitFourierMultiplier')
  if (a.shape[0] !== b.shape[0] || a.shape[1] !== b.shape[1])
    throw new OmaiError(
      'shape',
      `fitFourierMultiplier: inputs [${a.shape.join(', ')}] and outputs [${b.shape.join(', ')}] differ`,
    )
  const ridge = options.ridge ?? 1e-12
  if (!(ridge >= 0)) throw new OmaiError('value', 'fitFourierMultiplier: ridge must not be negative')
  const A = rfft(a)
  const B = rfft(b)
  const energy = add(sum(add(mul(A.re, A.re), mul(A.im, A.im)), 0), ridge)
  const re = div(sum(add(mul(A.re, B.re), mul(A.im, B.im)), 0), energy)
  const im = div(sum(sub(mul(A.re, B.im), mul(A.im, B.re)), 0), energy)
  return { re: re as Tensor, im: im as Tensor }
}

/**
 * A Fourier multiplier applied to functions on a periodic grid of any length: each frequency of an input is scaled by its
 * complex multiplier, frequencies the multiplier does not have (a finer grid than it was fitted on) are zeroed and
 * multipliers beyond the grid's Nyquist frequency are ignored. The same map therefore runs on a finer or coarser grid than
 * the one it was fitted on.
 *
 * @param multiplier - The multipliers.
 * @param inputs - Functions `[N, n]` on a uniform periodic grid of n points.
 * @returns The outputs `[N, n]`.
 * @throws OmaiError with code `shape` unless the inputs are a matrix and the multiplier parts are vectors of one length.
 * @concept fourier-neural-operator
 * @index function Apply a Fourier multiplier to functions on a periodic grid of any length.
 * @example
 * ```ts
 * import { applyFourierMultiplier } from 'omai-engine/signal'
 * import { toFlat } from 'omai-engine/tensor'
 * // Multiply the first frequency by 0.5 and drop the rest: a smoothed copy of cos(2 pi x) on 8 points.
 * const x = [0, 1, 2, 3, 4, 5, 6, 7].map((j) => Math.cos((2 * Math.PI * j) / 8))
 * toFlat(applyFourierMultiplier({ re: [1, 0.5, 0, 0, 0], im: [0, 0, 0, 0, 0] }, [x])).map((v) => Math.round(v * 1e6) / 1e6)
 * // => [0.5, 0.353553, 0, -0.353553, -0.5, -0.353553, 0, 0.353553]
 * ```
 */
export function applyFourierMultiplier(multiplier: FourierMultiplier, inputs: TensorLike): Tensor {
  const x = functions(inputs, 'applyFourierMultiplier')
  const re = reshape(asFloat(asTensor(multiplier.re)), [-1])
  const im = reshape(asFloat(asTensor(multiplier.im)), [-1])
  if (re.shape[0] !== im.shape[0])
    throw new OmaiError('shape', 'applyFourierMultiplier: re and im need the same length')
  const n = x.shape[1] ?? 0
  const half = Math.floor(n / 2) + 1
  const have = re.shape[0] ?? 0
  const fit = (v: Tensor): Tensor =>
    (have >= half ? sliceAxis(v, 0, 0, half) : concat([v, zeros([half - have])], 0)) as Tensor
  const [mr, mi] = [fit(re as Tensor), fit(im as Tensor)]
  const A = rfft(x)
  const out = {
    re: sub(mul(mr, A.re), mul(mi, A.im)),
    im: add(mul(mr, A.im), mul(mi, A.re)),
  }
  return irfft(out, n) as Tensor
}
