/**
 * Circular-harmonic steerable filters in the plane: the basis R_m(r) cos(m phi) and R_m(r) sin(m phi) sampled on a centred
 * pixel grid, and the rule that steers a filter given by its coefficients to any angle by turning each order's (cos, sin)
 * pair by m times the angle, with no resampling. The one-dimensional analogue of the spherical harmonics beside it.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arange,
  arctan2,
  broadcastShapes,
  broadcastTo,
  concat,
  cos,
  exp,
  mul,
  pow,
  promoteFloat,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  sub,
  type TensorLike,
  type Value,
} from '../../tensor/index.ts'

/** One filter of the circular-harmonic basis. */
export interface CircularHarmonic {
  /** The angular order m (0 for the radial-only filter). */
  readonly order: number
  /** `'cos'` for R_m(r) cos(m phi), `'sin'` for R_m(r) sin(m phi); order 0 has only `'cos'`. */
  readonly part: 'cos' | 'sin'
  /** The filter sampled on the grid, `[size, size]`: rows run from bottom (y smallest) to top, columns from left to right. */
  readonly filter: Value
}

/** Options of {@link circularHarmonicBasis}. */
export interface CircularHarmonicOptions {
  /** The radial profile R_m(r) of order m on the distances r (in pixels); default (r / sigma)^m exp(-r^2 / (2 sigma^2)). */
  readonly radial?: (m: number, r: Value) => Value
  /** The width of the default profile in pixels (default size / 6). */
  readonly sigma?: number
}

/**
 * The circular-harmonic steerable basis on a centred pixel grid: for each order m = 0..maxOrder the filters R_m(r) cos(m phi)
 * and (for m >= 1) R_m(r) sin(m phi), where (r, phi) are polar coordinates about the grid's centre (x to the right, y up, the
 * first row at the bottom), in the order 0, 1 cos, 1 sin, 2 cos, 2 sin, and so on: 2 maxOrder + 1 filters. A filter
 * with coefficients a on this basis is steered by {@link steerCoefficients}.
 *
 * @param size - The grid is `size` by `size` pixels, centred between pixels when size is even.
 * @param maxOrder - The highest angular order (a non-negative integer).
 * @param options - The radial profile and its width.
 * @returns The filters with their order and kind.
 * @throws OmaiError with code `value` for a size below 1 or a negative or non-integer order.
 * @concept steerable-filters
 * @index function Circular-harmonic steerable filter basis on a centred pixel grid.
 * @example
 * ```ts
 * import { circularHarmonicBasis } from 'omai-engine/numerics/geometry'
 * const basis = circularHarmonicBasis(5, 2)
 * basis.map((b) => `${b.order}${b.part}`) // => ['0cos', '1cos', '1sin', '2cos', '2sin']
 * basis[0]?.filter.shape // => [5, 5]
 * ```
 */
export function circularHarmonicBasis(
  size: number,
  maxOrder: number,
  options: CircularHarmonicOptions = {},
): CircularHarmonic[] {
  if (!(Number.isInteger(size) && size >= 1))
    throw new OmaiError('value', 'circularHarmonicBasis: size must be a positive integer')
  if (!(Number.isInteger(maxOrder) && maxOrder >= 0))
    throw new OmaiError('value', 'circularHarmonicBasis: maxOrder must be a non-negative integer')
  const sigma = options.sigma ?? size / 6
  if (!(sigma > 0)) throw new OmaiError('value', 'circularHarmonicBasis: sigma must be positive')
  const radial =
    options.radial ??
    ((m: number, r: Value): Value => {
      const envelope = exp(mul(mul(r, r), -1 / (2 * sigma * sigma)))
      return m === 0 ? envelope : mul(pow(mul(r, 1 / sigma), m), envelope)
    })
  const axis = sub(arange(size), (size - 1) / 2)
  const x = reshape(axis, [1, size])
  const y = reshape(axis, [size, 1])
  const r = sqrt(add(mul(x, x), mul(y, y)))
  const phi = arctan2(add(mul(x, 0), y), add(mul(y, 0), x))
  const out: CircularHarmonic[] = [{ order: 0, part: 'cos', filter: radial(0, r) }]
  for (let m = 1; m <= maxOrder; m++) {
    const profile = radial(m, r)
    out.push({ order: m, part: 'cos', filter: mul(profile, cos(mul(phi, m))) })
    out.push({ order: m, part: 'sin', filter: mul(profile, sin(mul(phi, m))) })
  }
  return out
}

/**
 * Steer a filter, given by its coefficients on {@link circularHarmonicBasis}, to an angle: the filter turned counter-clockwise
 * by theta has the coefficients where each order m's (cos, sin) pair is rotated by m theta, (a, b) to (a cos m theta - b sin m
 * theta, a sin m theta + b cos m theta), and order 0 is unchanged. Steering by theta then by phi is steering by their sum, and
 * the filter built from the steered coefficients is the original sampled at the rotated points.
 *
 * @param coefficients - Coefficients `[..., 2 maxOrder + 1]` in the order of the basis.
 * @param theta - The angle (radians), a scalar or an array that broadcasts against the leading axes of the coefficients (one
 *   coefficient vector and n angles give n steered vectors).
 * @returns The steered coefficients, shape `[...broadcast(leading axes, angle shape), 2 maxOrder + 1]`.
 * @throws OmaiError with code `shape` unless the last axis has an odd length.
 * @concept steerable-filters
 * @index function Steer circular-harmonic filter coefficients to an angle.
 * @example
 * ```ts
 * import { steerCoefficients } from 'omai-engine/numerics/geometry'
 * import { toFlat } from 'omai-engine/tensor'
 * // A first-order filter (0, 1, 0) turned by a quarter turn becomes (0, 0, 1).
 * toFlat(steerCoefficients([0, 1, 0], Math.PI / 2)).map((v) => Math.round(v * 1e9) / 1e9 + 0) // => [0, 0, 1]
 * ```
 */
export function steerCoefficients(coefficients: TensorLike, theta: TensorLike): Value {
  const c = promoteFloat(coefficients)[0] as Value
  const length = c.shape[c.shape.length - 1] as number
  if (length % 2 !== 1) throw new OmaiError('shape', 'steerCoefficients: the last axis must have length 2 maxOrder + 1')
  const angle = promoteFloat(theta)[0] as Value
  const lead = broadcastShapes(c.shape.slice(0, -1), angle.shape)
  const full = broadcastTo(c, [...lead, length])
  const column = reshape(angle, [...angle.shape, 1])
  const parts: Value[] = [sliceAxis(full, -1, 0, 1)]
  for (let m = 1; m <= (length - 1) / 2; m++) {
    const a = sliceAxis(full, -1, 2 * m - 1, 2 * m)
    const b = sliceAxis(full, -1, 2 * m, 2 * m + 1)
    const turn = mul(column, m)
    parts.push(sub(mul(a, cos(turn)), mul(b, sin(turn))), add(mul(a, sin(turn)), mul(b, cos(turn))))
  }
  return concat(parts, -1)
}
