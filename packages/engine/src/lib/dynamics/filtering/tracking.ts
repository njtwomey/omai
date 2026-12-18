/**
 * Tracking models for the Kalman filter: the constant-velocity model of a point moving through `dim` dimensions, observed
 * through noisy positions, in the form the filter takes (a `LinearGaussianModel`).
 */

import { OmaiError } from '../../base/index.ts'
import {
  asFloat,
  asTensor,
  concat,
  diag,
  eye,
  full,
  kron,
  mul,
  reshape,
  type TensorLike,
  tensor,
  toFlat,
  zeros,
} from '../../tensor/index.ts'
import type { LinearGaussianModel } from './kalman.ts'

/** Options of {@link constantVelocityModel}. */
export interface ConstantVelocityOptions {
  /** The number of space dimensions (default 2). */
  readonly dim?: number
  /** The time between measurements (default 1). */
  readonly dt?: number
  /** The intensity of the white-noise acceleration, the spectral density of the continuous noise (default 1). */
  readonly q?: number
  /** The standard deviation of each measured position (default 1). */
  readonly measurementStd?: number
  /** The first state: the positions `[dim]` (velocities zero) or positions then velocities `[2 dim]` (default zeros). */
  readonly x0?: TensorLike
  /** The standard deviation of the first positions (default 1). */
  readonly positionStd?: number
  /** The standard deviation of the first velocities (default 1). */
  readonly velocityStd?: number
}

/**
 * The constant-velocity (white-noise acceleration) model of a point in `dim` dimensions: the state is the positions and
 * then the velocities, positions advance by velocity times `dt`, the velocities change by white noise of intensity `q`, and
 * the positions are measured with independent noise. The process noise is the exact discretisation of the continuous
 * model, Q = q [[dt^3 / 3, dt^2 / 2], [dt^2 / 2, dt]] on each axis (Bar-Shalom, Li and Kirubarajan, 2001, section 6.2).
 *
 * @param options - Dimensions, sample time, noise, first state and its spread.
 * @returns F, H, Q, R, x0 and P0, to give to `kalmanFilter`, `kalmanFilterAlgorithm` or `kalmanEm`.
 * @throws OmaiError with code `value` for a dimension that is not a positive integer, a non-positive sample time, spread or
 *   noise, or a first state of the wrong length.
 * @concept kalman-filter
 * @reference Bar-Shalom, Li and Kirubarajan (2001), Estimation with Applications to Tracking and Navigation, section 6.2.
 * @index function Constant-velocity tracking model for the Kalman filter, positions observed.
 * @example
 * ```ts
 * import { filtering } from 'omai-engine/dynamics'
 * import { toArray } from 'omai-engine/tensor'
 * const model = filtering.constantVelocityModel({ dim: 1, dt: 2, q: 3 })
 * toArray(model.F) // => [[1, 2], [0, 1]]
 * toArray(model.Q) // => [[8, 6], [6, 6]]
 * ```
 */
export function constantVelocityModel(options: ConstantVelocityOptions = {}): LinearGaussianModel {
  const dim = options.dim ?? 2
  const dt = options.dt ?? 1
  const q = options.q ?? 1
  const measurementStd = options.measurementStd ?? 1
  const positionStd = options.positionStd ?? 1
  const velocityStd = options.velocityStd ?? 1
  if (!Number.isInteger(dim) || dim < 1)
    throw new OmaiError('value', 'constantVelocityModel: dim must be a positive integer')
  if (!(dt > 0) || !(q >= 0) || !(measurementStd > 0) || !(positionStd > 0) || !(velocityStd > 0))
    throw new OmaiError(
      'value',
      'constantVelocityModel: dt, measurementStd, positionStd and velocityStd must be positive and q not negative',
    )
  const axes = eye(dim)
  const state = reshape(options.x0 === undefined ? zeros([2 * dim]) : asFloat(asTensor(options.x0)), [-1])
  const known = toFlat(state).length
  if (known !== dim && known !== 2 * dim)
    throw new OmaiError('value', `constantVelocityModel: x0 needs ${dim} or ${2 * dim} entries, got ${known}`)
  return {
    F: kron(
      tensor([
        [1, dt],
        [0, 1],
      ]),
      axes,
    ),
    H: concat([axes, zeros([dim, dim])], 1),
    Q: mul(
      kron(
        tensor([
          [dt ** 3 / 3, dt ** 2 / 2],
          [dt ** 2 / 2, dt],
        ]),
        axes,
      ),
      q,
    ),
    R: mul(axes, measurementStd ** 2),
    x0: known === dim ? concat([state, zeros([dim])], 0) : state,
    P0: diag(concat([full([dim], positionStd ** 2), full([dim], velocityStd ** 2)], 0)),
  }
}
