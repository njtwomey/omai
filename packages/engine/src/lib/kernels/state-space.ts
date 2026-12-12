/**
 * The state-space form of the Matérn kernels with half-integer smoothness (Hartikainen and Särkkä 2010): a stationary
 * Gaussian process with the Matérn covariance is the first component of a linear stochastic differential equation
 * dx = F x dt + L dw, with white noise of spectral density Qc, observed through H, and with the stationary
 * covariance Pinf. Over a gap dt the state moves by an exact transition A = exp(F dt) with process noise
 * Pinf - A Pinf A', so a Kalman filter and smoother over the sorted inputs does Gaussian-process regression in time
 * linear in the number of points (see `stateSpaceGp` in the gp domain).
 */

import { OmaiError } from '../base/index.ts'
import { expm } from '../numerics/linalg/index.ts'
import {
  abs,
  asTensor,
  matmul,
  mul,
  reshape,
  stack,
  sub,
  swapaxes,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'

/** A stationary process as a linear stochastic differential equation observed through H. */
export interface StateSpaceKernel {
  /** The drift of the state, `[order, order]`. */
  readonly F: Tensor
  /** How the white noise enters the state, `[order, 1]`. */
  readonly L: Tensor
  /** The spectral density of the white noise, `[1, 1]`. */
  readonly Qc: Tensor
  /** Reads the process off the state, `[1, order]`. */
  readonly H: Tensor
  /** The stationary covariance of the state, `[order, order]`. */
  readonly Pinf: Tensor
  /** The size of the state: nu + 1/2. */
  readonly order: number
}

/** Options of {@link maternStateSpace}. */
export interface MaternStateSpaceOptions {
  /** The smoothness, one of 0.5, 1.5 and 2.5 (the orders with a finite-dimensional state). */
  readonly nu: 0.5 | 1.5 | 2.5
  /** The length scale (default 1). */
  readonly lengthScale?: number
  /** The marginal variance (default 1). */
  readonly variance?: number
}

/**
 * The state-space form of the Matérn kernel with nu 1/2, 3/2 or 5/2: the matrices of the stochastic differential
 * equation whose stationary output has covariance variance times the Matérn kernel (`maternKernel` with the same nu and
 * length scale), with lambda = sqrt(2 nu) / lengthScale. For nu = 1/2 the state is the Ornstein-Uhlenbeck process; for 3/2
 * and 5/2 it holds the process and its first one or two derivatives.
 *
 * @param options - nu, the length scale and the variance.
 * @returns The matrices `{ F, L, Qc, H, Pinf, order }`.
 * @throws OmaiError with code `domain` for a nu other than 0.5, 1.5 or 2.5, or a length scale or variance that is not positive.
 * @reference Hartikainen and Särkkä (2010), Kalman filtering and smoothing solutions to temporal Gaussian process regression models; Särkkä and Solin (2019), Applied Stochastic Differential Equations.
 * @index function State-space form of a Matern kernel, for linear-time Kalman Gaussian-process regression.
 * @example
 * ```ts
 * import { maternStateSpace } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * const m = maternStateSpace({ nu: 1.5, lengthScale: Math.sqrt(3) })
 * toArray(m.F) // => [[0, 1], [-1, -2]]
 * toArray(m.Pinf) // => [[1, 0], [0, 1]]
 * ```
 */
export function maternStateSpace(options: MaternStateSpaceOptions): StateSpaceKernel {
  const { nu } = options
  const lengthScale = options.lengthScale ?? 1
  const variance = options.variance ?? 1
  if (nu !== 0.5 && nu !== 1.5 && nu !== 2.5)
    throw new OmaiError('domain', `maternStateSpace: nu must be 0.5, 1.5 or 2.5, got ${nu}`)
  if (!(lengthScale > 0) || !(variance > 0))
    throw new OmaiError(
      'domain',
      `maternStateSpace: the length scale and the variance must be positive, got ${lengthScale} and ${variance}`,
    )
  const lambda = Math.sqrt(2 * nu) / lengthScale
  const s2 = variance
  if (nu === 0.5)
    return {
      F: tensor([[-lambda]]),
      L: tensor([[1]]),
      Qc: tensor([[2 * lambda * s2]]),
      H: tensor([[1]]),
      Pinf: tensor([[s2]]),
      order: 1,
    }
  if (nu === 1.5)
    return {
      F: tensor([
        [0, 1],
        [-lambda * lambda, -2 * lambda],
      ]),
      L: tensor([[0], [1]]),
      Qc: tensor([[4 * lambda ** 3 * s2]]),
      H: tensor([[1, 0]]),
      Pinf: tensor([
        [s2, 0],
        [0, lambda * lambda * s2],
      ]),
      order: 2,
    }
  const kappa = (lambda * lambda * s2) / 3
  return {
    F: tensor([
      [0, 1, 0],
      [0, 0, 1],
      [-(lambda ** 3), -3 * lambda * lambda, -3 * lambda],
    ]),
    L: tensor([[0], [0], [1]]),
    Qc: tensor([[(16 / 3) * lambda ** 5 * s2]]),
    H: tensor([[1, 0, 0]]),
    Pinf: tensor([
      [s2, 0, -kappa],
      [0, kappa, 0],
      [-kappa, 0, lambda ** 4 * s2],
    ]),
    order: 3,
  }
}

/**
 * The exact discretisation of a stationary state-space process over a gap: the transition A = exp(F dt) and the process
 * noise Q = Pinf - A Pinf A', which keeps the state's covariance at Pinf (the stationary covariance does not need the
 * matrix-fraction integral). A gap of zero gives the identity and no noise.
 *
 * @param model - The process, from {@link maternStateSpace}.
 * @param dt - The gap between two inputs (not negative).
 * @returns The transition `A` and the process noise `Q`, `[order, order]`.
 * @throws OmaiError with code `domain` for a negative gap.
 * @example
 * ```ts
 * import { discretise, maternStateSpace } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * const { A, Q } = discretise(maternStateSpace({ nu: 0.5, lengthScale: 2 }), 1)
 * toArray(A) // => [[0.6065306597126334]]
 * toArray(Q) // => [[0.6321205588285577]]
 * ```
 */
export function discretise(
  model: Pick<StateSpaceKernel, 'F' | 'Pinf'>,
  dt: number,
): { readonly A: Tensor; readonly Q: Tensor } {
  if (!(dt >= 0)) throw new OmaiError('domain', `discretise: the gap must not be negative, got ${dt}`)
  const A = expm(mul(model.F, dt)) as Tensor
  const Q = sub(model.Pinf, matmul(A, matmul(model.Pinf, swapaxes(A, 0, 1)))) as Tensor
  return { A, Q }
}

/**
 * The covariance function of a state-space process, k(tau) = H exp(F |tau|) Pinf H': the Matérn kernel back from its
 * stochastic differential equation, which is how the matrices are checked.
 *
 * @param model - The process.
 * @param tau - Lags (any real numbers; the sign does not matter).
 * @returns The covariance at each lag, `[n]`.
 * @index function Covariance function of a linear state-space process.
 * @example
 * ```ts
 * import { maternStateSpace, stateSpaceCovariance } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(stateSpaceCovariance(maternStateSpace({ nu: 0.5 }), [0, 1])) // => [1, 0.36787944117144233]
 * ```
 */
export function stateSpaceCovariance(model: Pick<StateSpaceKernel, 'F' | 'H' | 'Pinf'>, tau: TensorLike): Value {
  const lags = toFlat(abs(asTensor(tau)) as Tensor)
  const at = (t: number): Value =>
    reshape(matmul(model.H, matmul(expm(mul(model.F, t)), matmul(model.Pinf, swapaxes(model.H, 0, 1)))), [])
  return stack(Array.from(lags, at), 0)
}
