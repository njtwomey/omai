/**
 * The accelerated-failure-time log-likelihood as a function of each subject's own location, `log T_i = f_i + sigma W`
 * with a standard normal, logistic or extreme-value error `W` and right censoring, with its first and second
 * derivatives in `f`, in closed form and one pass. `aftProblem` is the likelihood of a linear location fitted by a
 * solver; this is the same likelihood for a location that is anything else, a boosted ensemble's current predictions for
 * instance, which needs the gradient to fit a tree to and the curvature for a Newton step in its leaves.
 */

import { LOG_SQRT_2PI, OmaiError } from '../base/index.ts'
import { logNdtr } from '../numerics/special/index.ts'
import { item, type TensorLike, toVector } from '../tensor/index.ts'
import { survivalSample } from './data.ts'

/** The standard error distribution of the log time: normal (log-normal times), logistic or extreme value (Weibull times). */
export type AftError = 'normal' | 'logistic' | 'extreme'

/** The log-likelihood of right-censored times at given locations, with its derivatives in the locations. */
export interface AftLocationDerivatives {
  /** The log-likelihood, including the `-log sigma - log t` terms of the events. */
  readonly logLikelihood: number
  /** Its derivative in each location. */
  readonly gradient: Float64Array
  /** Minus its second derivative in each location, which is positive. */
  readonly weight: Float64Array
}

/** Options of {@link aftLocationDerivatives}. */
export interface AftLocationOptions {
  /** The error distribution (default `'extreme'`, the Weibull model). */
  readonly error?: AftError
  /** The scale `sigma` (default 1). */
  readonly scale?: number
}

const softplus = (z: number): number => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)))
const sigmoid = (z: number): number => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)))

/**
 * The log-likelihood of right-censored times when `log T_i = location_i + sigma W_i`, and its gradient and curvature in
 * the locations. With `z = (log t - f) / sigma`, an event contributes `log p(z) - log sigma - log t` and a censoring
 * `log S(z)` (`p` and `S` of the error), whose derivatives in `f` are `-(log p)'(z) / sigma` and `h(z) / sigma`, with
 * curvatures `-(log p)''(z) / sigma^2` and `-h'(z) / sigma^2` (the hazard `h` of the error), in closed form for each of the
 * three errors.
 *
 * @param location - The location `f_i` of each subject's log time.
 * @param time - Observed times (positive).
 * @param event - Event indicators (omitted: all events).
 * @param options - The error distribution and the scale.
 * @returns The log-likelihood, its gradient and minus its second derivative, one entry per subject.
 * @throws OmaiError with code `value` for a non-positive time or scale, and `shape` when the lengths disagree.
 * @index function Censored accelerated-failure-time log-likelihood with derivatives.
 * @example
 * ```ts
 * import { aftLocationDerivatives } from 'omai-engine/survival'
 * const d = aftLocationDerivatives([0, 0], [1, 2], [1, 0], { error: 'normal' })
 * Array.from(d.gradient).map((g) => Number(g.toFixed(4))) // => [0, 1.2853]
 * ```
 */
export function aftLocationDerivatives(
  location: TensorLike,
  time: TensorLike,
  event?: TensorLike,
  options: AftLocationOptions = {},
): AftLocationDerivatives {
  const locationFlat = toVector(location, 'aftLocationDerivatives')
  const sample = survivalSample(time, event, 'aftLocationDerivatives')
  const n = sample.n
  if (locationFlat.length !== n)
    throw new OmaiError('shape', `aftLocationDerivatives: ${locationFlat.length} locations for ${n} times`)
  const sigma = options.scale ?? 1
  if (!(sigma > 0)) throw new OmaiError('value', `aftLocationDerivatives: scale must be positive, got ${sigma}`)
  const error = options.error ?? 'extreme'
  const gradient = new Float64Array(n)
  const weight = new Float64Array(n)
  let logLikelihood = 0
  for (let i = 0; i < n; i++) {
    const t = sample.time[i] ?? 0
    if (!(t > 0)) throw new OmaiError('value', `aftLocationDerivatives: time ${i} must be positive, got ${t}`)
    const z = (Math.log(t) - (locationFlat[i] ?? 0)) / sigma
    const observed = sample.event[i] === 1
    // g = (log p)'(z) and its derivative for an event; the hazard h(z) and its derivative for a censoring.
    let value: number
    let first: number
    let second: number
    if (error === 'normal') {
      if (observed) {
        value = -0.5 * z * z - LOG_SQRT_2PI
        first = -z
        second = -1
      } else {
        value = item(logNdtr(-z))
        const h = Math.exp(-0.5 * z * z - LOG_SQRT_2PI - value)
        first = h
        second = h * (h - z)
      }
    } else if (error === 'logistic') {
      if (observed) {
        value = z - 2 * softplus(z)
        first = 1 - 2 * sigmoid(z)
        second = -2 * sigmoid(z) * (1 - sigmoid(z))
      } else {
        value = -softplus(z)
        first = sigmoid(z)
        second = sigmoid(z) * (1 - sigmoid(z))
      }
    } else {
      const e = Math.exp(Math.min(z, 50))
      if (observed) {
        value = z - e
        first = 1 - e
        second = -e
      } else {
        value = -e
        first = e
        second = e
      }
    }
    if (observed) {
      logLikelihood += value - Math.log(sigma) - Math.log(t)
      gradient[i] = -first / sigma
      weight[i] = -second / (sigma * sigma)
    } else {
      logLikelihood += value
      gradient[i] = first / sigma
      weight[i] = second / (sigma * sigma)
    }
  }
  return { logLikelihood, gradient, weight }
}
