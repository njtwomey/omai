/**
 * The likelihood of observed paths under an SDE: the Euler-Maruyama transition likelihood, in which each step is
 * Gaussian with mean y + f dt and covariance g g' dt, summed over the steps and paths and differentiable in whatever
 * the coefficients close over, which is what fitting a parametric diffusion or a neural SDE to densely observed paths
 * needs. The exact transition law of a named diffusion can be used instead, as a check on the approximation.
 */

import { OmaiError } from '../base/index.ts'
import { type Distribution, multivariateNormal, normal } from '../dists/index.ts'
import {
  abs,
  add,
  asFloat,
  asTensor,
  fromVector,
  matmul,
  mul,
  reshape,
  sliceAxis,
  sqrt,
  sum,
  type TensorLike,
  tile,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { asTimes, stepsOf, type TimesLike } from './_shared.ts'
import type { Diffusion } from './diffusions.ts'
import { valuesAt } from './paths.ts'
import { convertCalculus, type Sde } from './sde.ts'

/** Options of {@link eulerMaruyamaLogLikelihood}. */
export interface EulerMaruyamaOptions {
  /**
   * Use the exact transition law of the diffusion (its `transition`, as the Ornstein-Uhlenbeck and geometric Brownian
   * motion have) instead of the Gaussian approximation: the likelihood the approximation converges to as the steps
   * shrink. The `sde` must then be such a {@link Diffusion}.
   */
  readonly exact?: boolean
  /**
   * The drift and the diffusion do not read the time (a time-homogeneous equation, as every neural SDE without a time
   * input is): they are then evaluated once on the start states of all the steps of all the paths, as one batch, and
   * not once per observation time, which is many times faster when they are a network. They are called with
   * `t = NaN`, so a coefficient that does read the time fails with an error (the normal rejects a NaN mean) rather than
   * giving a wrong likelihood. The value is the same as without it. Ignored with `exact`.
   */
  readonly autonomous?: boolean
}

/** The transition law of one step under the Euler-Maruyama approximation, for the equation's noise type. */
function stepLaw(sde: Sde, t: number, y: Value, dt: number | Value): Distribution {
  const mean = add(y, mul(sde.drift(t, y), dt))
  const g = sde.diffusion(t, y)
  const noise = sde.noise ?? 'diagonal'
  if (noise === 'general') {
    // g is [paths, d, m]: the covariance g g' dt of each path's step.
    const dtCov = typeof dt === 'number' ? dt : reshape(dt, [dt.shape[0] ?? 1, 1, 1])
    return multivariateNormal(mean, { covariance: mul(matmul(g, transpose(g, [0, 2, 1])), dtCov) })
  }
  const size = y.shape.slice(1).reduce((a, b) => a * b, 1)
  if (noise === 'scalar' && size > 1) {
    throw new OmaiError(
      'not-implemented',
      'eulerMaruyamaLogLikelihood: one Brownian motion driving several coordinates has a singular transition (no density)',
    )
  }
  return normal(mean, mul(abs(g), typeof dt === 'number' ? Math.sqrt(dt) : sqrt(dt)))
}

/**
 * The Euler-Maruyama log-likelihood of observed paths under an SDE: the sum over the paths and the steps of
 * `log N(y_{k+1}; y_k + f(t_k, y_k) dt_k, g g'(t_k, y_k) dt_k)`. With diagonal noise the coordinates are independent
 * normals with standard deviation `|g| sqrt(dt)`; with general noise (`g` of shape `[paths, d, m]`) each step is a
 * multivariate normal with covariance `g g' dt` (which must be full rank). Stratonovich equations are read as Ito after
 * {@link convertCalculus}. The result is built from tensor operations, so it differentiates in the parameters the
 * drift and the diffusion close over.
 *
 * The approximation is exact for a drift and a diffusion constant over the step (Brownian motion with drift) and
 * converges to the true likelihood as the steps shrink for smooth coefficients (the error per transition is of the
 * order of `dt` relative to the exact density), so `exact: true` with a diffusion that has a closed-form
 * transition is a check on it.
 *
 * @param sde - The equation (a {@link Diffusion} for `exact`).
 * @param paths - The observed paths `[paths, times, ...state]`.
 * @param times - The observation times (strictly increasing, one per column of `paths`).
 * @param options - `exact`: use the diffusion's own transition law; `autonomous`: the coefficients do not read the time,
 *   so they run once on all the transitions (one batched network pass instead of one per observation time).
 * @returns The log-likelihood, a scalar.
 * @throws OmaiError with code `shape` when the paths and times disagree, `value` for `exact` without a transition law,
 *   `not-implemented` for scalar noise on several coordinates.
 * @concept stochastic-differential-equations
 * @index function Euler-Maruyama transition log-likelihood of observed paths under an SDE.
 * @example
 * ```ts
 * import { eulerMaruyamaLogLikelihood } from 'omai-engine/stochastic'
 * import { add, item, zeros } from 'omai-engine/tensor'
 * // Brownian motion with unit volatility: a step of 1 from 0 has density exp(-1/2) / sqrt(2 pi).
 * const drift = (_t, y) => zeros(y.shape)
 * const diffusion = (_t, y) => add(zeros(y.shape), 1)
 * item(eulerMaruyamaLogLikelihood({ drift, diffusion }, [[0, 1]], [0, 1])) // => -1.4189385332046727
 * ```
 */
export function eulerMaruyamaLogLikelihood(
  sde: Sde,
  paths: TensorLike,
  times: TimesLike,
  options: EulerMaruyamaOptions = {},
): Value {
  const t = asTimes(times, 'eulerMaruyamaLogLikelihood')
  const x = asFloat(asTensor(paths))
  if (x.shape.length < 2 || x.shape[1] !== t.length) {
    throw new OmaiError(
      'shape',
      `eulerMaruyamaLogLikelihood: paths must be [paths, ${t.length} times, ...state], got [${x.shape.join(', ')}]`,
    )
  }
  if (t.length < 2) throw new OmaiError('value', 'eulerMaruyamaLogLikelihood: need at least two observation times')
  const exact = options.exact ?? false
  const transition = (sde as Partial<Diffusion>).transition
  if (exact && transition === undefined) {
    throw new OmaiError('value', 'eulerMaruyamaLogLikelihood: exact needs a diffusion with a transition law')
  }
  const ito = (sde.calculus ?? 'ito') === 'ito' || exact ? sde : convertCalculus(sde)
  if (options.autonomous === true && !exact) {
    // One evaluation of the coefficients on every transition: the start states of all the paths and steps as rows.
    const steps = t.length - 1
    const rows = (x.shape[0] ?? 0) * steps
    const state = x.shape.slice(2)
    const start = reshape(sliceAxis(x, 1, 0, steps), [rows, ...state])
    const next = reshape(sliceAxis(x, 1, 1, steps + 1), [rows, ...state])
    const dt = reshape(tile(fromVector(stepsOf(t)), [x.shape[0] ?? 0]), [rows, ...state.map(() => 1)])
    return sum(stepLaw(ito, Number.NaN, start, dt).logProb(next))
  }
  let total: Value | undefined
  for (let k = 0; k < t.length - 1; k++) {
    const y = valuesAt(x, k)
    const next = valuesAt(x, k + 1)
    const dt = (t[k + 1] ?? 0) - (t[k] ?? 0)
    const law = exact && transition !== undefined ? transition(y, dt) : stepLaw(ito, t[k] ?? 0, y, dt)
    const term = sum(law.logProb(next))
    total = total === undefined ? term : add(total, term)
  }
  return total as Value
}
