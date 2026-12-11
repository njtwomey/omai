/**
 * The interpolant paths of flow matching: x_t = a(t) x_0 + b(t) x_1 with noise x_0 at t = 0 and data x_1 at t = 1, so
 * the conditional target velocity is a'(t) x_0 + b'(t) x_1. The straight (rectified-flow) path, the trigonometric
 * path of Albergo and Vanden-Eijnden, and any diffusion {@link NoiseSchedule} read backwards (a = sigma, b = alpha at the
 * diffusion time u = tMax - (tMax - tMin) t) are given as the four functions of time that the batch builders, the exact
 * mixture velocity and the few-step losses all share.
 */

import type { NoiseSchedule } from './diffusion-models.ts'

/**
 * The path between noise and data: 'linear' (a = 1 - t, b = t), 'trigonometric' (a = cos(pi t / 2), b = sin(pi t / 2),
 * variance preserving) or a diffusion noise schedule run backwards.
 *
 * @index structure A flow-matching path: linear, trigonometric or a diffusion schedule read backwards.
 */
export type FlowPath = 'linear' | 'trigonometric' | NoiseSchedule

/** The coefficients of x_t = noise(t) x_0 + data(t) x_1 and their time derivatives, for t in [0, 1]. */
export interface FlowPathCoefficients {
  readonly name: string
  /** a(t), the weight of the noise sample x_0. */
  noise(t: number): number
  /** b(t), the weight of the data sample x_1. */
  data(t: number): number
  /** a'(t). */
  dNoise(t: number): number
  /** b'(t). */
  dData(t: number): number
}

/**
 * The coefficients of a path and their derivatives.
 *
 * For a schedule, the diffusion time is u = tMax - (tMax - tMin) t (so t = 0 is the schedule's terminal noise and t = 1
 * its smallest time), a(t) = sigma(u), b(t) = alpha(u); the derivatives use d alpha / du = f alpha and d sigma / du =
 * (g^2 + 2 f sigma^2) / (2 sigma) from the schedule's drift f and squared diffusion g^2, times du / dt.
 *
 * @param path - The path.
 * @param options - `sigmaMin` for the linear path (a = 1 - (1 - sigmaMin) t, as the flow-matching paper, default 0).
 * @returns The four functions of time.
 * @concept flow-matching
 * @index function The coefficients a(t), b(t) of a flow-matching path and their derivatives.
 * @example
 * ```ts
 * import { flowPathCoefficients } from 'omai-engine/stochastic'
 * const c = flowPathCoefficients('trigonometric')
 * [c.noise(0), c.data(1), Math.abs(c.dData(0) - Math.PI / 2) < 1e-12] // => [1, 1, true]
 * ```
 */
export function flowPathCoefficients(
  path: FlowPath,
  options: { readonly sigmaMin?: number } = {},
): FlowPathCoefficients {
  if (path === 'linear') {
    const k = 1 - (options.sigmaMin ?? 0)
    return { name: 'linear', noise: (t) => 1 - k * t, data: (t) => t, dNoise: () => -k, dData: () => 1 }
  }
  if (path === 'trigonometric') {
    const w = Math.PI / 2
    return {
      name: 'trigonometric',
      noise: (t) => Math.cos(w * t),
      data: (t) => Math.sin(w * t),
      dNoise: (t) => -w * Math.sin(w * t),
      dData: (t) => w * Math.cos(w * t),
    }
  }
  const span = path.tMax - path.tMin
  const u = (t: number): number => path.tMax - span * Math.min(Math.max(t, 0), 1)
  const dSigma = (v: number): number => {
    const s = path.sigma(v)
    return s === 0 ? 0 : (path.diffusionSquared(v) + 2 * path.drift(v) * s * s) / (2 * s)
  }
  return {
    name: path.name,
    noise: (t) => path.sigma(u(t)),
    data: (t) => path.alpha(u(t)),
    dNoise: (t) => -span * dSigma(u(t)),
    dData: (t) => -span * path.drift(u(t)) * path.alpha(u(t)),
  }
}
