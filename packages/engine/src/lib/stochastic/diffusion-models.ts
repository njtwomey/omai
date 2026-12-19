/**
 * Diffusion models as generative models (as opposed to the SDE solvers of `sde.ts`): the noise schedules (linear,
 * cosine, sigmoid, the discrete DDPM betas, the variance-exploding and EDM ones) each with its signal scale alpha(t),
 * noise scale sigma(t), log signal-to-noise ratio and the drift and diffusion of the equivalent forward SDE; the
 * variance-preserving and variance-exploding SDEs with their closed-form marginals and reverse-time form; the forward
 * process sampler q(x_t | x_0); the training losses with their weightings (L_simple, SNR-plus-one, truncated and
 * min-SNR, the ELBO, EDM's); classifier and classifier-free guidance; and the exact score of a Gaussian mixture under the
 * forward process, a planted truth against which samplers and trained networks can be verified. The reverse samplers
 * and the trainable network are in `diffusion-samplers.ts`.
 *
 * @index module Diffusion models: noise schedules, forward process, losses, guidance, exact mixture score.
 */

import { OmaiError } from '../base/index.ts'
import { odeint, rk4 } from '../dynamics/ode/index.ts'
import { eigh, slogdet, solve } from '../numerics/linalg/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import {
  add,
  asFloat,
  asTensor,
  bincount,
  cast,
  clip,
  cumsum,
  div,
  einsum,
  exp,
  eye,
  full,
  greater,
  item,
  linspace,
  log,
  logsumexp,
  matmul,
  max,
  maximum,
  mean,
  min,
  minimum,
  mul,
  neg,
  ones,
  promoteFloat,
  reshape,
  searchsorted,
  segmentSum,
  sliceAxis,
  softmax,
  sqrt,
  square,
  squeeze,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  toVector,
  type Value,
  zeros,
  zerosLike,
} from '../tensor/index.ts'
import { type FlowPath, flowPathCoefficients } from './flow-paths.ts'
import type { Sde } from './sde.ts'

// --- Schedules -------------------------------------------------------------------------------------------------------

/**
 * A noise schedule: the process x_t = alpha(t) x_0 + sigma(t) epsilon over t in (0, 1], with the log signal-to-noise
 * ratio and the drift f(t) = d log alpha / dt and squared diffusion g^2(t) = d sigma^2/dt - 2 f(t) sigma^2 of the forward
 * SDE dx = f(t) x dt + g(t) dw that has these marginals. `kind` is 'vp' (variance preserving: alpha^2 + sigma^2 = 1) or
 * 've' (variance exploding: alpha = 1).
 *
 * @concept diffusion-models
 *
 * @index structure A diffusion noise schedule: signal and noise scales, log-SNR, forward drift.
 */
export interface NoiseSchedule {
  readonly name: string
  readonly kind: 'vp' | 've'
  /** The smallest time a sampler visits before its final step to zero noise. */
  readonly tMin: number
  /** The time sampling starts from. */
  readonly tMax: number
  alpha(t: number): number
  sigma(t: number): number
  /** log(alpha^2 / sigma^2), decreasing in t (plus infinity where sigma is zero). */
  logSnr(t: number): number
  /** f(t) = d log alpha / dt. */
  drift(t: number): number
  /** g^2(t) = d sigma^2 / dt - 2 f(t) sigma^2. */
  diffusionSquared(t: number): number
}

/** What defines a schedule; the derivatives default to central differences. */
export interface ScheduleSpec {
  readonly name: string
  readonly kind: 'vp' | 've'
  readonly tMin: number
  readonly tMax: number
  alpha(t: number): number
  sigma(t: number): number
  /** d log alpha / dt, when known in closed form. */
  dLogAlpha?(t: number): number
  /** d sigma^2 / dt, when known in closed form. */
  dSigma2?(t: number): number
}

/**
 * Build a {@link NoiseSchedule} from its alpha and sigma, deriving the log-SNR, drift and squared diffusion (the
 * derivatives by central differences unless the spec gives them).
 *
 * @param spec - Name, kind, time range, alpha, sigma and optionally their derivatives.
 * @returns The schedule.
 * @index function Build a custom diffusion noise schedule from its alpha and sigma.
 * @example
 * ```ts
 * import { defineSchedule } from 'omai-engine/stochastic'
 * const s = defineSchedule({ name: 've', kind: 've', tMin: 0.01, tMax: 1, alpha: () => 1, sigma: (t) => t })
 * Math.abs(s.diffusionSquared(0.5) - 1) < 1e-8 // => true
 * ```
 */
export function defineSchedule(spec: ScheduleSpec): NoiseSchedule {
  const h = 1e-6
  const dLogAlpha =
    spec.dLogAlpha ?? ((t: number) => (Math.log(spec.alpha(t + h)) - Math.log(spec.alpha(t - h))) / (2 * h))
  const dSigma2 = spec.dSigma2 ?? ((t: number) => (spec.sigma(t + h) ** 2 - spec.sigma(t - h) ** 2) / (2 * h))
  return {
    name: spec.name,
    kind: spec.kind,
    tMin: spec.tMin,
    tMax: spec.tMax,
    alpha: spec.alpha,
    sigma: spec.sigma,
    logSnr: (t) => 2 * (Math.log(spec.alpha(t)) - Math.log(spec.sigma(t))),
    drift: dLogAlpha,
    diffusionSquared: (t) => dSigma2(t) - 2 * dLogAlpha(t) * spec.sigma(t) ** 2,
  }
}

/**
 * The linear variance-preserving schedule of the VP-SDE (Song et al., 2021): beta(t) = betaMin + t (betaMax - betaMin),
 * alpha(t) = exp(-(t^2 (betaMax - betaMin) / 4 + t betaMin / 2)), sigma^2 = 1 - alpha^2; the continuous limit of DDPM's
 * linear betas.
 *
 * @param options - betaMin (default 0.1) and betaMax (default 20).
 * @returns The schedule, with `drift(t) = -beta(t) / 2` and `diffusionSquared(t) = beta(t)`.
 * @concept diffusion-models
 * @index function Linear-beta variance-preserving noise schedule of the VP-SDE.
 * @example
 * ```ts
 * import { linearSchedule } from 'omai-engine/stochastic'
 * const s = linearSchedule()
 * Math.abs(s.diffusionSquared(0.5) - (0.1 + 0.5 * 19.9)) < 1e-12 // => true
 * ```
 */
export function linearSchedule(options: { readonly betaMin?: number; readonly betaMax?: number } = {}): NoiseSchedule {
  const [b0, b1] = [options.betaMin ?? 0.1, options.betaMax ?? 20]
  const beta = (t: number): number => b0 + t * (b1 - b0)
  const logAlpha = (t: number): number => -(0.25 * t * t * (b1 - b0) + 0.5 * t * b0)
  return defineSchedule({
    name: 'linear',
    kind: 'vp',
    tMin: 1e-3,
    tMax: 1,
    alpha: (t) => Math.exp(logAlpha(t)),
    sigma: (t) => Math.sqrt(-Math.expm1(2 * logAlpha(t))),
    dLogAlpha: (t) => -0.5 * beta(t),
    dSigma2: (t) => 2 * Math.exp(2 * logAlpha(t)) * 0.5 * beta(t),
  })
}

/** The floor on alpha-bar of the cosine and sigmoid schedules, so alpha stays positive and x0 predictions stay finite. */
const ALPHA_BAR_FLOOR = 1e-5

/**
 * The cosine schedule (Nichol and Dhariwal, 2021): alpha-bar(t) = cos^2((t + s) / (1 + s) pi / 2) / cos^2(s / (1 + s)
 * pi / 2), with alpha-bar floored at 1e-5 (so sampling starts at t = 0.998 where alpha is small but positive).
 *
 * @param options - s, the offset that keeps beta small near zero (default 0.008).
 * @returns The schedule.
 * @index function Cosine variance-preserving noise schedule (Nichol and Dhariwal).
 * @example
 * ```ts
 * import { cosineSchedule } from 'omai-engine/stochastic'
 * Math.abs(cosineSchedule().alpha(0) - 1) < 1e-12 // => true
 * ```
 */
export function cosineSchedule(options: { readonly s?: number } = {}): NoiseSchedule {
  const s = options.s ?? 0.008
  const angle = (t: number): number => (((t + s) / (1 + s)) * Math.PI) / 2
  const f0 = Math.cos(angle(0)) ** 2
  const alphaBar = (t: number): number => Math.max(Math.cos(angle(t)) ** 2 / f0, ALPHA_BAR_FLOOR)
  const dAngle = Math.PI / (2 * (1 + s))
  return defineSchedule({
    name: 'cosine',
    kind: 'vp',
    tMin: 1e-3,
    tMax: 0.998,
    alpha: (t) => Math.sqrt(alphaBar(t)),
    sigma: (t) => Math.sqrt(1 - alphaBar(t)),
    dLogAlpha: (t) => -Math.tan(angle(t)) * dAngle,
    dSigma2: (t) => 2 * alphaBar(t) * Math.tan(angle(t)) * dAngle,
  })
}

/**
 * The sigmoid schedule (Jabri et al., 2022): alpha-bar(t) = (sigmoid(end / tau) - sigmoid((t (end - start) + start) /
 * tau)) / (sigmoid(end / tau) - sigmoid(start / tau)), floored at 1e-5.
 *
 * @param options - start (default -3), end (default 3) and tau (default 1).
 * @returns The schedule.
 * @index function Sigmoid variance-preserving noise schedule.
 * @example
 * ```ts
 * import { sigmoidSchedule } from 'omai-engine/stochastic'
 * Math.abs(sigmoidSchedule().alpha(0) - 1) < 1e-12 // => true
 * ```
 */
export function sigmoidSchedule(
  options: { readonly start?: number; readonly end?: number; readonly tau?: number } = {},
): NoiseSchedule {
  const [start, end, tau] = [options.start ?? -3, options.end ?? 3, options.tau ?? 1]
  const sig = (x: number): number => 1 / (1 + Math.exp(-x))
  const [vStart, vEnd] = [sig(start / tau), sig(end / tau)]
  const alphaBar = (t: number): number =>
    Math.max((vEnd - sig((t * (end - start) + start) / tau)) / (vEnd - vStart), ALPHA_BAR_FLOOR)
  return defineSchedule({
    name: 'sigmoid',
    kind: 'vp',
    tMin: 1e-3,
    tMax: 0.999,
    alpha: (t) => Math.sqrt(alphaBar(t)),
    sigma: (t) => Math.sqrt(1 - alphaBar(t)),
  })
}

/**
 * DDPM's discrete linear betas (Ho et al., 2020): `n` values from `start` to `end`.
 *
 * @param n - The number of steps (default 1000).
 * @param options - start (default 1e-4) and end (default 0.02).
 * @returns The betas.
 * @example
 * ```ts
 * import { linearBetas } from 'omai-engine/stochastic'
 * linearBetas(3, { start: 0, end: 1 }) // => [0, 0.5, 1]
 * ```
 */
export function linearBetas(n = 1000, options: { readonly start?: number; readonly end?: number } = {}): number[] {
  const [a, b] = [options.start ?? 1e-4, options.end ?? 0.02]
  return Array.from({ length: n }, (_, i) => (n === 1 ? a : a + ((b - a) * i) / (n - 1)))
}

/**
 * The discrete cosine betas of Nichol and Dhariwal: beta_i = min(1 - alpha-bar(i / n) / alpha-bar((i - 1) / n), 0.999).
 *
 * @param n - The number of steps.
 * @param options - s (default 0.008) and the clip (default 0.999).
 * @returns The betas.
 * @example
 * ```ts
 * import { cosineBetas } from 'omai-engine/stochastic'
 * cosineBetas(1000).length // => 1000
 * ```
 */
export function cosineBetas(n: number, options: { readonly s?: number; readonly clip?: number } = {}): number[] {
  const s = options.s ?? 0.008
  const fn = (t: number): number => Math.cos(((t + s) / (1 + s)) * (Math.PI / 2)) ** 2
  return Array.from({ length: n }, (_, i) => Math.min(1 - fn((i + 1) / n) / fn(i / n), options.clip ?? 0.999))
}

/**
 * A discrete DDPM schedule as a continuous one: step i of n sits at t = i / n, alpha-bar_i = prod_{j <= i} (1 - beta_j),
 * and log alpha-bar is interpolated linearly in between, so the schedule is exact at the grid points and a sampler on
 * those points is DDPM itself.
 *
 * @param betas - The betas of the n steps.
 * @returns The schedule, with tMin = 1 / n and tMax = 1.
 * @throws OmaiError with code `value` for a beta outside [0, 1).
 * @index function Noise schedule from a list of discrete DDPM betas.
 * @example
 * ```ts
 * import { discreteSchedule, linearBetas } from 'omai-engine/stochastic'
 * const betas = linearBetas(10, { start: 0.1, end: 0.1 })
 * Math.abs(discreteSchedule(betas).alpha(0.1) ** 2 - 0.9) < 1e-14 // => true
 * ```
 */
export function discreteSchedule(betas: TensorLike): NoiseSchedule {
  const betasFlat = toVector(betas, 'discreteSchedule')
  const n = betasFlat.length
  const logBar = [0]
  for (const b of betasFlat) {
    if (!(b >= 0 && b < 1)) throw new OmaiError('value', 'discreteSchedule: betas must lie in [0, 1)')
    logBar.push((logBar[logBar.length - 1] ?? 0) + Math.log1p(-b))
  }
  const at = (t: number): number => {
    const u = Math.min(Math.max(t, 0), 1) * n
    const i = Math.min(Math.floor(u), n - 1)
    const w = u - i
    return (logBar[i] ?? 0) * (1 - w) + (logBar[i + 1] ?? 0) * w
  }
  const slope = (t: number): number => {
    const i = Math.min(Math.floor(Math.min(Math.max(t, 0), 1) * n), n - 1)
    return ((logBar[i + 1] ?? 0) - (logBar[i] ?? 0)) * n
  }
  return defineSchedule({
    name: 'discrete',
    kind: 'vp',
    tMin: 1 / n,
    tMax: 1,
    alpha: (t) => Math.exp(0.5 * at(t)),
    sigma: (t) => Math.sqrt(-Math.expm1(at(t))),
    dLogAlpha: (t) => 0.5 * slope(t),
    dSigma2: (t) => -Math.exp(at(t)) * slope(t),
  })
}

/**
 * The variance-exploding schedule of the VE-SDE (Song et al., 2021): alpha = 1 and sigma(t) = sigmaMin
 * (sigmaMax / sigmaMin)^t, the noise scales of NCSN.
 *
 * @param options - sigmaMin (default 0.01) and sigmaMax (default 50).
 * @returns The schedule, with zero drift and `diffusionSquared(t) = 2 sigma(t)^2 log(sigmaMax / sigmaMin)`.
 * @index function Variance-exploding noise schedule (NCSN, sigma from min to max).
 * @example
 * ```ts
 * import { veSchedule } from 'omai-engine/stochastic'
 * veSchedule({ sigmaMin: 1, sigmaMax: 100 }).sigma(0.5) // => 10
 * ```
 */
export function veSchedule(options: { readonly sigmaMin?: number; readonly sigmaMax?: number } = {}): NoiseSchedule {
  const [lo, hi] = [options.sigmaMin ?? 0.01, options.sigmaMax ?? 50]
  const rate = Math.log(hi / lo)
  return defineSchedule({
    name: 've',
    kind: 've',
    tMin: 1e-3,
    tMax: 1,
    alpha: () => 1,
    sigma: (t) => lo * (hi / lo) ** t,
    dLogAlpha: () => 0,
    dSigma2: (t) => 2 * rate * (lo * (hi / lo) ** t) ** 2,
  })
}

/**
 * The EDM parameterisation of Karras et al. (2022): the time is the noise scale itself, sigma(t) = t and alpha = 1, over
 * [sigmaMin, sigmaMax].
 *
 * @param options - sigmaMin (default 0.002) and sigmaMax (default 80).
 * @returns The schedule.
 * @index function EDM noise schedule where the time is the noise scale.
 * @example
 * ```ts
 * import { edmSchedule } from 'omai-engine/stochastic'
 * edmSchedule().sigma(3) // => 3
 * ```
 */
export function edmSchedule(options: { readonly sigmaMin?: number; readonly sigmaMax?: number } = {}): NoiseSchedule {
  return defineSchedule({
    name: 'edm',
    kind: 've',
    tMin: options.sigmaMin ?? 0.002,
    tMax: options.sigmaMax ?? 80,
    alpha: () => 1,
    sigma: (t) => t,
    dLogAlpha: () => 0,
    dSigma2: (t) => 2 * t,
  })
}

/**
 * The signal-to-noise ratio alpha^2 / sigma^2 of a schedule at a time: large near clean data, small near pure noise.
 *
 * @param schedule - The noise schedule.
 * @param t - The time.
 * @returns exp of the schedule's log-SNR at `t`.
 * @index function Signal-to-noise ratio of a noise schedule at a time.
 * @example
 * ```ts
 * import { linearSchedule, snr } from 'omai-engine/stochastic'
 * const schedule = linearSchedule()
 * snr(schedule, 0.1) > snr(schedule, 0.9) // => true
 * ```
 */
export function snr(schedule: NoiseSchedule, t: number): number {
  return Math.exp(schedule.logSnr(t))
}

/**
 * The preconditioning of EDM (Karras et al., 2022, table 1) for a network F: the denoiser is D(x, sigma) = c_skip x +
 * c_out F(c_in x, c_noise), with c_skip = sigmaData^2 / (sigma^2 + sigmaData^2), c_out = sigma sigmaData /
 * sqrt(sigma^2 + sigmaData^2), c_in = 1 / sqrt(sigma^2 + sigmaData^2) and c_noise = log(sigma) / 4, which keep the
 * network's inputs and targets at unit variance at every noise level.
 *
 * @param sigma - The noise level.
 * @param sigmaData - The data's standard deviation (default 0.5).
 * @returns The four coefficients.
 * @index function EDM preconditioning of a network: skip, output and input scalings.
 * @example
 * ```ts
 * import { edmPreconditioning } from 'omai-engine/stochastic'
 * edmPreconditioning(0.5, 0.5).cSkip // => 0.5
 * ```
 */
export function edmPreconditioning(
  sigma: number,
  sigmaData = 0.5,
): { readonly cSkip: number; readonly cOut: number; readonly cIn: number; readonly cNoise: number } {
  const total = sigma * sigma + sigmaData * sigmaData
  return {
    cSkip: (sigmaData * sigmaData) / total,
    cOut: (sigma * sigmaData) / Math.sqrt(total),
    cIn: 1 / Math.sqrt(total),
    cNoise: Math.log(sigma) / 4,
  }
}

/**
 * EDM's training noise levels: log sigma ~ Normal(pMean, pStd).
 *
 * @param k - The random key.
 * @param n - The number of levels.
 * @param options - pMean (default -1.2) and pStd (default 1.2).
 * @returns The noise levels `[n]`.
 * @example
 * ```ts
 * import { edmNoiseLevels } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * edmNoiseLevels(key(0), 5).length // => 5
 * ```
 */
export function edmNoiseLevels(
  k: Key,
  n: number,
  options: { readonly pMean?: number; readonly pStd?: number } = {},
): number[] {
  const z = normal(k, [n]).data
  return Array.from(z, (v) => Math.exp((options.pMean ?? -1.2) + (options.pStd ?? 1.2) * v))
}

/** How a sampler spaces its times between tMax and tMin. */
export type TimeSpacing = 'uniform' | 'quadratic' | 'logSnr' | 'karras'

/** Bisection of a monotone function for the argument at which it reaches a target. */
function invert(f: (t: number) => number, target: number, lo: number, hi: number): number {
  const increasing = f(hi) > f(lo)
  let [a, b] = [lo, hi]
  for (let i = 0; i < 200; i++) {
    const mid = 0.5 * (a + b)
    if (f(mid) < target === increasing) a = mid
    else b = mid
  }
  return 0.5 * (a + b)
}

/**
 * The time at which the schedule has a given log-SNR (by bisection; the log-SNR decreases in t).
 *
 * @param schedule - The schedule.
 * @param logSnr - The target log-SNR.
 * @returns The time in [tMin / 100, tMax].
 * @example
 * ```ts
 * import { linearSchedule, timeAtLogSnr } from 'omai-engine/stochastic'
 * const s = linearSchedule()
 * Math.abs(timeAtLogSnr(s, s.logSnr(0.3)) - 0.3) < 1e-9 // => true
 * ```
 */
export function timeAtLogSnr(schedule: NoiseSchedule, logSnr: number): number {
  return invert((t) => schedule.logSnr(t), logSnr, schedule.tMin / 100, schedule.tMax)
}

/**
 * The times of a sampler: `n` points from tMax down to tMin by the chosen spacing, then 0 (clean data) as the final
 * point, so a sampler takes `n` steps and ends at zero noise. Uniform in t, quadratic (the DDIM paper's, finer near the
 * data), uniform in log-SNR (DPM-Solver's recommendation), or Karras's rho = 7 spacing in sigma.
 *
 * @param schedule - The schedule.
 * @param n - The number of steps.
 * @param options - spacing (default 'uniform').
 * @returns `n + 1` decreasing times ending in 0.
 * @index function Times a sampler visits: uniform, quadratic, log-SNR or Karras spacing.
 * @example
 * ```ts
 * import { linearSchedule, samplerTimes } from 'omai-engine/stochastic'
 * samplerTimes(linearSchedule(), 2).length // => 3
 * ```
 */
export function samplerTimes(
  schedule: NoiseSchedule,
  n: number,
  options: { readonly spacing?: TimeSpacing } = {},
): number[] {
  if (!(n >= 1)) throw new OmaiError('value', 'samplerTimes: need at least one step')
  const [hi, lo] = [schedule.tMax, schedule.tMin]
  const u = (i: number): number => (n === 1 ? 0 : i / (n - 1))
  const points = Array.from({ length: n }, (_, i): number => {
    switch (options.spacing ?? 'uniform') {
      case 'uniform':
        return hi + (lo - hi) * u(i)
      case 'quadratic':
        return lo + (hi - lo) * (1 - u(i)) ** 2
      case 'logSnr':
        return timeAtLogSnr(schedule, schedule.logSnr(hi) + (schedule.logSnr(lo) - schedule.logSnr(hi)) * u(i))
      case 'karras': {
        const [sHi, sLo, rho] = [schedule.sigma(hi), schedule.sigma(lo), 7]
        const sigma = (sHi ** (1 / rho) + u(i) * (sLo ** (1 / rho) - sHi ** (1 / rho))) ** rho
        return invert((t) => schedule.sigma(t), sigma, lo / 100, hi)
      }
      default:
        throw new OmaiError('value', `samplerTimes: unknown spacing ${String(options.spacing)}`)
    }
  })
  return [...points, 0]
}

// --- Forward process -------------------------------------------------------------------------------------------------

/**
 * The mean multiplier alpha and standard deviation sigma of q(x_t | x_0) at a time: x_t is alpha x_0 plus sigma times
 * standard normal noise.
 *
 * @param schedule - The noise schedule.
 * @param t - The time.
 * @returns `{ alpha, sigma }`.
 * @index function Signal and noise scales of the forward process at a time.
 * @example
 * ```ts
 * import { edmSchedule, forwardMarginal } from 'omai-engine/stochastic'
 * forwardMarginal(edmSchedule(), 1) // => { alpha: 1, sigma: 1 }
 * ```
 */
export function forwardMarginal(
  schedule: NoiseSchedule,
  t: number,
): { readonly alpha: number; readonly sigma: number } {
  return { alpha: schedule.alpha(t), sigma: schedule.sigma(t) }
}

/** A per-sample column of numbers shaped to broadcast against `ref` (`[N, 1, ...]`), or a scalar for one number. */
function column(values: number | readonly number[], ref: Value): Value {
  if (typeof values === 'number') return tensor(values)
  return reshape(tensor([...values]), [values.length, ...ref.shape.slice(1).map(() => 1)])
}

/** The result of {@link forwardSample}. */
export interface ForwardSample {
  /** x_t = alpha x_0 + sigma epsilon. */
  readonly xt: Value
  readonly noise: Value
  readonly alpha: Value
  readonly sigma: Value
}

/**
 * Sample the forward process q(x_t | x_0) = N(alpha(t) x_0, sigma(t)^2 I) in one step.
 *
 * @param schedule - The schedule.
 * @param x0 - Clean samples `[N, ...]`.
 * @param t - A time for all samples, or one per sample `[N]`.
 * @param k - The random key.
 * @returns x_t, the noise that made it, and alpha and sigma shaped to broadcast against x0.
 * @concept diffusion-models
 * @index function Noise clean samples to a time in one step: q(x_t | x_0).
 * @example
 * ```ts
 * import { forwardSample, linearSchedule } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * forwardSample(linearSchedule(), [[1, 1]], 0.5, key(0)).xt.shape // => [1, 2]
 * ```
 */
export function forwardSample(
  schedule: NoiseSchedule,
  x0: TensorLike,
  t: number | readonly number[],
  k: Key,
): ForwardSample {
  const [x] = promoteFloat(x0) as [Value]
  const noise = normal(k, [...x.shape])
  const times = typeof t === 'number' ? t : [...t]
  const [alpha, sigma] = [
    column(typeof times === 'number' ? schedule.alpha(times) : times.map((u) => schedule.alpha(u)), x),
    column(typeof times === 'number' ? schedule.sigma(times) : times.map((u) => schedule.sigma(u)), x),
  ]
  return { xt: add(mul(alpha, x), mul(sigma, noise)), noise, alpha, sigma }
}

/**
 * The variance-preserving SDE dx = -beta(t) x / 2 dt + sqrt(beta(t)) dw (Song et al., 2021) with its closed-form
 * marginal, as an {@link Sde} for the library's solvers (`reverseSde` and `probabilityFlow` of `sde.ts` take it with a score) and the
 * schedule it comes from.
 *
 * @param options - betaMin and betaMax of the linear schedule (defaults 0.1 and 20).
 * @returns The forward SDE (`drift`, `diffusion`) and the schedule.
 * @concept diffusion-models
 * @index function Variance-preserving SDE of a diffusion model, with reverse and flow forms.
 * @example
 * ```ts
 * import { vpSde } from 'omai-engine/stochastic'
 * vpSde().schedule.name // => 'linear'
 * ```
 */
export function vpSde(options: { readonly betaMin?: number; readonly betaMax?: number } = {}): DiffusionSde {
  return diffusionSde(linearSchedule(options))
}

/**
 * The variance-exploding SDE dx = sqrt(d sigma^2 / dt) dw with sigma(t) = sigmaMin (sigmaMax / sigmaMin)^t.
 *
 * @param options - sigmaMin and sigmaMax (defaults 0.01 and 50).
 * @returns As {@link vpSde}.
 * @index function Variance-exploding SDE of a diffusion model.
 * @example
 * ```ts
 * import { veSde } from 'omai-engine/stochastic'
 * veSde().schedule.kind // => 've'
 * ```
 */
export function veSde(options: { readonly sigmaMin?: number; readonly sigmaMax?: number } = {}): DiffusionSde {
  return diffusionSde(veSchedule(options))
}

/**
 * A forward diffusion SDE with the schedule whose marginals it has.
 *
 * @index structure A diffusion's forward SDE together with its noise schedule.
 */
export interface DiffusionSde extends Sde {
  readonly schedule: NoiseSchedule
}

function diffusionSde(schedule: NoiseSchedule): DiffusionSde {
  return {
    schedule,
    drift: (t, x) => mul(x, schedule.drift(t)),
    diffusion: (t, x) => mul(add(mul(x, 0), 1), Math.sqrt(schedule.diffusionSquared(t))),
    noise: 'diagonal',
  }
}

// --- Predictions, losses and weightings --------------------------------------------------------------------------------

/**
 * What a diffusion model's output estimates: the noise epsilon, the clean sample x0, the velocity v = alpha epsilon -
 * sigma x0 (variance-preserving schedules), or the score of the noisy marginal, -epsilon / sigma.
 */
export type DiffusionPrediction = 'epsilon' | 'x0' | 'v' | 'score'

/**
 * A model of the reverse process: a prediction for a batch `[N, ...]` of noisy samples at one time.
 *
 * @index structure A network function (x_t, t) giving a diffusion model's prediction.
 */
export type DiffusionModel = (xt: Value, t: number) => Value

/**
 * The clean-sample and noise estimates implied by a prediction at x_t = alpha x0 + sigma epsilon.
 *
 * @param prediction - What the model predicts.
 * @param output - The model output.
 * @param xt - The noisy samples.
 * @param alpha - The signal scale.
 * @param sigma - The noise scale.
 * @returns The estimates of x0 and epsilon.
 * @throws OmaiError with code `value` for the velocity of a variance-exploding schedule.
 * @concept diffusion-models
 * @index function Convert an epsilon, x0, v or score prediction to clean sample and noise.
 * @example
 * ```ts
 * import { toX0AndNoise } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * // x_t = 0.6 * 2 + 0.8 * 1 = 2: the noise estimate 1 gives x0 = 2.
 * toArray(toX0AndNoise('epsilon', [1], [2], 0.6, 0.8).x0) // => [2]
 * ```
 */
export function toX0AndNoise(
  prediction: DiffusionPrediction,
  output: TensorLike,
  xt: TensorLike,
  alpha: number,
  sigma: number,
): { readonly x0: Value; readonly noise: Value } {
  const [o, x] = promoteFloat(output, xt) as [Value, Value]
  switch (prediction) {
    case 'epsilon':
      return { noise: o, x0: div(sub(x, mul(o, sigma)), alpha) }
    case 'x0':
      return { x0: o, noise: div(sub(x, mul(o, alpha)), sigma) }
    case 'v': {
      if (Math.abs(alpha * alpha + sigma * sigma - 1) > 1e-6)
        throw new OmaiError('value', 'toX0AndNoise: the velocity needs a variance-preserving schedule')
      return { x0: sub(mul(x, alpha), mul(o, sigma)), noise: add(mul(x, sigma), mul(o, alpha)) }
    }
    case 'score':
      return { noise: mul(o, -sigma), x0: div(add(x, mul(o, sigma * sigma)), alpha) }
  }
}

/**
 * The model output in a prediction's parameterisation for given clean-sample and noise values at x_t = alpha x0 +
 * sigma epsilon: the inverse of {@link toX0AndNoise}. Epsilon returns the noise, x0 the clean sample, the velocity
 * alpha epsilon - sigma x0 and the score -epsilon / sigma.
 *
 * @param prediction - The parameterisation wanted.
 * @param x0 - The clean-sample value.
 * @param noise - The noise value.
 * @param alpha - The signal scale.
 * @param sigma - The noise scale.
 * @returns The output a model of that parameterisation would give.
 * @concept diffusion-models
 * @index function Diffusion model output in a parameterisation from x0 and noise.
 * @example
 * ```ts
 * import { fromX0AndNoise } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * // Velocity alpha eps - sigma x0 = 0.6 * 1 - 0.8 * 2.
 * toArray(fromX0AndNoise('v', [2], [1], 0.6, 0.8)) // => [-1]
 * ```
 */
export function fromX0AndNoise(
  prediction: DiffusionPrediction,
  x0: TensorLike,
  noise: TensorLike,
  alpha: number,
  sigma: number,
): Value {
  const [x, e] = promoteFloat(x0, noise) as [Value, Value]
  return targetOf(prediction, x, e, tensor(alpha), tensor(sigma))
}

/** How training errors are weighted across noise levels (the weight of the x0 error at time t). */
export type DiffusionWeighting = 'simple' | 'uniform' | 'snr-plus-one' | 'truncated-snr' | 'min-snr' | 'elbo' | 'edm'

/** Options of {@link x0ErrorWeight} and {@link weightedDiffusionLoss}. */
export interface WeightingOptions {
  /** The cap of 'min-snr' (default 5). */
  readonly gamma?: number
  /** The data's standard deviation, for 'edm' (default 0.5). */
  readonly sigmaData?: number
}

/**
 * The weight of the clean-sample error ||x0_hat - x0||^2 at time t, in Kingma's formulation of the diffusion objective:
 * 'simple' is the SNR (which makes the loss DDPM's epsilon-MSE, L_simple), 'uniform' is 1, 'snr-plus-one' SNR + 1 (the
 * velocity-MSE, Salimans and Ho), 'truncated-snr' max(SNR, 1), 'min-snr' min(SNR, gamma) (Hang et al., 2023), 'elbo'
 * |d SNR / dt| / 2 (the continuous-time evidence lower bound, Kingma et al., 2021) and 'edm' the weighting of Karras et al.
 * with the effective noise sigma / alpha.
 *
 * @param schedule - The schedule.
 * @param t - The time.
 * @param weighting - The weighting.
 * @param options - gamma and sigmaData.
 * @returns The weight.
 * @concept diffusion-models
 * @example
 * ```ts
 * import { linearSchedule, snr, x0ErrorWeight } from 'omai-engine/stochastic'
 * const s = linearSchedule()
 * Math.abs(x0ErrorWeight(s, 0.4, 'simple') - snr(s, 0.4)) < 1e-12 // => true
 * ```
 */
export function x0ErrorWeight(
  schedule: NoiseSchedule,
  t: number,
  weighting: DiffusionWeighting,
  options: WeightingOptions = {},
): number {
  const ratio = snr(schedule, t)
  switch (weighting) {
    case 'simple':
      return ratio
    case 'uniform':
      return 1
    case 'snr-plus-one':
      return ratio + 1
    case 'truncated-snr':
      return Math.max(ratio, 1)
    case 'min-snr':
      return Math.min(ratio, options.gamma ?? 5)
    case 'elbo': {
      const sigma2 = schedule.sigma(t) ** 2
      // d SNR / dt = SNR (2 f - (d sigma^2 / dt) / sigma^2), with d sigma^2 / dt = g^2 + 2 f sigma^2.
      const dLambda = 2 * schedule.drift(t) - (schedule.diffusionSquared(t) + 2 * schedule.drift(t) * sigma2) / sigma2
      return 0.5 * ratio * Math.abs(dLambda)
    }
    case 'edm': {
      const sd = options.sigmaData ?? 0.5
      const effective = schedule.sigma(t) / schedule.alpha(t)
      return (effective * effective + sd * sd) / (effective * sd) ** 2
    }
  }
}

/** The factor from a clean-sample error to the squared error of the model's own output at x_t. */
function errorFactor(prediction: DiffusionPrediction, alpha: number, sigma: number): number {
  switch (prediction) {
    case 'x0':
      return 1
    case 'epsilon':
      return (sigma * sigma) / (alpha * alpha)
    case 'v':
      return sigma * sigma
    case 'score':
      return sigma ** 4 / (alpha * alpha)
  }
}

/**
 * The target of a prediction at x_t = alpha x0 + sigma epsilon, per sample.
 *
 * @param prediction - What is predicted.
 * @param x0 - Clean samples.
 * @param noise - The noise.
 * @param alpha - The signal scales, shaped to broadcast.
 * @param sigma - The noise scales, shaped to broadcast.
 * @returns The target.
 */
function targetOf(prediction: DiffusionPrediction, x0: Value, noise: Value, alpha: Value, sigma: Value): Value {
  switch (prediction) {
    case 'epsilon':
      return noise
    case 'x0':
      return x0
    case 'v':
      return sub(mul(alpha, noise), mul(sigma, x0))
    case 'score':
      return neg(div(noise, sigma))
  }
}

/** Options of {@link weightedDiffusionLoss}. */
export interface DiffusionLossOptions extends WeightingOptions {
  /** What the model predicts (default 'epsilon'). */
  readonly prediction?: DiffusionPrediction
  /** The weighting across noise levels (default 'simple': L_simple, whatever the prediction). */
  readonly weighting?: DiffusionWeighting
}

/**
 * The diffusion training loss with a weighting across noise levels: the mean over samples of w(t) times the mean
 * squared error of the model's output against its target, where w converts the chosen weighting of the clean-sample
 * error ({@link x0ErrorWeight}) to the output's own units, so every prediction trains the same objective: with
 * 'simple' the epsilon-MSE of DDPM whichever of epsilon, x0, velocity or score the network outputs.
 *
 * @param output - The model output at x_t `[N, ...]`.
 * @param x0 - Clean samples `[N, ...]`.
 * @param noise - The noise that made x_t.
 * @param times - The time of each sample `[N]`.
 * @param schedule - The schedule.
 * @param options - The prediction, the weighting and their parameters.
 * @returns The scalar loss, differentiable in the output.
 * @concept diffusion-models
 * @index function Diffusion training loss: simple, min-SNR, ELBO or EDM weighting.
 * @example
 * ```ts
 * import { linearSchedule, weightedDiffusionLoss } from 'omai-engine/stochastic'
 * import { item } from 'omai-engine/tensor'
 * item(weightedDiffusionLoss([[1, 2]], [[0, 0]], [[1, 2]], [0.5], linearSchedule())) // => 0
 * ```
 */
export function weightedDiffusionLoss(
  output: TensorLike,
  x0: TensorLike,
  noise: TensorLike,
  times: TensorLike,
  schedule: NoiseSchedule,
  options: DiffusionLossOptions = {},
): Value {
  const timesFlat = toVector(times, 'weightedDiffusionLoss')
  return mean(diffusionSampleLosses(output, x0, noise, timesFlat, schedule, options))
}

/**
 * The weighted loss of each sample of a batch: the squared error against the prediction's target, averaged over the
 * sample's elements and times the weight of its noise level. Their mean is {@link weightedDiffusionLoss}.
 *
 * @param output - The network output, shaped like x0.
 * @param x0 - The clean samples.
 * @param noise - The noise drawn for them.
 * @param times - The time of each sample `[N]`.
 * @param schedule - The schedule.
 * @param options - The prediction, the weighting and their parameters.
 * @returns The losses `[N]`.
 * @concept diffusion-models
 * @index function The weighted denoising loss of each sample, not averaged.
 * @example
 * ```ts
 * import { diffusionSampleLosses, linearSchedule } from 'omai-engine/stochastic'
 * import { toFlat } from 'omai-engine/tensor'
 * // The first sample's noise is predicted exactly; the second is off by 3 in both elements.
 * const each = diffusionSampleLosses([[1, 2], [0, 0]], [[0, 0], [0, 0]], [[1, 2], [3, 3]], [0.5, 0.5], linearSchedule())
 * toFlat(each).map((v) => Math.round(Number(v))) // => [0, 9]
 * ```
 */
export function diffusionSampleLosses(
  output: TensorLike,
  x0: TensorLike,
  noise: TensorLike,
  times: TensorLike,
  schedule: NoiseSchedule,
  options: DiffusionLossOptions = {},
): Value {
  const timesFlat = toVector(times, 'diffusionSampleLosses')
  const [o, x, e] = promoteFloat(output, x0, noise) as [Value, Value, Value]
  const prediction = options.prediction ?? 'epsilon'
  const weighting = options.weighting ?? 'simple'
  const alpha = column(
    timesFlat.map((t) => schedule.alpha(t)),
    x,
  )
  const sigma = column(
    timesFlat.map((t) => schedule.sigma(t)),
    x,
  )
  const weights = timesFlat.map(
    (t) =>
      x0ErrorWeight(schedule, t, weighting, options) * errorFactor(prediction, schedule.alpha(t), schedule.sigma(t)),
  )
  const perElement = square(sub(o, targetOf(prediction, x, e, alpha, sigma)))
  const perSample = mean(reshape(perElement, [x.shape[0] ?? 1, -1]), 1)
  return mul(perSample, tensor(weights))
}

/** Per-sample losses averaged within bins of a noise level. */
export interface LossByLevel {
  /** The edges of the bins `[B + 1]`, increasing. */
  readonly edges: readonly number[]
  /** The mean loss of the samples in each bin `[B]`; NaN for a bin with none. */
  readonly loss: Value
  /** The number of samples in each bin `[B]`. */
  readonly count: Value
}

/**
 * Where a denoiser or a velocity network finds its problem hard: per-sample losses averaged within bins of the noise
 * level of each sample (a time, a sigma, a log signal-to-noise ratio). Bin k holds the levels from edge k up to but not
 * including edge k + 1; levels outside the edges go to the first or last bin.
 *
 * @param losses - The loss of each sample `[N]` (see {@link diffusionSampleLosses}).
 * @param levels - The noise level of each sample `[N]`.
 * @param edges - The edges of the bins `[B + 1]`, increasing.
 * @returns The mean loss and the number of samples of each bin.
 * @throws OmaiError with code `value` for edges that do not increase, and `shape` for losses and levels of different
 *   sizes.
 * @concept diffusion-models
 * @index function Per-sample losses averaged within bins of noise level.
 * @example
 * ```ts
 * import { lossByNoiseLevel } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * const r = lossByNoiseLevel([1, 3, 10], [0.1, 0.2, 0.9], [0, 0.5, 1])
 * toArray(r.loss) // => [2, 10]
 * toArray(r.count) // => [2, 1]
 * ```
 */
export function lossByNoiseLevel(losses: TensorLike, levels: TensorLike, edges: TensorLike): LossByLevel {
  const bounds = Array.from(toFlat(asTensor(edges)), Number)
  const bins = bounds.length - 1
  if (bins < 1 || bounds.some((b, i) => i > 0 && !(b > (bounds[i - 1] as number))))
    throw new OmaiError('value', 'lossByNoiseLevel: edges must be two or more increasing numbers')
  const [loss, level] = [asTensor(losses) as Tensor, asTensor(levels) as Tensor]
  if (loss.shape.length !== 1 || level.shape.length !== 1 || loss.shape[0] !== level.shape[0])
    throw new OmaiError(
      'shape',
      `lossByNoiseLevel: losses [${loss.shape}] and noise levels [${level.shape}] must be [N]`,
    )
  const at = clip(sub(searchsorted(tensor(bounds), level, 'right'), 1), 0, bins - 1)
  const index = cast(at, 'int32')
  const count = bincount(index, bins)
  return { edges: bounds, loss: div(segmentSum(loss, index, bins), count), count }
}

/** A training batch: noisy samples with the times, noise and targets that make the loss. */
export interface DiffusionBatch {
  readonly xt: Value
  readonly noise: Value
  readonly x0: Value
  /** The time of each sample. */
  readonly times: readonly number[]
}

/**
 * A training batch: a time per sample (uniform over [tMin, tMax], or EDM's log-normal noise levels for the `edm`
 * schedule), and x_t from the forward process.
 *
 * @param schedule - The schedule.
 * @param x0 - Clean samples `[N, ...]`.
 * @param k - The random key.
 * @param options - tMin and tMax (default the schedule's) and `logNormal` to draw sigma as EDM does (only for a schedule
 *   whose time is sigma).
 * @returns The batch.
 * @index function A noised training batch for a diffusion model: times and x_t.
 * @example
 * ```ts
 * import { diffusionBatch, linearSchedule } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * diffusionBatch(linearSchedule(), [[0, 0], [1, 1]], key(0)).times.length // => 2
 * ```
 */
export function diffusionBatch(
  schedule: NoiseSchedule,
  x0: TensorLike,
  k: Key,
  options: { readonly tMin?: number; readonly tMax?: number; readonly logNormal?: boolean } = {},
): DiffusionBatch {
  const [x] = promoteFloat(x0) as [Value]
  const n = x.shape[0] ?? 1
  const [kt, kn] = [key0(k, 0), key0(k, 1)]
  const [lo, hi] = [options.tMin ?? schedule.tMin, options.tMax ?? schedule.tMax]
  const times =
    options.logNormal === true ? edmNoiseLevels(kt, n) : Array.from(uniform(kt, [n]).data, (u) => lo + (hi - lo) * u)
  const f = forwardSample(schedule, x, times, kn)
  return { xt: f.xt, noise: f.noise, x0: x, times }
}

const key0 = (k: Key, i: number): Key => foldIn(k, i)

// --- Guidance ---------------------------------------------------------------------------------------------------------

/**
 * Classifier-free guidance (Ho and Salimans, 2021): extrapolate from the unconditional prediction toward the
 * conditional one, u + s (c - u). A scale of 1 is the conditional model; the paper's w is s - 1. Applies to any
 * prediction that is linear in the score (epsilon, score, and velocity).
 *
 * @param conditional - The conditional prediction.
 * @param unconditional - The unconditional prediction.
 * @param scale - The guidance scale s (default 1).
 * @returns The guided prediction.
 * @concept diffusion-models
 * @index function Combine conditional and unconditional predictions with a guidance scale.
 * @example
 * ```ts
 * import { classifierFreeGuidance } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(classifierFreeGuidance([2], [1], 3)) // => [4]
 * ```
 */
export function classifierFreeGuidance(conditional: TensorLike, unconditional: TensorLike, scale = 1): Value {
  const [c, u] = promoteFloat(conditional, unconditional) as [Value, Value]
  return add(u, mul(sub(c, u), scale))
}

/**
 * Classifier guidance in score form (Dhariwal and Nichol, 2021): the score plus the scaled gradient of a classifier's
 * log-probability of the label, grad_x log p(y | x_t), which tilts the marginal toward p(x_t) p(y | x_t)^s.
 *
 * @param score - The unconditional score.
 * @param classifierGradient - grad_x log p(y | x_t) from a classifier trained on noisy samples.
 * @param scale - The guidance scale (default 1).
 * @returns The guided score.
 * @example
 * ```ts
 * import { guidedScore } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(guidedScore([1], [2], 3)) // => [7]
 * ```
 */
export function guidedScore(score: TensorLike, classifierGradient: TensorLike, scale = 1): Value {
  const [s, g] = promoteFloat(score, classifierGradient) as [Value, Value]
  return add(s, mul(g, scale))
}

/**
 * Classifier guidance in noise form: epsilon_hat - s sigma_t grad_x log p(y | x_t) (the score is minus epsilon over sigma).
 *
 * @param noise - The unconditional noise prediction.
 * @param classifierGradient - grad_x log p(y | x_t).
 * @param sigma - The noise scale at the time.
 * @param scale - The guidance scale (default 1).
 * @returns The guided noise prediction.
 * @example
 * ```ts
 * import { guidedNoise } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(guidedNoise([1], [2], 0.5, 3)) // => [-2]
 * ```
 */
export function guidedNoise(noise: TensorLike, classifierGradient: TensorLike, sigma: number, scale = 1): Value {
  const [e, g] = promoteFloat(noise, classifierGradient) as [Value, Value]
  return sub(e, mul(g, sigma * scale))
}

/**
 * A classifier-free guided model from a conditional and an unconditional one (both predicting the same quantity).
 *
 * @param conditional - The conditional model.
 * @param unconditional - The unconditional model.
 * @param scale - The guidance scale.
 * @returns The guided model.
 * @index function Classifier-free guided model from a conditional and an unconditional one.
 * @example
 * ```ts
 * import { guidedModel } from 'omai-engine/stochastic'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(guidedModel(() => tensor([2]), () => tensor([1]), 3)(tensor([0]), 0.5)) // => [4]
 * ```
 */
export function guidedModel(conditional: DiffusionModel, unconditional: DiffusionModel, scale: number): DiffusionModel {
  return (x, t) => classifierFreeGuidance(conditional(x, t), unconditional(x, t), scale)
}

// --- A planted truth: a Gaussian mixture ----------------------------------------------------------------------------------

/**
 * The mixture a {@link GaussianMixtureTruth} is made of: Gaussian components that are round (one spread), axis-aligned (one
 * spread per axis) or tilted (a full covariance matrix each).
 */
export interface GaussianMixtureSpec {
  /** The component means `[K, D]`. */
  readonly means: TensorLike
  /**
   * The component standard deviations: one for all, one each `[K]`, or one per axis for each `[K, D]` (axis-aligned
   * components); default 0.3. Not together with `covariances`.
   */
  readonly stds?: number | TensorLike
  /** Full covariance matrices `[K, D, D]` (symmetric, positive definite), for components tilted against the axes. */
  readonly covariances?: TensorLike
  /** The mixture weights `[K]` (default equal), normalised. */
  readonly weights?: TensorLike
}

/**
 * A Gaussian mixture data distribution whose noised marginals are Gaussian mixtures again, so the score of every
 * noise level is exact: under x_t = alpha x0 + sigma epsilon, component k becomes N(alpha mu_k, alpha^2 Sigma_k +
 * sigma^2 I), with Sigma_k = s_k^2 I for round components, a diagonal matrix for axis-aligned ones and a full matrix for
 * tilted ones. A sampler run with this score must reproduce the data, which verifies the sampler independently of
 * any network, and a trained network can be compared with it.
 */
export interface GaussianMixtureTruth {
  readonly dim: number
  readonly components: number
  /** Draws `n` points and their component. */
  sample(k: Key, n: number): { readonly x: Tensor; readonly component: readonly number[] }
  /** log p_t(x), the log density of the noised marginal, per row. */
  logDensity(x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value
  /** grad_x log p_t(x), the exact score, per row. */
  score(x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value
  /** The posterior probability of each component given x_t `[N, K]`. */
  responsibilities(x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value
  /** grad_x log p_t(x | component k): the score of one component alone. */
  componentScore(k: number, x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value
  /**
   * The Bayes-optimal denoiser E[x_0 | x_t = x] `[N, d]` (Tweedie's formula, (x + sigma^2 score) / alpha): the best
   * squared-error prediction of the clean sample, at one time or a time per row. With alpha = 1 it is the optimal
   * denoising autoencoder under noise sigma; it is the optimal x_0 prediction of a diffusion model.
   */
  posteriorMean(x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value
  /**
   * The posterior covariance Cov[x_0 | x_t = x] `[N, d, d]`: the error of {@link GaussianMixtureTruth.posteriorMean}
   * and, divided by sigma^2 / alpha, its Jacobian in x (the sensitivity of the optimal denoiser).
   */
  posteriorCovariance(x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value
  /** The exact model in a parameterisation, for a sampler. */
  model(schedule: NoiseSchedule, prediction: DiffusionPrediction): DiffusionModel
  /** The exact model conditioned on one component (for guidance). */
  conditionalModel(k: number, schedule: NoiseSchedule, prediction: DiffusionPrediction): DiffusionModel
  /**
   * The law of the unknown coordinates given the known ones, p(x_unknown | x_known = values) at no noise, as a mixture
   * over the unknown coordinates: the components keep their spreads there (tilted ones take the Gaussian conditional,
   * their mean shifting with the known values), and their weights become proportional to weight times the density of the
   * known values under the component. The planted truth of inpainting.
   */
  conditional(known: { readonly mask: TensorLike; readonly values: TensorLike }): GaussianMixtureTruth
  /**
   * The exact marginal velocity E[x_1 - x_0 | x_t = x] (more generally E[a' x_0 + b' x_1 | x_t]) of a flow-matching
   * path from x_0 ~ N(0, I) at t = 0 to this mixture at t = 1, per row, at one time or a time per row. The default path
   * is the straight one.
   */
  velocity(x: TensorLike, t: number | readonly number[], path?: FlowPath): Value
  /**
   * The exact displacement x_t - x_r of the flow of {@link GaussianMixtureTruth.velocity} over [r, t], for points x at time r
   * (RK4, `steps` steps, default 32); `t < r` runs it backwards.
   */
  flowMap(x: TensorLike, r: number, t: number, options?: FlowMapOptions): Value
  /** The mean-flow average velocity u(x, r, t) = (x_t - x_r) / (t - r), the velocity itself when t = r. */
  averageVelocity(x: TensorLike, r: number, t: number, options?: FlowMapOptions): Value
}

/** Options of the exact flow map of a mixture: the path (default straight) and the RK4 steps (default 32). */
export interface FlowMapOptions {
  readonly path?: FlowPath
  readonly steps?: number
}

/**
 * The exact noised score of a Gaussian mixture, with round, axis-aligned or tilted components. See
 * {@link GaussianMixtureTruth}.
 *
 * @param spec - Means, standard deviations (one, one each, or one per axis for each) or full covariances, and weights.
 * @returns The truth.
 * @throws OmaiError with code `value` for no components, non-positive spreads or weights, covariances that are not
 *   positive definite, or standard deviations and covariances together.
 * @throws OmaiError with code `shape` for spreads or weights that do not fit the components.
 * @concept diffusion-models
 * @index function Exact noised score of a Gaussian mixture, to verify samplers and networks.
 * @example
 * ```ts
 * import { gaussianMixtureTruth, linearSchedule } from 'omai-engine/stochastic'
 * import { item, sum } from 'omai-engine/tensor'
 * // One standard normal: the score at x is -x at every noise level.
 * const t = gaussianMixtureTruth({ means: [[0]], stds: 1 })
 * Math.abs(item(sum(t.score([[2]], linearSchedule(), 0.5))) + 2) < 1e-12 // => true
 * ```
 *
 * The exact denoiser of a standard normal at x_t = 2, alpha = 0.6, sigma = 0.8: the mean is alpha x / (alpha^2 + sigma^2)
 * = 1.2 and the variance sigma^2 / (alpha^2 + sigma^2) = 0.64.
 *
 * ```ts
 * import { defineSchedule, gaussianMixtureTruth } from 'omai-engine/stochastic'
 * import { item, sum } from 'omai-engine/tensor'
 * const fixed = defineSchedule({ name: 'fixed', kind: 'vp', tMin: 0.5, tMax: 0.5, alpha: () => 0.6, sigma: () => 0.8 })
 * const t = gaussianMixtureTruth({ means: [[0]], stds: 1 })
 * Math.abs(item(sum(t.posteriorMean([[2]], fixed, 0.5))) - 1.2) < 1e-12 // => true
 * Math.abs(item(sum(t.posteriorCovariance([[2]], fixed, 0.5))) - 0.64) < 1e-12 // => true
 * ```
 *
 * A component with spreads 1 and 2 along the two axes: the score at (2, 2) divides each coordinate by its own variance
 * alpha^2 s^2 + sigma^2, here 1 and 2.08.
 *
 * ```ts
 * import { defineSchedule, gaussianMixtureTruth } from 'omai-engine/stochastic'
 * import { toFlat } from 'omai-engine/tensor'
 * const fixed = defineSchedule({ name: 'fixed', kind: 'vp', tMin: 0.5, tMax: 0.5, alpha: () => 0.6, sigma: () => 0.8 })
 * const t = gaussianMixtureTruth({ means: [[0, 0]], stds: [[1, 2]] })
 * const [a = 0, b = 0] = toFlat(t.score([[2, 2]], fixed, 0.5))
 * Math.abs(a + 2) < 1e-12 && Math.abs(b + 2 / 2.08) < 1e-12 // => true
 * ```
 */
export function gaussianMixtureTruth(spec: GaussianMixtureSpec): GaussianMixtureTruth {
  const means = asFloat(asTensor(spec.means))
  if (means.shape.length !== 2 || (means.shape[0] ?? 0) === 0 || (means.shape[1] ?? 0) === 0)
    throw new OmaiError('value', 'gaussianMixtureTruth: need at least one component')
  const k = means.shape[0] as number
  const dim = means.shape[1] as number
  const raw = spec.weights === undefined ? ones([k]) : asFloat(asTensor(spec.weights))
  if (raw.shape.length !== 1 || raw.shape[0] !== k)
    throw new OmaiError('shape', `gaussianMixtureTruth: need one weight for each of the ${k} components`)
  if (!(item(min(raw)) > 0)) throw new OmaiError('value', 'gaussianMixtureTruth: spreads and weights must be positive')
  const { variances, deviations, bases } = mixtureSpread(spec, k, dim)
  const total = sum(raw)
  const logWeights = log(div(raw, total))
  const LOG_2PI = Math.log(2 * Math.PI)

  /** Rotate the offsets of every component into the axes of its own covariance, and back (nothing for axis-aligned ones). */
  const toBasis = (diff: Value): Value => (bases === undefined ? diff : einsum('nkd,kde->nke', diff, bases))
  const fromBasis = (w: Value): Value => (bases === undefined ? w : einsum('nke,kde->nkd', w, bases))

  /** A column `[n, 1]` of a function of the time, at one time or a time per row. */
  const columnOf = (fn: (u: number) => number, t: number | readonly number[], n: number): Value =>
    typeof t === 'number' ? full([n, 1], fn(t)) : reshape(tensor(t.map(fn)), [n, 1])

  const variancesRow = reshape(variances, [1, k, dim])

  /**
   * Per-component log N(x; alpha mu_k, alpha^2 Sigma_k + sigma^2 I) `[N, K]` with the weights, the variances along the axes of
   * each component `[N, K, D]` and the offsets x - alpha mu_k in those axes, for alpha and sigma per row.
   */
  const parts = (
    x: Value,
    schedule: NoiseSchedule,
    t: number | readonly number[],
  ): { logp: Value; v: Value; z: Value } => {
    const n = x.shape[0] ?? 1
    const alpha = columnOf(schedule.alpha, t, n)
    const sig2 = columnOf((u) => schedule.sigma(u) ** 2, t, n)
    // v[n, k, d] = alpha^2 lambda_kd + sigma^2
    const v = add(mul(reshape(square(alpha), [n, 1, 1]), variancesRow), reshape(sig2, [n, 1, 1]))
    // z[n, k, d] = the offset x[n] - alpha mu[k] in the axes of component k
    const z = toBasis(sub(reshape(x, [n, 1, dim]), mul(reshape(alpha, [n, 1, 1]), reshape(means, [1, k, dim]))))
    const logp = sub(mul(sum(log(v), -1), -0.5), mul(sum(div(square(z), v), -1), 0.5))
    return { logp: add(sub(logp, 0.5 * dim * LOG_2PI), logWeights), v, z }
  }

  const responsibilities = (x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value =>
    softmax(parts(promoteFloat(x)[0] as Value, schedule, t).logp, -1)

  const scoreOf = (x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value => {
    const { logp, v, z } = parts(promoteFloat(x)[0] as Value, schedule, t)
    const r = softmax(logp, -1)
    const n = z.shape[0] ?? 1
    // sum_k r_k * (-Sigma_k(t)^-1 (x - alpha mu_k))
    return neg(sum(mul(reshape(r, [n, k, 1]), fromBasis(div(z, v))), 1))
  }

  const componentScore = (c: number, x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value => {
    const { v, z } = parts(promoteFloat(x)[0] as Value, schedule, t)
    return neg(squeeze(sliceAxis(fromBasis(div(z, v)), 1, c, c + 1), 1))
  }

  const asModel =
    (
      scoreFn: (x: Value, t: number) => Value,
      schedule: NoiseSchedule,
      prediction: DiffusionPrediction,
    ): DiffusionModel =>
    (xt, t) => {
      const score = scoreFn(xt, t)
      const [a, s] = [schedule.alpha(t), schedule.sigma(t)]
      switch (prediction) {
        case 'score':
          return score
        case 'epsilon':
          return mul(score, -s)
        case 'x0':
          return div(add(xt, mul(score, s * s)), a)
        case 'v':
          return sub(mul(mul(score, -s), a), mul(div(add(xt, mul(score, s * s)), a), s))
      }
    }

  /**
   * E[a' x_0 + b' x_1 | x_t = x] for x_t = a x_0 + b x_1, x_0 ~ N(0, I), x_1 from the mixture. Given component c,
   * (x_0, x_1, x_t) are jointly Gaussian with x_t of covariance V = b^2 Sigma_c + a^2 I about b mu_c, so the conditional mean
   * of a' x_0 + b' x_1 is b' mu_c + (a a' I + b b' Sigma_c) V^-1 (x - b mu_c): finite wherever V is, at a = 0 and at b = 0.
   * In the axes of Sigma_c everything is a division along each axis.
   */
  const velocityOf = (x: TensorLike, t: number | readonly number[], path: FlowPath = 'linear'): Value => {
    const c = flowPathCoefficients(path)
    const [xs] = promoteFloat(x) as [Value]
    const n = xs.shape[0] ?? 1
    const schedule = defineSchedule({ name: c.name, kind: 'vp', tMin: 0, tMax: 1, alpha: c.data, sigma: c.noise })
    const { logp, v, z } = parts(xs, schedule, t)
    const r = softmax(logp, -1)
    const [a, b] = [columnOf(c.noise, t, n), columnOf(c.data, t, n)]
    const [da, db] = [columnOf(c.dNoise, t, n), columnOf(c.dData, t, n)]
    const gain = div(add(reshape(mul(a, da), [n, 1, 1]), mul(reshape(mul(b, db), [n, 1, 1]), variancesRow)), v)
    const along = sum(mul(reshape(r, [n, k, 1]), fromBasis(mul(gain, z))), 1)
    return add(along, mul(db, matmul(r, means)))
  }

  /**
   * The law of x_0 given x_t = x and each component c: Gaussian with mean mu_c + alpha Sigma_c V_c^-1 (x - alpha mu_c) and
   * covariance sigma^2 Sigma_c V_c^-1, where V_c = alpha^2 Sigma_c + sigma^2 I (along the axes of Sigma_c: a mean gain
   * alpha lambda / v and a variance lambda sigma^2 / v each); and the posterior weights of the components.
   */
  const posteriorOf = (
    x: TensorLike,
    schedule: NoiseSchedule,
    t: number | readonly number[],
  ): { r: Value; means: Value; variance: Value; n: number } => {
    const [xs] = promoteFloat(x) as [Value]
    const n = xs.shape[0] ?? 1
    const { logp, v, z } = parts(xs, schedule, t)
    const alpha = columnOf(schedule.alpha, t, n)
    const sigma2 = columnOf((u) => schedule.sigma(u) ** 2, t, n)
    const gain = div(mul(reshape(alpha, [n, 1, 1]), variancesRow), v)
    return {
      r: softmax(logp, -1),
      means: add(reshape(means, [1, k, dim]), fromBasis(mul(gain, z))),
      variance: div(mul(variancesRow, reshape(sigma2, [n, 1, 1])), v),
      n,
    }
  }

  const posteriorMeanOf = (x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value => {
    const p = posteriorOf(x, schedule, t)
    return sum(mul(reshape(p.r, [p.n, k, 1]), p.means), 1)
  }

  const posteriorCovarianceOf = (x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value => {
    const p = posteriorOf(x, schedule, t)
    const weight = reshape(p.r, [p.n, k, 1])
    const mean = sum(mul(weight, p.means), 1)
    // E[x_0 x_0^T | x_t] = sum_c r_c (m_c m_c^T + C_c), then subtract the mean's outer product.
    const second = sum(
      mul(reshape(p.r, [p.n, k, 1, 1]), mul(reshape(p.means, [p.n, k, dim, 1]), reshape(p.means, [p.n, k, 1, dim]))),
      1,
    )
    // sum_c r_c C_c, with C_c = Q_c diag(variance_c) Q_c^T for the axes Q_c of component c.
    const spread = mul(weight, p.variance)
    const within =
      bases === undefined
        ? mul(reshape(sum(spread, 1), [p.n, dim, 1]), eye(dim))
        : einsum('kde,nke,kfe->ndf', bases, spread, bases)
    return add(sub(second, mul(reshape(mean, [p.n, dim, 1]), reshape(mean, [p.n, 1, dim]))), within)
  }

  const flowMapOf = (x: TensorLike, r: number, t: number, options: FlowMapOptions = {}): Value => {
    const [xs] = promoteFloat(x) as [Value]
    if (r === t) return zerosLike(xs)
    const steps = options.steps ?? 32
    const times = toArray(linspace(r, t, steps + 1)) as number[]
    const states = odeint((tau, y) => velocityOf(y, tau, options.path), xs, times, {
      method: rk4({ dt: Math.abs(t - r) / steps }),
    })
    return sub(squeeze(sliceAxis(states, 0, steps, steps + 1), 0), xs)
  }

  /** The mixture of the unknown coordinates given the known ones (see {@link GaussianMixtureTruth.conditional}). */
  const conditionOn = (known: { readonly mask: TensorLike; readonly values: TensorLike }): GaussianMixtureTruth => {
    const hidden = toFlat(cast(asTensor(known.mask), 'float64'))
    const given = reshape(asFloat(asTensor(known.values)), [-1])
    if (hidden.length !== dim || given.shape[0] !== dim)
      throw new OmaiError(
        'shape',
        `conditional: mask and values need ${dim} entries, got ${hidden.length} and ${given.shape[0]}`,
      )
    const [fixed, free] = [
      hidden.map((v, d) => (v !== 0 ? d : -1)).filter((d) => d >= 0),
      hidden.map((v, d) => (v === 0 ? d : -1)).filter((d) => d >= 0),
    ]
    if (free.length === 0) throw new OmaiError('value', 'conditional: every coordinate is known')
    // log w_k + log N(c; mu_k, Sigma_k) over the known coordinates, up to a constant shared by the components.
    let logw: Value = logWeights
    let result: GaussianMixtureSpec
    if (fixed.length === 0) {
      result =
        bases === undefined ? { means, stds: deviations } : { means, covariances: covarianceOf(variances, bases) }
    } else if (bases === undefined) {
      const spreadKnown = take(variances, fixed, 1)
      const offset = sub(take(given, fixed), take(means, fixed, 1))
      logw = sub(logw, sum(add(mul(log(spreadKnown), 0.5), mul(div(square(offset), spreadKnown), 0.5)), 1))
      result = { means: take(means, free, 1), stds: take(deviations, free, 1) }
    } else {
      // Full covariances: the Gaussian conditioning formulas, one solve per component.
      const sigma = covarianceOf(variances, bases)
      const rows = (index: readonly number[]): Value => take(sigma, index, 1)
      const [known, hiddenBlock] = [take(rows(fixed), fixed, 2), take(rows(free), fixed, 2)]
      const offset = reshape(sub(take(given, fixed), take(means, fixed, 1)), [k, fixed.length, 1])
      const solved = solve(known, offset, { assume: 'spd' })
      logw = sub(
        logw,
        add(
          mul(reshape(slogdet(known, { assume: 'spd' }).logabsdet, [k]), 0.5),
          mul(reshape(sum(mul(offset, solved), [1, 2]), [k]), 0.5),
        ),
      )
      const shift = reshape(matmul(hiddenBlock, solved), [k, free.length])
      const reduction = matmul(hiddenBlock, solve(known, swapaxes(hiddenBlock, 1, 2), { assume: 'spd' }))
      result = {
        means: add(take(means, free, 1), shift),
        covariances: sub(take(rows(free), free, 2), reduction),
      }
    }
    // A component the known values rule out keeps a vanishing weight: the constructor needs positive ones.
    return gaussianMixtureTruth({ ...result, weights: maximum(exp(sub(logw, max(logw))), 1e-300) })
  }

  return {
    dim,
    components: k,
    sample: (key, n) => {
      const u = uniform(key0(key, 0), [n])
      const edges = div(cumsum(raw), total)
      const component = minimum(sum(cast(greater(reshape(u, [n, 1]), reshape(edges, [1, k])), 'int32'), 1), k - 1)
      const z = mul(take(deviations, component, 0), normal(key0(key, 1), [n, dim]))
      const offset = bases === undefined ? z : einsum('nde,ne->nd', take(bases, component, 0), z)
      return {
        x: add(take(means, component, 0), offset) as Tensor,
        component: Array.from(toFlat(component)),
      }
    },
    logDensity: (x, schedule, t) => logsumexp(parts(promoteFloat(x)[0] as Value, schedule, t).logp, -1),
    score: scoreOf,
    responsibilities,
    componentScore,
    posteriorMean: posteriorMeanOf,
    posteriorCovariance: posteriorCovarianceOf,
    model: (schedule, prediction) => asModel((x, t) => scoreOf(x, schedule, t), schedule, prediction),
    conditionalModel: (c, schedule, prediction) =>
      asModel((x, t) => componentScore(c, x, schedule, t), schedule, prediction),
    velocity: velocityOf,
    flowMap: flowMapOf,
    averageVelocity: (x, r, t, options = {}) =>
      r === t ? velocityOf(x, r, options.path) : div(flowMapOf(x, r, t, options), t - r),
    conditional: conditionOn,
  }
}

/** The covariance matrices `[K, D, D]` of components with variances `[K, D]` along the axes `[K, D, D]`. */
function covarianceOf(variances: Value, bases: Value): Value {
  return einsum('kde,ke,kfe->kdf', bases, variances, bases)
}

/**
 * The spread of the components of a spec: the variances along their axes `[K, D]`, the standard deviations `[K, D]` and the
 * axes `[K, D, D]` (columns the eigenvectors of the covariance; undefined for axis-aligned components, whose axes are the
 * coordinates).
 */
function mixtureSpread(
  spec: GaussianMixtureSpec,
  k: number,
  dim: number,
): { variances: Value; deviations: Value; bases: Value | undefined } {
  if (spec.covariances !== undefined) {
    if (spec.stds !== undefined)
      throw new OmaiError('value', 'gaussianMixtureTruth: give the spreads as stds or as covariances, not both')
    const covariances = asFloat(asTensor(spec.covariances))
    if (
      covariances.shape.length !== 3 ||
      covariances.shape[0] !== k ||
      covariances.shape[1] !== dim ||
      covariances.shape[2] !== dim
    )
      throw new OmaiError('shape', `gaussianMixtureTruth: covariances need shape [${k}, ${dim}, ${dim}]`)
    const { eigenvalues, eigenvectors } = eigh(covariances, { symmetrise: true })
    if (!(item(min(eigenvalues)) > 0))
      throw new OmaiError('value', 'gaussianMixtureTruth: covariances must be positive definite')
    return { variances: eigenvalues, deviations: sqrt(eigenvalues), bases: eigenvectors }
  }
  const stds = asFloat(asTensor(spec.stds ?? 0.3))
  const rows = stds.shape.length === 0 ? reshape(stds, [1, 1]) : stds.shape.length === 1 ? reshape(stds, [-1, 1]) : stds
  if (rows.shape.length !== 2 || ![1, k].includes(rows.shape[0] ?? 0) || ![1, dim].includes(rows.shape[1] ?? 0))
    throw new OmaiError(
      'shape',
      `gaussianMixtureTruth: stds need one value, one for each of the ${k} components or one for each axis`,
    )
  if (!(item(min(rows)) > 0)) throw new OmaiError('value', 'gaussianMixtureTruth: spreads and weights must be positive')
  const deviations = add(zeros([k, dim]), rows)
  return { variances: square(deviations), deviations, bases: undefined }
}
