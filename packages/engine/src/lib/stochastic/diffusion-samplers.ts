/**
 * The reverse process of a diffusion model as stepped algorithms, and the network that is trained to run it: the DDPM
 * ancestral sampler, DDIM (deterministic or with noise eta), the probability-flow ODE with Euler, Heun and fourth-order
 * Runge-Kutta steps, and DPM-Solver-2, each an `Algorithm` whose state (the sample cloud, the prediction of the clean sample, the noise
 * level) serialises and logs on typed paths. The network and the trainer that fits it are in `diffusion-training.ts`, so
 * a full train-and-sample loop runs on a toy mixture.
 *
 * @index module Reverse diffusion samplers as stepped algorithms: DDPM, DDIM, Euler, Heun, RK4, DPM-Solver-2.
 */

import type { Json } from '../base/index.ts'
import { OmaiError } from '../base/index.ts'
import { pointsSteps } from '../exposition/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import {
  add,
  asFloat,
  asTensor,
  cast,
  div,
  mul,
  sub,
  type Tensor,
  type TensorLike,
  toArray,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  derived,
  Log,
  type LogSpec,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  withContract,
} from '../trace/index.ts'
import { lostSamples, traceOf, withShapes } from './_shared.ts'
import {
  type DiffusionModel,
  type DiffusionPrediction,
  type NoiseSchedule,
  samplerTimes,
  type TimeSpacing,
  timeAtLogSnr,
  toX0AndNoise,
} from './diffusion-models.ts'
import { type ClipX0, thresholdX0 } from './diffusion-thresholding.ts'
import type { TraceOptions } from './paths.ts'

/** The reverse samplers. */
export type SamplerMethod = 'ddpm' | 'ddim' | 'euler' | 'heun' | 'dpm2' | 'rk4'

/** The state of a reverse sampler. */
export interface SamplerState {
  /** The sample cloud x_t `[N, ...]`. */
  readonly x: Tensor
  /** The latest estimate of the clean sample (before the first step: the cloud itself). */
  readonly x0Hat: Tensor
  /** Steps taken. */
  readonly step: number
  /** The time of x. */
  readonly t: number
}

/** The paths a sampler logs. */
export type DiffusionSamplerPath =
  | 'sampler/xt'
  | 'sampler/x0Hat'
  | 'sampler/noiseLevel'
  | 'sampler/time'
  | 'sampler/step'
  | 'sampler/evaluations'
  | 'sampler/cloud'

/** The contract of a reverse sampler: the cloud, the clean-sample estimate, the noise level, the time and the step. */
export const diffusionSamplerContract: Contract<SamplerState, DiffusionSamplerPath> = defineContract({
  'sampler/xt': tensorSource({ role: 'state', description: 'the sample cloud x_t after the step' }),
  'sampler/x0Hat': tensorSource({
    role: 'output',
    description: "the model's estimate of the clean samples at the step",
  }),
  'sampler/noiseLevel': scalar({ description: 'sigma(t) of the cloud after the step', direction: 'lower' }),
  'sampler/time': scalar({
    description: 'the diffusion time t after the step',
    direction: 'lower',
    quantity: 'progress',
  }),
  'sampler/step': scalar({ description: 'the steps taken' }),
  'sampler/evaluations': scalar({ description: 'the model evaluations made so far' }),
  'sampler/cloud': derived<SamplerState>({
    description: 'the cloud as points (the first two coordinates) at the step',
    compute: (s) => {
      const rows = toArray(s.x) as number[][]
      return pointsSteps({
        dims: 2,
        accumulate: false,
        steps: [{ step: s.step, points: rows.map((r) => [r[0] ?? 0, r[1] ?? 0]) }],
      }) as unknown as Json
    },
  }),
})

/** What a sampler's paths keep by default. */
export const diffusionSamplerDefaults: Readonly<Record<DiffusionSamplerPath, LogSpec>> = {
  'sampler/xt': Log(),
  'sampler/x0Hat': Log(),
  'sampler/noiseLevel': Log(),
  'sampler/time': Log(),
  'sampler/step': Log(),
  'sampler/evaluations': Log(),
  'sampler/cloud': Log({ every: 10 }),
}

/** Options of {@link diffusionSampler}. */
export interface DiffusionSamplerOptions {
  readonly schedule: NoiseSchedule
  /** The model: a prediction of the given kind for a noisy batch at a time. */
  readonly model: DiffusionModel
  /** What the model predicts (default 'epsilon'). */
  readonly prediction?: DiffusionPrediction
  /** The shape of the cloud `[N, ...]`. */
  readonly shape: readonly number[]
  /** The number of steps (model evaluations: one per step, two for 'heun' and 'dpm2', four for 'rk4'). */
  readonly steps: number
  /** The sampler (default 'ddim'). */
  readonly method?: SamplerMethod
  /** The noise of 'ddim' as a share of DDPM's posterior noise (default 0: deterministic; 1 is DDPM). */
  readonly eta?: number
  /** The times (default `n + 1` points spaced uniformly, ending at zero noise); see `samplerTimes`. */
  readonly times?: readonly number[]
  readonly spacing?: TimeSpacing
  /**
   * The cloud at the first time, shaped like `shape`, instead of the draw sigma(t_0) epsilon from the run's key: the same start
   * for several samplers, so that their paths can be compared.
   */
  readonly start?: TensorLike
  /**
   * Keep the clean-sample estimate in range at every step: a fixed `[lo, hi]` (as DDPM implementations do for images), or
   * `{ kind: 'dynamic', percentile, floor? }`, Imagen's dynamic thresholding (see `thresholdX0`).
   */
  readonly clipX0?: ClipX0
  /**
   * Conditional sampling by replacement (inpainting): after every step the known coordinates are overwritten by a
   * forward-noised copy of their values, and the rest is generated by the unconditional model.
   */
  readonly known?: KnownValues
  readonly name?: string
}

/** The coordinates a sampler is given instead of generating them (see `DiffusionSamplerOptions.known`). */
export interface KnownValues {
  /** Which coordinates are known (bool): shaped like one sample `[...]`, applied to every row, or like the cloud `[N, ...]`. */
  readonly mask: TensorLike
  /** Their values, shaped like the mask (the entries outside the mask are ignored). */
  readonly values: TensorLike
  /**
   * RePaint's resampling: how many times each step is taken (default 1). After each repeat but the last the state is
   * noised one step back, so the generated part can react to the known part.
   */
  readonly resample?: number
}

const sq = (x: number): number => x * x

/** What {@link diffusionSampler}, {@link ddpmSampler} and {@link ddimSampler} write. */
export interface SamplerChannels {
  readonly 'sampler/noiseLevel': RealSteps
  readonly 'sampler/time': RealSteps
  readonly 'sampler/step': RealSteps
  readonly 'sampler/evaluations': RealSteps
  readonly 'sampler/xt': TensorSteps<'float64'>
  readonly 'sampler/x0Hat': TensorSteps<'float64'>
}

/**
 * The channels of {@link diffusionSampler}, {@link ddpmSampler} and {@link ddimSampler}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { samplerChannels } from 'omai-engine/stochastic'
 * Object.keys(samplerChannels).length // => 6
 * ```
 */
export const samplerChannels: ChannelTable<SamplerChannels> = {
  'sampler/noiseLevel': stepChannels.real(diffusionSamplerContract['sampler/noiseLevel'].description, 'lower'),
  'sampler/time': stepChannels.real(diffusionSamplerContract['sampler/time'].description, 'lower'),
  'sampler/step': stepChannels.real(diffusionSamplerContract['sampler/step'].description),
  'sampler/evaluations': stepChannels.real(diffusionSamplerContract['sampler/evaluations'].description),
  'sampler/xt': stepChannels.float64(diffusionSamplerContract['sampler/xt'].description, 'points', 'dims'),
  'sampler/x0Hat': stepChannels.float64(diffusionSamplerContract['sampler/x0Hat'].description, 'points', 'dims'),
}

/**
 * A reverse sampler as an {@link Algorithm}. All start from x_T = sigma(tMax) epsilon (or from `start`) and visit the times
 * of `samplerTimes` down to zero noise, counting the model evaluations they make:
 *
 * - 'ddpm': ancestral sampling from the posterior q(x_s | x_t, x0_hat) of the forward process (Ho et al., 2020), whose
 *   mean is a combination of the model's clean-sample and noise estimates and whose variance is the posterior's.
 * - 'ddim': x_s = alpha_s x0_hat + sqrt(sigma_s^2 - eta^2 v) epsilon_hat + eta sqrt(v) z with v the posterior variance
 *   (Song et al., 2021); eta = 0 is a deterministic map from noise to sample, eta = 1 is DDPM.
 * - 'euler' and 'heun': the probability-flow ODE dx/dt = f(t) x - g(t)^2 score / 2, which has the same marginals as the
 *   SDE, by Euler's method and by Heun's second-order method (Karras et al., 2022; the last step is Euler).
 * - 'dpm2': DPM-Solver-2 (Lu et al., 2022), a second-order exponential integrator in the log-SNR with a midpoint
 *   evaluation (the last step, to zero noise, is DDIM).
 * - 'rk4': the same probability-flow ODE by the classical fourth-order Runge-Kutta method, four evaluations a step (the
 *   last step, to zero noise, is Euler: the flow divides by sigma, which is zero there).
 *
 * With `known`, some coordinates are given and the rest is generated around them (inpainting by replacement): after every
 * step the known coordinates are overwritten by alpha(s) value + sigma(s) epsilon, a fresh forward-noised copy, and with
 * `known.resample` above one each step is repeated after noising back one step (RePaint, Lugmayr et al., 2022). The
 * result approximates the conditional of the data given the known coordinates; for a Gaussian mixture the exact one is
 * `GaussianMixtureTruth.conditional`.
 *
 * @param options - Schedule, model and what it predicts, shape, steps, method and its parameters.
 * @returns The algorithm; its paths are {@link DiffusionSamplerPath}.
 * @throws OmaiError with code `value` for an unknown method or times that do not decrease to zero.
 * @throws OmaiError with code `shape` for a `start` that is not shaped like the cloud.
 * @concept diffusion-models
 * @index algorithm Reverse diffusion sampler: DDPM, DDIM, Euler, Heun, DPM-Solver-2 or RK4.
 * @example
 * ```ts
 * import { diffusionSampler, gaussianMixtureTruth, linearSchedule } from 'omai-engine/stochastic'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const schedule = linearSchedule()
 * const truth = gaussianMixtureTruth({ means: [[3]], stds: 0.5 })
 * const sampler = diffusionSampler({ schedule, model: truth.model(schedule, 'epsilon'), shape: [2, 1], steps: 20 })
 * runAlgorithm(sampler, { maxSteps: 20, seed: 1 }).state.step // => 20
 * ```
 */
export function diffusionSampler(options: DiffusionSamplerOptions): Algorithm<SamplerState, keyof SamplerChannels> {
  const { schedule, model } = options
  const prediction = options.prediction ?? 'epsilon'
  const method = options.method ?? 'ddim'
  const eta = method === 'ddpm' ? 1 : (options.eta ?? 0)
  const times =
    options.times ??
    samplerTimes(schedule, options.steps, options.spacing === undefined ? {} : { spacing: options.spacing })
  const steps = times.length - 1
  if (steps < 1 || times[steps] !== 0 || times.some((t, i) => i > 0 && !(t < (times[i - 1] ?? 0))))
    throw new OmaiError('value', 'diffusionSampler: times must decrease to zero')
  const clip = options.clipX0
  const start = options.start === undefined ? undefined : asFloat(asTensor(options.start))
  if (start !== undefined && start.shape.join(',') !== options.shape.join(','))
    throw new OmaiError('shape', `diffusionSampler: start must have the shape [${options.shape.join(', ')}]`)
  const resample = Math.max(1, Math.floor(options.known?.resample ?? 1))
  const known =
    options.known === undefined
      ? undefined
      : { mask: cast(asTensor(options.known.mask), 'bool'), values: asFloat(asTensor(options.known.values)) }

  /** The model's clean-sample and noise estimates at (x, t). */
  const estimate = (x: Value, t: number): { x0: Value; noise: Value } => {
    const [a, s] = [schedule.alpha(t), schedule.sigma(t)]
    const e = toX0AndNoise(prediction, model(x, t), x, a, s)
    if (clip === undefined) return e
    const x0 = thresholdX0(e.x0, clip)
    return { x0, noise: div(sub(x, mul(x0, a)), s) }
  }

  /** The DDIM/DDPM move from t to s given the estimates. */
  const ancestral = (x0: Value, noise: Value, t: number, s: number, key: Key, shape: readonly number[]): Value => {
    const [at, st, as, ss] = [schedule.alpha(t), schedule.sigma(t), schedule.alpha(s), schedule.sigma(s)]
    const transition = sq(at / as)
    const posterior = st > 0 ? ((sq(st) - transition * sq(ss)) * sq(ss)) / sq(st) : 0
    const noiseScale = eta * Math.sqrt(Math.max(posterior, 0))
    const direction = Math.sqrt(Math.max(sq(ss) - sq(noiseScale), 0))
    let out = add(mul(x0, as), mul(noise, direction))
    if (noiseScale > 0) out = add(out, mul(normal(key, [...shape]), noiseScale))
    return out
  }

  /** The probability-flow drift f(t) x - g^2(t) score / 2 with the score -epsilon / sigma. */
  const flow = (x: Value, noise: Value, t: number): Value =>
    add(mul(x, schedule.drift(t)), mul(noise, (0.5 * schedule.diffusionSquared(t)) / schedule.sigma(t)))

  /** One move from t to s: the estimates at (x, t) and the next state. */
  const move = (x: Value, t: number, s: number, key: Key): { first: { x0: Value; noise: Value }; next: Value } => {
    const first = estimate(x, t)
    let next: Value
    switch (method) {
      case 'ddpm':
      case 'ddim':
        next = ancestral(first.x0, first.noise, t, s, key, options.shape)
        break
      case 'euler':
        next = add(x, mul(flow(x, first.noise, t), s - t))
        break
      case 'heun': {
        const d1 = flow(x, first.noise, t)
        const predictor = add(x, mul(d1, s - t))
        if (s === 0) next = predictor
        else {
          const d2 = flow(predictor, estimate(predictor, s).noise, s)
          next = add(x, mul(add(d1, d2), 0.5 * (s - t)))
        }
        break
      }
      case 'rk4': {
        // Classical Runge-Kutta on the flow. The stage at s would divide by sigma(0) = 0, so the last step is Euler.
        const h = s - t
        const k1 = flow(x, first.noise, t)
        if (s === 0) {
          next = add(x, mul(k1, h))
          break
        }
        const mid = t + 0.5 * h
        const x2 = add(x, mul(k1, 0.5 * h))
        const k2 = flow(x2, estimate(x2, mid).noise, mid)
        const x3 = add(x, mul(k2, 0.5 * h))
        const k3 = flow(x3, estimate(x3, mid).noise, mid)
        const x4 = add(x, mul(k3, h))
        const k4 = flow(x4, estimate(x4, s).noise, s)
        next = add(x, mul(add(add(k1, k4), mul(add(k2, k3), 2)), h / 6))
        break
      }
      case 'dpm2': {
        if (s === 0) {
          next = ancestral(first.x0, first.noise, t, s, key, options.shape)
          break
        }
        const [lt, ls] = [schedule.logSnr(t) / 2, schedule.logSnr(s) / 2]
        const h = ls - lt
        const mid = timeAtLogSnr(schedule, 2 * (lt + 0.5 * h))
        const [at, as, am, ss, sm] = [
          schedule.alpha(t),
          schedule.alpha(s),
          schedule.alpha(mid),
          schedule.sigma(s),
          schedule.sigma(mid),
        ]
        const u = sub(mul(x, am / at), mul(first.noise, sm * Math.expm1(0.5 * h)))
        const noiseMid = estimate(u, mid).noise
        next = sub(
          sub(mul(x, as / at), mul(first.noise, ss * Math.expm1(h))),
          mul(sub(noiseMid, first.noise), ss * Math.expm1(h)),
        )
        break
      }
      default:
        throw new OmaiError('value', `diffusionSampler: unknown method ${String(method)}`)
    }
    return { first, next }
  }

  /** The known coordinates (if any) replaced by a forward-noised copy of their values at time `time`. */
  const overwrite = (x: Value, time: number, key: Key): Value => {
    if (known === undefined) return x
    const noised = add(
      mul(known.values, schedule.alpha(time)),
      mul(normal(key, [...options.shape]), schedule.sigma(time)),
    )
    return where(known.mask, noised, x)
  }

  /** Noise a state at time s up to the later time t: x_t = (alpha_t / alpha_s) x_s + sqrt(sigma_t^2 - (alpha_t / alpha_s)^2 sigma_s^2) z. */
  const renoise = (x: Value, s: number, t: number, key: Key): Value => {
    const ratio = schedule.alpha(t) / schedule.alpha(s)
    const spread = Math.sqrt(Math.max(sq(schedule.sigma(t)) - sq(ratio) * sq(schedule.sigma(s)), 0))
    return add(mul(x, ratio), mul(normal(key, [...options.shape]), spread))
  }

  // The model evaluations after n steps: a move costs what its method needs and is taken again for each repeat of RePaint
  // (not on the last step, to zero noise, where every method makes one).
  const perStep = samplerProperties[method].evaluationsPerStep * resample
  const evaluationsAfter = (n: number): number => (n < steps ? n * perStep : (steps - 1) * perStep + 1)

  return {
    name: options.name ?? `diffusion-${method}`,
    config: { method, eta, steps, schedule: schedule.name, prediction },
    schema: withShapes(withContract(channels({}), diffusionSamplerContract), {
      'sampler/xt': options.shape,
      'sampler/x0Hat': options.shape,
    }),
    init: (key) => {
      const top = times[0] ?? schedule.tMax
      const noise = start ?? mul(normal(foldIn(key, 0), [...options.shape]), schedule.sigma(top))
      const x = overwrite(noise, top, foldIn(key, 1)) as Tensor
      return { x, x0Hat: x, step: 0, t: top }
    },
    step: (state, ctx) => {
      const i = state.step
      const [t, s] = [times[i] ?? 0, times[i + 1] ?? 0]
      let moved = move(state.x, t, s, ctx.key)
      let next = overwrite(moved.next, s, foldIn(ctx.key, 1 << 20))
      // RePaint: noise the result one step back to t and take the step again (not on the last step, to zero noise).
      for (let u = 1; u < resample && s > 0; u++) {
        moved = move(renoise(next, s, t, foldIn(ctx.key, (1 << 21) + u)), t, s, foldIn(ctx.key, u))
        next = overwrite(moved.next, s, foldIn(ctx.key, (1 << 20) + u))
      }
      const first = moved.first
      const nextState: SamplerState = {
        x: next as Tensor,
        x0Hat: first.x0 as Tensor,
        step: i + 1,
        t: s,
      }
      ctx.log('sampler/xt', next)
      ctx.log('sampler/x0Hat', first.x0)
      ctx.log('sampler/noiseLevel', schedule.sigma(s))
      ctx.log('sampler/time', s)
      ctx.log('sampler/step', i + 1)
      ctx.log('sampler/evaluations', evaluationsAfter(i + 1))
      return nextState
    },
    // One sample leaving the finite numbers does not end the others: the run stops at once only when none is left, and
    // is diverged at its end when some were lost.
    done: (state) => {
      const over = state.step >= steps
      const lost = state.step > 0 ? lostSamples(state.x) : 0
      if (lost > 0 && (over || lost >= (options.shape[0] ?? 1))) return 'diverged'
      return over ? 'completed' : undefined
    },
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the samples left the finite numbers' : 'the last time of the schedule was reached',
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SamplerState,
  }
}

/**
 * DDPM ancestral sampling: {@link diffusionSampler} with the method 'ddpm'.
 *
 * @param options - As {@link diffusionSampler}, without a method.
 * @returns The algorithm.
 * @index algorithm DDPM ancestral sampler as a steppable Algorithm.
 * @example
 * ```ts
 * import { ddpmSampler, linearSchedule } from 'omai-engine/stochastic'
 * import { zeros } from 'omai-engine/tensor'
 * ddpmSampler({ schedule: linearSchedule(), model: (x) => zeros(x.shape), shape: [1, 1], steps: 5 }).name // => 'diffusion-ddpm'
 * ```
 */
export function ddpmSampler(
  options: Omit<DiffusionSamplerOptions, 'method' | 'eta'>,
): Algorithm<SamplerState, keyof SamplerChannels> {
  return diffusionSampler({ ...options, method: 'ddpm' })
}

/**
 * DDIM: {@link diffusionSampler} with the method 'ddim' and the given eta (0, a deterministic map, by default).
 *
 * @param options - As {@link diffusionSampler}, without a method.
 * @returns The algorithm.
 * @index algorithm DDIM sampler (deterministic, or noisy with eta) as a steppable Algorithm.
 * @example
 * ```ts
 * import { ddimSampler, linearSchedule } from 'omai-engine/stochastic'
 * import { zeros } from 'omai-engine/tensor'
 * ddimSampler({ schedule: linearSchedule(), model: (x) => zeros(x.shape), shape: [1, 1], steps: 5 }).name // => 'diffusion-ddim'
 * ```
 */
export function ddimSampler(
  options: Omit<DiffusionSamplerOptions, 'method'>,
): Algorithm<SamplerState, keyof SamplerChannels> {
  return diffusionSampler({ ...options, method: 'ddim' })
}

/**
 * Run a sampler to the end.
 *
 * @param options - As {@link diffusionSampler}, with the tracer and policy of the run.
 * @param key - The random key (default key 0).
 * @returns The final cloud (at zero noise) and the last clean-sample estimate.
 * @index function Run a diffusion sampler to the end and return the samples.
 * @example
 * ```ts
 * import { gaussianMixtureTruth, linearSchedule, sampleDiffusion } from 'omai-engine/stochastic'
 * const schedule = linearSchedule()
 * const truth = gaussianMixtureTruth({ means: [[3]], stds: 0.1 })
 * const { x } = sampleDiffusion({ schedule, model: truth.model(schedule, 'epsilon'), shape: [50, 1], steps: 50 })
 * x.shape // => [50, 1]
 * ```
 */
export function sampleDiffusion(
  options: DiffusionSamplerOptions & TraceOptions,
  key?: Key,
): { readonly x: Tensor; readonly x0Hat: Tensor } {
  const algorithm = diffusionSampler(options)
  const result = runAlgorithm(algorithm, {
    ...traceOf(options),
    maxSteps: options.steps + 1,
    ...(key === undefined ? { seed: 0 } : { key }),
  })
  return { x: result.state.x, x0Hat: result.state.x0Hat }
}

// --- The samplers as a slot -------------------------------------------------------------------------------------------

/** What a sampler is, for validity rules and selectors. */
export interface SamplerProperties {
  /** Whether it injects noise at every step (a different draw each run from one start). */
  readonly stochastic: boolean
  /** The order of its local error in the step. */
  readonly order: 1 | 2 | 4
  /** Model evaluations per step (the last step, to zero noise, makes one whatever the method). */
  readonly evaluationsPerStep: 1 | 2 | 4
}

/**
 * The samplers' properties by method.
 *
 * @index table Order, evaluations per step and stochasticity of each diffusion sampler.
 */
export const samplerProperties: Readonly<Record<SamplerMethod, SamplerProperties>> = {
  ddpm: { stochastic: true, order: 1, evaluationsPerStep: 1 },
  ddim: { stochastic: false, order: 1, evaluationsPerStep: 1 },
  euler: { stochastic: false, order: 1, evaluationsPerStep: 1 },
  heun: { stochastic: false, order: 2, evaluationsPerStep: 2 },
  dpm2: { stochastic: false, order: 2, evaluationsPerStep: 2 },
  rk4: { stochastic: false, order: 4, evaluationsPerStep: 4 },
}
