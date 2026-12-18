/**
 * Score distillation: optimising the parameters of a renderer (a particle, an image, a field) so that what it draws looks
 * likely to a frozen diffusion model, without sampling from it. Each step noises the render at a random level, asks the
 * model for its noise estimate and pulls the difference between that and the noise injected back through the renderer
 * (Poole et al. 2023, DreamFusion). The variational form (Wang et al. 2023, ProlificDreamer) replaces the injected noise
 * by the noise estimate of a model of the particles themselves, so that a cloud of renders matches the model's
 * distribution instead of collapsing to its mode.
 */

import { vjp } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { inv } from '../numerics/linalg/index.ts'
import { applyUpdates, sgd } from '../optim/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  div,
  eye,
  item,
  matmul,
  mean,
  min,
  mul,
  primalOf,
  reshape,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  onlyWhen,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import type { DiffusionModel, NoiseSchedule } from './diffusion-models.ts'

const WHO = 'scoreDistillation'

/** How the residual at a noise level is weighted: `sigma-squared` (DreamFusion), `sigma` or `constant`. */
export type ScoreDistillationWeighting = 'sigma-squared' | 'sigma' | 'constant'

/** What a score-distillation step uses besides the model. */
export interface ScoreDistillationOptions {
  /** The renderer from parameters `[n, p]` to images `[n, d]`, differentiable (default: the identity). */
  readonly render?: (parameters: Value) => Value
  /** The weight w(t) of the residual at noise level t (default `sigma-squared`). */
  readonly weighting?: ScoreDistillationWeighting
  /** Subtract the injected noise from the model's estimate, the control variate of DreamFusion (default true). */
  readonly baseline?: boolean
  /** The lowest and highest noise levels drawn (default 0.02 and 0.98). */
  readonly tMin?: number
  readonly tMax?: number
  /** A noise level to use in place of a random one. */
  readonly t?: number
  /** A model of the current renders, whose noise estimate replaces the injected noise (variational score distillation). */
  readonly fakeModel?: DiffusionModel
}

/** One score-distillation estimate. */
export interface ScoreDistillationEstimate {
  /** The gradient with respect to the parameters `[n, p]`: the weighted residual pulled back through the renderer. */
  readonly gradient: Tensor
  /** The renders `[n, d]`. */
  readonly images: Tensor
  /** The noise level used. */
  readonly t: number
  /** The weighted residual in image space `[n, d]`: what the model asks of each render. */
  readonly residual: Tensor
}

const weightAt = (weighting: ScoreDistillationWeighting, schedule: NoiseSchedule, t: number): number =>
  weighting === 'constant' ? 1 : weighting === 'sigma' ? schedule.sigma(t) : schedule.sigma(t) ** 2

/**
 * The score-distillation gradient at some parameters: one noise level and fresh noise per row, the model's noise estimate
 * at the noised render, and `w(t) (estimate - noise)` carried back through the renderer. It is the direction in which
 * the render becomes more likely under the model, with no gradient through the model itself.
 *
 * @param model - The frozen noise-predicting model.
 * @param schedule - Its noise schedule.
 * @param parameters - The parameters `[n, p]`, one row per particle.
 * @param key - The random key of the noise level and the noise.
 * @param options - The renderer, weighting, baseline, noise levels and (for the variational form) the fake model.
 * @returns The gradient, the renders, the noise level and the residual.
 * @throws OmaiError with code `value` for parameters that are not a matrix.
 * @concept diffusion-models
 * @index function One score-distillation gradient through a renderer.
 * @example
 * ```ts
 * import { key } from 'omai-engine/random'
 * import { linearSchedule, scoreDistillationGradient } from 'omai-engine/stochastic'
 * import { div, sub, toFlat, type Value } from 'omai-engine/tensor'
 * // A model that knows every sample is 1: its noise estimate is (x_t - alpha) / sigma, and the gradient at 0.5 is
 * // alpha sigma (0.5 - 1), whatever the noise drawn.
 * const schedule = linearSchedule()
 * const model = (xt: Value, t: number) => div(sub(xt, schedule.alpha(t)), schedule.sigma(t))
 * const { gradient } = scoreDistillationGradient(model, schedule, [[0.5]], key(0), { t: 0.5 })
 * const expected = schedule.alpha(0.5) * schedule.sigma(0.5) * (0.5 - 1)
 * Math.abs((toFlat(gradient)[0] ?? 0) - expected) < 1e-12 // => true
 * ```
 */
export function scoreDistillationGradient(
  model: DiffusionModel,
  schedule: NoiseSchedule,
  parameters: TensorLike,
  key: Key,
  options: ScoreDistillationOptions = {},
): ScoreDistillationEstimate {
  const theta = asTensor(parameters)
  if (theta.shape.length !== 2) throw new OmaiError('shape', `${WHO}: the parameters must be [n, p]`)
  const lo = options.tMin ?? 0.02
  const hi = options.tMax ?? 0.98
  const t = options.t ?? lo + (hi - lo) * (item(uniform(foldIn(key, 0), [1])) as number)
  const alpha = schedule.alpha(t)
  const sigma = schedule.sigma(t)
  const render = options.render ?? ((p: Value): Value => p)
  const { out, pullback } = vjp(render, theta as Value)
  const eps = normal(foldIn(key, 1), out.shape)
  const noised = add(mul(out, alpha), mul(eps, sigma))
  const estimate = model(noised, t)
  const reference = options.fakeModel === undefined ? eps : options.fakeModel(noised, t)
  const residual = mul(
    options.baseline === false && options.fakeModel === undefined ? estimate : sub(estimate, reference),
    weightAt(options.weighting ?? 'sigma-squared', schedule, t),
  )
  return {
    gradient: pullback(residual) as Tensor,
    images: out as Tensor,
    t,
    residual: residual as Tensor,
  }
}

/**
 * The exact noise predictor of a Gaussian fitted to some images: if the clean samples are `N(m, S)`, the noise given
 * `x_t = alpha x + sigma eps` has mean `sigma (alpha^2 S + sigma^2 I)^-1 (x_t - alpha m)`. This is the model of the
 * particles that variational score distillation needs, in closed form.
 *
 * @param schedule - The noise schedule.
 * @param images - The images `[n, d]`.
 * @returns A diffusion model that predicts noise.
 * @concept diffusion-models
 * @index function The exact noise predictor of a Gaussian fitted to some images.
 * @example
 * ```ts
 * import { gaussianNoiseModel, linearSchedule } from 'omai-engine/stochastic'
 * import { toFlat } from 'omai-engine/tensor'
 * // Images that all sit at 1: the clean sample is known, so the noise is (x_t - alpha) / sigma.
 * const schedule = linearSchedule()
 * const model = gaussianNoiseModel(schedule, [[1], [1], [1]])
 * const t = 0.5
 * const expected = (2 - schedule.alpha(t)) / schedule.sigma(t)
 * Math.abs((toFlat(model([[2]], t))[0] ?? 0) - expected) < 1e-3 // => true
 * ```
 */
export function gaussianNoiseModel(schedule: NoiseSchedule, images: TensorLike): DiffusionModel {
  const x = primalOf(asTensor(images)) as Tensor
  const [n, d] = x.shape as [number, number]
  const centre = mean(x, 0)
  const centred = sub(x, centre)
  const covariance = add(div(matmul(transpose(centred), centred), n), mul(eye(d), 1e-9))
  return (xt, t) => {
    const alpha = schedule.alpha(t)
    const sigma = schedule.sigma(t)
    const precision = inv(add(mul(covariance, alpha * alpha), mul(eye(d), sigma * sigma)))
    return mul(matmul(sub(xt, mul(centre, alpha)), precision), sigma)
  }
}

/** Options of {@link scoreDistillationAlgorithm}. */
export interface ScoreDistillationRunOptions extends Omit<ScoreDistillationOptions, 'fakeModel' | 't'> {
  /** Steps (default 300). */
  readonly steps?: number
  /** The step size of plain gradient descent (default 0.5). */
  readonly learningRate?: number
  /** Track the renders' fit to a fitted Gaussian of themselves instead of the injected noise (default false). */
  readonly variational?: boolean
  /** Points `[k, d]` to measure the renders' distance from: the nearest of them counts. */
  readonly reference?: TensorLike
}

/** The state of {@link scoreDistillationAlgorithm}. */
export interface ScoreDistillationState {
  readonly parameters: Tensor
  readonly images: Tensor
  readonly gradient: Tensor
  readonly t: number
  readonly gradientRms: number
  /** The root mean square distance of the renders from their centre. */
  readonly spread: number
  /** The root mean square distance of the renders from the nearest reference point. */
  readonly distance: number
  readonly iteration: number
}

/** What {@link scoreDistillationAlgorithm} writes. */
export interface ScoreDistillationChannels {
  readonly gradientRms: RealSteps
  readonly noiseLevel: RealSteps
  readonly spread: RealSteps
  readonly distance: RealSteps
  readonly images: TensorSteps<'float64'>
  readonly gradient: TensorSteps<'float64'>
}

/**
 * The channels of {@link scoreDistillationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { scoreDistillationChannels } from 'omai-engine/stochastic'
 * Object.keys(scoreDistillationChannels) // => ['gradientRms', 'noiseLevel', 'spread', 'distance', 'images', 'gradient']
 * ```
 */
export const scoreDistillationChannels: ChannelTable<ScoreDistillationChannels> = {
  gradientRms: stepChannels.real('root mean square of the parameter gradient over particles', 'lower'),
  noiseLevel: stepChannels.real('the noise level drawn at the step'),
  spread: stepChannels.real('root mean square distance of the renders from their centre', 'lower'),
  distance: onlyWhen(
    'with a reference',
    stepChannels.real('root mean square distance of the renders from the nearest reference point', 'lower'),
  ),
  images: stepChannels.float64('the renders', 'particles', 'dims'),
  gradient: stepChannels.float64('the gradient on each particle', 'particles', 'parameters'),
}

const rms = (x: Value): number => Math.sqrt(item(mean(square(x))) as number)

const nearestRms = (images: Tensor, reference: Tensor): number => {
  const [n, d] = images.shape as [number, number]
  const k = reference.shape[0] as number
  const gap = sub(reshape(images, [n, 1, d]), reshape(reference, [1, k, d]))
  return Math.sqrt(item(mean(min(sum(square(gap), 2), 1))) as number)
}

/**
 * Score distillation as a traced algorithm on a cloud of particles: each step draws one noise level, forms
 * {@link scoreDistillationGradient} and moves the parameters by gradient descent. A step records the gradient, the
 * renders, how spread out they are and, with a reference, how far they are from it. With the plain form the particles
 * collapse to the model's mode; with `variational` they spread over its distribution.
 *
 * @param model - The frozen noise-predicting model.
 * @param schedule - Its noise schedule.
 * @param start - The starting parameters `[n, p]`.
 * @param options - Steps, step size, renderer, weighting, baseline, the variational form and a reference.
 * @returns The algorithm.
 * @concept diffusion-models
 * @index algorithm Score distillation of a particle cloud through a renderer, plain or variational.
 * @example
 * ```ts
 * import { gaussianMixtureTruth, linearSchedule, scoreDistillationAlgorithm } from 'omai-engine/stochastic'
 * import { key, normal } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const schedule = linearSchedule()
 * // A model whose single class is a Gaussian at (0.5, -0.5).
 * const truth = gaussianMixtureTruth({ means: [[0.5, -0.5]], stds: 0.3 })
 * const start = normal(key(0), [16, 2])
 * const algorithm = scoreDistillationAlgorithm(truth.model(schedule, 'epsilon'), schedule, start, {
 *   steps: 200,
 *   reference: [[0.5, -0.5]],
 * })
 * runAlgorithm(algorithm, { maxSteps: 200 }).state.distance < 0.2 // => true
 * ```
 */
export function scoreDistillationAlgorithm(
  model: DiffusionModel,
  schedule: NoiseSchedule,
  start: TensorLike,
  options: ScoreDistillationRunOptions = {},
): Algorithm<ScoreDistillationState, keyof ScoreDistillationChannels> {
  const steps = options.steps ?? 300
  const theta0 = asTensor(start) as Tensor
  if (theta0.shape.length !== 2) throw new OmaiError('shape', `${WHO}: the start must be [n, p]`)
  const render = options.render ?? ((p: Value): Value => p)
  const reference = options.reference === undefined ? undefined : (asTensor(options.reference) as Tensor)
  const optimiser = sgd({ learningRate: options.learningRate ?? 0.5 })
  const seen = (images: Tensor): { spread: number; distance: number } => ({
    spread: rms(sub(images, mean(images, 0))),
    distance: reference === undefined ? Number.NaN : nearestRms(images, reference),
  })
  return {
    name: 'score-distillation',
    config: {
      steps,
      learningRate: options.learningRate ?? 0.5,
      weighting: options.weighting ?? 'sigma-squared',
      baseline: options.baseline ?? true,
      variational: options.variational ?? false,
      particles: theta0.shape[0] as number,
    },
    schema: channels({
      metrics: {
        gradientRms: {
          description: scoreDistillationChannels.gradientRms.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
        noiseLevel: { description: scoreDistillationChannels.noiseLevel.description },
        spread: { description: scoreDistillationChannels.spread.description, direction: 'lower' },
        distance: { description: scoreDistillationChannels.distance.description, direction: 'lower' },
      },
      tensors: {
        images: {
          role: 'output',
          description: scoreDistillationChannels.images.description,
          shape: ['particles', 'dims'],
        },
        gradient: {
          role: 'grad',
          description: scoreDistillationChannels.gradient.description,
          shape: ['particles', 'parameters'],
        },
      },
    }),
    init: () => {
      const images = primalOf(render(theta0)) as Tensor
      return {
        parameters: theta0,
        images,
        gradient: mul(theta0, 0) as Tensor,
        t: Number.NaN,
        gradientRms: Number.NaN,
        ...seen(images),
        iteration: 0,
      }
    },
    step: (s, ctx) => {
      const fake = options.variational === true ? gaussianNoiseModel(schedule, s.images) : undefined
      const estimate = scoreDistillationGradient(model, schedule, s.parameters, ctx.key, {
        ...options,
        ...(fake === undefined ? {} : { fakeModel: fake }),
      })
      const move = optimiser.update(estimate.gradient, optimiser.init(s.parameters), s.parameters)
      const parameters = applyUpdates(s.parameters, move.updates) as Tensor
      const images = primalOf(render(parameters)) as Tensor
      return {
        parameters,
        images,
        gradient: estimate.gradient,
        t: estimate.t,
        gradientRms: rms(estimate.gradient),
        ...seen(images),
        iteration: s.iteration + 1,
      }
    },
    done: (s) =>
      (s.iteration > 0 ? divergedIfNotFinite(s.gradientRms) : undefined) ??
      (s.iteration >= steps ? 'completed' : undefined),
    reason: (s) => (s.iteration >= steps ? 'the steps are used up' : undefined),
    observe: (s) => ({
      metrics:
        s.iteration === 0
          ? { spread: s.spread, ...(reference === undefined ? {} : { distance: s.distance }) }
          : {
              gradientRms: s.gradientRms,
              noiseLevel: s.t,
              spread: s.spread,
              ...(reference === undefined ? {} : { distance: s.distance }),
            },
      tensors: {
        images: { role: 'output', value: s.images },
        ...(s.iteration === 0 ? {} : { gradient: { role: 'grad' as const, value: s.gradient } }),
      },
    }),
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as ScoreDistillationState,
  }
}
