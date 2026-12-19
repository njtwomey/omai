/**
 * Few-step generation from a diffusion model, in EDM's noise-level parameterisation (x_sigma = x_0 + sigma eps, the
 * probability-flow ODE dx/dsigma = (x - D(x; sigma)) / sigma for a denoiser D): single DDIM and Heun steps with a
 * different noise level per sample (`ddimStep`, `heunStep`; `diffusionSampler` steps a whole batch at one time), the
 * boundary-respecting parameterisation of consistency models (`consistencyParameterisation`), their distillation and
 * training losses (Song et al., 2023; Song and Dhariwal, 2024), their multistep sampler, and the regression target of
 * progressive distillation (Salimans and Ho, 2022). The networks and the training loops of these methods are in
 * `few-step-training.ts`.
 *
 * @index module Few-step diffusion: per-sample DDIM and Heun steps, consistency models, progressive distillation target.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key, normal, randint } from '../random/index.ts'
import {
  add,
  div,
  mean,
  mul,
  promoteFloat,
  reshape,
  sqrt,
  square,
  stopGradient,
  sub,
  sum,
  type TensorLike,
  toArray,
  toVector,
  type Value,
} from '../tensor/index.ts'
import { sampleColumn } from './_columns.ts'
import type { NoiseSchedule } from './diffusion-models.ts'

/**
 * Noise levels (or times) for a batch: one number for every sample, or one per sample.
 *
 * @index structure Noise levels of a batch: one number for all samples or one per sample.
 */
export type Levels = number | readonly number[]

/**
 * A denoiser: the clean-sample estimate for a batch `[N, ...]` of noisy samples at a noise level for every sample or one
 * per sample. A consistency function f(x, sigma) is a denoiser whose estimate is the end of the trajectory.
 *
 * @index structure A denoiser function (x, sigma) giving the clean-sample estimate of a noisy batch.
 */
export type LevelDenoiser = (x: Value, sigma: Levels) => Value

/** Options of {@link ddimStep} and {@link progressiveDistillationTarget}. */
export interface LevelStepOptions {
  /**
   * Read `from` and `to` as times of this schedule, with x_t = alpha(t) x_0 + sigma(t) eps, instead of EDM noise levels
   * (alpha = 1, the level is sigma itself).
   */
  readonly schedule?: NoiseSchedule
}

const alphaOf =
  (o: LevelStepOptions): ((u: number) => number) =>
  (u) =>
    o.schedule?.alpha(u) ?? 1
const sigmaOf =
  (o: LevelStepOptions): ((u: number) => number) =>
  (u) =>
    o.schedule?.sigma(u) ?? u

/**
 * One deterministic DDIM step with a noise level per sample: the sample moves from level `from` to level `to` along the
 * probability-flow ODE with the denoiser held fixed over the step, x' = alpha_to D + (sigma_to / sigma_from)(x - alpha_from D);
 * in EDM's parameterisation (alpha = 1) an Euler step of dx/dsigma = (x - D) / sigma. A `to` of 0 returns the denoised
 * estimate.
 *
 * @param x - Noisy samples `[N, ...]` at level `from`.
 * @param denoised - The denoiser's estimate D(x; from) of the same shape.
 * @param from - The level of x, one for all samples or one per sample.
 * @param to - The level to move to, in the same form.
 * @param options - A schedule, to read the levels as its times.
 * @returns The samples at level `to`.
 * @throws OmaiError with code `shape` when a per-sample list is not one number per sample.
 * @concept diffusion-models
 * @index function One DDIM step with a different noise level per sample.
 * @example
 * ```ts
 * import { ddimStep } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(ddimStep([[4]], [[1]], 2, 1)) // => [[2.5]]
 * ```
 */
export function ddimStep(
  x: TensorLike,
  denoised: TensorLike,
  from: Levels,
  to: Levels,
  options: LevelStepOptions = {},
): Value {
  const [xs, d] = promoteFloat(x, denoised) as [Value, Value]
  const column = (levels: Levels, fn: (u: number) => number): Value => sampleColumn(levels, xs.shape, fn)
  const [alpha, sigma] = [alphaOf(options), sigmaOf(options)]
  const ratio = div(column(to, sigma), column(from, sigma))
  return add(mul(column(to, alpha), d), mul(ratio, sub(xs, mul(column(from, alpha), d))))
}

/**
 * One Heun step of dx/dsigma = (x - D(x; sigma)) / sigma from level `from` to level `to`, a level per sample (EDM's
 * second-order step): the average of the slopes at both ends, and a plain Euler step for the samples that end at 0, where
 * the second slope is undefined.
 *
 * @param denoise - The denoiser, called at the start levels and at the end levels.
 * @param x - Noisy samples `[N, ...]` at level `from`.
 * @param from - The level of x, one for all samples or one per sample.
 * @param to - The level to move to, in the same form.
 * @returns The samples at level `to`.
 * @concept diffusion-models
 * @index function One second-order Heun step of the EDM ODE with a different noise level per sample.
 * @example
 * ```ts
 * import { heunStep } from 'omai-engine/stochastic'
 * import { mul, toArray } from 'omai-engine/tensor'
 * // D = 0 makes dx/dsigma = x / sigma, whose solution x = c sigma Heun follows exactly: 4 at sigma 2 is 2 at sigma 1.
 * toArray(heunStep((x) => mul(x, 0), [[4]], 2, 1)) // => [[2]]
 * ```
 */
export function heunStep(denoise: LevelDenoiser, x: TensorLike, from: Levels, to: Levels): Value {
  const [xs] = promoteFloat(x) as [Value]
  const slope = (y: Value, s: Levels): Value => div(sub(y, denoise(y, s)), sampleColumn(s, xs.shape))
  const h = sub(sampleColumn(to, xs.shape), sampleColumn(from, xs.shape))
  const d1 = slope(xs, from)
  const euler = add(xs, mul(d1, h))
  const [zeros, rows] = typeof to === 'number' ? [to === 0 ? 1 : 0, 1] : [to.filter((s) => s === 0).length, to.length]
  if (zeros === rows) return euler
  // The second slope is taken at a positive level also for the samples that end at 0, whose result is replaced below.
  const safe: Levels = typeof to === 'number' ? to : to.map((s) => (s > 0 ? s : 1))
  const trapezoid = add(xs, mul(add(d1, slope(euler, safe)), mul(h, 0.5)))
  if (zeros === 0) return trapezoid
  const atZero = sampleColumn(to, xs.shape, (s) => (s === 0 ? 1 : 0))
  return add(mul(euler, atZero), mul(trapezoid, sub(1, atZero)))
}

/** Options of {@link ddimSample}. */
export interface LevelSampleOptions {
  /** The step: 'ddim' (first order, default) or 'heun' (second order, a denoiser call more per step). */
  readonly method?: 'ddim' | 'heun'
}

/**
 * Deterministic sampling through a decreasing grid of noise levels ending at 0: {@link ddimStep} (or {@link heunStep})
 * from each level to the next, the whole batch at the same levels.
 *
 * @param denoise - The denoiser.
 * @param grid - The levels, decreasing, from the starting level to 0 (for example `samplerTimes` with Karras spacing).
 * @param x - The starting samples at `grid[0]`.
 * @param options - The step method.
 * @returns The samples at the end of the grid.
 * @throws OmaiError with code `value` for fewer than two levels.
 * @concept diffusion-models
 * @index function Deterministic DDIM or Heun sampling of a denoiser through a grid of noise levels.
 * @example
 * ```ts
 * import { ddimSample } from 'omai-engine/stochastic'
 * import { add, mul, toArray } from 'omai-engine/tensor'
 * // A denoiser that always answers 3 sends every sample to 3 in one step.
 * toArray(ddimSample((x) => add(mul(x, 0), 3), [5, 1, 0], [[7]])) // => [[3]]
 * ```
 */
export function ddimSample(
  denoise: LevelDenoiser,
  grid: TensorLike,
  x: TensorLike,
  options: LevelSampleOptions = {},
): Value {
  const gridFlat = toVector(grid, 'ddimSample')
  if (gridFlat.length < 2) throw new OmaiError('value', 'ddimSample: the grid needs at least two levels')
  let y = promoteFloat(x)[0] as Value
  for (let i = 0; i + 1 < gridFlat.length; i++) {
    const [from, to] = [gridFlat[i] ?? 0, gridFlat[i + 1] ?? 0]
    y = options.method === 'heun' ? heunStep(denoise, y, from, to) : ddimStep(y, denoise(y, from), from, to)
  }
  return y
}

// --- Consistency models ---------------------------------------------------------------------------------------------

/** The scalings of a preconditioned network at one noise level: D = c_skip x + c_out F(c_in x, c_noise). */
export interface Preconditioning {
  readonly cSkip: number
  readonly cOut: number
  readonly cIn: number
  readonly cNoise: number
}

/** Options of {@link consistencyParameterisation}. */
export interface ConsistencyParameterisationOptions {
  /** The smallest noise level epsilon, where the function is the identity (default 0.002). */
  readonly sigmaMin?: number
  /** The standard deviation of the data (default 0.5). */
  readonly sigmaData?: number
}

/**
 * The parameterisation of a consistency function (Song et al., 2023): f(x, sigma) = c_skip(sigma) x + c_out(sigma) F(c_in x,
 * c_noise) with c_skip = sigma_d^2 / ((sigma - epsilon)^2 + sigma_d^2) and c_out = sigma_d (sigma - epsilon) /
 * sqrt(sigma_d^2 + sigma^2), so that c_skip(epsilon) = 1 and c_out(epsilon) = 0: the boundary condition f(x, epsilon) = x holds
 * whatever the network. The input and noise scalings are EDM's ({@link edmPreconditioning}).
 *
 * @param options - The smallest level epsilon (default 0.002) and the data's standard deviation (default 0.5).
 * @returns A function of the noise level giving the four scalings.
 * @concept consistency-models
 * @index function Consistency-model scalings c_skip and c_out that make f(x, epsilon) = x exact.
 * @example
 * ```ts
 * import { consistencyParameterisation } from 'omai-engine/stochastic'
 * const c = consistencyParameterisation()
 * [c(0.002).cSkip, c(0.002).cOut] // => [1, 0]
 * ```
 */
export function consistencyParameterisation(
  options: ConsistencyParameterisationOptions = {},
): (sigma: number) => Preconditioning {
  const [eps, data] = [options.sigmaMin ?? 0.002, options.sigmaData ?? 0.5]
  return (sigma) => {
    const total = sigma * sigma + data * data
    return {
      cSkip: (data * data) / ((sigma - eps) ** 2 + data * data),
      cOut: (data * (sigma - eps)) / Math.sqrt(total),
      cIn: 1 / Math.sqrt(total),
      cNoise: Math.log(sigma) / 4,
    }
  }
}

/**
 * A denoiser made of a raw network and its scalings: D(x, sigma) = c_skip x + c_out F(c_in x, c_noise), at a noise level per
 * sample. With {@link consistencyParameterisation} it is a consistency function, with `edmPreconditioning` an EDM denoiser.
 *
 * @param raw - The network F: the scaled input `[N, ...]` and the noise feature c_noise (a number, or one per sample).
 * @param preconditioning - The scalings at a noise level.
 * @returns The denoiser.
 * @concept consistency-models
 * @index function A denoiser from a raw network and its preconditioning scalings.
 * @example
 * ```ts
 * import { preconditionedDenoiser } from 'omai-engine/stochastic'
 * import { mul, toArray } from 'omai-engine/tensor'
 * // With c_skip = 1 and c_out = 0 the network does not matter: D = x.
 * const d = preconditionedDenoiser((input) => mul(input, 9), () => ({ cSkip: 1, cOut: 0, cIn: 1, cNoise: 0 }))
 * toArray(d(mul([[2]], 1), 1)) // => [[2]]
 * ```
 */
export function preconditionedDenoiser(
  raw: (input: Value, noise: Levels) => Value,
  preconditioning: (sigma: number) => Preconditioning,
): LevelDenoiser {
  return (x, sigma) => {
    const column = (pick: (c: Preconditioning) => number): Value =>
      sampleColumn(sigma, x.shape, (s) => pick(preconditioning(s)))
    const noise: Levels =
      typeof sigma === 'number' ? preconditioning(sigma).cNoise : sigma.map((s) => preconditioning(s).cNoise)
    return add(
      mul(
        column((c) => c.cSkip),
        x,
      ),
      mul(
        column((c) => c.cOut),
        raw(
          mul(
            column((c) => c.cIn),
            x,
          ),
          noise,
        ),
      ),
    )
  }
}

/** How two consistency outputs are compared: mean squared error, or the pseudo-Huber distance of Song and Dhariwal (2024). */
export type ConsistencyDistance = 'l2' | 'pseudo-huber'

/** Options of {@link consistencyDistillationLoss} and {@link consistencyTrainingLoss}. */
export interface ConsistencyLossOptions {
  /** The discretisation of the noise levels, increasing: the pair (levels[n], levels[n + 1]) is drawn for each sample. */
  readonly levels: readonly number[]
  /** The distance between the two outputs (default 'l2'). */
  readonly distance?: ConsistencyDistance
}

/** Options of {@link consistencyDistillationLoss}. */
export interface ConsistencyDistillationOptions extends ConsistencyLossOptions {
  /** The teacher's one step from the upper level to the lower: 'heun' (default) or 'euler' (a DDIM step). */
  readonly solver?: 'heun' | 'euler'
}

function checkLevels(levels: readonly number[], who: string): void {
  if (levels.length < 2 || levels.some((s, i) => !(s > 0) || (i > 0 && !(s > (levels[i - 1] ?? 0)))))
    throw new OmaiError('value', `${who}: levels must be at least two positive, increasing noise levels`)
}

/** The distance between two batches of outputs, averaged over the batch. */
function outputDistance(a: Value, b: Value, kind: ConsistencyDistance): Value {
  const diff = sub(a, b)
  if (kind === 'l2') return mean(square(diff))
  const n = a.shape[0] ?? 1
  const c = 0.00054 * Math.sqrt(a.shape.slice(1).reduce((p, q) => p * q, 1))
  const squared = sum(reshape(square(diff), [n, -1]), 1)
  return mean(sub(sqrt(add(squared, c * c)), c))
}

/** A pair of adjacent levels for each of n samples: the lower and the upper one. */
function levelPairs(k: Key, n: number, levels: readonly number[]): { lower: number[]; upper: number[] } {
  const index = toArray(randint(k, [n], 0, levels.length - 1)) as number[]
  return { lower: index.map((i) => levels[i] ?? 0), upper: index.map((i) => levels[i + 1] ?? 0) }
}

/**
 * The consistency-distillation loss (Song et al., 2023): for each sample a pair of adjacent levels (lower, upper), the
 * noised data x = x_0 + upper z, one step of the teacher's ODE solver from x down to the lower level, and the distance between
 * the student's output at (x, upper) and the target network's output at the stepped point and the lower level, which carries no gradient.
 * Differentiate through the student's parameters; the target is usually an exponential moving average of the student.
 *
 * @param student - The consistency function being trained.
 * @param target - The target consistency function (held constant).
 * @param teacher - The teacher's denoiser, whose ODE gives the step.
 * @param x0 - Clean samples `[N, ...]`.
 * @param k - The random key (the levels and the noise draw from it).
 * @param options - The levels, the teacher's solver and the distance.
 * @returns The scalar loss.
 * @throws OmaiError with code `value` for fewer than two increasing positive levels.
 * @concept consistency-models
 * @index function Consistency-distillation loss against a teacher denoiser's ODE step.
 * @example
 * ```ts
 * import { consistencyDistillationLoss } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * import { item, mul } from 'omai-engine/tensor'
 * // Student, target and teacher that all answer 0 agree everywhere.
 * const zero = (x: never) => mul(x, 0)
 * item(consistencyDistillationLoss(zero, zero, zero, [[1], [2]], key(0), { levels: [0.1, 1, 10] })) // => 0
 * ```
 */
export function consistencyDistillationLoss(
  student: LevelDenoiser,
  target: LevelDenoiser,
  teacher: LevelDenoiser,
  x0: TensorLike,
  k: Key,
  options: ConsistencyDistillationOptions,
): Value {
  checkLevels(options.levels, 'consistencyDistillationLoss')
  const [data] = promoteFloat(x0) as [Value]
  const { lower, upper } = levelPairs(foldIn(k, 0), data.shape[0] ?? 1, options.levels)
  const x = add(data, mul(normal(foldIn(k, 1), data.shape), sampleColumn(upper, data.shape)))
  const stepped =
    options.solver === 'euler' ? ddimStep(x, teacher(x, upper), upper, lower) : heunStep(teacher, x, upper, lower)
  return outputDistance(student(x, upper), stopGradient(target(stepped, lower)), options.distance ?? 'l2')
}

/**
 * The consistency-training loss (Song et al., 2023), with no teacher: the same noise z gives x = x_0 + upper z and
 * x' = x_0 + lower z, and the loss is the distance between the student's output at (x, upper) and the target network's
 * output at (x', lower), which carries no gradient.
 *
 * @param student - The consistency function being trained.
 * @param target - The target consistency function (held constant).
 * @param x0 - Clean samples `[N, ...]`.
 * @param k - The random key.
 * @param options - The levels and the distance.
 * @returns The scalar loss.
 * @throws OmaiError with code `value` for fewer than two increasing positive levels.
 * @concept consistency-models
 * @index function Consistency-training loss: neighbouring noise levels of the same sample, no teacher.
 * @example
 * ```ts
 * import { consistencyTrainingLoss } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * import { item, mul } from 'omai-engine/tensor'
 * // A function that ignores its noisy input agrees with itself at every level.
 * const same = (x: never) => mul(x, 0)
 * item(consistencyTrainingLoss(same, same, [[1], [2]], key(0), { levels: [0.1, 1, 10] })) // => 0
 * ```
 */
export function consistencyTrainingLoss(
  student: LevelDenoiser,
  target: LevelDenoiser,
  x0: TensorLike,
  k: Key,
  options: ConsistencyLossOptions,
): Value {
  checkLevels(options.levels, 'consistencyTrainingLoss')
  const [data] = promoteFloat(x0) as [Value]
  const { lower, upper } = levelPairs(foldIn(k, 0), data.shape[0] ?? 1, options.levels)
  const z = normal(foldIn(k, 1), data.shape)
  const at = (levels: readonly number[]): Value => add(data, mul(z, sampleColumn(levels, data.shape)))
  return outputDistance(student(at(upper), upper), stopGradient(target(at(lower), lower)), options.distance ?? 'l2')
}

/** Options of {@link consistencySample}. */
export interface ConsistencySampleOptions {
  /** The noise levels of the steps, decreasing: the first is where the noise is drawn, each later one a re-noising. */
  readonly levels: readonly number[]
  /** The shape of the samples `[N, ...]`. */
  readonly shape: readonly number[]
  /** The smallest level epsilon (default 0.002), the noise that the data are taken to have at the end. */
  readonly sigmaMin?: number
}

/**
 * Multistep consistency sampling (Song et al., 2023, algorithm 1): draw x = levels[0] z, apply the consistency function;
 * then for each later level tau, add noise sqrt(tau^2 - epsilon^2) z' to the current estimate and apply the function at tau.
 * One level is single-step sampling; each added level spends a network call to correct the estimate.
 *
 * @param f - The consistency function.
 * @param k - The random key.
 * @param options - The levels (decreasing), the sample shape and epsilon.
 * @returns The samples.
 * @throws OmaiError with code `value` for levels that are not decreasing and above epsilon.
 * @concept consistency-models
 * @index function Single- or multistep consistency sampling with re-noising between steps.
 * @example
 * ```ts
 * import { consistencySample } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * import { add, mul, toArray } from 'omai-engine/tensor'
 * toArray(consistencySample((x) => add(mul(x, 0), 1), key(0), { levels: [80, 5], shape: [2, 1] })) // => [[1], [1]]
 * ```
 */
export function consistencySample(f: LevelDenoiser, k: Key, options: ConsistencySampleOptions): Value {
  const eps = options.sigmaMin ?? 0.002
  const levels = options.levels
  if (levels.length < 1 || levels.some((s, i) => !(s > eps) || (i > 0 && !(s < (levels[i - 1] ?? 0)))))
    throw new OmaiError('value', `consistencySample: levels must be decreasing and above sigmaMin = ${eps}`)
  const [first = 0, ...rest] = levels
  let x = f(mul(normal(foldIn(k, 0), options.shape), first), first)
  for (const [i, tau] of rest.entries())
    x = f(add(x, mul(normal(foldIn(k, i + 1), options.shape), Math.sqrt(tau * tau - eps * eps))), tau)
  return x
}

// --- Progressive distillation ---------------------------------------------------------------------------------------

/**
 * The regression target of progressive distillation (Salimans and Ho, 2022): the clean-sample estimate whose single DDIM
 * step from level `from` to level `to` lands on the result of the teacher's two steps. With r = sigma_to / sigma_from the step
 * x' = alpha_to D + r (x - alpha_from D) is solved for D, D = (x_end - r x) / (alpha_to - r alpha_from); in EDM's
 * parameterisation (alpha = 1) that is (x_end - r x) / (1 - r).
 *
 * @param x - Noisy samples at level `from`.
 * @param xTwoSteps - The teacher's result after two DDIM steps, through the middle level, at level `to`.
 * @param from - The starting level, one for all samples or one per sample.
 * @param to - The end level, in the same form.
 * @param options - A schedule, to read the levels as its times.
 * @returns The target for the student's denoiser output at (x, from).
 * @concept diffusion-models
 * @index function Progressive-distillation target: the denoised value whose DDIM step equals two teacher steps.
 * @example
 * ```ts
 * import { progressiveDistillationTarget } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * // Levels 2 to 1 give r = 1/2: (3 - 4 / 2) / (1 - 1/2) = 2.
 * toArray(progressiveDistillationTarget([[4]], [[3]], 2, 1)) // => [[2]]
 * ```
 */
export function progressiveDistillationTarget(
  x: TensorLike,
  xTwoSteps: TensorLike,
  from: Levels,
  to: Levels,
  options: LevelStepOptions = {},
): Value {
  const [xs, xe] = promoteFloat(x, xTwoSteps) as [Value, Value]
  const column = (levels: Levels, fn: (u: number) => number): Value => sampleColumn(levels, xs.shape, fn)
  const [alpha, sigma] = [alphaOf(options), sigmaOf(options)]
  const ratio = div(column(to, sigma), column(from, sigma))
  return div(sub(xe, mul(ratio, xs)), sub(column(to, alpha), mul(ratio, column(from, alpha))))
}
