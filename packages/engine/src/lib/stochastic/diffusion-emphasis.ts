/**
 * Training recipes of diffusion models in one currency (Kingma and Gao, 2023): the weight a recipe puts on the squared
 * error of the noise prediction per unit of log signal-to-noise ratio lambda = log(alpha^2 / sigma^2). It is the
 * weighting of the loss times the density of the noise levels the recipe trains at, so recipes that differ in both
 * (uniform time with SNR-plus-one weights, EDM's log-normal noise with its own weights, the ELBO) compare on one axis;
 * the evidence lower bound is flat in it.
 */

import { asTensor, reshape, type Tensor, type TensorLike, tensor, toFlat } from '../tensor/index.ts'
import {
  type DiffusionWeighting,
  type NoiseSchedule,
  timeAtLogSnr,
  type WeightingOptions,
  x0ErrorWeight,
} from './diffusion-models.ts'

/** Options of {@link lossWeightDensity}. */
export interface LossWeightDensityOptions extends WeightingOptions {
  /**
   * How the training noise levels are drawn: 'uniform-t' (default), uniform in time over the schedule's range, or
   * `{ logNormal: [mean, sd] }`, ln(sigma / alpha) normal as in EDM (mean -1.2 and sd 1.2 there).
   */
  readonly sampling?: 'uniform-t' | { readonly logNormal: readonly [number, number] }
  /** Scale the result to a peak of 1, to compare the shapes of recipes (default false). */
  readonly normalise?: boolean
}

const normalDensity = (x: number, mean: number, sd: number): number =>
  Math.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))

/**
 * The weight on the noise-prediction error per unit of log-SNR of a training recipe. An error delta in the noise estimate
 * is an error (sigma / alpha) delta in the clean-sample estimate, so the clean-sample weight of
 * {@link x0ErrorWeight} becomes w(t) e^(-lambda) on the noise error; the density of the training levels turns time into
 * lambda: 1 / (|d lambda / dt| (tMax - tMin)) for uniform time, with |d lambda / dt| = g^2 / sigma^2, and
 * N(-lambda / 2; mean, sd) / 2 for a log-normal noise level. The density is zero outside the levels the schedule covers.
 *
 * @param schedule - The schedule.
 * @param weighting - The weighting of the loss.
 * @param logSnr - The values of lambda to evaluate at (any shape).
 * @param options - How levels are sampled, the weighting's parameters, normalisation.
 * @returns The weight density at each lambda, shaped like `logSnr`.
 * @concept diffusion-models
 * @index function Weight of a diffusion training recipe per unit of log-SNR, to compare recipes.
 * @example
 * ```ts
 * import { lossWeightDensity, linearSchedule } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * // The ELBO weights every log-SNR equally: 1 / (2 (tMax - tMin)) with uniform time.
 * const s = linearSchedule()
 * const w = toArray(lossWeightDensity(s, 'elbo', [-2, 0, 3])) as number[]
 * Math.abs((w[0] ?? 0) - (w[2] ?? 1)) < 1e-9 // => true
 * ```
 */
export function lossWeightDensity(
  schedule: NoiseSchedule,
  weighting: DiffusionWeighting,
  logSnr: TensorLike,
  options: LossWeightDensityOptions = {},
): Tensor {
  const sampling = options.sampling ?? 'uniform-t'
  const [lo, hi] = [schedule.logSnr(schedule.tMax), schedule.logSnr(schedule.tMin)]
  const span = schedule.tMax - schedule.tMin
  const grid = asTensor(logSnr)
  const raw = Array.from(toFlat(grid), (lambda) => {
    if (!(lambda >= lo && lambda <= hi)) return 0
    const t = timeAtLogSnr(schedule, lambda)
    const density =
      sampling === 'uniform-t'
        ? schedule.sigma(t) ** 2 / (schedule.diffusionSquared(t) * span)
        : normalDensity(-lambda / 2, sampling.logNormal[0], sampling.logNormal[1]) / 2
    return x0ErrorWeight(schedule, t, weighting, options) * Math.exp(-lambda) * density
  })
  const peak = options.normalise === true ? Math.max(...raw) : 1
  return reshape(tensor(raw.map((v) => (peak > 0 ? v / peak : v))), [...grid.shape]) as Tensor
}
