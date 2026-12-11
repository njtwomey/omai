/**
 * Keeping the clean-sample estimate of a diffusion sampler in range: the static clip to a fixed interval, and dynamic
 * thresholding (Saharia et al., 2022, Imagen), which rescales each sample by a high quantile of its own absolute values
 * when that quantile exceeds one, so strong guidance saturates a sample's shape instead of its pixels. The rule is a
 * function of the estimate ({@link thresholdX0}), an option of the samplers (`clipX0`) and a wrapper of a model
 * ({@link dynamicThresholding}).
 */

import { OmaiError } from '../base/index.ts'
import {
  abs,
  add,
  clip as clamp,
  div,
  maximum,
  mul,
  neg,
  promoteFloat,
  reshape,
  sliceAxis,
  sort,
  stopGradient,
  sub,
  type TensorLike,
  type Value,
} from '../tensor/index.ts'
import {
  type DiffusionModel,
  type DiffusionPrediction,
  fromX0AndNoise,
  type NoiseSchedule,
  toX0AndNoise,
} from './diffusion-models.ts'

/** Dynamic thresholding: per sample, s = max(floor, quantile(|x0|, percentile)); clip to [-s, s]; divide by s. */
export interface DynamicClip {
  readonly kind: 'dynamic'
  /** The level of the quantile of the absolute values, in [0, 1] (Imagen uses 0.995). */
  readonly percentile: number
  /** The smallest scale s (default 1, so samples already inside [-1, 1] are left alone). */
  readonly floor?: number
}

/** How a sampler keeps the clean-sample estimate in range: a fixed interval, or {@link DynamicClip}. */
export type ClipX0 = readonly [number, number] | DynamicClip

/**
 * The quantile of each row of a matrix by linear interpolation of the sorted row (numpy's default), in tensor operations.
 *
 * @param x - A matrix `[n, m]`.
 * @param level - The level in [0, 1].
 * @returns The quantile of every row `[n]`.
 */
function rowQuantile(x: Value, level: number): Value {
  const [n, m] = [x.shape[0] ?? 1, x.shape[1] ?? 1]
  const sorted = sort(x, 1)
  const position = level * (m - 1)
  const lo = Math.floor(position)
  const weight = position - lo
  const at = (i: number): Value => reshape(sliceAxis(sorted, 1, i, i + 1), [n])
  return weight === 0 ? at(lo) : add(mul(at(lo), 1 - weight), mul(at(Math.min(lo + 1, m - 1)), weight))
}

/**
 * Keep a clean-sample estimate in range: a fixed interval clips to it; the dynamic rule divides each sample by the
 * scale s = max(floor, quantile of its absolute values) after clipping to [-s, s], so the result lies in [-1, 1] when the
 * floor is at least 1. The scale is treated as a constant for gradients.
 *
 * @param x0 - The estimate `[N, ...]`.
 * @param clip - The interval, or the dynamic rule.
 * @returns The thresholded estimate, shaped like `x0`.
 * @throws OmaiError with code `value` for a percentile outside [0, 1] or a non-positive floor.
 * @concept diffusion-models
 * @index function Clip a diffusion clean-sample estimate to a range or by dynamic thresholding.
 * @example
 * ```ts
 * import { thresholdX0 } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * // The largest absolute value is 3, so the row is clipped to [-3, 3] and divided by 3.
 * toArray(thresholdX0([[1.5, -3]], { kind: 'dynamic', percentile: 1 })) // => [[0.5, -1]]
 * ```
 */
export function thresholdX0(x0: TensorLike, clip: ClipX0): Value {
  const [x] = promoteFloat(x0) as [Value]
  if (Array.isArray(clip)) return clamp(x, clip[0], clip[1])
  const { percentile, floor = 1 } = clip as DynamicClip
  if (!(percentile >= 0 && percentile <= 1))
    throw new OmaiError('value', `thresholdX0: percentile ${percentile} is not in [0, 1] (0.995 is Imagen's)`)
  if (!(floor > 0)) throw new OmaiError('value', 'thresholdX0: the floor must be positive')
  const n = x.shape[0] ?? 1
  const scale = stopGradient(maximum(rowQuantile(reshape(abs(x), [n, -1]), percentile), floor))
  const column = reshape(scale, [n, ...x.shape.slice(1).map(() => 1)])
  return div(clamp(x, neg(column), column), column)
}

/** Options of {@link dynamicThresholding}. */
export interface DynamicThresholdingOptions {
  /** The level of the quantile of the absolute values, in [0, 1] (Imagen uses 0.995). */
  readonly percentile: number
  /** The smallest scale (default 1). */
  readonly floor?: number
  /** What the wrapped model predicts, and so what the wrapper returns (default 'epsilon'). */
  readonly prediction?: DiffusionPrediction
}

/**
 * Dynamic thresholding as a wrapper of a model: the clean-sample estimate implied by the model's output is thresholded
 * ({@link thresholdX0}) and the output consistent with the new estimate is returned, in the same parameterisation, so any
 * sampler (and the guidance that came before) runs unchanged. The same as the samplers' `clipX0: { kind: 'dynamic' }`.
 *
 * @param model - The model to wrap, usually the guided one.
 * @param schedule - Its schedule.
 * @param options - The percentile, the floor and what the model predicts.
 * @returns The thresholded model.
 * @concept diffusion-models
 * @index function Wrap a diffusion model so its clean-sample estimate is dynamically thresholded.
 * @example
 * ```ts
 * import { dynamicThresholding, gaussianMixtureTruth, linearSchedule } from 'omai-engine/stochastic'
 * import { item, sum, tensor } from 'omai-engine/tensor'
 * const schedule = linearSchedule()
 * const truth = gaussianMixtureTruth({ means: [[3]], stds: 0.1 })
 * // Data near 3: the clean-sample estimate 3 is divided by itself, giving 1.
 * const wrapped = dynamicThresholding(truth.model(schedule, 'x0'), schedule, { percentile: 1, prediction: 'x0' })
 * Math.round(item(sum(wrapped(tensor([[3]]), 0.001)))) // => 1
 * ```
 */
export function dynamicThresholding(
  model: DiffusionModel,
  schedule: NoiseSchedule,
  options: DynamicThresholdingOptions,
): DiffusionModel {
  const prediction = options.prediction ?? 'epsilon'
  const clip: DynamicClip =
    options.floor === undefined
      ? { kind: 'dynamic', percentile: options.percentile }
      : { kind: 'dynamic', percentile: options.percentile, floor: options.floor }
  return (x, t) => {
    const [alpha, sigma] = [schedule.alpha(t), schedule.sigma(t)]
    const { x0 } = toX0AndNoise(prediction, model(x, t), x, alpha, sigma)
    const fixed = thresholdX0(x0, clip)
    return fromX0AndNoise(prediction, fixed, div(sub(x, mul(fixed, alpha)), sigma), alpha, sigma)
  }
}
