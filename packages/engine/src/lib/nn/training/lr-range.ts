/**
 * The learning-rate range test (Smith, 2017): train for a short run while the learning rate rises geometrically from a
 * tiny value to a large one, and read the loss against the rate. The loss is flat while the rate is too small to matter,
 * falls while the rate suits the problem and blows up past it, so the rate where it falls fastest is a good step size
 * to train with. The run is `fitAlgorithm`'s own, so it can be traced like any training, and the model is left as it was.
 *
 * @index module The learning-rate range test: loss against a rising rate, and a step size from it.
 */

import { OmaiError } from '../../base/index.ts'
import type { TabularData } from '../../data/index.ts'
import { adam, type GradientTransformation, type LearningRate } from '../../optim/index.ts'
import { exponentialMovingAverage } from '../../signal/index.ts'
import {
  argmin,
  geomspace,
  isfinite,
  item,
  min,
  sliceAxis,
  sub,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import { type RunOptions, runAlgorithm } from '../../trace/index.ts'
import type { Module } from '../module/module.ts'
import type { Callback } from './callbacks.ts'
import { type FitOptions, fitAlgorithm } from './fit.ts'

/**
 * Options of {@link learningRateRangeTest}: the loss or objective, batch size, key, penalty and clipping of the training
 * it stands in for, the range of rates, and the run's tracer and policy.
 */
export interface LearningRateRangeOptions
  extends Pick<FitOptions, 'loss' | 'objective' | 'batchSize' | 'key' | 'penalty' | 'clipNorm'>,
    Pick<RunOptions, 'tracer' | 'policy'> {
  /** The first rate (default 1e-6). */
  readonly from?: number
  /** The last rate (default 1). */
  readonly to?: number
  /** The number of steps from the first rate to the last (default 100). */
  readonly steps?: number
  /** The optimiser under test, given the rising rate (default Adam). */
  readonly optimizer?: (learningRate: LearningRate) => GradientTransformation
  /** The weight of the past in the smoothed loss, in [0, 1) (default 0.9; 0 is the loss itself). */
  readonly smoothing?: number
  /** Stop once the smoothed loss is this many times its lowest (default 4). */
  readonly stopRatio?: number
}

/** What a range test found. */
export interface LearningRateRange {
  /** The rate of each step taken `[n]`. */
  readonly rates: Value
  /** The minibatch loss before each step's update `[n]`. */
  readonly losses: Value
  /** The exponentially smoothed losses `[n]`. */
  readonly smoothed: Value
  /**
   * The step size to try: the rate in the middle of the tenth of the run over which the smoothed loss fell most, after
   * the first steps (as many as the smoothing averages).
   */
  readonly steepest: number
  /** The rate at the lowest smoothed loss, which is already close to too large. */
  readonly minimum: number
  /** How the run ended: `completed`, `stopped` (the loss grew past the stop ratio) or `diverged`. */
  readonly status: string
}

/** The index of the smallest finite value (0 when there is none). */
const lowest = (x: Value): number => item(argmin(where(isfinite(x), x, Number.POSITIVE_INFINITY)))

/**
 * Run a learning-rate range test: minibatch training with the rate rising geometrically from `from` to `to`, one rate
 * per step, stopped early when the loss blows up. The model is not changed.
 *
 * @param model - The module; its current parameters are the starting point.
 * @param data - The training data.
 * @param options - Loss or objective, batch size, key, the range and number of steps, and the optimiser.
 * @returns The rates, the losses and two readings of the step size.
 * @throws OmaiError with code `value` for a range that does not rise from a positive rate, fewer than two steps or a
 *   smoothing outside [0, 1).
 * @concept training
 * @index function Learning-rate range test: loss against a rising rate, and a step size.
 * @example
 * ```ts
 * import { learningRateRangeTest, Linear } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const data = xy([[0], [1], [2]], [[1], [3], [5]])
 * const optimizer = (learningRate) => sgd({ learningRate })
 * const r = learningRateRangeTest(new Linear(1, 1, { key: key(0) }), data, { loss: mse, optimizer, from: 1e-4, to: 10, steps: 40 })
 * r.status // => 'stopped'
 * r.steepest > 0.01 && r.steepest < 1 // => true
 * ```
 */
export function learningRateRangeTest(
  model: Module,
  data: TabularData,
  options: LearningRateRangeOptions,
): LearningRateRange {
  const { from = 1e-6, to = 1, steps = 100, smoothing = 0.9, stopRatio = 4 } = options
  if (!(from > 0 && to > from))
    throw new OmaiError('value', `learningRateRangeTest: rates must rise from a positive one, got ${from} to ${to}`)
  if (!Number.isInteger(steps) || steps < 2) throw new OmaiError('value', 'learningRateRangeTest: need steps >= 2')
  if (!(smoothing >= 0 && smoothing < 1))
    throw new OmaiError('value', `learningRateRangeTest: smoothing must be in [0, 1), got ${smoothing}`)
  const grid = geomspace(from, to, steps) as Tensor
  const values = toFlat(grid)
  const schedule = (t: number): number => values[Math.min(t, steps - 1)] as number
  const losses: number[] = []
  const smoothedLosses = (): Value => exponentialMovingAverage(tensor(losses), 1 - smoothing)
  const watch: Callback = {
    name: 'learning-rate range',
    onBatchEnd: (ctx) => {
      losses.push(ctx.loss)
      if (!Number.isFinite(ctx.loss)) return
      const smoothed = smoothedLosses()
      const best = item(min(smoothed))
      const last = item(sliceAxis(smoothed, 0, losses.length - 1, losses.length))
      // `ratio` times the lowest, written so that it also holds for a loss that goes below zero.
      if (last - best > (stopRatio - 1) * Math.abs(best))
        ctx.stop(`the smoothed loss passed ${stopRatio} times its lowest at rate ${schedule(losses.length - 1)}`)
    },
  }
  const optimizer = options.optimizer ?? ((learningRate: LearningRate) => adam({ learningRate }))
  const algorithm = fitAlgorithm(model, data, {
    ...(options.loss === undefined ? {} : { loss: options.loss }),
    ...(options.objective === undefined ? {} : { objective: options.objective }),
    ...(options.batchSize === undefined ? {} : { batchSize: options.batchSize }),
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(options.penalty === undefined ? {} : { penalty: options.penalty }),
    ...(options.clipNorm === undefined ? {} : { clipNorm: options.clipNorm }),
    phases: [{ name: 'range test', optimizer: optimizer(schedule), learningRate: schedule, steps }],
    callbacks: [watch],
  })
  const run = runAlgorithm(algorithm, {
    maxSteps: steps,
    ...(options.tracer === undefined ? {} : { tracer: options.tracer }),
    ...(options.policy === undefined ? {} : { policy: options.policy }),
  })
  const n = losses.length
  const smoothed = smoothedLosses()
  // The fall over a tenth of the run, since one step's fall is mostly the difference between two minibatches; and only
  // once the smoothed loss averages enough of them.
  const window = Math.max(1, Math.floor(n / 10))
  const start = Math.min(Math.ceil(1 / (1 - smoothing)), Math.floor(n / 4))
  const change =
    n - start > window
      ? sub(sliceAxis(smoothed, 0, start + window, n), sliceAxis(smoothed, 0, start, n - window))
      : undefined
  return {
    rates: sliceAxis(grid, 0, 0, n),
    losses: tensor(losses),
    smoothed,
    steepest: values[change === undefined ? 0 : start + lowest(change) + (window >> 1)] as number,
    minimum: values[lowest(smoothed)] as number,
    status: run.status,
  }
}
