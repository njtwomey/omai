/**
 * Three things about a training that are worked out only when asked for: the loss of each row, how much the rows'
 * gradients disagree (gradient noise) and the sharpness of the loss (the largest eigenvalue of its Hessian,
 * `sharpness` of `optim`). `rowLosses` and `gradientNoise` take any loss over rows; the loggers are callbacks of
 * `fit` and `fitAlgorithm` that take them from the run's own loss as it trains and put them on its tape. None of them
 * costs anything unless it is among the callbacks, and each takes `every` to be taken less often.
 *
 * How they can mislead: the losses are taken with the model in evaluation mode, so with dropout or batch normalisation
 * they are not the minibatch losses of `loss`; a penalty is left out; and the gradient noise is that of a sample of the
 * rows.
 */

import { grad } from '../../autodiff/index.ts'
import { range } from '../../base/index.ts'
import { rowCount, type TabularData, take } from '../../data/index.ts'
import { globalNorm, sharpness } from '../../optim/index.ts'
import { add, item, stack, type Tensor, treeMap, type Value } from '../../tensor/index.ts'
import { type RealSteps, stepChannels, type TensorSteps } from '../../trace/index.ts'
import type { Params } from '../module/module.ts'
import type { Callback, TrainingHookContext } from './callbacks.ts'

/** A loss of the parameters on some rows, one number. */
export type RowsLoss = (params: Params, rows: TabularData) => Value

/** How much the gradients of single rows differ. */
export interface GradientNoise {
  /** The mean squared distance of the rows' gradients from their mean: the trace of their covariance. */
  readonly variance: number
  /** The squared length of the mean gradient, what the noise is to be measured against. */
  readonly signal: number
  /** How many rows were used. */
  readonly rows: number
}

/**
 * The loss of each row by itself, in the order of the rows. Under a loss that is a mean over rows, their mean is the
 * loss on all of them: the rows with the largest values are those the model gets most wrong, or cannot fit.
 *
 * @param loss - The loss on some rows.
 * @param params - The parameters.
 * @param data - The rows.
 * @returns One loss per row `[n]`.
 * @index function Loss of each row by itself.
 * @example
 * ```ts
 * import { rowLosses } from 'omai-engine/nn'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { mul, tensor, toFlat } from 'omai-engine/tensor'
 * const data = xy([[1], [2]], [[1], [3]])
 * toFlat(rowLosses((w, rows) => mse(mul(rows.x, w['w']), rows.y), { w: tensor([1]) }, data)) // => [0, 1]
 * ```
 */
export function rowLosses(loss: RowsLoss, params: Params, data: TabularData): Tensor<'float64'> {
  const each = range(rowCount(data)).map((i) => loss(params, take(data, [i])))
  return stack(each) as Tensor<'float64'>
}

/**
 * The noise of the gradient: the gradient of each row by itself, and how far they lie from their mean. A minibatch of
 * `b` rows drawn with replacement has `variance / b` of noise about `signal`: once that is the larger, a step mostly
 * follows the draw of the batch, and a larger batch or a smaller learning rate is what helps. Each row costs one
 * backward pass.
 *
 * @param loss - The loss on some rows, a mean over them.
 * @param params - The parameters.
 * @param data - The rows.
 * @param options - `rows`: how many to use, spread evenly over the data (default 128, or all of them if fewer).
 * @returns The variance of the gradient over rows and the squared length of their mean.
 * @index function Noise of the per-row gradients against their mean.
 * @example
 * ```ts
 * import { gradientNoise } from 'omai-engine/nn'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { mul, tensor } from 'omai-engine/tensor'
 * // The two rows pull w = 1 by 0 and by -8: a mean of -4, and 4 away from it on each side.
 * const data = xy([[1], [2]], [[1], [4]])
 * const noise = gradientNoise((w, rows) => mse(mul(rows.x, w['w']), rows.y), { w: tensor([1]) }, data)
 * noise.variance // => 16
 * noise.signal // => 16
 * ```
 */
export function gradientNoise(
  loss: RowsLoss,
  params: Params,
  data: TabularData,
  options: { readonly rows?: number } = {},
): GradientNoise {
  const n = rowCount(data)
  const m = Math.min(options.rows ?? 128, n)
  let total: Params | undefined
  let squares = 0
  for (let j = 0; j < m; j++) {
    const row = take(data, [Math.floor((j * n) / m)])
    const g = grad((p: Params) => loss(p, row))(params) as Params
    squares += item(globalNorm(g)) ** 2
    total = total === undefined ? g : (treeMap((a, b) => add(a, b as Value), total, g) as Params)
  }
  const signal = total === undefined ? 0 : (item(globalNorm(total)) / m) ** 2
  return { variance: Math.max(0, squares / m - signal), signal, rows: m }
}

/** What the loggers of this file are set by. */
export interface ProbeOptions {
  /** Take it at step 0, every this many steps and at the last step (default 1). */
  readonly every?: number
  /** The rows to take it on (default those the run is fitted to). */
  readonly data?: TabularData
}

/** What {@link rowLossLogger} writes. */
export interface RowLossChannels {
  readonly rowLoss: TensorSteps<'float64'>
}

/** What {@link gradientNoiseLogger} writes. */
export interface GradientNoiseChannels {
  readonly 'gradNoise/variance': RealSteps
  readonly 'gradNoise/signal': RealSteps
}

/** What {@link sharpnessLogger} writes. */
export interface SharpnessChannels {
  readonly sharpness: RealSteps
}

/** The hooks that take something at the start, every `every` steps and at the end, once at each. */
const at = (every: number, record: (ctx: TrainingHookContext<never>) => void) => ({
  onTrainStart: (ctx: TrainingHookContext<never>) => record(ctx),
  onBatchEnd: (ctx: TrainingHookContext<never>) => {
    if (ctx.step % every === 0) record(ctx)
  },
  onTrainEnd: (ctx: TrainingHookContext<never>) => {
    if (ctx.step % every !== 0) record(ctx)
  },
})

/**
 * Record the loss of each row as the training goes, `rowLoss` `[rows]`: which rows are learnt first, which never, and
 * which get worse.
 *
 * @param options - How often, and on which rows.
 * @returns The callback.
 * @concept training-callbacks
 * @example
 * ```ts
 * import { fitAlgorithm, fitChannels, mlp, rowLossLogger } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { observedRun } from 'omai-engine/trace'
 * const options = { loss: mse, optimizer: sgd({ learningRate: 0.1 }), epochs: 2, callbacks: [rowLossLogger()] }
 * const data = xy([[1], [2]], [[1], [2]])
 * const run = observedRun(fitAlgorithm(mlp([1, 1]), data, options), fitChannels(options), { rowLoss: true }, { maxSteps: 2 })
 * run.observed.rowLoss.values.length // => 3
 * ```
 */
export function rowLossLogger(options: ProbeOptions = {}): Callback<'rowLoss', RowLossChannels> {
  const description = 'loss of each row'
  return {
    name: 'rowLossLogger',
    channels: { rowLoss: stepChannels.float64(description, 'rows') },
    declares: () => ({ tensors: { rowLoss: { role: 'output', description, shape: ['rows'] } } }),
    ...at(options.every ?? 1, (ctx: TrainingHookContext<'rowLoss'>) =>
      ctx.logTensor('rowLoss', 'output', rowLosses(ctx.lossAt, ctx.params, options.data ?? ctx.data)),
    ),
  }
}

/**
 * Record the noise of the gradient as the training goes, `gradNoise/variance` and `gradNoise/signal`
 * ({@link gradientNoise}).
 *
 * @param options - How often, on which rows and how many of them (default 128, one backward pass each).
 * @returns The callback.
 * @concept training-callbacks
 * @example
 * ```ts
 * import { gradientNoiseLogger } from 'omai-engine/nn'
 * gradientNoiseLogger({ every: 10 }).name // => 'gradientNoiseLogger'
 * ```
 */
export function gradientNoiseLogger(
  options: ProbeOptions & { readonly rows?: number } = {},
): Callback<'gradNoise/variance' | 'gradNoise/signal', GradientNoiseChannels> {
  const variance = 'mean squared distance of the per-row gradients from their mean'
  const signal = 'squared length of the mean gradient of the rows'
  return {
    name: 'gradientNoiseLogger',
    channels: {
      'gradNoise/variance': stepChannels.real(variance, 'lower'),
      'gradNoise/signal': stepChannels.real(signal),
    },
    declares: () => ({
      metrics: { 'gradNoise/variance': { description: variance }, 'gradNoise/signal': { description: signal } },
    }),
    ...at(options.every ?? 1, (ctx: TrainingHookContext<'gradNoise/variance' | 'gradNoise/signal'>) => {
      const noise = gradientNoise(ctx.lossAt, ctx.params, options.data ?? ctx.data, options)
      ctx.log('gradNoise/variance', noise.variance)
      ctx.log('gradNoise/signal', noise.signal)
    }),
  }
}

/**
 * Record the sharpness of the loss as the training goes, `sharpness`: the largest eigenvalue of its Hessian, from
 * Hessian-vector products (`sharpness` of `optim`). Gradient descent with step `eta` is stable only while it is below
 * `2 / eta`, and in practice it rises to about that and stays there (the edge of stability). Each time costs tens of
 * gradient passes over the rows.
 *
 * @param options - How often, on which rows, and `tol` of the eigenvalue (default 1e-6).
 * @returns The callback.
 * @concept sharpness
 * @example
 * ```ts
 * import { fitAlgorithm, fitChannels, mlp, sharpnessLogger } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { observedRun } from 'omai-engine/trace'
 * // One weight and one bias on x = -1 and 1: the Hessian of the mean squared error is twice the identity.
 * const options = { loss: mse, optimizer: sgd({ learningRate: 0.1 }), epochs: 1, callbacks: [sharpnessLogger()] }
 * const data = xy([[-1], [1]], [[1], [2]])
 * const run = observedRun(fitAlgorithm(mlp([1, 1]), data, options), fitChannels(options), { sharpness: true }, { maxSteps: 1 })
 * Array.from(run.observed.sharpness.values.data, (v) => Math.round(v * 1e6) / 1e6) // => [2, 2]
 * ```
 */
export function sharpnessLogger(
  options: ProbeOptions & { readonly tol?: number } = {},
): Callback<'sharpness', SharpnessChannels> {
  const description = 'largest eigenvalue of the Hessian of the loss'
  return {
    name: 'sharpnessLogger',
    channels: { sharpness: stepChannels.real(description) },
    declares: () => ({ metrics: { sharpness: { description } } }),
    ...at(options.every ?? 1, (ctx: TrainingHookContext<'sharpness'>) => {
      const rows = options.data ?? ctx.data
      const top = sharpness((p) => ctx.lossAt(p as Params, rows), ctx.params, { tol: options.tol ?? 1e-6 })
      ctx.log('sharpness', top.value)
    }),
  }
}
