/**
 * Training a neural process: `neuralProcessLoss` is the negative log-likelihood of every point of a task under the
 * model's Gaussian given the first points as context (for a latent model, the negative evidence lower bound, with the
 * KL between the Gaussian given all the points and the one given the context), and `neuralProcessAlgorithm` runs the
 * loop over fresh tasks from a sampler: a batch of tasks, a random context size, a gradient step. `trainNeuralProcess`
 * runs it and returns the parameters and the history of losses.
 */

import { valueAndGrad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { gaussianNll } from '../../losses/index.ts'
import { adam, applyUpdates, type GradientTransformation, globalNorm } from '../../optim/index.ts'
import { foldIn, type Key, key as makeKey, normal, uniform } from '../../random/index.ts'
import {
  add,
  asTensor,
  div,
  item,
  mean,
  mul,
  primalOf,
  reshape,
  sliceAxis,
  stack,
  sum,
  type Value,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  withContract,
} from '../../trace/index.ts'
import type { Params } from '../module/module.ts'
import { latentKl, type NeuralProcess, type PointSet } from '../module/neural-process.ts'

/** The options of {@link neuralProcessLoss}. */
export interface NeuralProcessLossOptions {
  /** How many of the first points of each task are the context (at least 1, at most the number of points). */
  readonly contextSize: number
  /** The key of the latent sample (latent models; default `key(0)`). */
  readonly key?: Key
  /** The weight of the KL term of a latent model (default 1). */
  readonly klWeight?: number
}

/**
 * The loss of a neural process on a batch of tasks: the mean over tasks and target points of the negative Gaussian
 * log-density of the targets (summed over the output dimensions), with the first `contextSize` points as context and
 * all the points as targets. A latent model adds `klWeight` times the KL from the Gaussian given the context to the one
 * given all the points, over the number of points, the negative ELBO with the latent decoded from a draw of the second.
 * The points of a task should be in random order, so the context is a random subset.
 *
 * @param model - The neural process.
 * @param params - Its parameters.
 * @param task - The tasks' points: `x` `[b, n, xDim]` and `y` `[b, n, yDim]` (or one task, `[n, .]`).
 * @param options - The context size, the key of the latent draw and the KL weight.
 * @returns The scalar loss, differentiable in `params`.
 * @throws OmaiError with code `value` for a context size outside 1 to n.
 * @concept meta-learning
 * @index function Neural-process loss: Gaussian negative log-likelihood given a context prefix, or the negative ELBO.
 * @example
 * ```ts
 * import { neuralProcess, neuralProcessLoss } from 'omai-engine/nn'
 * import { item } from 'omai-engine/tensor'
 * const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 8 })
 * const task = { x: [[0], [1], [2]], y: [[0], [1], [0]] }
 * Number.isFinite(item(neuralProcessLoss(model, model.params, task, { contextSize: 2 }))) // => true
 * ```
 */
export function neuralProcessLoss(
  model: NeuralProcess,
  params: Params,
  task: PointSet,
  options: NeuralProcessLossOptions,
): Value {
  const x0 = asTensor(task.x) as Value
  const y0 = asTensor(task.y) as Value
  const x = x0.shape.length === 2 ? reshape(x0, [1, ...x0.shape]) : x0
  const y = y0.shape.length === 2 ? reshape(y0, [1, ...y0.shape]) : y0
  const n = x.shape[1] ?? 0
  const c = options.contextSize
  if (!Number.isInteger(c) || c < 1 || c > n) {
    throw new OmaiError('value', `neuralProcessLoss: the context size must be an integer from 1 to ${n}, got ${c}`)
  }
  const context = { x: sliceAxis(x, 1, 0, c), y: sliceAxis(y, 1, 0, c) }
  let prediction: ReturnType<NeuralProcess['apply']>
  let kl: Value | undefined
  if (model.latentDim > 0) {
    const posterior = model.latentDistribution(params, { x, y })
    const prior = model.latentDistribution(params, context)
    const draw = normal(options.key ?? makeKey(0), posterior.mean.shape)
    prediction = model.apply(params, context, x, { z: add(posterior.mean, mul(posterior.std, draw)) })
    kl = mean(latentKl(posterior, prior))
  } else {
    prediction = model.apply(params, context, x)
  }
  const perPoint = sum(
    gaussianNll(prediction.mean, y, mul(prediction.std, prediction.std), { full: true, reduction: 'none' }),
    -1,
  )
  const nll = mean(perPoint)
  return kl === undefined ? nll : add(nll, mul(div(kl, n), options.klWeight ?? 1))
}

/** One iteration of a neural-process run. */
export interface NeuralProcessHistoryEntry {
  readonly iteration: number
  /** The loss on the batch of this iteration. */
  readonly loss: number
  /** The context size of this iteration. */
  readonly contextSize: number
  readonly gradNorm: number
}

/** The state of a neural-process run. */
export interface NeuralProcessState {
  readonly params: Params
  readonly optState: unknown
  readonly iteration: number
  readonly history: readonly NeuralProcessHistoryEntry[]
}

/** The paths a neural-process run logs. */
export type NeuralProcessPath = 'np/loss' | 'np/contextSize' | 'np/gradNorm'

/** What a neural-process run logs. */
export const neuralProcessContract: Contract<NeuralProcessState, NeuralProcessPath> = defineContract({
  'np/loss': scalar({
    description: 'the loss on the batch of tasks of this iteration',
    direction: 'lower',
    quantity: 'objective',
  }),
  'np/contextSize': scalar({ description: 'the number of context points of this iteration' }),
  'np/gradNorm': scalar({
    description: 'the norm of the gradient of the loss',
    direction: 'lower',
    quantity: 'stationarity',
  }),
})

/** Options of {@link trainNeuralProcess} and {@link neuralProcessAlgorithm}. */
export interface NeuralProcessTrainOptions {
  readonly model: NeuralProcess
  /** A task from a key: points `x` `[n, xDim]` and `y` `[n, yDim]`, the same `n` every time (see `gpFunctionTasks`). */
  readonly sampleTask: (key: Key) => PointSet
  /** Iterations (gradient steps). */
  readonly iterations: number
  /** Tasks per iteration (default 16). */
  readonly batch?: number
  /** The context size, or the range `[least, most]` it is drawn from each iteration (default `[1, 10]`, capped at n). */
  readonly contextSize?: number | readonly [number, number]
  /** The optimiser (default Adam at 1e-3). */
  readonly optimiser?: GradientTransformation
  /** The KL weight of a latent model (default 1). */
  readonly klWeight?: number
  /** Start from these parameters instead of the model's own. */
  readonly params?: Params
  /** The key of the run (default `key(0)`). */
  readonly key?: Key
}

/** What {@link neuralProcessAlgorithm} writes. */
export interface NeuralProcessChannels {
  readonly loss: RealSteps
  readonly 'np/loss': RealSteps
  readonly 'np/contextSize': CountSteps
  readonly 'np/gradNorm': RealSteps
}

/**
 * The channels of {@link neuralProcessAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { neuralProcessChannels } from 'omai-engine/nn/training'
 * Object.keys(neuralProcessChannels) // => ['loss', 'np/loss', 'np/contextSize', 'np/gradNorm']
 * ```
 */
export const neuralProcessChannels: ChannelTable<NeuralProcessChannels> = {
  loss: stepChannels.real('the loss on the batch of tasks', 'lower'),
  'np/loss': stepChannels.real(neuralProcessContract['np/loss'].description, 'lower'),
  'np/contextSize': stepChannels.integer(neuralProcessContract['np/contextSize'].description),
  'np/gradNorm': stepChannels.real(neuralProcessContract['np/gradNorm'].description, 'lower'),
}

/**
 * The training loop of a neural process as an algorithm: each iteration draws `batch` tasks, a context size, takes the
 * gradient of {@link neuralProcessLoss} and steps the optimiser. Logs the loss, the context size and the gradient norm.
 *
 * @param options - The model, the task sampler and the knobs of the loop.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a non-positive batch or iteration count.
 * @concept meta-learning
 * @index algorithm Neural-process training over tasks from a sampler, with a random context size.
 * @example
 * ```ts
 * import { neuralProcess, neuralProcessAlgorithm } from 'omai-engine/nn'
 * const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 4 })
 * const sampleTask = () => ({ x: [[0], [1], [2]], y: [[0], [1], [0]] })
 * neuralProcessAlgorithm({ model, sampleTask, iterations: 2, batch: 1 }).name // => 'neural-process'
 * ```
 */
export function neuralProcessAlgorithm(
  options: NeuralProcessTrainOptions,
): Algorithm<NeuralProcessState, keyof NeuralProcessChannels> {
  const batch = options.batch ?? 16
  if (batch < 1 || options.iterations < 1) {
    throw new OmaiError('value', 'neuralProcessAlgorithm: the batch and the iterations must be at least 1')
  }
  const { model } = options
  const optimiser = options.optimiser ?? adam({ learningRate: 1e-3 })
  const range: readonly [number, number] =
    typeof options.contextSize === 'number'
      ? [options.contextSize, options.contextSize]
      : (options.contextSize ?? [1, 10])
  return {
    name: 'neural-process',
    config: { batch, iterations: options.iterations, contextSize: [...range], latent: model.latentDim },
    init: () => {
      const params = options.params ?? model.params
      return { params, optState: optimiser.init(params), iteration: 0, history: [] }
    },
    step: (s, ctx) => {
      const tasks = Array.from({ length: batch }, (_, b) => options.sampleTask(foldIn(ctx.key, 1 + b)))
      const x = stack(tasks.map((t) => asTensor(t.x)))
      const y = stack(tasks.map((t) => asTensor(t.y)))
      const n = x.shape[1] ?? 1
      const lo = Math.min(range[0], n)
      const hi = Math.min(range[1], n)
      const u = uniform(foldIn(ctx.key, 0), [])
      const c = Math.min(hi, lo + Math.floor((hi - lo + 1) * (u.data[0] ?? 0)))
      const loss = (p: Params): Value =>
        neuralProcessLoss(
          model,
          p,
          { x, y },
          {
            contextSize: c,
            key: foldIn(ctx.key, 1 + batch),
            ...(options.klWeight === undefined ? {} : { klWeight: options.klWeight }),
          },
        )
      const { value, grad } = valueAndGrad(loss)(s.params)
      const u2 = optimiser.update(grad as Params, s.optState, s.params)
      const entry: NeuralProcessHistoryEntry = {
        iteration: s.iteration,
        loss: item(primalOf(value)),
        contextSize: c,
        gradNorm: item(globalNorm(grad as Params)),
      }
      ctx.log('np/loss', entry.loss)
      ctx.log('np/contextSize', c)
      ctx.log('np/gradNorm', entry.gradNorm)
      return {
        params: applyUpdates(s.params, u2.updates) as Params,
        optState: u2.state,
        iteration: s.iteration + 1,
        history: [...s.history, entry],
      }
    },
    done: (s) => {
      const last = s.history[s.history.length - 1]
      const lost = last === undefined ? undefined : divergedIfNotFinite(last.loss, last.gradNorm)
      return lost ?? (s.iteration >= options.iterations ? 'completed' : undefined)
    },
    reason: (_s, _t, status) => (status === 'completed' ? `all ${options.iterations} iterations done` : undefined),
    schema: withContract(
      channels({ metrics: { loss: { description: neuralProcessChannels.loss.description, direction: 'lower' } } }),
      neuralProcessContract,
    ),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as NeuralProcessState,
    observe: (s): ObservationOf<NeuralProcessChannels> => {
      const last = s.history[s.history.length - 1]
      return { metrics: last === undefined ? {} : { loss: last.loss } }
    },
  }
}

/** The outcome of {@link trainNeuralProcess}. */
export interface NeuralProcessResult {
  readonly params: Params
  readonly history: readonly NeuralProcessHistoryEntry[]
}

/**
 * Train a neural process on tasks from a sampler: runs {@link neuralProcessAlgorithm} and returns the parameters and the
 * per-iteration history of the loss.
 *
 * @param options - The model, the task sampler and the knobs of the loop.
 * @returns The trained parameters and the history.
 * @throws OmaiError with code `value` for a non-positive batch or iteration count.
 * @concept meta-learning
 * @index function Train a neural process over functions from a task sampler.
 * @example
 * ```ts
 * import { neuralProcess, trainNeuralProcess } from 'omai-engine/nn'
 * const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 4 })
 * const sampleTask = () => ({ x: [[0], [1], [2]], y: [[0], [1], [0]] })
 * trainNeuralProcess({ model, sampleTask, iterations: 2, batch: 1 }).history.length // => 2
 * ```
 */
export function trainNeuralProcess(options: NeuralProcessTrainOptions): NeuralProcessResult {
  const { state } = runAlgorithm(neuralProcessAlgorithm(options), {
    maxSteps: options.iterations,
    key: options.key ?? makeKey(0),
  })
  return { params: state.params, history: state.history }
}
