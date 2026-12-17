/**
 * Flow matching (Lipman et al., 2023; rectified flow, Liu et al., 2023; stochastic interpolants, Albergo and
 * Vanden-Eijnden, 2023) on low-dimensional data: the training batch of a conditional path (an independent or a
 * minibatch-optimal-transport pairing of noise with data, a time per sample from a uniform or logit-normal density), the
 * conditional flow-matching loss of a velocity model, the training loop as an `Algorithm` over nn's `TrainState` (the
 * same network and time encoding as the diffusion trainer: `scoreNetwork` is a velocity network here), and the
 * coupling of a reflow round, the noise paired with the samples the current flow carries it to. Time runs from noise
 * (t = 0) to data (t = 1); the exact velocity of a Gaussian mixture, to check a learned flow against, is
 * `gaussianMixtureTruth(...).velocity`.
 *
 * @index module Flow matching: conditional paths, minibatch-OT coupling, loss, trainer, reflow pairs.
 */

import { OmaiError } from '../base/index.ts'
import { euler, heun, midpoint, odeint, rk4 } from '../dynamics/ode/index.ts'
import type { Module, TrainState } from '../nn/index.ts'
import { trainState, trainStep } from '../nn/index.ts'
import { cdist } from '../numerics/geometry/index.ts'
import { adam, type GradientTransformation, linearSumAssignment } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey, normal, randint, uniform } from '../random/index.ts'
import {
  add,
  argsort,
  linspace,
  mean,
  mul,
  promoteFloat,
  reshape,
  sigmoid,
  sliceAxis,
  square,
  squeeze,
  sub,
  type TensorLike,
  take,
  tensor,
  toArray,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  Log,
  type LogSpec,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  withContract,
} from '../trace/index.ts'
import { sampleColumn } from './_columns.ts'
import { traceOf } from './_shared.ts'
import type { ScoreNetwork } from './diffusion-training.ts'
import { type FlowPath, flowPathCoefficients } from './flow-paths.ts'
import type { TraceOptions } from './paths.ts'

/**
 * A velocity model of a flow: the predicted velocity for a batch `[N, ...]` of points at one time or a time per row.
 *
 * @index structure A velocity function (x_t, t) of a flow-matching model.
 */
export type FlowModel = (xt: Value, t: number | readonly number[]) => Value

/** How noise samples are paired with data samples: independently, or by optimal transport within the minibatch. */
export type FlowCoupling = 'independent' | 'minibatch-ot'

/** The density the training times are drawn from: uniform on [0, 1], or the logistic transform of a normal. */
export type FlowTimeDensity = 'uniform' | { readonly logitNormal: readonly [mean: number, sd: number] }

/** Options of the flow-matching batch and loss. */
export interface FlowMatchingOptions {
  /** The path (default 'linear', the straight path of rectified flow). */
  readonly path?: FlowPath
  /** The pairing of noise with data (default 'independent'). */
  readonly coupling?: FlowCoupling
  /** The density of the training times (default 'uniform'). */
  readonly timeDensity?: FlowTimeDensity
  /** The linear path's smallest noise scale (as the flow-matching paper, default 0). */
  readonly sigmaMin?: number
  /** Source samples paired row by row with the data (for example a reflow coupling), instead of fresh N(0, I) noise. */
  readonly x0?: TensorLike
}

/** A flow-matching training batch: the pairs, the times, the points on the path and the velocities to regress. */
export interface FlowBatch {
  /** The noise samples, after the coupling. */
  readonly x0: Value
  readonly x1: Value
  /** The point of each pair on the path at its time. */
  readonly xt: Value
  /** The time of each sample. */
  readonly times: readonly number[]
  /** The conditional target velocity a'(t) x_0 + b'(t) x_1. */
  readonly target: Value
}

/**
 * Times for a batch: uniform on [0, 1], or sigmoid(mean + sd z) for z standard normal (Esser et al., 2024).
 *
 * @param k - The key.
 * @param n - The number of times.
 * @param density - The density (default uniform).
 * @returns The times in (0, 1).
 * @throws OmaiError with code `value` for a non-positive sd.
 * @concept flow-matching
 * @index function Batch of times for flow-matching training.
 * @example
 * ```ts
 * import { flowTimes } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * flowTimes(key(0), 5, { logitNormal: [0, 1] }).every((t) => t > 0 && t < 1) // => true
 * ```
 */
export function flowTimes(k: Key, n: number, density: FlowTimeDensity = 'uniform'): number[] {
  if (density === 'uniform') return toArray(uniform(k, [n])) as number[]
  const [m, sd] = density.logitNormal
  if (!(sd > 0)) throw new OmaiError('value', `flowTimes: the logit-normal sd must be positive, got ${sd}`)
  return toArray(sigmoid(add(mul(normal(k, [n]), sd), m))) as number[]
}

/**
 * Pair noise with data by optimal transport inside the minibatch (Tong et al., 2024; Pooladian et al., 2023): the
 * assignment of the noise rows to the data rows of least total squared distance, returned as the noise reordered so that
 * row i is the partner of data row i.
 *
 * @param x0 - Noise samples `[N, ...]`.
 * @param x1 - Data samples `[N, ...]`.
 * @returns The noise rows in the order of their partners.
 * @throws OmaiError with code `shape` when the batches differ in size.
 * @concept flow-matching
 * @index function Optimal-transport pairing of noise and data within a minibatch.
 * @example
 * ```ts
 * import { minibatchCoupling } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(minibatchCoupling([[10], [0]], [[1], [9]])) // => [[0], [10]]
 * ```
 */
export function minibatchCoupling(x0: TensorLike, x1: TensorLike): Value {
  const [a, b] = promoteFloat(x0, x1) as [Value, Value]
  const n = a.shape[0] ?? 0
  if (n !== (b.shape[0] ?? 0))
    throw new OmaiError('shape', `minibatchCoupling: ${n} noise rows for ${b.shape[0]} data rows`)
  const cost = cdist(reshape(a, [n, -1]), reshape(b, [n, -1]), 'sqeuclidean')
  const { colInd } = linearSumAssignment(cost)
  // Noise row i is the partner of data row colInd[i]; the inverse permutation lists, for each data row, its noise row.
  return take(a, argsort(tensor(colInd)), 0)
}

/**
 * A conditional flow-matching batch: noise paired with the data (independently or by minibatch optimal transport), a time
 * per sample, the point x_t = a(t) x_0 + b(t) x_1 on the path and the target velocity a'(t) x_0 + b'(t) x_1, whose
 * conditional expectation given x_t is the marginal velocity the model learns.
 *
 * @param x1 - Data samples `[N, ...]`.
 * @param k - The random key (the noise, the times and nothing else draw from it).
 * @param options - Path, coupling, time density, sigmaMin and given noise.
 * @returns The batch.
 * @concept flow-matching
 * @index function A conditional flow-matching batch: paired noise and data, times, x_t and the target velocity.
 * @example
 * ```ts
 * import { flowMatchingBatch } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * const b = flowMatchingBatch([[2]], key(0), { x0: [[0]] })
 * [toArray(b.xt)[0][0] - 2 * b.times[0], toArray(b.target)[0][0]] // => [0, 2]
 * ```
 */
export function flowMatchingBatch(x1: TensorLike, k: Key, options: FlowMatchingOptions = {}): FlowBatch {
  const [data] = promoteFloat(x1) as [Value]
  const n = data.shape[0] ?? 1
  const source = options.x0 === undefined ? normal(foldIn(k, 0), data.shape) : (promoteFloat(options.x0)[0] as Value)
  const x0 = options.coupling === 'minibatch-ot' ? minibatchCoupling(source, data) : source
  const times = flowTimes(foldIn(k, 1), n, options.timeDensity ?? 'uniform')
  const c = flowPathCoefficients(
    options.path ?? 'linear',
    options.sigmaMin === undefined ? {} : { sigmaMin: options.sigmaMin },
  )
  const at = (fn: (t: number) => number): Value => sampleColumn(times, data.shape, fn)
  return {
    x0,
    x1: data,
    xt: add(mul(at(c.noise), x0), mul(at(c.data), data)),
    times,
    target: add(mul(at(c.dNoise), x0), mul(at(c.dData), data)),
  }
}

/**
 * The conditional flow-matching loss of a velocity model: the mean squared error, over every element, between the
 * model's velocity at x_t and the path's target velocity ({@link flowMatchingBatch}). With the linear path and
 * independent coupling it is `flowMatching` of the `losses` domain on the same batch.
 *
 * @param model - The velocity model (x_t, times) -> velocity; differentiate through its parameters.
 * @param x1 - Data samples `[N, ...]`.
 * @param k - The random key.
 * @param options - Path, coupling, time density, sigmaMin and given noise.
 * @returns The scalar loss.
 * @concept flow-matching
 * @index function Conditional flow-matching loss of a velocity model on data samples.
 * @example
 * ```ts
 * import { flowMatchingLoss } from 'omai-engine/stochastic'
 * import { key } from 'omai-engine/random'
 * import { item, tensor } from 'omai-engine/tensor'
 * // The velocity x1 - x0 = 2 of the straight path between the fixed endpoints 0 and 2, given exactly.
 * item(flowMatchingLoss(() => tensor([[2]]), [[2]], key(0), { x0: [[0]] })) // => 0
 * ```
 */
export function flowMatchingLoss(model: FlowModel, x1: TensorLike, k: Key, options: FlowMatchingOptions = {}): Value {
  const batch = flowMatchingBatch(x1, k, options)
  return mean(square(sub(model(batch.xt, batch.times), batch.target)))
}

/**
 * A network with given parameters as a velocity model for a sampler or a loss.
 *
 * @param network - The network (`scoreNetwork` serves as a velocity network).
 * @param params - Its parameters (a `TrainState`'s).
 * @returns The model.
 * @concept flow-matching
 * @index function A velocity network with given parameters as a FlowModel.
 * @example
 * ```ts
 * import { networkFlow, scoreNetwork } from 'omai-engine/stochastic'
 * import { tensor } from 'omai-engine/tensor'
 * const net = scoreNetwork({ dim: 2, hidden: [4] })
 * networkFlow(net, net.module.params)(tensor([[0, 0], [1, 1]]), [0.2, 0.7]).shape // => [2, 2]
 * ```
 */
export function networkFlow(network: ScoreNetwork, params: Module['params']): FlowModel {
  return (xt, t) => network.module.apply(params, network.input(xt, t), { train: false })
}

/** The paths the trainer logs. */
export type FlowTrainPath = 'flow/loss' | 'flow/gradNorm'

/** The contract of the trainer. */
export const flowTrainContract: Contract<TrainState, FlowTrainPath> = defineContract({
  'flow/loss': scalar({
    description: 'the flow-matching loss of the minibatch',
    quantity: 'objective',
    direction: 'lower',
  }),
  'flow/gradNorm': scalar({
    description: 'the norm of the gradient of the minibatch loss',
    quantity: 'stationarity',
    direction: 'lower',
  }),
})

/** What the trainer's paths keep by default. */
export const flowTrainDefaults: Readonly<Record<FlowTrainPath, LogSpec>> = {
  'flow/loss': Log(),
  'flow/gradNorm': Log(),
}

/** Options of {@link flowMatchingTrainer}. */
export interface FlowTrainerOptions extends Omit<FlowMatchingOptions, 'x0'> {
  /** The training data `[M, D]`. */
  readonly data: TensorLike
  /** Noise paired row by row with the data (a reflow coupling `z0`), instead of fresh N(0, I) noise each step. */
  readonly noise?: TensorLike
  /** The velocity network. */
  readonly network: ScoreNetwork
  readonly optimizer: GradientTransformation
  /** Minibatch size (default 128). */
  readonly batchSize?: number
  /** The number of steps. */
  readonly steps: number
}

/** What {@link flowMatchingTrainer} writes. */
export interface FlowMatchingTrainerChannels {
  readonly 'flow/loss': RealSteps
  readonly 'flow/gradNorm': RealSteps
}

/**
 * The channels of {@link flowMatchingTrainer}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { flowMatchingTrainerChannels } from 'omai-engine/stochastic'
 * Object.keys(flowMatchingTrainerChannels) // => ['flow/loss', 'flow/gradNorm']
 * ```
 */
export const flowMatchingTrainerChannels: ChannelTable<FlowMatchingTrainerChannels> = {
  'flow/loss': stepChannels.real(flowTrainContract['flow/loss'].description, 'lower'),
  'flow/gradNorm': stepChannels.real(flowTrainContract['flow/gradNorm'].description, 'lower'),
}

/**
 * Training a velocity network by flow matching as an {@link Algorithm}: each step draws a minibatch of the data (and of
 * its paired noise, when given), pairs and times it as the options say, and takes an optimiser step on the
 * conditional flow-matching loss. The state is nn's `TrainState`, so it serialises, and the parameters at any step feed
 * {@link networkFlow}.
 *
 * @param options - Data, network, optimiser, steps, batch size, path, coupling, time density and paired noise.
 * @returns The algorithm; its paths are {@link FlowTrainPath}.
 * @concept flow-matching
 * @index algorithm Train a velocity network by flow matching: minibatch, pairing, time, optimiser step.
 * @example
 * ```ts
 * import { flowMatchingTrainer, scoreNetwork } from 'omai-engine/stochastic'
 * import { adam } from 'omai-engine/optim'
 * const network = scoreNetwork({ dim: 1, hidden: [4] })
 * flowMatchingTrainer({ data: [[0], [1]], network, optimizer: adam({ learningRate: 0.01 }), steps: 3 }).name // => 'flow-matching-train'
 * ```
 */
export function flowMatchingTrainer(options: FlowTrainerOptions): Algorithm<TrainState, FlowTrainPath> {
  const [data] = promoteFloat(options.data) as [Value]
  const noise = options.noise === undefined ? undefined : (promoteFloat(options.noise)[0] as Value)
  const rows = data.shape[0] ?? 1
  if (noise !== undefined && (noise.shape[0] ?? 0) !== rows)
    throw new OmaiError('shape', `flowMatchingTrainer: ${noise.shape[0]} noise rows for ${rows} data rows`)
  const batchSize = options.batchSize ?? 128
  const { data: _data, noise: _noise, network, optimizer, batchSize: _batch, steps, ...path } = options
  return {
    name: 'flow-matching-train',
    config: {
      steps,
      batchSize,
      path: typeof path.path === 'object' ? path.path.name : (path.path ?? 'linear'),
      coupling: path.coupling ?? 'independent',
      timeDensity:
        path.timeDensity === undefined || path.timeDensity === 'uniform'
          ? 'uniform'
          : [...path.timeDensity.logitNormal],
    },
    init: (key) => trainState(network.module, optimizer, key),
    step: (state, ctx) => {
      const indices = randint(foldIn(ctx.key, 0), [batchSize], 0, rows)
      const batch = flowMatchingBatch(take(data, indices, 0), foldIn(ctx.key, 1), {
        ...path,
        ...(noise === undefined ? {} : { x0: take(noise, indices, 0) }),
      })
      const next = trainStep(
        network.module,
        state,
        network.input(batch.xt, batch.times),
        (out) => mean(square(sub(out, batch.target))),
        optimizer,
      )
      ctx.log('flow/loss', next.loss)
      ctx.log('flow/gradNorm', next.gradNorm)
      return next
    },
    schema: withContract(channels({}), flowTrainContract),
    done: (state) =>
      (state.step > 0 ? divergedIfNotFinite(state.loss, state.gradNorm) : undefined) ??
      (state.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the loss or its gradient is not finite' : 'every training step has been taken',
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as TrainState,
  }
}

/** Options of {@link trainFlowMatching}. */
export interface TrainFlowOptions
  extends Omit<FlowTrainerOptions, 'data' | 'network' | 'optimizer' | 'steps' | 'batchSize'>,
    TraceOptions {
  readonly steps: number
  /** Adam's learning rate (default 2e-3), unless an optimiser is given. */
  readonly rate?: number
  readonly optimizer?: GradientTransformation
  /** Minibatch size (default 128). */
  readonly batch?: number
  /** The key of the run (default key(0)). */
  readonly key?: Key
  /** Called after every step with the step number (from 1) and its loss. */
  readonly onProgress?: (step: number, loss: number) => void
}

/** A trained flow: the final parameters, the velocity model they give and the loss of every step. */
export interface TrainedFlow {
  readonly params: Module['params']
  readonly model: FlowModel
  readonly losses: readonly number[]
  readonly state: TrainState
}

/**
 * Train a velocity network by flow matching and return it as a model: {@link flowMatchingTrainer} run for `steps` steps
 * with Adam (or the optimiser given). A loss or gradient that is not finite ends the run at once, as `diverged`.
 *
 * @param network - The velocity network (`scoreNetwork({ dim })`).
 * @param data - The training data `[M, D]`.
 * @param options - Steps, learning rate, batch size, key, path, coupling, time density, paired noise, a progress callback
 *   and the tracer and policy of the run.
 * @returns The final parameters, the velocity model, the losses and the training state.
 * @concept flow-matching
 * @index function Train a velocity network by flow matching and get it back as a FlowModel.
 * @example
 * ```ts
 * import { scoreNetwork, trainFlowMatching } from 'omai-engine/stochastic'
 * const r = trainFlowMatching(scoreNetwork({ dim: 1, hidden: [4] }), [[0], [1]], { steps: 3, batch: 4 })
 * r.losses.length // => 3
 * ```
 */
export function trainFlowMatching(network: ScoreNetwork, data: TensorLike, options: TrainFlowOptions): TrainedFlow {
  const { steps, rate, optimizer, batch, key, onProgress, tracer, policy, parent, runId, ...path } = options
  const algorithm = flowMatchingTrainer({
    ...path,
    data,
    network,
    optimizer: optimizer ?? adam({ learningRate: rate ?? 2e-3 }),
    batchSize: batch ?? 128,
    steps,
  })
  const losses: number[] = []
  const tracked: Algorithm<TrainState, FlowTrainPath> = {
    ...algorithm,
    step: (state, ctx) => {
      const next = algorithm.step(state, ctx)
      losses.push(next.loss)
      onProgress?.(next.step, next.loss)
      return next
    },
  }
  const { state } = runAlgorithm(tracked, { ...traceOf(options), maxSteps: steps, key: key ?? makeKey(0) })
  return { params: state.params, model: networkFlow(network, state.params), losses, state }
}

/** The fixed-step solvers {@link reflowPairs} integrates with. */
export type FlowSolver = 'euler' | 'heun' | 'midpoint' | 'rk4'

/** Options of {@link reflowPairs}. */
export interface ReflowOptions {
  /** The fixed-step solver (default 'rk4'). */
  readonly solver?: FlowSolver
  /** The number of steps over [0, 1] (default 32). */
  readonly steps?: number
}

/**
 * The coupling of a reflow round (Liu et al., 2023): each noise sample z_0 carried along the current flow to its end
 * point z_1. Training the next velocity on these pairs, with `flowMatchingTrainer({ noise: z0, data: z1 })`, straightens
 * the paths, since pairs from one flow no longer cross.
 *
 * @param velocity - The current velocity model.
 * @param noise - Noise samples `[N, ...]` (the start points z_0).
 * @param options - The solver and the number of steps.
 * @returns The pairs: `z0` (the noise as given) and `z1` (the flow's value at t = 1).
 * @throws OmaiError with code `value` for fewer than one step.
 * @concept flow-matching
 * @index function Reflow coupling: noise samples paired with the end points of the current flow.
 * @example
 * ```ts
 * import { reflowPairs } from 'omai-engine/stochastic'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // A constant velocity of 2 moves every point by 2 over [0, 1].
 * toArray(reflowPairs(() => tensor([[2]]), [[1]], { solver: 'euler', steps: 4 }).z1) // => [[3]]
 * ```
 */
export function reflowPairs(
  velocity: FlowModel,
  noise: TensorLike,
  options: ReflowOptions = {},
): { readonly z0: Value; readonly z1: Value } {
  const [z0] = promoteFloat(noise) as [Value]
  const steps = options.steps ?? 32
  if (!Number.isInteger(steps) || steps < 1) throw new OmaiError('value', `reflowPairs: need steps >= 1, got ${steps}`)
  const dt = 1 / steps
  const method = { euler, heun, midpoint, rk4 }[options.solver ?? 'rk4']({ dt })
  const times = toArray(linspace(0, 1, steps + 1)) as number[]
  const states = odeint((t, y) => velocity(y, t), z0, times, { method })
  return { z0, z1: squeeze(sliceAxis(states, 0, steps, steps + 1), 0) }
}
