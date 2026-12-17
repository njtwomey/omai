/**
 * Training few-step generators on low-dimensional data: a small denoiser network with the preconditioning of EDM or of
 * consistency models (`denoiserNetwork`, `networkDenoiser`), consistency distillation and consistency training as an
 * `Algorithm` with an exponential-moving-average target (`consistencyTrainer`), and progressive distillation, each
 * round a student that does in one DDIM step what its teacher does in two (`progressiveDistillation`, `distilProgressive`).
 * The losses and the target they use are in `few-step.ts`.
 *
 * @index module Training consistency models and progressively distilled students on low-dimensional data.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { applyGradients, type Module, mlp, type Params, SiLU, type TrainState, trainState } from '../nn/index.ts'
import { adam, type GradientTransformation, globalNorm, incrementalUpdate } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey, normal, randint } from '../random/index.ts'
import {
  add,
  concat,
  item,
  mean,
  mul,
  promoteFloat,
  square,
  stopGradient,
  sub,
  type TensorLike,
  take,
  toArray,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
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
import { edmPreconditioning } from './diffusion-models.ts'
import {
  type ConsistencyDistance,
  consistencyDistillationLoss,
  consistencyParameterisation,
  consistencyTrainingLoss,
  ddimStep,
  type LevelDenoiser,
  type Levels,
  type Preconditioning,
  preconditionedDenoiser,
  progressiveDistillationTarget,
} from './few-step.ts'
import type { TraceOptions } from './paths.ts'

/**
 * A network for few-step generation of `[N, dim]` data: an MLP of SiLU layers over [c_in x, c_noise], wrapped in the
 * skip and output scalings of EDM or of consistency models, so the denoiser of given parameters is
 * {@link networkDenoiser}.
 *
 * @index structure A denoiser network: module, preconditioning and the raw network of given parameters.
 */
export interface DenoiserNetwork {
  readonly module: Module<Value, Value>
  readonly dim: number
  /** The scalings at a noise level. */
  readonly preconditioning: (sigma: number) => Preconditioning
  /** The raw network F of given parameters, as {@link preconditionedDenoiser} takes it. */
  raw(params: Params): (input: Value, noise: Levels) => Value
}

/** Options of {@link denoiserNetwork}. */
export interface DenoiserNetworkOptions {
  readonly dim: number
  /** Hidden widths (default [32, 32]). */
  readonly hidden?: readonly number[]
  /** 'edm' (default) or 'consistency' (the boundary condition f(x, sigmaMin) = x holds exactly). */
  readonly parameterisation?: 'edm' | 'consistency'
  /** The data's standard deviation (default 0.5). */
  readonly sigmaData?: number
  /** The smallest noise level of the consistency parameterisation (default 0.002). */
  readonly sigmaMin?: number
  /** The initialisation key. */
  readonly key?: Key
}

/**
 * A denoiser network for `[N, dim]` data.
 *
 * @param options - Size, hidden widths, the parameterisation and the initialisation key.
 * @returns The network.
 * @concept consistency-models
 * @index function A small denoiser MLP with EDM or consistency-model preconditioning.
 * @example
 * ```ts
 * import { denoiserNetwork } from 'omai-engine/stochastic'
 * denoiserNetwork({ dim: 1, hidden: [4] }).module.parameterCount() // => 17
 * ```
 */
export function denoiserNetwork(options: DenoiserNetworkOptions): DenoiserNetwork {
  const [sigmaData, sigmaMin] = [options.sigmaData ?? 0.5, options.sigmaMin ?? 0.002]
  const preconditioning =
    options.parameterisation === 'consistency'
      ? consistencyParameterisation({ sigmaMin, sigmaData })
      : (sigma: number): Preconditioning => edmPreconditioning(sigma, sigmaData)
  const module = mlp([options.dim + 1, ...(options.hidden ?? [32, 32]), options.dim], {
    activation: () => new SiLU(),
    ...(options.key === undefined ? {} : { key: options.key }),
  }) as unknown as Module<Value, Value>
  return {
    module,
    dim: options.dim,
    preconditioning,
    raw: (params) => (input, noise) =>
      module.apply(params, concat([input, sampleColumn(noise, input.shape)], 1), { train: false }),
  }
}

/**
 * The denoiser of a network with given parameters.
 *
 * @param network - The network.
 * @param params - Its parameters (a `TrainState`'s).
 * @returns The denoiser (x, sigma).
 * @concept consistency-models
 * @index function A denoiser network with given parameters as a LevelDenoiser.
 * @example
 * ```ts
 * import { denoiserNetwork, networkDenoiser } from 'omai-engine/stochastic'
 * import { tensor } from 'omai-engine/tensor'
 * const net = denoiserNetwork({ dim: 1, hidden: [4] })
 * networkDenoiser(net, net.module.params)(tensor([[1], [2]]), [0.5, 1]).shape // => [2, 1]
 * ```
 */
export function networkDenoiser(network: DenoiserNetwork, params: Params): LevelDenoiser {
  return preconditionedDenoiser(network.raw(params), network.preconditioning)
}

// --- Consistency training -------------------------------------------------------------------------------------------

/** The state of consistency training: the training state and the target network's parameters. */
export interface ConsistencyState extends TrainState {
  readonly target: Params
}

/** The paths the consistency trainer logs. */
export type ConsistencyTrainPath = 'consistency/loss' | 'consistency/gradNorm'

/** The contract of the consistency trainer. */
export const consistencyTrainContract: Contract<ConsistencyState, ConsistencyTrainPath> = defineContract({
  'consistency/loss': scalar({
    description: 'the consistency loss of the minibatch',
    quantity: 'objective',
    direction: 'lower',
  }),
  'consistency/gradNorm': scalar({
    description: 'the norm of the gradient of the minibatch loss',
    quantity: 'stationarity',
    direction: 'lower',
  }),
})

/** What the consistency trainer's paths keep by default. */
export const consistencyTrainDefaults: Readonly<Record<ConsistencyTrainPath, LogSpec>> = {
  'consistency/loss': Log(),
  'consistency/gradNorm': Log(),
}

/** A source of clean data: `n` fresh rows `[n, dim]` drawn with the given key. */
export type DataSampler = (key: Key, n: number) => TensorLike

/** A minibatch from a fixed set (rows with replacement) or from a sampler. */
function minibatches(
  options: { readonly data?: TensorLike; readonly sample?: DataSampler },
  batchSize: number,
  who: string,
): (key: Key) => Value {
  const { data, sample } = options
  if ((data === undefined) === (sample === undefined))
    throw new OmaiError('value', `${who}: give either data or sample`)
  if (sample !== undefined)
    return (key) => {
      const [x] = promoteFloat(sample(key, batchSize)) as [Value]
      if (x.shape.length !== 2 || x.shape[0] !== batchSize)
        throw new OmaiError('shape', `${who}: sample must give [${batchSize}, dim], got [${x.shape.join(', ')}]`)
      return x
    }
  const [set] = promoteFloat(data as TensorLike) as [Value]
  const rows = set.shape[0] ?? 1
  return (key) => take(set, randint(key, [batchSize], 0, rows), 0)
}

/** Options of {@link consistencyTrainer}. */
export interface ConsistencyTrainerOptions {
  readonly network: DenoiserNetwork
  /** The training data `[M, dim]`, sampled with replacement. Give this or `sample`. */
  readonly data?: TensorLike
  /** Fresh clean data for each minibatch, in place of a fixed set. */
  readonly sample?: DataSampler
  readonly optimizer: GradientTransformation
  /** The number of steps. */
  readonly steps: number
  /** Minibatch size (default 128). */
  readonly batchSize?: number
  /** The discretisation of the noise levels, increasing. */
  readonly levels: readonly number[]
  /** The teacher's denoiser: consistency distillation. Absent: consistency training. */
  readonly teacher?: LevelDenoiser
  /** The teacher's ODE solver (default 'heun'). */
  readonly solver?: 'heun' | 'euler'
  /** The distance between outputs (default 'l2'). */
  readonly distance?: ConsistencyDistance
  /** The decay of the exponential moving average that is the target network (default 0.95; 0 holds the target at the student). */
  readonly ema?: number
}

/** What {@link consistencyTrainer} writes. */
export interface ConsistencyTrainerChannels {
  readonly 'consistency/loss': RealSteps
  readonly 'consistency/gradNorm': RealSteps
}

/**
 * The channels of {@link consistencyTrainer}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { consistencyTrainerChannels } from 'omai-engine/stochastic'
 * Object.keys(consistencyTrainerChannels) // => ['consistency/loss', 'consistency/gradNorm']
 * ```
 */
export const consistencyTrainerChannels: ChannelTable<ConsistencyTrainerChannels> = {
  'consistency/loss': stepChannels.real(consistencyTrainContract['consistency/loss'].description, 'lower'),
  'consistency/gradNorm': stepChannels.real(consistencyTrainContract['consistency/gradNorm'].description, 'lower'),
}

/**
 * Consistency distillation (with a teacher) or consistency training (without) as an {@link Algorithm}: each step draws a
 * minibatch and takes an optimiser step on {@link consistencyDistillationLoss} or {@link consistencyTrainingLoss}, then moves the
 * target parameters toward the student's, theta_target = mu theta_target + (1 - mu) theta, by `incrementalUpdate`. The
 * network should be a `parameterisation: 'consistency'` one, so f(x, sigmaMin) = x holds.
 *
 * @param options - Network, data, optimiser, steps, levels, an optional teacher, solver, distance and EMA decay.
 * @returns The algorithm; its paths are {@link ConsistencyTrainPath}.
 * @concept consistency-models
 * @index algorithm Consistency distillation or training with an EMA target network.
 * @example
 * ```ts
 * import { consistencyTrainer, denoiserNetwork } from 'omai-engine/stochastic'
 * import { adam } from 'omai-engine/optim'
 * const network = denoiserNetwork({ dim: 1, hidden: [4], parameterisation: 'consistency' })
 * consistencyTrainer({ network, data: [[0], [1]], optimizer: adam({ learningRate: 0.01 }), steps: 3, levels: [0.1, 1, 10] }).name // => 'consistency-train'
 * ```
 */
export function consistencyTrainer(
  options: ConsistencyTrainerOptions,
): Algorithm<ConsistencyState, ConsistencyTrainPath> {
  const batchSize = options.batchSize ?? 128
  const draw = minibatches(options, batchSize, 'consistencyTrainer')
  const ema = options.ema ?? 0.95
  const { network, optimizer, teacher } = options
  return {
    name: 'consistency-train',
    config: {
      steps: options.steps,
      batchSize,
      mode: teacher === undefined ? 'training' : 'distillation',
      ema,
      levels: [...options.levels],
    },
    init: (key) => ({ ...trainState(network.module, optimizer, key), target: network.module.params }),
    step: (state, ctx) => {
      const x0 = draw(foldIn(ctx.key, 0))
      const target = networkDenoiser(network, state.target)
      const lossOf = (params: Params): Value => {
        const student = networkDenoiser(network, params)
        const k = foldIn(ctx.key, 1)
        return teacher === undefined
          ? consistencyTrainingLoss(student, target, x0, k, {
              levels: options.levels,
              ...(options.distance === undefined ? {} : { distance: options.distance }),
            })
          : consistencyDistillationLoss(student, target, teacher, x0, k, {
              levels: options.levels,
              ...(options.solver === undefined ? {} : { solver: options.solver }),
              ...(options.distance === undefined ? {} : { distance: options.distance }),
            })
      }
      const { value, grad } = valueAndGrad(lossOf)(state.params)
      const stepped = applyGradients(state, grad, optimizer).state
      const next: ConsistencyState = {
        ...stepped,
        target: incrementalUpdate(stepped.params, state.target, 1 - ema) as Params,
        step: state.step + 1,
        loss: item(value),
        gradNorm: item(globalNorm(grad)),
      }
      ctx.log('consistency/loss', next.loss)
      ctx.log('consistency/gradNorm', next.gradNorm)
      return next
    },
    schema: withContract(channels({}), consistencyTrainContract),
    done: (state) =>
      (state.step > 0 ? divergedIfNotFinite(state.loss, state.gradNorm) : undefined) ??
      (state.step >= options.steps ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the loss or its gradient is not finite' : 'every training step has been taken',
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ConsistencyState,
  }
}

// --- Progressive distillation ---------------------------------------------------------------------------------------

/** The state of progressive distillation: the training state, the round, the step within it and the teacher's parameters. */
export interface ProgressiveState extends TrainState {
  /** The round being trained (rounds done so far). */
  readonly round: number
  /** The steps taken in this round. */
  readonly roundStep: number
  /** The previous round's student, the teacher of this round (unused in round 0, whose teacher is given). */
  readonly teacher: Params
}

/** The paths the progressive distillation logs. */
export type ProgressiveTrainPath = 'distill/loss' | 'distill/gradNorm' | 'distill/round'

/** The contract of progressive distillation. */
export const progressiveTrainContract: Contract<ProgressiveState, ProgressiveTrainPath> = defineContract({
  'distill/loss': scalar({
    description: 'the squared error to the two-step teacher target',
    quantity: 'objective',
    direction: 'lower',
  }),
  'distill/gradNorm': scalar({
    description: 'the norm of the gradient of the minibatch loss',
    quantity: 'stationarity',
    direction: 'lower',
  }),
  'distill/round': scalar({ description: 'the round: round r has a student with half the steps of its teacher' }),
})

/** What the progressive distillation's paths keep by default. */
export const progressiveTrainDefaults: Readonly<Record<ProgressiveTrainPath, LogSpec>> = {
  'distill/loss': Log(),
  'distill/gradNorm': Log(),
  'distill/round': Log(),
}

/** Options of {@link progressiveDistillation}. */
export interface ProgressiveOptions {
  /** The round-0 teacher. */
  readonly teacher: LevelDenoiser
  /** The student's network (each round's student starts from the previous round's). */
  readonly network: DenoiserNetwork
  /** The training data `[M, dim]`, sampled with replacement. Give this or `sample`. */
  readonly data?: TensorLike
  /** Fresh clean data for each minibatch, in place of a fixed set. */
  readonly sample?: DataSampler
  /**
   * The teacher's noise levels, decreasing and ending at 0, with 2^rounds m + 1 entries: round r's teacher steps through
   * every 2^r-th level and its student through every 2^(r+1)-th.
   */
  readonly grid: readonly number[]
  readonly rounds: number
  /** The steps of each round. */
  readonly steps: number
  /** The optimiser, restarted at each round. */
  readonly optimizer: GradientTransformation
  /** Minibatch size (default 128). */
  readonly batchSize?: number
}

/** The grid of a round's teacher (round 0: the grid itself): every 2^round-th level. */
const gridAt = (grid: readonly number[], round: number): readonly number[] =>
  grid.filter((_, i) => i % 2 ** round === 0)

/** What {@link progressiveDistillation} writes. */
export interface ProgressiveDistillationChannels {
  readonly 'distill/loss': RealSteps
  readonly 'distill/gradNorm': RealSteps
  readonly 'distill/round': CountSteps
}

/**
 * The channels of {@link progressiveDistillation}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { progressiveDistillationChannels } from 'omai-engine/stochastic'
 * Object.keys(progressiveDistillationChannels) // => ['distill/loss', 'distill/gradNorm', 'distill/round']
 * ```
 */
export const progressiveDistillationChannels: ChannelTable<ProgressiveDistillationChannels> = {
  'distill/loss': stepChannels.real(progressiveTrainContract['distill/loss'].description, 'lower'),
  'distill/gradNorm': stepChannels.real(progressiveTrainContract['distill/gradNorm'].description, 'lower'),
  'distill/round': stepChannels.integer(progressiveTrainContract['distill/round'].description),
}

/**
 * Progressive distillation (Salimans and Ho, 2022) as an {@link Algorithm}: in each round a student learns to do in one DDIM
 * step what the teacher does in two, so the number of sampling steps halves per round. A step draws a minibatch, a pair of
 * adjacent student levels (from, to) with the teacher's middle level between them, noises the data to `from`, takes the
 * teacher's two DDIM steps, and regresses the student's denoiser on {@link progressiveDistillationTarget}. After the last
 * step of a round the student becomes the teacher and the optimiser starts again.
 *
 * @param options - Teacher, network, data, grid, rounds, steps per round and optimiser.
 * @returns The algorithm; its paths are {@link ProgressiveTrainPath}.
 * @throws OmaiError with code `value` for a grid that is not decreasing to 0 with 2^rounds m + 1 entries.
 * @concept diffusion-models
 * @index algorithm Progressive distillation: each round a student does two teacher DDIM steps in one.
 * @example
 * ```ts
 * import { denoiserNetwork, progressiveDistillation } from 'omai-engine/stochastic'
 * import { adam } from 'omai-engine/optim'
 * import { mul } from 'omai-engine/tensor'
 * const network = denoiserNetwork({ dim: 1, hidden: [4] })
 * progressiveDistillation({ teacher: (x) => mul(x, 0), network, data: [[0], [1]], grid: [2, 1, 0], rounds: 1, steps: 2, optimizer: adam({ learningRate: 0.01 }) }).name // => 'progressive-distillation'
 * ```
 */
export function progressiveDistillation(
  options: ProgressiveOptions,
): Algorithm<ProgressiveState, ProgressiveTrainPath> {
  const { grid, rounds, network, optimizer } = options
  if (
    !(rounds >= 1) ||
    (grid.length - 1) % 2 ** rounds !== 0 ||
    grid.length < 2 ** rounds + 1 ||
    grid.some((s, i) => (i > 0 && !(s < (grid[i - 1] ?? 0))) || s < 0) ||
    grid[grid.length - 1] !== 0
  )
    throw new OmaiError(
      'value',
      `progressiveDistillation: the grid must decrease to 0 and have 2^rounds m + 1 levels, got ${grid.length} levels for ${rounds} rounds`,
    )
  const batchSize = options.batchSize ?? 128
  const draw = minibatches(options, batchSize, 'progressiveDistillation')
  return {
    name: 'progressive-distillation',
    config: { rounds, steps: options.steps, batchSize, grid: [...grid] },
    init: (key) => ({
      ...trainState(network.module, optimizer, key),
      round: 0,
      roundStep: 0,
      teacher: network.module.params,
    }),
    step: (state, ctx) => {
      const [teacherGrid, studentGrid] = [gridAt(grid, state.round), gridAt(grid, state.round + 1)]
      const frozen = state.round === 0 ? options.teacher : networkDenoiser(network, state.teacher)
      const x0 = draw(foldIn(ctx.key, 0))
      const j = toArray(randint(foldIn(ctx.key, 1), [batchSize], 0, studentGrid.length - 1)) as number[]
      const from = j.map((i) => studentGrid[i] ?? 0)
      const mid = j.map((i) => teacherGrid[2 * i + 1] ?? 0)
      const to = j.map((i) => studentGrid[i + 1] ?? 0)
      const x = add(x0, mul(normal(foldIn(ctx.key, 2), x0.shape), sampleColumn(from, x0.shape)))
      const xMid = ddimStep(x, frozen(x, from), from, mid)
      const xEnd = ddimStep(xMid, frozen(xMid, mid), mid, to)
      const goal = stopGradient(progressiveDistillationTarget(x, xEnd, from, to))
      const lossOf = (params: Params): Value => mean(square(sub(networkDenoiser(network, params)(x, from), goal)))
      const { value, grad } = valueAndGrad(lossOf)(state.params)
      const stepped = applyGradients(state, grad, optimizer).state
      const base = { ...stepped, step: state.step + 1, loss: item(value), gradNorm: item(globalNorm(grad)) }
      ctx.log('distill/loss', base.loss)
      ctx.log('distill/gradNorm', base.gradNorm)
      ctx.log('distill/round', state.round)
      if (state.roundStep + 1 < options.steps)
        return { ...base, round: state.round, roundStep: state.roundStep + 1, teacher: state.teacher }
      return {
        ...base,
        round: state.round + 1,
        roundStep: 0,
        teacher: base.params,
        optState: optimizer.init(base.params),
      }
    },
    schema: withContract(channels({}), progressiveTrainContract),
    done: (state) =>
      (state.step > 0 ? divergedIfNotFinite(state.loss, state.gradNorm) : undefined) ??
      (state.round >= rounds ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the loss or its gradient is not finite' : 'every round of distillation is done',
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ProgressiveState,
  }
}

/** Options of {@link distilProgressive}. */
export interface DistilProgressiveOptions extends TraceOptions {
  /** The training data `[M, dim]`, sampled with replacement. Give this or `sample`. */
  readonly data?: TensorLike
  /** Fresh clean data for each minibatch, in place of a fixed set. */
  readonly sample?: DataSampler
  /** The teacher's levels, decreasing to 0, with 2^rounds m + 1 entries. */
  readonly grid: readonly number[]
  readonly rounds: number
  /** The steps of each round. */
  readonly steps: number
  /** Adam's learning rate (default 1e-3), unless an optimiser is given. */
  readonly rate?: number
  readonly optimizer?: GradientTransformation
  /** Minibatch size (default 128). */
  readonly batch?: number
  /** The key of the run (default key(0)). */
  readonly key?: Key
}

/** One round of distillation: the student's grid and its parameters at the end of the round. */
export interface DistilledRound {
  readonly grid: readonly number[]
  readonly params: Params
}

/**
 * Progressive distillation, run: {@link progressiveDistillation} for `rounds` rounds with the student at the end of each
 * round kept, so every halving of the step count is a sampler to compare ({@link ddimSample} on the round's grid). A
 * loss or gradient that is not finite ends the run at once, as `diverged`, and the rounds after it are missing.
 *
 * @param teacher - The teacher's denoiser.
 * @param student - The student network.
 * @param options - Data, grid, rounds, steps per round, learning rate or optimiser, batch size, key and the tracer and
 *   policy of the run.
 * @returns The students by round, and the loss of every step.
 * @concept diffusion-models
 * @index function Run progressive distillation and keep the student of every round.
 * @example
 * ```ts
 * import { denoiserNetwork, distilProgressive } from 'omai-engine/stochastic'
 * import { mul } from 'omai-engine/tensor'
 * const r = distilProgressive((x) => mul(x, 0), denoiserNetwork({ dim: 1, hidden: [4] }), { data: [[0], [1]], grid: [2, 1, 0], rounds: 1, steps: 2, batch: 4 })
 * r.rounds.map((round) => round.grid) // => [[2, 0]]
 * ```
 */
export function distilProgressive(
  teacher: LevelDenoiser,
  student: DenoiserNetwork,
  options: DistilProgressiveOptions,
): { readonly rounds: readonly DistilledRound[]; readonly losses: readonly number[] } {
  const algorithm = progressiveDistillation({
    teacher,
    network: student,
    ...(options.data === undefined ? {} : { data: options.data }),
    ...(options.sample === undefined ? {} : { sample: options.sample }),
    grid: options.grid,
    rounds: options.rounds,
    steps: options.steps,
    optimizer: options.optimizer ?? adam({ learningRate: options.rate ?? 1e-3 }),
    ...(options.batch === undefined ? {} : { batchSize: options.batch }),
  })
  const rounds: DistilledRound[] = []
  const losses: number[] = []
  const tracked: Algorithm<ProgressiveState, ProgressiveTrainPath> = {
    ...algorithm,
    step: (state, ctx) => {
      const next = algorithm.step(state, ctx)
      losses.push(next.loss)
      if (next.round > state.round) rounds.push({ grid: gridAt(options.grid, state.round + 1), params: next.params })
      return next
    },
  }
  const run = { ...traceOf(options), maxSteps: options.rounds * options.steps, key: options.key ?? makeKey(0) }
  runAlgorithm(tracked, run)
  return { rounds, losses }
}
