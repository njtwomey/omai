/**
 * Minibatch training of a module: `fitAlgorithm` runs the loop as a traced `Algorithm` (loss on each minibatch in
 * training mode, gradients, optimiser update, optional validation and callbacks), and `fit` runs it on a dataset and
 * loads the trained parameters and buffers back into the module. The loss is either a function of predictions and
 * targets or an objective of the parameters and a minibatch (a VAE's ELBO, a contrastive, preference or
 * physics-informed loss); readouts are functions of the parameters taken at chosen steps and kept with the run (a field
 * on a grid, samples, a metric); phases train with one optimiser for some steps and then another (Adam, then L-BFGS
 * over the whole dataset).
 */

import { valueAndGrad } from '../../autodiff/index.ts'
import { type Json, OmaiError } from '../../base/index.ts'
import { epochBatches, rowCount, type TabularData } from '../../data/index.ts'
import { dnrm2 } from '../../numerics/linalg/index.ts'
import {
  clipByGlobalNorm,
  flatObjective,
  type GradientTransformation,
  globalNorm,
  identity,
  type LbfgsOptions,
  type LbfgsState,
  type LearningRate,
  lbfgsFlatAlgorithm,
} from '../../optim/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { add, div, item, norm, type Tensor, treeMap, treePaths, type Value } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Concrete,
  type CountSteps,
  channels,
  type MetricChannel,
  type RealSteps,
  type RunHandle,
  type RunOptions,
  type RunStatus,
  runAlgorithm,
  stepChannel,
  stepChannels,
  type TapContext,
  type TensorChannel,
  type TraceSchema,
  tapContext,
  valueTypes,
} from '../../trace/index.ts'
import { concreteTree, type Module, type Params } from '../module/module.ts'
import type { Callback, LeafSteps, NormSteps, TrainingHookContext } from './callbacks.ts'
import {
  accumulate,
  applyGradients,
  hasFrozen,
  type LossAndGrads,
  lossAndGrads,
  type ReadoutRecord,
  type TrainPhase,
  type TrainState,
  trainState,
} from './state.ts'

/** Validation during training. */
export interface ValidationOptions {
  readonly data: TabularData
  /** Validate every this many epochs (default 1). */
  readonly every?: number
  /** Further metrics of predictions and targets, logged as `val_<name>`. */
  readonly metrics?: Readonly<Record<string, (prediction: Value, target: Value) => number>>
}

/**
 * What a training objective over the parameters and a minibatch may use besides them.
 *
 * @example
 * ```ts
 * import { fit, mlp } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * const r = fit(mlp([1, 1]), xy([[0], [1]], [[1], [3]]), { objective: (p, b, scope) => mse(scope.apply(p, b.x), b.y), optimizer: sgd({ learningRate: 0.1 }), epochs: 2 })
 * r.losses.length // => 2
 * ```
 */
export interface ObjectiveScope {
  /**
   * The model applied to an input with the given parameters: in training mode with the step's dropout key (or the key
   * given, for two passes that should draw different masks) and the current buffers, whose updates are carried on.
   */
  apply(params: Params, x: Value, key?: Key): Value
  /** A key for the objective's own randomness at this step (reparameterised samples, negatives, collocation points). */
  readonly key: Key
  /** The step (minibatches so far), for a weight that changes during training. */
  readonly step: number
  /** False when the objective is evaluated on validation data (the model then runs in evaluation mode). */
  readonly train: boolean
}

/**
 * A training objective of the parameters and a minibatch, for losses that are not a function of predictions and
 * targets alone: a VAE's negative ELBO (an encoder and a decoder, reparameterised noise from `scope.key`), a
 * contrastive loss over two views, a preference loss over pairs, a physics-informed residual (derivatives of the network
 * with respect to its input). The batch is a minibatch of the training rows (all of them in an L-BFGS phase).
 *
 * @example
 * ```ts
 * import type { FitObjective } from 'omai-engine/nn'
 * import { mse } from 'omai-engine/losses'
 * const objective: FitObjective = (params, batch, scope) => mse(scope.apply(params, batch.x), batch.y)
 * typeof objective // => 'function'
 * ```
 */
export type FitObjective = (params: Params, batch: TabularData, scope: ObjectiveScope) => Value

/**
 * What a readout sees besides the parameters.
 *
 * @example
 * ```ts
 * import { fit, mlp } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * const read = (_params: unknown, scope: { readonly step: number }) => scope.step
 * const r = fit(mlp([1, 1]), xy([[0], [1]], [[1], [3]]), { loss: mse, optimizer: sgd({ learningRate: 0.1 }), epochs: 4, readouts: { step: { every: 2, read } } })
 * r.readouts['step']?.map((v) => v.value) // => [0, 2, 4]
 * ```
 */
export interface ReadoutScope {
  /** The step the readout is taken at (after that many steps; 0 is the start). */
  readonly step: number
  /** The name of the phase the run is in. */
  readonly phase: string
  readonly buffers: Params
  /** The model at these parameters in evaluation mode. */
  apply(x: Value): Value
  /** A key for this step's readout (samples drawn from the model). */
  readonly key: Key
}

/**
 * A quantity of the parameters taken at chosen steps and kept with the run, so a figure can play it back: a field on a
 * grid, generated samples, a held-out metric. A number is kept as a metric, a tensor as a tensor of role `output`,
 * both under `readout/<name>` on the tape (as the run's policy selects) and in `fit`'s result (always).
 *
 * @example
 * ```ts
 * import type { Readout } from 'omai-engine/nn'
 * import { item, sum, tensor } from 'omai-engine/tensor'
 * const output: Readout = { every: 10, read: (_params, scope) => item(sum(scope.apply(tensor([[0, 1]])))) }
 * output.every // => 10
 * ```
 */
export interface Readout {
  /** The steps to read at (after that many steps; 0 is the start). */
  readonly at?: readonly number[]
  /** Read every this many steps, at step 0 and at the last step (default 1, when `at` is not given). */
  readonly every?: number
  read(params: Params, scope: ReadoutScope): number | Value
}

/**
 * A phase of minibatch training with a gradient transformation.
 *
 * @example
 * ```ts
 * import type { GradientPhase } from 'omai-engine/nn'
 * import { adam } from 'omai-engine/optim'
 * const warm: GradientPhase = { name: 'warm-up', optimizer: adam({ learningRate: 0.01 }), epochs: 5 }
 * warm.epochs // => 5
 * ```
 */
export interface GradientPhase {
  /** The phase's name on the tape (default `train` for a single phase, else `phase <i>`). */
  readonly name?: string
  readonly optimizer: GradientTransformation
  /** Passes over the rows (default 1), or `steps` minibatches instead. */
  readonly epochs?: number
  readonly steps?: number
  /** The optimiser's learning rate (or schedule, from the phase's start), recorded as `lr`. */
  readonly learningRate?: LearningRate
}

/**
 * The L-BFGS options a phase takes: memory and tolerances (`optim`'s `lbfgsAlgorithm`).
 *
 * @example
 * ```ts
 * import type { LbfgsPhaseOptions } from 'omai-engine/nn'
 * const tight: LbfgsPhaseOptions = { memory: 20, gradTol: 1e-8 }
 * tight.memory // => 20
 * ```
 */
export type LbfgsPhaseOptions = Pick<LbfgsOptions, 'memory' | 'gradTol' | 'ftol' | 'lineSearch'>

/**
 * A phase of L-BFGS iterations over the whole dataset, one iteration a step (and an epoch): the objective is the full
 * batch in training mode with one key for the phase and the buffers of its start (so it is a fixed function, as a line
 * search needs), and the penalty at the phase's first step. The phase ends early when L-BFGS converges.
 *
 * @example
 * ```ts
 * import { fit, Linear } from 'omai-engine/nn'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const r = fit(new Linear(1, 1, { key: key(0) }), xy([[0], [1], [2]], [[1], [3], [5]]), { loss: mse, phases: [{ lbfgs: {}, steps: 20 }] })
 * r.status // => 'converged'
 * ```
 */
export interface LbfgsPhase {
  /** The phase's name on the tape (default `lbfgs`). */
  readonly name?: string
  readonly lbfgs: LbfgsPhaseOptions
  /** The most iterations. */
  readonly steps: number
}

/**
 * One phase of a training run: minibatch steps of a gradient transformation, or L-BFGS over the whole dataset.
 *
 * @example
 * ```ts
 * import type { FitPhase } from 'omai-engine/nn'
 * import { adam } from 'omai-engine/optim'
 * const phases: FitPhase[] = [{ name: 'adam', optimizer: adam({ learningRate: 0.01 }), steps: 100 }, { lbfgs: {}, steps: 50 }]
 * phases.length // => 2
 * ```
 */
export type FitPhase = GradientPhase | LbfgsPhase

/**
 * Options of {@link fitAlgorithm} and {@link fit}. The loss is `loss` (of predictions and targets) or `objective` (of
 * the parameters and a minibatch); the schedule is `optimizer` with `epochs` (one phase), or `phases`.
 *
 * @example
 * ```ts
 * import type { FitOptions } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * const options: FitOptions = { loss: mse, optimizer: sgd({ learningRate: 0.1 }), epochs: 10, batchSize: 32 }
 * options.epochs // => 10
 * ```
 */
export interface FitOptions {
  /** The training objective of predictions and targets (for example `mse` or `crossEntropy`). */
  readonly loss?: (prediction: Value, target: Value) => Value
  /** The training objective of the parameters and a minibatch, instead of `loss`. */
  readonly objective?: FitObjective
  /** The optimiser of a run in one phase (with `epochs`). */
  readonly optimizer?: GradientTransformation
  readonly epochs?: number
  /** The phases of the run in order, instead of `optimizer` and `epochs`; the step at which each began is on the tape. */
  readonly phases?: readonly FitPhase[]
  /** Minibatch size (default: the whole dataset). */
  readonly batchSize?: number
  /**
   * A regulariser of the parameters added to the minibatch loss (and so to the gradients), for penalties that belong to
   * the model rather than to the predictions: weight decay as a loss term, a smoothness penalty on spline coefficients.
   * It is given the step as well, for a weight that changes during training (the KL term of a variational network,
   * annealed). Validation reports the data loss alone.
   */
  readonly penalty?: (params: Params, step: number) => Value
  /** Clip the gradient's global norm before the optimiser. */
  readonly clipNorm?: number
  /** Sum gradients over this many minibatches per update (default 1); the epoch's last update takes what is left. */
  readonly accumulateGradients?: number
  /** The optimiser's learning rate (or schedule), recorded as `lr` times the plateau scale (one phase). */
  readonly learningRate?: LearningRate
  /** Hooks called in Lightning's order (logging, early stopping, checkpoints, learning-rate reduction). */
  readonly callbacks?: readonly Callback[]
  readonly validation?: ValidationOptions
  /** Quantities of the parameters taken at chosen steps, by name. */
  readonly readouts?: Readonly<Record<string, Readout>>
}

/**
 * What a run of {@link fitAlgorithm} writes, whatever its options. A channel that only some options write (`lr`,
 * `phase`, `valLoss`, `activations.*`) reads as an empty series under the others. A family holds one value per
 * parameter (or tap), by name.
 */
export interface FitRunChannels {
  readonly loss: RealSteps
  readonly gradNorm: RealSteps
  readonly lrScale: RealSteps
  readonly epochLoss: RealSteps
  readonly lr: RealSteps
  readonly phase: CountSteps
  readonly valLoss: RealSteps
  readonly 'gradNorm/*': NormSteps
  readonly 'paramNorm/*': NormSteps
  readonly 'params.*': LeafSteps
  readonly 'grads.*': LeafSteps
  readonly 'activations.*': LeafSteps
}

/** `val_<name>` for each validation metric whose name is in the type `M` of the metrics; none when it is not. */
export type ValidationChannels<M> = string extends keyof M
  ? unknown
  : { readonly [N in keyof M & string as `val_${N}`]: RealSteps }

/** The tables of the callbacks in `C`, together; a callback without one adds nothing. */
export type CallbackTables<C> = C extends readonly (infer E)[]
  ? TablesOf<E extends Callback<string, infer V> ? (unknown extends V ? never : V) : never>
  : unknown

/** The members of a union of tables as one table. */
type TablesOf<U> = (U extends unknown ? (table: U) => void : never) extends (table: infer T) => void ? T : never

/** What a run writes under the validation metrics `M` and the callbacks `C`, by name. */
export type FitChannels<M = unknown, C = unknown> = FitRunChannels & ValidationChannels<M> & CallbackTables<C>

/** The names a run with the validation metrics `M` and the callbacks `C` declares. */
export type FitPath<M = unknown, C = unknown> = Concrete<keyof FitChannels<M, C> & string>

const series = (description: string, direction?: 'lower') => stepChannels.real(description, direction)
const perName = (description: string) => stepChannel(description, valueTypes.map(valueTypes.real()))
const leafOf = (description: string) => stepChannel(description, valueTypes.map(valueTypes.float64(['...'])))

const FIT_RUN: ChannelTable<FitRunChannels> = {
  loss: series('minibatch loss', 'lower'),
  gradNorm: series('global gradient norm', 'lower'),
  lrScale: series('the factor on every update (1 unless a callback lowered it)'),
  epochLoss: series('mean minibatch loss of the epoch', 'lower'),
  lr: series('learning rate (times the plateau scale)'),
  phase: stepChannels.integer('the index of the phase the step belongs to'),
  valLoss: series('validation loss', 'lower'),
  'gradNorm/*': perName('gradient norm of each parameter'),
  'paramNorm/*': perName('norm of each parameter'),
  'params.*': leafOf('each parameter'),
  'grads.*': leafOf('the gradient of each parameter'),
  'activations.*': leafOf('each tapped activation'),
}

/**
 * The channel table of a run of {@link fitAlgorithm} under these options, for `observedRun`: the run's own channels,
 * `val_<name>` per validation metric and the tables of the callbacks that have one. Give it the options given to
 * `fitAlgorithm`: the metrics' names and the callbacks are typed from them. A readout is not a channel here, since
 * whether it is a number or a tensor is only known by running it: read `state.readouts`.
 *
 * @param options - The options of the run; only `validation` and `callbacks` are read.
 * @returns The table.
 * @example
 * ```ts
 * import { fitAlgorithm, fitChannels, mlp } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { observedRun } from 'omai-engine/trace'
 * const options = { loss: mse, optimizer: sgd({ learningRate: 0.1 }), epochs: 3, validation: { data: xy([[1]], [[2]]), metrics: { bias: () => 0 } } }
 * const run = observedRun(fitAlgorithm(mlp([1, 1]), xy([[1]], [[2]]), options), fitChannels(options), { val_bias: true }, { maxSteps: 3 })
 * Array.from(run.observed.val_bias.values.data) // => [0, 0, 0]
 * ```
 */
export function fitChannels<M = unknown, C = unknown>(
  options: Partial<FitOptions> & {
    readonly validation?: { readonly metrics?: M }
    readonly callbacks?: C
  },
): ChannelTable<FitChannels<M, C>> {
  const validation = Object.keys(options.validation?.metrics ?? {}).map((name) => [
    `val_${name}`,
    series(`validation ${name}`),
  ])
  const callbacks = (options.callbacks ?? []) as readonly Callback[]
  return Object.assign(
    { ...FIT_RUN },
    Object.fromEntries(validation),
    ...callbacks.map((c) => c.channels ?? {}),
  ) as ChannelTable<FitChannels<M, C>>
}

const rate = (lr: LearningRate, step: number): number => (typeof lr === 'number' ? lr : lr(step))

/** A phase with its plan: the kind, the minibatches per epoch and the most steps. */
interface Planned {
  readonly name: string
  readonly optimizer: GradientTransformation | undefined
  readonly lbfgs: LbfgsPhaseOptions | undefined
  readonly perEpoch: number
  readonly steps: number
  readonly learningRate: LearningRate | undefined
}

/** The phases of a run, each with its minibatches per epoch and most steps. */
function planOf(options: FitOptions, n: number): readonly Planned[] {
  const perEpoch = Math.ceil(n / (options.batchSize ?? n))
  const clip = (o: GradientTransformation): GradientTransformation =>
    options.clipNorm === undefined ? o : chainClip(options.clipNorm, o)
  if ((options.loss === undefined) === (options.objective === undefined))
    throw new OmaiError('value', 'fitAlgorithm: give a loss of predictions and targets or an objective, one of them')
  if (options.phases !== undefined) {
    if (options.optimizer !== undefined || options.epochs !== undefined)
      throw new OmaiError('value', 'fitAlgorithm: give phases, or an optimizer with epochs, not both')
    if (options.phases.length === 0) throw new OmaiError('value', 'fitAlgorithm: phases is empty')
    return options.phases.map((p, i): Planned => {
      if ('lbfgs' in p) {
        if (!Number.isInteger(p.steps) || p.steps < 1)
          throw new OmaiError('value', `fitAlgorithm: phase ${i} needs steps >= 1`)
        return {
          name: p.name ?? 'lbfgs',
          optimizer: undefined,
          lbfgs: p.lbfgs,
          perEpoch: 1,
          steps: p.steps,
          learningRate: undefined,
        }
      }
      const steps = p.steps ?? (p.epochs ?? 1) * perEpoch
      if (!Number.isInteger(steps) || steps < 1)
        throw new OmaiError('value', `fitAlgorithm: phase ${i} needs steps >= 1`)
      return {
        name: p.name ?? `phase ${i}`,
        optimizer: clip(p.optimizer),
        lbfgs: undefined,
        perEpoch,
        steps,
        learningRate: p.learningRate,
      }
    })
  }
  if (options.optimizer === undefined || options.epochs === undefined)
    throw new OmaiError('value', 'fitAlgorithm: give an optimizer and epochs, or phases')
  return [
    {
      name: 'train',
      optimizer: clip(options.optimizer),
      lbfgs: undefined,
      perEpoch,
      steps: options.epochs * perEpoch,
      learningRate: options.learningRate,
    },
  ]
}

/**
 * The channels of a fit: the run's scalars, those of each parameter under its path and the taps of the layers under
 * theirs, with only what the options can write (a learning rate, a validation, phases, a gradient), and what the
 * callbacks declare.
 */
function fitSchema(model: Module, plan: readonly Planned[], options: FitOptions): TraceSchema {
  const params = Object.entries(treePaths(model.params))
  const gradient = plan.some((p) => p.lbfgs === undefined)
  const taps = model.tapNames()
  const declared = (options.callbacks ?? []).map((c) => c.declares?.({ params: model.params, taps }) ?? {})
  const metric = (description: string, direction?: 'lower'): MetricChannel => ({
    description,
    ...(direction === undefined ? {} : { direction }),
  })
  const metrics: Record<string, MetricChannel> = {
    loss: { description: 'minibatch loss', direction: 'lower', quantity: 'objective' },
    gradNorm: { description: 'global gradient norm', direction: 'lower', quantity: 'stationarity' },
    lrScale: metric('the factor on every update (1 unless a callback lowered it)'),
    epochLoss: metric('mean minibatch loss of the epoch', 'lower'),
  }
  const tensors: Record<string, TensorChannel> = {}
  if (plan.some((p) => p.learningRate !== undefined)) metrics['lr'] = metric('learning rate (times the plateau scale)')
  if (options.validation !== undefined) {
    metrics['valLoss'] = metric('validation loss', 'lower')
    for (const name of Object.keys(options.validation.metrics ?? {}))
      metrics[`val_${name}`] = metric(`validation ${name}`)
  }
  if (plan.length > 1)
    metrics['phase'] = { ...metric('the index of the phase the step belongs to'), quantity: 'progress' }
  for (const [path, p] of params) {
    const shape = [...(p as Tensor).shape]
    metrics[`paramNorm/${path}`] = metric(`norm of the parameter ${path}`)
    tensors[`params.${path}`] = { role: 'param', description: `the parameter ${path}`, shape }
    if (!gradient) continue
    metrics[`gradNorm/${path}`] = metric(`gradient norm of the parameter ${path}`, 'lower')
    tensors[`grads.${path}`] = { role: 'grad', description: `the gradient of ${path}`, shape }
  }
  if (gradient)
    for (const name of taps)
      tensors[`activations.${name}`] = { role: 'activation', description: `tapped at ${name}`, shape: ['batch', '...'] }
  return channels({
    // A callback that declares a name of the run's own does not redescribe it.
    metrics: Object.assign({}, ...declared.map((d) => d.metrics ?? {}), metrics),
    tensors: Object.assign(tensors, ...declared.map((d) => d.tensors ?? {})),
  })
}

/** The most steps of a run: the sum of its phases' (an L-BFGS phase may end sooner). */
function stepsOf(plan: readonly Planned[]): number {
  return plan.reduce((total, p) => total + p.steps, 0)
}

const FIRST: TrainPhase = { index: 0, start: 0, epoch: 0, updates: 0 }

/**
 * The per-layer norms and gradients of a step, as the run's policy asks (roles grad and param). `step` is the one the run
 * is at after the step, the label of everything the step records (the global `loss` and `gradNorm` that `observe` reports
 * carry it too), and `params` the parameters after the update. The parameters themselves, `params.<path>`, are `observe`'s:
 * a tape path has one writer.
 */
function recordLayers(run: RunHandle, step: number, params: Params, grads: Params | undefined): void {
  if (!run.due(step)) return
  const roles = run.policy.roles
  if (roles.includes('grad') && grads !== undefined) {
    for (const [path, g] of Object.entries(treePaths(grads))) {
      run.metric(step, `gradNorm/${path}`, item(norm(g)))
      run.tensor(step, `grads.${path}`, 'grad', g)
    }
  }
  if (roles.includes('param')) {
    for (const [path, p] of Object.entries(treePaths(params))) run.metric(step, `paramNorm/${path}`, item(norm(p)))
  }
}

/** The objective of the parameters and a batch, its gradient and the buffers after the forward passes. */
function objectiveAndGrads(
  model: Module,
  params: Params,
  buffers: Params,
  batch: TabularData,
  objective: FitObjective,
  options: {
    readonly key: Key
    readonly noise: Key
    readonly step: number
    readonly taps?: TapContext
    readonly penalty?: (params: Params, step: number) => Value
  },
): LossAndGrads {
  let next = buffers
  const scope: ObjectiveScope = {
    key: options.noise,
    step: options.step,
    train: true,
    apply: (p, x, key) =>
      model.apply(p, x, {
        train: true,
        buffers: next,
        onBuffers: (b) => {
          next = b
        },
        key: key ?? options.key,
        ...(options.taps === undefined ? {} : { taps: options.taps }),
      }),
  }
  const f = (p: Params): Value => {
    next = buffers
    const v = objective(p, batch, scope)
    return options.penalty === undefined ? v : add(v, options.penalty(p, options.step))
  }
  const { value, grad } = valueAndGrad(f)(params)
  return { loss: item(value), grads: grad, buffers: concreteTree(next) }
}

/**
 * Minibatch training of a module as an {@link Algorithm}: each step evaluates the loss on one minibatch (in training
 * mode, with the step's dropout key and the current buffers), differentiates it with respect to the parameters, and
 * applies the optimiser (after `accumulateGradients` minibatches, with frozen parameters masked and the update scaled
 * by the plateau factor); epochs reshuffle with their own keys and buffers (batch statistics) are carried along. It
 * takes no key: every draw comes from the run's keys, the first state from the init key and each step's minibatch
 * order (at an epoch's first step), dropout, noise, validation and readouts from that step's key, so a fork on another
 * seed trains on from there with draws of its own.
 * Records loss, gradient norm, learning rate, epoch loss and validation metrics; with the policy's tensor roles,
 * per-layer gradient and parameter norms and values (`grad`, `param`) and tapped activations (`activation`). Calls the
 * callbacks' hooks in Lightning's order: train start, epoch start, batch start, after backward, before optimiser step,
 * batch end, epoch end, validation end, train end. A non-finite loss ends the run as `diverged`. Everything a step
 * records carries one step label, the number of minibatches taken after it (the first minibatch's loss, gradient norms,
 * learning rate and per-layer series are at step 1), and the parameters `params.<path>` are on the tape once a step: at
 * step 0 the starting ones, then the ones after each update.
 *
 * The loss is `loss(prediction, target)` or `objective(params, batch, scope)`. With `phases` the run goes through
 * them in order, each with a fresh optimiser state: a gradient phase takes minibatch steps, an L-BFGS phase takes one
 * iteration over the whole dataset per step (calling the batch and epoch hooks, not the gradient ones) and may end
 * early when it converges (the run then ends `converged` if it was the last). The phase is on the tape as the metric
 * `phase` (its index) and a log line where it begins. `readouts` are taken after the steps they ask for and kept
 * under `readout/<name>` and in the state's `readouts` of that step.
 *
 * @param model - The module (its current parameters and buffers are the starting point; it is not modified).
 * @param data - The training data.
 * @param options - Loss or objective, optimiser and epochs or phases, batch size, clipping, accumulation, learning
 *   rate, callbacks, validation and readouts.
 * @returns The algorithm. Its type names what it writes: the run's channels, `val_<name>` for each validation metric and
 *   what each callback with a table writes (see {@link fitChannels}).
 * @concept training
 * @index algorithm Train a module by minibatches, as a traced loop.
 * @example
 * ```ts
 * import { fitAlgorithm, mlp } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * fitAlgorithm(mlp([1, 1]), xy([[1]], [[2]]), { loss: (p, t) => mse(p, t), optimizer: sgd({ learningRate: 0.1 }), epochs: 1 }).name // => 'fit'
 * ```
 */
export function fitAlgorithm<M = unknown, C = unknown>(
  model: Module,
  data: TabularData,
  options: FitOptions & { readonly validation?: { readonly metrics?: M }; readonly callbacks?: C },
): Algorithm<TrainState, FitPath<M, C>> {
  const n = rowCount(data)
  // A plain object without the dataset's meta counts no rows, and the run would train nothing and report completed.
  if (n === 0) throw new OmaiError('value', 'fitAlgorithm: the dataset has no rows; build one with xy(x, y)')
  const batchSize = options.batchSize ?? n
  const plan = planOf(options, n)
  const last = plan.length - 1
  const several = plan.length > 1
  const callbacks = options.callbacks ?? []
  const window = Math.max(1, options.accumulateGradients ?? 1)
  const mask = model.trainableMask()
  const frozen = hasFrozen(mask)
  const wantsActivations = callbacks.some((c) => c.tapsActivations === true)
  const readouts = Object.entries(options.readouts ?? {}).map(([name, r]) => ({
    name,
    read: r.read,
    at: r.at === undefined ? undefined : new Set(r.at),
    every: Math.max(1, r.every ?? 1),
  }))
  // The objective at fixed buffers and key: validation (evaluation mode) and the full batch of an L-BFGS phase.
  const objectiveOf =
    (f: FitObjective, rows: TabularData, train: boolean, key: Key, buffers: Params, step: number) =>
    (p: Params): Value =>
      f(p, rows, {
        key,
        step,
        train,
        apply: (q, input, k) => model.apply(q, input, { train, buffers, key: k ?? key }),
      })
  // An epoch's minibatch order comes from the key its first step drew (kept in the state), so a fork on another seed
  // reshuffles from the next epoch on and the rest of the epoch it starts in stays as it was.
  let cached: { epoch: number; key: Key; batches: TabularData[] } | undefined
  const batchAt = (epoch: number, index: number, key: Key): TabularData => {
    if (cached?.epoch !== epoch || cached.key !== key) {
      cached = {
        epoch,
        key,
        batches: epochBatches(data, epoch, {
          batchSize,
          ...(options.batchSize === undefined ? {} : { key }),
        }),
      }
    }
    return cached.batches[index] as TabularData
  }
  // The run's data loss at any parameters, the model in evaluation mode: what validation records and callbacks ask for.
  const lossOf =
    (buffers: Params, step: number, key: Key) =>
    (params: Params, rows: TabularData): Value => {
      if (options.objective !== undefined)
        return objectiveOf(options.objective, rows, false, key, buffers, step)(params)
      const prediction = model.apply(params, rows.x, { train: false, buffers })
      return (options.loss as (p: Value, t: Value) => Value)(prediction, rows.y)
    }
  const dataLoss = (params: Params, buffers: Params, rows: TabularData, step: number, key: Key): number =>
    item(lossOf(buffers, step, key)(params, rows))
  const validate = (params: Params, buffers: Params, step: number, key: Key): Record<string, number> => {
    const v = options.validation
    if (v === undefined) return {}
    const metrics: Record<string, number> = { valLoss: dataLoss(params, buffers, v.data, step, key) }
    const extra = Object.entries(v.metrics ?? {})
    if (extra.length > 0) {
      const prediction = model.apply(params, v.data.x, { train: false, buffers })
      for (const [name, f] of extra) metrics[`val_${name}`] = f(prediction, v.data.y)
    }
    return metrics
  }
  // The L-BFGS algorithm of a phase over the full batch, built at the phase's first step (its start point is the
  // parameters there) and again after a resume, with the unravelling of its flat point into a parameter tree. Its
  // objective is a fixed function: its key is drawn at the phase's first step and kept in the state.
  let lbfgsOf: LbfgsPhaseRun | undefined
  const lbfgsFor = (s: TrainState, phase: TrainPhase, planned: Planned, key: Key): LbfgsPhaseRun => {
    if (lbfgsOf?.start === phase.start && s.step !== phase.start) return lbfgsOf
    const buffers = s.buffers
    const f =
      options.objective !== undefined
        ? objectiveOf(options.objective, data, true, key, buffers, phase.start)
        : (p: Params): Value =>
            (options.loss as (p: Value, t: Value) => Value)(
              model.apply(p, data.x, { train: true, buffers, key }),
              data.y,
            )
    const objective =
      options.penalty === undefined
        ? f
        : (p: Params): Value => add(f(p), (options.penalty as (p: Params, step: number) => Value)(p, phase.start))
    // One flat objective for the algorithm and the unravelling of its iterates.
    const flat = flatObjective((p: unknown): Value => objective(p as Params), s.params)
    lbfgsOf = {
      start: phase.start,
      algorithm: lbfgsFlatAlgorithm(flat, planned.lbfgs ?? {}),
      unravel: flat.unravel,
    }
    return lbfgsOf
  }
  const lbfgsStatus = (s: TrainState): RunStatus | undefined => {
    const phase = s.phase ?? FIRST
    if (plan[phase.index]?.lbfgs === undefined || s.step === phase.start) return undefined
    return (s.optState as LbfgsState | undefined)?.stop?.status
  }
  const finished = (s: TrainState): RunStatus | undefined => {
    const phase = s.phase ?? FIRST
    if (phase.index < last) return undefined
    const status = lbfgsStatus(s)
    if (status !== undefined) return status
    return s.step - phase.start >= (plan[last] as Planned).steps ? 'completed' : undefined
  }
  const doneOf = (s: TrainState): RunStatus | undefined =>
    s.stopped !== undefined
      ? 'stopped'
      : (finished(s) ?? (s.step > 0 && !Number.isFinite(s.loss) ? 'diverged' : undefined))
  const readAt = (
    s: TrainState,
    step: number,
    phase: string,
    ending: boolean,
    run: RunHandle,
    key: Key,
  ): readonly ReadoutRecord[] => {
    const out: ReadoutRecord[] = []
    for (const r of readouts) {
      const due = r.at !== undefined ? r.at.has(step) : step % r.every === 0 || ending
      if (!due) continue
      const raw = r.read(s.params, {
        step,
        phase,
        buffers: s.buffers,
        key,
        apply: (x) => model.apply(s.params, x, { train: false, buffers: s.buffers }),
      })
      const value = typeof raw === 'number' ? raw : (concreteTree(raw) as Tensor)
      if (typeof value === 'number') run.metric(step, `readout/${r.name}`, value)
      else run.tensor(step, `readout/${r.name}`, 'output', value)
      out.push({ name: r.name, step, value })
    }
    return out
  }
  const first = plan[0] as Planned
  return {
    name: 'fit',
    config: {
      model: model.kind,
      optimizer: first.optimizer?.name ?? 'lbfgs',
      ...(several ? { phases: plan.map((p) => ({ name: p.name, steps: p.steps })) } : { epochs: options.epochs ?? 0 }),
      batchSize,
      accumulateGradients: window,
      callbacks: callbacks.map((c) => c.name),
      ...(readouts.length === 0 ? {} : { readouts: readouts.map((r) => r.name) }),
    } as Json,
    schema: fitSchema(model, plan, options),
    reason: (s, _t, status) => {
      if (s.stopped !== undefined) return s.stopped
      // An L-BFGS phase that ended the run says why in its own words.
      const message = lbfgsStatus(s) === undefined ? undefined : (s.optState as LbfgsState).stop?.message
      if (message !== undefined) return `${(plan[(s.phase ?? FIRST).index] as Planned).name}: ${message}`
      if (status !== 'completed') return undefined
      if (options.epochs !== undefined) return `all ${options.epochs} epochs done`
      return several ? `all ${plan.length} phases done` : `all ${stepsOf(plan)} steps done`
    },
    init: (key) => {
      const s = trainState(model, first.optimizer ?? identity(), key)
      return several ? { ...s, phase: FIRST } : s
    },
    step: (s, ctx) => {
      const phase = s.phase ?? FIRST
      const planned = plan[phase.index] as Planned
      const local = s.step - phase.start
      const perEpoch = planned.perEpoch
      const epoch = phase.epoch + Math.floor(local / perEpoch)
      const batchIndex = local % perEpoch
      const lastOfPhase = local + 1 >= planned.steps
      // The step the run is at after this one: the label of what this step records, as `observe` labels its state.
      const step = s.step + 1
      // Every draw of the step comes from its own key: dropout, an objective's noise, validation and readouts; and the
      // key of an epoch's minibatch order (or of an L-BFGS phase's objective) at its first step, kept in the state.
      // (A trainer that takes a whole epoch in one step of its own calls this with one key: the step count tells apart
      // the minibatches it takes.)
      const own = (tag: number): Key => foldIn(foldIn(ctx.key, tag), s.step)
      const drawn = local === 0 || (planned.lbfgs === undefined && batchIndex === 0) ? own(0) : s.key
      const evaluation = own(5)
      let stopped: string | undefined
      let lrScale = s.lrScale
      // What the loop writes itself at a step: a callback that logs one of these is not a second writer of it.
      const writtenByLoop = (name: string, at: number): boolean => {
        if (name === 'lr') return planned.lbfgs === undefined && planned.learningRate !== undefined
        const [kind, ...rest] = name.split('/')
        const role = kind === 'gradNorm' ? 'grad' : kind === 'paramNorm' ? 'param' : undefined
        if (role === undefined || !ctx.run.due(at) || !ctx.run.policy.roles.includes(role)) return false
        return rest.join('/') in treePaths(s.params)
      }
      // `at` is the step the tape labels the hook's records with: for the hooks of a step under way, the one after it,
      // as the loop labels its own series of that step.
      const hook = (params: Params, step: number, at: number, buffers: Params): TrainingHookContext => ({
        step,
        epoch,
        batch: batchIndex,
        params,
        data,
        lossAt: lossOf(buffers, step, evaluation),
        lrScale,
        run: ctx.run,
        log: (name, value) => {
          if (!writtenByLoop(name, at)) ctx.run.metric(at, name, value)
        },
        logTensor: (name, role, value) => ctx.run.tensor(at, name, role, value),
        stop: (reason) => {
          stopped ??= reason
        },
        setLearningRateScale: (scale) => {
          lrScale = scale
        },
      })
      const call = <K extends keyof Callback>(
        name: K,
        extra: object,
        params: Params,
        step = s.step,
        at = step,
        buffers = s.buffers,
      ): void => {
        for (const c of callbacks) {
          const f = c[name]
          if (typeof f === 'function')
            (f as (x: unknown) => void).call(c, { ...hook(params, step, at, buffers), ...extra })
        }
      }
      if (s.step === 0) call('onTrainStart', {}, s.params)
      if (local === 0 && several) ctx.run.log(s.step, 'info', `phase ${phase.index}: ${planned.name}`)
      const early = s.step === 0 ? readAt(s, 0, planned.name, false, ctx.run, own(6)) : []
      if (batchIndex === 0) call('onEpochStart', {}, s.params, s.step, step)
      call('onBatchStart', {}, s.params, s.step, step)
      let state: TrainState
      let loss: number
      let gradNorm: number
      let activations = new Map<string, Value>()
      let lbfgsEnded = false
      if (planned.lbfgs !== undefined) {
        const lb = lbfgsFor(s, phase, planned, drawn)
        const before = local === 0 ? lb.algorithm.init(ctx.key) : (s.optState as LbfgsState)
        const after = before.stop === undefined ? lb.algorithm.step(before, ctx) : before
        lbfgsEnded = after.stop !== undefined
        loss = after.value
        gradNorm = dnrm2(after.grad)
        state = {
          ...s,
          key: drawn,
          params: concreteTree(lb.unravel(after.x) as Params),
          optState: after,
          updates: s.updates + 1,
          lrScale,
        }
        recordLayers(ctx.run, step, state.params, undefined)
      } else {
        const optimizer = planned.optimizer as GradientTransformation
        const batch = batchAt(epoch, batchIndex, drawn)
        const taps =
          wantsActivations || (ctx.run.policy.roles.includes('activation') && ctx.run.due(step))
            ? tapContext(true, { outputs: true })
            : undefined
        const dropout = own(1)
        const r =
          options.objective !== undefined
            ? objectiveAndGrads(model, s.params, s.buffers, batch, options.objective, {
                key: dropout,
                noise: own(2),
                step: s.step,
                ...(taps === undefined ? {} : { taps }),
                ...(options.penalty === undefined ? {} : { penalty: options.penalty }),
              })
            : lossAndGrads(
                model,
                s.params,
                s.buffers,
                batch.x,
                (y) => (options.loss as (p: Value, t: Value) => Value)(y, batch.y),
                {
                  key: dropout,
                  step: s.step,
                  ...(taps === undefined ? {} : { taps }),
                  ...(options.penalty === undefined ? {} : { penalty: options.penalty }),
                },
              )
        call('onAfterBackward', { loss: r.loss, grads: r.grads }, s.params, s.step, step)
        const acc = accumulate(s.accumulated, r.grads)
        const lastOfEpoch = batchIndex === perEpoch - 1
        state = { ...s, key: drawn, buffers: r.buffers, lrScale }
        if (acc.count >= window || lastOfEpoch || lastOfPhase) {
          const grads = acc.count === 1 ? acc.grads : treeMap((g) => div(g, acc.count), acc.grads)
          const applied = applyGradients(state, grads, optimizer, { ...(frozen ? { mask } : {}), scale: lrScale })
          const clipped =
            options.clipNorm !== undefined && callbacks.some((c) => c.onBeforeOptimizerStep !== undefined)
              ? { clipped: item(globalNorm(grads)) > options.clipNorm }
              : {}
          call('onBeforeOptimizerStep', { grads, updates: applied.updates, ...clipped }, s.params, s.step, step)
          const { accumulated: _, ...rest } = applied.state
          state = rest
        } else {
          state = { ...state, accumulated: acc }
        }
        loss = r.loss
        gradNorm = item(globalNorm(r.grads))
        if (taps !== undefined) activations = new Map([...taps.entries].map(([k, v]) => [k, v.value]))
        for (const [name, value] of activations) ctx.run.tensor(step, `activations.${name}`, 'activation', value)
        recordLayers(ctx.run, step, state.params, r.grads)
        if (planned.learningRate !== undefined)
          ctx.run.metric(step, 'lr', rate(planned.learningRate, s.updates - phase.updates) * lrScale)
      }
      if (several) ctx.run.metric(step, 'phase', phase.index)
      call('onBatchEnd', { loss, activations }, state.params, step, step, state.buffers)
      let epochLossSum = s.epochLossSum + loss
      const phaseEnds = lastOfPhase || lbfgsEnded
      const epochEnds = (local + 1) % perEpoch === 0 || phaseEnds
      if (epochEnds) {
        const meanLoss = epochLossSum / (batchIndex + 1)
        ctx.run.metric(step, 'epochLoss', meanLoss)
        call('onEpochEnd', { meanLoss }, state.params, step, step, state.buffers)
        if (options.validation !== undefined && (epoch + 1) % (options.validation.every ?? 1) === 0) {
          const metrics = validate(state.params, state.buffers, step, evaluation)
          for (const [k, v] of Object.entries(metrics)) ctx.run.metric(step, k, v)
          call('onValidationEnd', { metrics }, state.params, step, step, state.buffers)
        }
        epochLossSum = 0
      }
      const epochs = epoch + (epochEnds ? 1 : 0)
      let next: TrainState = {
        ...state,
        lrScale,
        step,
        epoch: epochs,
        loss,
        gradNorm,
        epochLossSum,
        ...(stopped === undefined ? {} : { stopped }),
      }
      if (phaseEnds && phase.index < last) {
        const following = plan[phase.index + 1] as Planned
        const { accumulated: _, ...rest } = next
        next = {
          ...rest,
          phase: { index: phase.index + 1, start: step, epoch: epochs, updates: next.updates },
          optState: following.optimizer === undefined ? undefined : following.optimizer.init(next.params),
        }
      } else if (several) {
        next = { ...next, phase }
      }
      const status = doneOf(next)
      const ending = status !== undefined
      const read = readAt(next, step, planned.name, ending, ctx.run, own(3))
      const kept = [...early, ...read]
      const { readouts: _, ...withoutReadouts } = next
      next = kept.length === 0 ? withoutReadouts : { ...withoutReadouts, readouts: kept }
      if (stopped !== undefined || ending)
        call(
          'onTrainEnd',
          { status: stopped !== undefined ? 'stopped' : 'completed' },
          next.params,
          step,
          step,
          next.buffers,
        )
      if (stopped !== undefined) ctx.run.log(step, 'info', stopped)
      if (lbfgsEnded) {
        const message = (state.optState as LbfgsState).stop?.message ?? ''
        ctx.run.log(step, 'info', `${planned.name}: ${message}`)
      }
      return next
    },
    done: (s) => doneOf(s),
    observe: (s) => {
      const tensors: Record<string, { role: 'param'; value: Value }> = {}
      for (const [path, v] of Object.entries(treePaths(s.params)))
        tensors[`params.${path}`] = { role: 'param', value: v }
      return {
        metrics: Number.isNaN(s.loss) ? {} : { loss: s.loss, gradNorm: s.gradNorm, lrScale: s.lrScale },
        tensors,
      }
    },
  }
}

/** The L-BFGS run of a phase: where it began, the algorithm and the unravelling of its flat point. */
interface LbfgsPhaseRun {
  readonly start: number
  readonly algorithm: Algorithm<LbfgsState>
  readonly unravel: (x: ArrayLike<number>) => unknown
}

function chainClip(maxNorm: number, optimizer: GradientTransformation): GradientTransformation<unknown[]> {
  const clip = clipByGlobalNorm(maxNorm)
  return {
    name: `clip(${maxNorm}) + ${optimizer.name}`,
    init: (p) => [undefined, optimizer.init(p)],
    update: (g, state, p) => {
      const clipped = clip.update(g, undefined).updates
      const r = optimizer.update(clipped, state[1], p)
      return { updates: r.updates, state: [undefined, r.state] }
    },
  }
}

/** Result of {@link fit}. */
export interface FitResult {
  /** The trained parameters (also loaded into the returned model). */
  readonly params: Params
  /** The final buffers (also loaded into the model). */
  readonly buffers: Params
  /** The minibatch losses, one per step (an L-BFGS iteration's loss is over the whole dataset). */
  readonly losses: readonly number[]
  readonly steps: number
  readonly status: string
  /** Each readout's values in step order, by name. */
  readonly readouts: Readonly<Record<string, readonly ReadoutRecord[]>>
  /** The phases the run went through: name, the step it began at and the steps it took. */
  readonly phases: readonly { readonly name: string; readonly start: number; readonly steps: number }[]
}

/** The run options among `fit`'s options, for `runAlgorithm`. */
function runOptionsOf(options: Partial<Omit<RunOptions, 'maxSteps'>>): Omit<RunOptions, 'maxSteps'> {
  return {
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(options.seed === undefined ? {} : { seed: options.seed }),
    ...(options.tracer === undefined ? {} : { tracer: options.tracer }),
    ...(options.policy === undefined ? {} : { policy: options.policy }),
    ...(options.runId === undefined ? {} : { runId: options.runId }),
    ...(options.parent === undefined ? {} : { parent: options.parent }),
    ...(options.start === undefined ? {} : { start: options.start }),
  }
}

/**
 * Train a module on a dataset and load the trained parameters and buffers into it.
 *
 * @param model - The module (updated in place with the trained parameters and buffers).
 * @param data - The training data.
 * @param options - Loss or objective, optimiser and epochs or phases, batch size, the run's key or seed, clipping, accumulation,
 *   callbacks, validation, readouts, and the run's tracer and policy.
 * @returns The trained parameters and buffers, per-step losses, the readouts, the phases and the run status.
 * @concept training
 * @index function Train a module on a dataset and load the trained parameters back.
 * @example
 * ```ts
 * import { fit, Linear } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const r = fit(new Linear(1, 1, { key: key(0) }), xy([[0], [1], [2]], [[1], [3], [5]]), { loss: (p, t) => mse(p, t), optimizer: sgd({ learningRate: 0.1 }), epochs: 500 })
 * (r.losses.at(-1) ?? 1) < 1e-8 // => true
 * ```
 */
export function fit(
  model: Module,
  data: TabularData,
  options: FitOptions & Partial<Omit<RunOptions, 'maxSteps'>>,
): FitResult {
  const alg = fitAlgorithm(model, data, options)
  const plan = planOf(options, rowCount(data))
  const losses: number[] = []
  const readouts: Record<string, ReadoutRecord[]> = Object.fromEntries(
    Object.keys(options.readouts ?? {}).map((name) => [name, []]),
  )
  const starts: number[] = [0]
  const tracked: Algorithm<TrainState> = {
    ...alg,
    step: (s, ctx) => {
      const next = alg.step(s, ctx)
      losses.push(next.loss)
      for (const r of next.readouts ?? []) readouts[r.name]?.push(r)
      const index = next.phase?.index ?? 0
      if (index >= starts.length) starts.push(next.phase?.start ?? next.step)
      return next
    },
  }
  const result = runAlgorithm(tracked, { ...runOptionsOf(options), maxSteps: stepsOf(plan) })
  model.setParams(result.state.params)
  model.setBuffers(result.state.buffers)
  return {
    params: result.state.params,
    buffers: result.state.buffers,
    losses,
    steps: result.steps,
    status: result.status,
    readouts,
    phases: starts.map((start, i) => ({
      name: (plan[i] as Planned).name,
      start,
      steps: (starts[i + 1] ?? result.steps) - start,
    })),
  }
}
