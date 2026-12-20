/**
 * The trainer base: an estimator whose fit is minibatch training of a module from `nn`, run as a session. A particular
 * declares the model, the objective, the optimiser (given the learning rate, which the settings' `schedule` shapes from
 * the `schedules` table), the data source (rows, or a stream drawn into the rows the budget needs), the batch size and
 * budget, and optionally validation data, metrics and readouts; the base owns the loop (an `Algorithm` over
 * `fitAlgorithm`, one step an optimiser step or, as an option, one epoch), the standard paths and those of the readouts,
 * the parameter checkpoints that let a probe run at any step, the kind's probes, the scikit-learn `fit` surface, and
 * `method` and `session` like the iterative base. One module and one optimiser: a trainer with several (a GAN's two) writes its own step over `trainState`.
 *
 * @index structure Trainer base: minibatch training of an nn module as a session.
 */

import type { Json } from '../../base/index.ts'
import type { IterativeSession, IterativeSessionOptions } from '../../estimator/bases/iterative.ts'
import type { KindPath, KindProbeTable, ParamsProbe } from '../../estimator/bases/kinds.ts'
import type { Estimator, EstimatorKind, Fitted, FittedFacts, LearnData, Verbs } from '../../estimator/estimator.ts'
import type { Exposition } from '../../exposition/index.ts'
import type { GradientTransformation, LearningRate } from '../../optim/index.ts'
import type { Key } from '../../random/index.ts'
import type { DictSpace, SpaceValue } from '../../space/index.ts'
import type { Value } from '../../tensor/index.ts'
import type { Config, Contract, Method, Run, Subscription, TimingChoice, TypedProbes } from '../../trace/index.ts'
import type { Module, Params } from '../module/module.ts'
import type { Callback } from '../training/callbacks.ts'
import type { FitPhase, Readout } from '../training/fit.ts'
import type { TrainState } from '../training/state.ts'
import type { LayerPath } from './_trainer.ts'

/** Data that arrives rather than sits: `draw(n, key)` gives `n` fresh rows, and a trainer draws what its budget needs. */
export interface LearnStream {
  draw(n: number, key: Key): LearnData
}

/**
 * A readout of a trainer: `nn`'s `Readout` (a quantity of the parameters taken at chosen steps), and whether it reads a
 * tensor, so that the base's contract can declare its path `readout/<name>` before the run.
 *
 * @example
 * ```ts
 * import type { TrainerReadout } from 'omai-engine/nn'
 * import { tensor } from 'omai-engine/tensor'
 * // The network's output at three inputs, every fifth step: a tensor.
 * const field: TrainerReadout = { every: 5, tensor: true, read: (_params, scope) => scope.apply(tensor([[0], [0.5], [1]])) }
 * field.every // => 5
 * ```
 */
export interface TrainerReadout extends Readout {
  /** `true` when `read` returns a tensor (a tensor path of role `output`); a number by default (a scalar path). */
  readonly tensor?: boolean
}

/** The training schedule a particular declares from its hyperparameters. */
export interface TrainerSettings {
  readonly learningRate: number
  /** A configuration of `schedules` (`{ kind: 'cosine', steps: 200 }`) shaping the learning rate; default constant. */
  readonly schedule?: SpaceValue
  /** Passes over the rows (default 1); `steps` instead counts minibatches in all (required for a stream). */
  readonly epochs?: number
  readonly steps?: number
  /** Minibatch size (default the whole data; required for a stream). */
  readonly batchSize?: number
  /** What one session step is: a minibatch (default) or an epoch. */
  readonly unit?: 'step' | 'epoch'
  /**
   * The phases of training (`nn`'s `FitPhase`: a gradient transformation for some steps, L-BFGS over all the rows), built
   * by the particular, instead of its `optimiser` for `epochs` or `steps`. One session step is then one step of a
   * phase, and `train/lr` is the learning rate of a gradient phase that declares one.
   */
  readonly phases?: readonly FitPhase[]
  readonly clipNorm?: number
  readonly accumulateGradients?: number
  readonly callbacks?: readonly Callback[]
  /** Hold out this share of the rows as validation data when the particular gives none. */
  readonly validationFraction?: number
  /** Rows the layer activations are computed on (default 64). */
  readonly probeRows?: number
  /**
   * Quantities of the parameters taken at chosen steps, by name (a field on a grid, samples, a held-out metric): the
   * contract declares each as `readout/<name>` and the default subscription keeps them on the tape.
   */
  readonly readouts?: Readonly<Record<string, TrainerReadout>>
}

/**
 * The paths of a session of the trainer base: the particular's own (`K`), the base's (`train/...`, `eval/<metric>`
 * for the validation metrics, `layer/<i>/...` for the layers, `model/params`) and the kind's probes. The layers are the
 * parts of the network's whole tree, in tree order: a flat `Sequential` numbers its children, any other network its
 * leaf modules (and the parameters of a module that also has parts), so `layer/0` is its first part, not the whole.
 * With `K` left at `string` every path is allowed.
 *
 * @example
 * ```ts
 * import type { TrainerPath } from 'omai-engine/nn'
 * type P = TrainerPath<'gan/critic'>   // 'gan/critic' | 'train/loss' | 'train/gradNorm' | ...
 * ```
 */
export type TrainerPath<K extends string = string> =
  | K
  | 'train/loss'
  | 'train/gradNorm'
  | 'train/lr'
  | 'train/step/end'
  | 'train/epoch/end'
  | 'eval/loss'
  | `eval/${string}`
  | `readout/${string}`
  | LayerPath
  | 'model/params'
  | KindPath

/**
 * What a particular declares over the trainer base. The last parameter is the type of the paths it adds to the base's
 * (`string` by default: unchecked); type them as for the iterative base (`IterativeParticular`): a `FooPath` union, the
 * `contract` returning `Contract<TrainState, FooPath>`, the estimator typed `TrainerEstimator<H, FooPath>`.
 */
export interface TrainerParticular<H extends object, K extends string = string> {
  readonly name: string
  readonly kind: EstimatorKind
  readonly defaults: H
  readonly hyperSpace?: (hyper: H) => DictSpace
  /** The module (a classifier ends in logits). Its parameters at the given key are the starting point. */
  model(data: LearnData, hyper: H, key: Key): Module
  /** The training objective of predictions and targets. */
  objective(hyper: H, data: LearnData): (prediction: Value, target: Value) => Value
  /**
   * A regulariser of the model's parameters, added to every minibatch loss (weight decay, a smoothness penalty on
   * spline coefficients, the KL term of a variational network). It is given the step, for a weight that changes during
   * training (KL annealing). `train/loss` then includes it; `eval/loss` is the objective alone.
   */
  penalty?(hyper: H, data: LearnData, model: Module): (params: Params, step: number) => Value
  /** The optimiser, given the learning rate (a number, or the schedule the settings asked for). */
  optimiser(learningRate: LearningRate, hyper: H): GradientTransformation
  settings(hyper: H, data: LearnData): TrainerSettings
  /** Where the batches come from (default the rows given to `fit`). */
  source?(data: LearnData, hyper: H): LearnData | LearnStream
  /** Validation data (else `validationFraction` of the rows, else none). */
  validation?(data: LearnData, hyper: H, key: Key): LearnData | undefined
  /** Metrics of predictions and targets logged as `eval/<name>` (default accuracy for a classifier, rmse otherwise). */
  metrics?(hyper: H): Readonly<Record<string, (prediction: Value, target: Value) => number>>
  /**
   * Verbs and facts beyond those of the kind (predicted distributions, per-term effects), over the model and the
   * parameters and buffers of a state; they are merged over the standard ones.
   */
  verbs?(
    model: Module,
    state: { readonly params: Params; readonly buffers: Params },
    data: LearnData,
    hyper: H,
  ): Verbs & FittedFacts & Readonly<Record<string, unknown>>
  /**
   * Callbacks that only record, made for the network that was built, beside those of the settings, and the families of
   * paths (`updateRatio/*`) they write: what they write there is logged at the session's own step, as the base's paths
   * are. How the observable base writes what is switched on.
   */
  observers?(model: Module): {
    readonly callbacks: readonly Callback[]
    readonly families: readonly string[]
    /** Which of the names under those families are written (default all). */
    readonly keep?: (name: string) => boolean
  }
  /** What the state can tell beyond the standard paths. */
  contract?(data: LearnData, hyper: H): Contract<TrainState, K>
  records?(state: TrainState, data: LearnData, hyper: H): readonly Exposition[]
  readonly projections?: Readonly<Record<string, (run: Run, data: LearnData, hyper: H) => Exposition | undefined>>
  /**
   * What `fit` keeps by default (default the loss, gradient norm and learning rate, and `eval/` when validating), or
   * how that follows the paths of the contract a session is made with.
   */
  readonly logs?:
    | Subscription<NoInfer<TrainerPath<K>>>
    | ((contract: Contract<TrainState, NoInfer<TrainerPath<K>>>) => Subscription<NoInfer<TrainerPath<K>>>)
  /** Time every fit and session, as the `timing` of a session (a model switches it on with its channels). */
  readonly timing?: TimingChoice
}

/** The parameters of a trained network as data, with what rebuilds its architecture. */
export type TrainerParams = {
  readonly params: Json
  readonly buffers: Json
  /** Input features, class labels (classifiers) and target width (`null` for a vector of targets). */
  readonly d: number
  readonly classes: number[] | null
  readonly outputs: number | null
}

/** A fitted trainer value: the verbs of its kind over the network, its records and the tape. */
export type TrainerFitted = Fitted<TrainerParams> &
  Verbs &
  FittedFacts & { readonly exposition: readonly Exposition[]; readonly run: Run }

/** The parameters and buffers of a network at a step, as plain JSON: what `model/params` of a trainer gives. */
export interface NetworkParams {
  readonly params: Json
  readonly buffers: Json
}

/** The typed probes of a trainer's session: its kind's, and `model/params` (the network's parameters and buffers). */
export type TrainerProbes = KindProbeTable & ParamsProbe<NetworkParams>

/**
 * A session of training: the iterative session, whose `fittedAt(t)` is the network at a reached step, and whose
 * `probe` is typed for {@link TrainerProbes}. The parameter is the type of the session's paths ({@link TrainerPath} of
 * the particular's).
 */
export type TrainerSession<K extends string = string> = Omit<
  IterativeSession<TrainState, TrainerParams, Verbs & FittedFacts, K>,
  'probe'
> &
  TypedProbes<TrainerProbes, K>

/** An estimator on the trainer base: `fit`, its method and a session of its training. */
export interface TrainerEstimator<H extends object, K extends string = string> extends Estimator<H, TrainerFitted> {
  method(data: LearnData): Method<TrainState, Config, TrainerPath<K>>
  session(data: LearnData, options?: IterativeSessionOptions<TrainerPath<K>>): TrainerSession<TrainerPath<K>>
  with(changes: Partial<H>): TrainerEstimator<H, K>
}
