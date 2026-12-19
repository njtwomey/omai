/**
 * Continuous-depth classifiers on the trainer base: a neural ODE (Chen et al. 2018) that carries each point along a learnt
 * vector field and reads the class from a linear layer on where it ends up, its augmented form (Dupont et al. 2019), which
 * adds zero coordinates to the state so that paths can pass around one another, and a ResNet of untied residual blocks, the
 * discrete network the flow is the limit of. All three are trained by the same loop on the cross-entropy, and a query
 * reports the path of every row through the state, frame by frame, with the work the solver did.
 *
 * A flow cannot cross itself, so a plain neural ODE in the plane cannot separate a disc from the ring round it (the ring
 * would have to be pulled through the disc); on points that only sample the two curves it gets there by stretching the
 * outer one away, slowly and not always. The augmented flow and the ResNet separate them without that, and the difference
 * is what the three kinds are here to show.
 */

import { odeSolver } from '../dynamics/ode/index.ts'
import type { ClassifierAnswers } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { crossEntropy } from '../losses/index.ts'
import { blocks, Linear, type Module, mlp, type Params, ReLU, Residual, Sequential, Tanh } from '../nn/index.ts'
import {
  CLASSIFIER_TRAINER_FIT,
  type ClassifierTrainerFitChannels,
  type NetworkSteps,
  type ObservableTrainerEstimator,
  observableTrainer,
} from '../nn/trainer/observable-trainer.ts'
import { heldOutRows, trainerClasses } from '../nn/trainer/rows.ts'
import type { TrainerParticular } from '../nn/trainer/trainer.ts'
import { optimisers } from '../optim/index.ts'
import { foldIn, type Key, key as keyOf } from '../random/index.ts'
import { choice, completeOption, dict, real, type SpaceValue } from '../space/index.ts'
import { asTensor, linspace, stack, type Tensor, type TensorLike, toFlat, type Value } from '../tensor/index.ts'
import { type ChannelTable, onceChannel, valueTypes } from '../trace/index.ts'

/** Which continuous-depth network: a neural ODE, an augmented one, or a ResNet. */
export type NeuralOdeKind = 'node' | 'anode' | 'resnet'

/**
 * The hyperparameters of {@link neuralOdeClassifier}.
 *
 * @example
 * ```ts
 * import { neuralOdeClassifier } from 'omai-engine/networks'
 * neuralOdeClassifier({ kind: 'anode', augment: 2 }).hyper.augment // => 2
 * ```
 */
export interface NeuralOdeHyper {
  /** `node` (default), `anode` (zero coordinates added to the state) or `resnet` (untied residual blocks). */
  readonly kind: NeuralOdeKind
  /** The hidden widths of the vector field, or of each residual block (default `[16]`). */
  readonly hidden: readonly number[]
  /** The activation of the field (default `tanh`; `relu` is not smooth, which the solver does not like). */
  readonly activation: 'tanh' | 'relu'
  /** The zero coordinates `anode` adds to the state (default 2); the other kinds ignore it. */
  readonly augment: number
  /** Whether the field also sees the time (default false: an autonomous flow, as in Dupont et al.). */
  readonly timeDependent: boolean
  /** The time the flow runs for (default 1). */
  readonly horizon: number
  /** The solver (default `RK4`): a fixed-step one (`Euler`, `Heun`, `RK4`) or an adaptive one (`RK45`, `Tsit5`). */
  readonly solver: 'Euler' | 'Heun' | 'RK4' | 'RK45' | 'Tsit5'
  /** The step of a fixed-step solver (default 0.25). */
  readonly dt: number
  /** The relative tolerance of an adaptive solver (default 1e-4; the absolute one is a hundredth of it). */
  readonly rtol: number
  /**
   * The times along the flow, equally spaced from 0 to the horizon, where a query reports the state and where the
   * solver is made to stop (default 5). The last is where the class is read.
   */
  readonly frames: number
  /** `backprop` (default): differentiate through the solver's steps; `adjoint`: solve the adjoint equation backwards. */
  readonly gradient: 'backprop' | 'adjoint'
  /** The number of residual blocks of the `resnet` kind (default 4). */
  readonly depth: number
  /** The `optimisers` option (default Adam). */
  readonly optimiser: SpaceValue
  /** The learning rate (default 0.01). */
  readonly learningRate: number
  /** A `schedules` option shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  /** Passes over the rows (default 100). */
  readonly epochs: number
  /** Minibatches in all, instead of epochs. */
  readonly steps?: number
  /** The minibatch size (default `min(64, n)`). */
  readonly batchSize?: number
  /** Hold out this share of the rows to log `eval/loss` and `eval/accuracy` (default none). */
  readonly validationFraction?: number
  /** Clip the gradient to this global norm. */
  readonly clipNorm?: number
}

/**
 * The defaults of {@link neuralOdeClassifier}: a neural ODE with a 16-unit tanh field run for time 1 by RK4 at step 0.25,
 * trained by Adam at 0.01 for 100 epochs.
 *
 * @example
 * ```ts
 * import { NEURAL_ODE_DEFAULTS } from 'omai-engine/networks'
 * NEURAL_ODE_DEFAULTS.solver // => 'RK4'
 * ```
 */
export const NEURAL_ODE_DEFAULTS: NeuralOdeHyper = {
  kind: 'node',
  hidden: [16],
  activation: 'tanh',
  augment: 2,
  timeDependent: false,
  horizon: 1,
  solver: 'RK4',
  dt: 0.25,
  rtol: 1e-4,
  frames: 5,
  gradient: 'backprop',
  depth: 4,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
  epochs: 100,
}

/** What lies behind the answer of a continuous-depth classifier. */
export interface NeuralOdePredictChannels {
  /** The logits `[queries, classes]`. */
  readonly 'query/score': Tensor<'float64'>
  /** The state of every row at each frame (the layers of a ResNet), augmented coordinates included `[frames, queries, width]`. */
  readonly 'query/paths': Tensor<'float64'>
  /** How many times the field was evaluated on the way (with the one the solver makes at the start); the blocks, for a ResNet. */
  readonly 'query/evaluations': number
}

/**
 * The predict channels of {@link neuralOdeClassifier}.
 *
 * @example
 * ```ts
 * import { NEURAL_ODE_PREDICT } from 'omai-engine/networks'
 * Object.keys(NEURAL_ODE_PREDICT) // => ['query/score', 'query/paths', 'query/evaluations']
 * ```
 */
export const NEURAL_ODE_PREDICT: ChannelTable<NeuralOdePredictChannels> = {
  'query/score': onceChannel(
    "the network's output before the answers are read from it",
    valueTypes.float64(['queries', 'classes']),
  ),
  'query/paths': onceChannel(
    'the state of each row at every frame of the flow',
    valueTypes.float64(['frames', 'queries', 'width']),
  ),
  'query/evaluations': onceChannel('how many times the field was evaluated on the way', valueTypes.integer()),
}

/** The verbs a continuous-depth classifier has beyond a classifier's. */
export interface NeuralOdeVerbs {
  /** The state of each row at every frame `[frames, rows, width]`. */
  readonly paths: (x: TensorLike) => Tensor<'float64'>
}

/** A continuous-depth classifier with typed observables: a query reports the logits, the paths and the work done. */
export type NeuralOdeClassifierEstimator = ObservableTrainerEstimator<
  NeuralOdeHyper,
  string,
  NeuralOdeVerbs,
  ClassifierAnswers,
  ClassifierTrainerFitChannels,
  NeuralOdePredictChannels
>

const activations = { tanh: Tanh, relu: ReLU }

const rowsOf = (data: LearnData): number => asTensor(data.x).shape[0] ?? 0

const classCount = (data: LearnData): number =>
  (trainerClasses('classifier', data, 'neural-ode-classifier') ?? [0, 1]).length

/** The frame times, equally spaced from 0 to the horizon. */
const frameTimes = (h: NeuralOdeHyper): readonly number[] => toFlat(linspace(0, h.horizon, Math.max(2, h.frames)))

/** The solver of the settings, counting the evaluations of the field into `work`. */
function countedSolver(
  h: NeuralOdeHyper,
  work: { evaluations: number },
): (f: (t: number, y: Value) => Value, y0: Value, times: readonly number[]) => Value[] {
  const base =
    h.solver === 'RK45' || h.solver === 'Tsit5'
      ? odeSolver(h.solver, { rtol: h.rtol, atol: h.rtol * 1e-2 })
      : odeSolver(h.solver, { dt: h.dt })
  return (f, y0, times) =>
    base(
      (t, y) => {
        work.evaluations += 1
        return f(t, y)
      },
      y0,
      times,
    )
}

/** The flow part of the network: an ODE block, an augmented one, or the residual blocks. */
function flowOf(h: NeuralOdeHyper, d: number, key: Key, work: { evaluations: number }, trajectory: boolean): Module {
  const Activation = activations[h.activation]
  const augment = h.kind === 'anode' ? h.augment : 0
  const width = d + augment
  if (h.kind === 'resnet') {
    return new Sequential(
      ...Array.from(
        { length: h.depth },
        (_, k) =>
          new Residual(mlp([width, ...h.hidden, width], { activation: () => new Activation(), key: foldIn(key, k) })),
      ),
    )
  }
  const field = mlp([width + (h.timeDependent ? 1 : 0), ...h.hidden, width], {
    activation: () => new Activation(),
    key: foldIn(key, 0),
  })
  const options = {
    solver: countedSolver(h, work),
    times: frameTimes(h),
    gradient: h.gradient,
    timeDependent: h.timeDependent,
    trajectory,
  }
  return augment > 0 ? new blocks.AugmentedODEBlock(field, augment, options) : new blocks.ODEBlock(field, options)
}

/** The network: the flow, then a linear layer from the final state to one logit per class. */
function networkOf(h: NeuralOdeHyper, d: number, classes: number, key: Key): Module {
  const width = d + (h.kind === 'anode' ? h.augment : 0)
  return new Sequential(
    flowOf(h, d, key, { evaluations: 0 }, false),
    new Linear(width, classes, { key: foldIn(key, 1000) }),
  )
}

/** The state at every frame of the flow for rows, and how many times the field was evaluated getting there. */
function pathsOf(h: NeuralOdeHyper, params: Params, x: TensorLike): { paths: Tensor<'float64'>; evaluations: number } {
  const rows = asTensor(x) as Tensor
  const d = rows.shape[1] ?? 1
  const flowParams = (params['0'] ?? {}) as Params
  if (h.kind === 'resnet') {
    const flow = flowOf(h, d, foldIn(keyOf(0), 0), { evaluations: 0 }, false) as Sequential
    let state: Value = rows
    const states: Value[] = [state]
    for (const [k, block] of flow.layers.entries()) {
      state = block.apply((flowParams[String(k)] ?? {}) as Params, state)
      states.push(state)
    }
    return { paths: stack(states) as Tensor<'float64'>, evaluations: h.depth }
  }
  const work = { evaluations: 0 }
  const flow = flowOf(h, d, keyOf(0), work, true)
  return { paths: flow.apply(flowParams, rows) as Tensor<'float64'>, evaluations: work.evaluations }
}

/** A query: the rows through the network, with the paths of the flow and the evaluations they cost. */
function neuralOdeQuery(
  _model: Module,
  state: { readonly params: Params; readonly buffers: Params },
  _data: LearnData,
  h: NeuralOdeHyper,
): NetworkSteps<NeuralOdePredictChannels> {
  return (x, step, forward) => {
    const flow = step('flow', () => pathsOf(h, state.params, x))
    return {
      'query/score': step('query/score', () => forward() as Tensor<'float64'>),
      'query/paths': step('query/paths', () => flow().paths),
      'query/evaluations': step('query/evaluations', () => flow().evaluations),
    }
  }
}

const withDefaults = (hyper: Partial<NeuralOdeHyper>): NeuralOdeHyper => ({
  ...NEURAL_ODE_DEFAULTS,
  ...hyper,
  optimiser: completeOption(optimisers, hyper.optimiser ?? NEURAL_ODE_DEFAULTS.optimiser),
})

const neuralOdeParticular: TrainerParticular<NeuralOdeHyper> = {
  name: 'neural-ode-classifier',
  kind: 'classifier',
  defaults: NEURAL_ODE_DEFAULTS,
  hyperSpace: (h) =>
    dict({
      kind: choice(['node', 'anode', 'resnet'], { default: h.kind, label: 'network' }),
      activation: choice(['tanh', 'relu'], { default: h.activation, label: 'activation' }),
      solver: choice(['Euler', 'Heun', 'RK4', 'RK45', 'Tsit5'], { default: h.solver, label: 'solver' }),
      gradient: choice(['backprop', 'adjoint'], { default: h.gradient, label: 'gradient' }),
      dt: real(0.01, 1, { log: true, default: h.dt, label: 'solver step' }),
      optimiser: optimisers.space,
      learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
    }),
  model: (data, h, key): Module => networkOf(h, asTensor(data.x).shape[1] ?? 1, classCount(data), key),
  objective: () => (p, t) => crossEntropy(p, t),
  optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
  settings: (h, data) => {
    const rows = rowsOf(data) - heldOutRows(rowsOf(data), h.validationFraction)
    return {
      learningRate: h.learningRate,
      epochs: h.epochs,
      batchSize: Math.min(h.batchSize ?? 64, rows),
      ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
      ...(h.steps === undefined ? {} : { steps: h.steps }),
      ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
      ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
    }
  },
  verbs: (_model, state, _data, h) => ({
    paths: (x: TensorLike): Tensor<'float64'> => pathsOf(h, state.params, x).paths,
  }),
}

/**
 * A continuous-depth classifier on the trainer base: the rows are carried along a learnt vector field for a fixed time
 * and a linear layer reads the class from where they end up (`kind: 'node'`, Chen et al. 2018); `'anode'` first adds zero
 * coordinates to the state (Dupont et al. 2019), so that paths can go round one another, and `'resnet'` replaces the flow
 * by untied residual blocks. The field is a small network, the solver any of `dynamics/ode`'s (fixed-step or adaptive),
 * and gradients go through its steps or by the adjoint method. `fit` returns the classifier verbs (`predict`,
 * `predictProba`, `decisionFunction`, `score`) and `paths`, the state of every row at each frame; a query reports the
 * logits, those paths and the evaluations of the field. A plain neural ODE cannot separate nested classes in the plane
 * as such, because its paths cannot cross; the other two can.
 *
 * @param hyper - Changes to the defaults (a 16-unit tanh field, RK4 at 0.25 over time 1, Adam at 0.01, 100 epochs).
 * @returns The estimator.
 * @concept neural-ode
 * @index estimator Neural ODE, augmented neural ODE and ResNet classifier with paths through the flow.
 * @example
 * ```ts
 * import { neuralOdeClassifier } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[-2, 0], [-1, 0], [1, 0], [2, 0]], y: [0, 0, 1, 1] }
 * const fitted = neuralOdeClassifier({ hidden: [6], epochs: 150, learningRate: 0.05 }).fit(data, { key: key(0) })
 * toFlat(fitted.predict(data.x)) // => [0, 0, 1, 1]
 * fitted.paths(data.x).shape // => [5, 4, 2]
 * ```
 */
export function neuralOdeClassifier(hyper: Partial<NeuralOdeHyper> = {}): NeuralOdeClassifierEstimator {
  checkOptions('neural-ode-classifier', hyper, {
    kind: ['node', 'anode', 'resnet'],
    hidden: 'any',
    activation: ['relu', 'tanh'],
    augment: 'number',
    timeDependent: 'boolean',
    horizon: 'number',
    solver: ['Euler', 'Heun', 'RK4', 'RK45', 'Tsit5'],
    dt: 'number',
    rtol: 'number',
    frames: 'number',
    gradient: ['backprop', 'adjoint'],
    depth: 'number',
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  return observableTrainer<
    NeuralOdeHyper,
    string,
    NeuralOdeVerbs,
    ClassifierAnswers,
    ClassifierTrainerFitChannels,
    NeuralOdePredictChannels
  >(
    {
      ...neuralOdeParticular,
      channels: { fit: CLASSIFIER_TRAINER_FIT, predict: NEURAL_ODE_PREDICT },
      query: neuralOdeQuery,
    },
    withDefaults(hyper),
  )
}
