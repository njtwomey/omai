/**
 * The autoencoder on the trainer base (`learn/bases`): an encoder squeezes each row through a narrow code and a decoder
 * rebuilds the row from it, the two trained together on the mean squared reconstruction error. Both are multilayer
 * perceptrons (`nn`'s `mlp`) of mirrored widths, with a linear code and a linear output; with no hidden layers the model
 * is linear, and the best a linear one can do is what PCA does with as many components. Noise on the inputs in training,
 * with the clean row as the target, makes it a denoising autoencoder (Vincent et al. 2008). It is a transformer:
 * `transform` gives the code and `inverseTransform` decodes it. Features are used as given, so put a scaler in front in
 * a `pipeline` when they are on different scales.
 */

import { OmaiError } from '../base/index.ts'
import { mse } from '../losses/index.ts'
import {
  Dropout,
  type FitPhase,
  GaussianNoise,
  Identity,
  type Module,
  mlp,
  ReLU,
  Sequential,
  Sigmoid,
  Tanh,
  type TrainState,
} from '../nn/index.ts'
import { optimisers } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import { asTensor, item, mean, square, sub, type Tensor, type TensorLike, type Value } from '../tensor/index.ts'
import {
  type ChannelTable,
  type Contract,
  derived,
  event,
  onceChannel,
  type RealSteps,
  scalar,
  stepChannels,
  type TensorSteps,
  tensor as tensorPath,
  valueTypes,
} from '../trace/index.ts'
import { heldOut, type Layer, layersOf, under } from './bases/_trainer.ts'
import type { RegressorAnswers } from './bases/observable.ts'
import {
  type NetworkSteps,
  type ObservableTrainerEstimator,
  observableTrainer,
  REGRESSOR_TRAINER_FIT,
  type RegressorTrainerFitChannels,
} from './bases/observable-trainer.ts'
import type { LearnData } from './estimator.ts'
import { referenceRows } from './kan.ts'

/**
 * The hyperparameters of {@link autoencoder}.
 *
 * @example
 * ```ts
 * import { autoencoder } from 'omai-engine/learn'
 * autoencoder({ code: 2, noise: 0.3 }).hyper.code // => 2
 * ```
 */
export interface AutoencoderHyper {
  /** The width of the code, the bottleneck each row passes through (default 8). */
  readonly code: number
  /** The hidden widths of the encoder, mirrored in the decoder (default `[32]`); `[]` is a linear autoencoder. */
  readonly hidden: readonly number[]
  /** The activation of the hidden layers: `relu` (default), `tanh`, `logistic` or `identity`. */
  readonly activation: 'relu' | 'tanh' | 'logistic' | 'identity'
  /** Denoising: the standard deviation of Gaussian noise added to the inputs in training (default 0, none). */
  readonly noise: number
  /**
   * Denoising: the share of the inputs zeroed at random in training, those left scaled up by `1 / (1 - masking)` as
   * dropout does (default 0, none).
   */
  readonly masking: number
  /** `gradient` (default): the `optimiser` over minibatches; `lbfgs`: L-BFGS over all the rows. */
  readonly solver: 'gradient' | 'lbfgs'
  /** The `optimisers` option of the gradient solver (default Adam). */
  readonly optimiser: SpaceValue
  /** The learning rate of the gradient solver (default 0.005). */
  readonly learningRate: number
  /** A `schedules` option shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  /** Passes over the rows for the gradient solver, iterations for L-BFGS (default 100). */
  readonly epochs: number
  /** Minibatches in all for the gradient solver, instead of epochs. */
  readonly steps?: number
  /** The minibatch size (default `min(100, n)`). */
  readonly batchSize?: number
  /** L-BFGS stops once the largest entry of the gradient is below this (default 1e-6). */
  readonly tol: number
  /** Hold out this share of the rows to log `eval/loss` and `eval/rmse` (default none). */
  readonly validationFraction?: number
  readonly clipNorm?: number
}

/**
 * The defaults of {@link autoencoder}.
 *
 * @example
 * ```ts
 * import { AUTOENCODER_DEFAULTS } from 'omai-engine/learn'
 * AUTOENCODER_DEFAULTS.code // => 8
 * ```
 */
export const AUTOENCODER_DEFAULTS: AutoencoderHyper = {
  code: 8,
  hidden: [32],
  activation: 'relu',
  noise: 0,
  masking: 0,
  solver: 'gradient',
  optimiser: { kind: 'adam' },
  learningRate: 0.005,
  epochs: 100,
  tol: 1e-6,
}

/** What a training of an autoencoder can report beside its training curves. */
export interface AutoencoderFitChannels extends RegressorTrainerFitChannels {
  /**
   * The mean squared error of rebuilding rows with nothing done to the inputs, on up to 256 of the rows given to `fit`,
   * spread evenly over them.
   */
  readonly 'ae/error': RealSteps
  /** The codes of the same rows `[rows, code]`. */
  readonly 'ae/code': TensorSteps<'float64'>
}

/**
 * The fit channels of {@link autoencoder}. The two of its own cost a forward pass over their rows at each step they are
 * kept; thin them with `Log({ every: 20 })` on a long training.
 *
 * @example
 * ```ts
 * import { AUTOENCODER_FIT } from 'omai-engine/learn'
 * AUTOENCODER_FIT['ae/code'].written // => 'perStep'
 * ```
 */
export const AUTOENCODER_FIT: ChannelTable<AutoencoderFitChannels> = {
  ...REGRESSOR_TRAINER_FIT,
  'ae/error': stepChannels.real('mean squared reconstruction error of up to 256 rows, inputs untouched', 'lower'),
  'ae/code': stepChannels.float64('the codes of the same rows', 'rows', 'code'),
}

/** What lies behind the reconstruction of a query. */
export interface AutoencoderPredictChannels {
  /** The code of each query `[queries, code]`, what `transform` returns. */
  readonly 'query/code': Tensor<'float64'>
  /** The mean squared reconstruction error of each query `[queries]`: large for a row unlike those fitted. */
  readonly 'query/error': Tensor<'float64'>
}

/**
 * The predict channels of {@link autoencoder}.
 *
 * @example
 * ```ts
 * import { AUTOENCODER_PREDICT } from 'omai-engine/learn'
 * Object.keys(AUTOENCODER_PREDICT) // => ['query/code', 'query/error']
 * ```
 */
export const AUTOENCODER_PREDICT: ChannelTable<AutoencoderPredictChannels> = {
  'query/code': onceChannel('the code of each query', valueTypes.float64(['queries', 'code'])),
  'query/error': onceChannel('the mean squared reconstruction error of each query', valueTypes.float64(['queries'])),
}

/** The paths an autoencoder adds to the trainer base's. */
export type AutoencoderPath = 'ae/error' | 'ae/code'

/** What a fitted autoencoder does beside `predict`, which rebuilds rows. */
export interface AutoencoderVerbs {
  /** The code of each row `[m, code]`. */
  readonly transform: (x: TensorLike) => Tensor
  /** The rows that codes `[m, code]` decode to `[m, d]`. */
  readonly inverseTransform: (z: TensorLike) => Tensor
}

/**
 * {@link autoencoder} with typed observables: a fit records its training curves and, when switched on, the clean
 * reconstruction error and the codes of a sample of rows; a query reports the code and the error of each row.
 */
export type AutoencoderEstimator = ObservableTrainerEstimator<
  AutoencoderHyper,
  AutoencoderPath,
  AutoencoderVerbs,
  RegressorAnswers,
  AutoencoderFitChannels,
  AutoencoderPredictChannels
>

const activations = { relu: ReLU, tanh: Tanh, logistic: Sigmoid, identity: Identity }

const widthOf = (data: LearnData): number => asTensor(data.x).shape[1] ?? 1

/** The layer whose output is the code: after the noise, the encoder's linear layers and activations. */
const codeLayer = (h: AutoencoderHyper): number => (h.masking > 0 ? 1 : 0) + (h.noise > 0 ? 1 : 0) + 2 * h.hidden.length

/**
 * The network as one `Sequential`, the noise first (layers that act only in training), then the encoder and the decoder.
 */
function network(d: number, h: AutoencoderHyper, key: Key): Sequential {
  if (!(Number.isInteger(h.code) && h.code >= 1))
    throw new OmaiError('value', `autoencoder: code must be a positive whole number, got ${h.code}`)
  if (!(h.noise >= 0) || !(h.masking >= 0 && h.masking < 1))
    throw new OmaiError('value', 'autoencoder: noise must be >= 0 and masking in [0, 1)')
  const Activation = activations[h.activation]
  const activation = (): Module => new Activation()
  const widths = [d, ...h.hidden, h.code]
  return new Sequential(
    ...(h.masking > 0 ? [new Dropout(h.masking)] : []),
    ...(h.noise > 0 ? [new GaussianNoise(h.noise)] : []),
    ...mlp(widths, { activation, key: foldIn(key, 0) }).layers,
    ...mlp([...widths].reverse(), { activation, key: foldIn(key, 1) }).layers,
  )
}

type State = Pick<TrainState, 'params' | 'buffers'>

/** The two halves of a network over a state, as they answer: no noise is added outside training. */
function halves(model: Module, state: State, h: AutoencoderHyper): AutoencoderVerbs {
  const layers = layersOf(model)
  const through =
    (part: readonly Layer[]) =>
    (x: TensorLike): Tensor =>
      part.reduce<Value>((v, layer) => {
        const at = { train: false, buffers: under(state.buffers, layer) }
        return layer.module.apply(under(state.params, layer), v, at)
      }, asTensor(x) as Value) as Tensor
  const after = codeLayer(h) + 1
  return { transform: through(layers.slice(0, after)), inverseTransform: through(layers.slice(after)) }
}

/**
 * What the tape says of the trainer base's paths where the base says nothing: the direction of the gradient norm, what
 * the two events are and the shapes of the layers' tensors.
 */
function described(model: Module): Contract<TrainState> {
  const out: Record<string, Contract<TrainState>[string]> = {
    'train/gradNorm': scalar({ description: 'global gradient norm', quantity: 'stationarity', direction: 'lower' }),
    'train/step/end': event({
      description: 'a training step has finished',
      context: { t: 'the step just finished', step: 'minibatches so far' },
    }),
    'train/epoch/end': event({
      description: 'a pass over the rows has finished',
      context: { t: 'the step just finished', epoch: 'epochs so far' },
    }),
  }
  for (const { index, module } of layersOf(model)) {
    out[`layer/${index}/activations`] = tensorPath({
      role: 'activation',
      shape: ['rows', 'units'],
      description: 'the layer’s output on the probe rows',
    })
    if (Object.keys(module.params).length === 0) continue
    out[`layer/${index}/weights`] = tensorPath({
      role: 'param',
      shape: ['outputs', 'inputs'],
      description: 'the layer’s weight (summarised unless asked in full)',
    })
    out[`layer/${index}/params`] = tensorPath({
      role: 'param',
      shape: ['parameters'],
      description: 'all of the layer’s parameters, flattened',
    })
  }
  return out
}

/** The mean squared reconstruction error of the rows of `x`, over every entry. */
const errorOf = (x: TensorLike, rebuilt: TensorLike): number => item(mean(square(sub(asTensor(x), asTensor(rebuilt)))))

/** The minibatch size: the one asked for, else `min(100, n)`; all the training rows for L-BFGS. */
const batchOf = (h: AutoencoderHyper, data: LearnData): number => {
  const n = asTensor(data.x).shape[0] ?? 0
  const rows = n - heldOut(n, h.validationFraction)
  return h.solver === 'lbfgs' ? rows : Math.min(h.batchSize ?? 100, rows)
}

/** A query of an autoencoder: the code of each row and how far its reconstruction is from it. */
const queryOf =
  (model: Module, state: State, _data: LearnData, h: AutoencoderHyper): NetworkSteps<AutoencoderPredictChannels> =>
  (x, step, forward) => ({
    'query/code': step('query/code', () => halves(model, state, h).transform(x) as Tensor<'float64'>),
    'query/error': step('query/error', () => mean(square(sub(asTensor(x), forward())), 1) as Tensor<'float64'>),
  })

const withDefaults = (hyper: Partial<AutoencoderHyper>): AutoencoderHyper => ({
  ...AUTOENCODER_DEFAULTS,
  ...hyper,
  optimiser: completeOption(optimisers, hyper.optimiser ?? AUTOENCODER_DEFAULTS.optimiser),
})

/**
 * An autoencoder (and, with `noise` or `masking`, a denoising autoencoder) on the trainer base: an encoder to a code of
 * the width asked for and a mirrored decoder, trained on the mean squared error of rebuilding each row. `fit` takes the
 * rows of `x` (targets are ignored) and returns `transform` (the codes), `inverseTransform`, `predict` (the rebuilt
 * rows) and `score` (minus the mean squared error, so higher is better); `session` steps the training with the trainer
 * base's paths.
 *
 * @param hyper - Changes to {@link AUTOENCODER_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Autoencoder and denoising autoencoder on the trainer base.
 * @example
 * ```ts
 * import { autoencoder } from 'omai-engine/learn'
 * import { key } from 'omai-engine/random'
 * // Points on a line in the plane: one number is enough to hold each.
 * const x = [[-2, -4], [-1, -2], [0, 0], [1, 2], [2, 4]]
 * const model = autoencoder({ code: 1, hidden: [], solver: 'lbfgs' }).fit({ x }, { key: key(0) })
 * model.transform(x).shape // => [5, 1]
 * const score = model.score?.({ x }) ?? -1
 * score > -1e-6 // => true
 * ```
 */
export function autoencoder(hyper: Partial<AutoencoderHyper> = {}): AutoencoderEstimator {
  return observableTrainer<
    AutoencoderHyper,
    AutoencoderPath,
    AutoencoderVerbs,
    RegressorAnswers,
    AutoencoderFitChannels,
    AutoencoderPredictChannels
  >(
    {
      name: 'autoencoder',
      kind: 'transformer',
      defaults: AUTOENCODER_DEFAULTS,
      channels: { fit: AUTOENCODER_FIT, predict: AUTOENCODER_PREDICT },
      update: (h, changes) => withDefaults({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          code: int(1, 256, { default: h.code, label: 'code width' }),
          activation: choice(['relu', 'tanh', 'logistic', 'identity'], { default: h.activation, label: 'activation' }),
          noise: real(0, 10, { default: h.noise, label: 'input noise' }),
          masking: real(0, 0.95, { default: h.masking, label: 'inputs zeroed' }),
          solver: choice(['gradient', 'lbfgs'], { default: h.solver, label: 'solver' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      model: (data, h, key) => network(widthOf(data), h, key),
      // The rows alone: the trainer takes a row as its own target when there is none, the labels of a dataset left out.
      source: (data) => ({ x: data.x }),
      objective: () => (p, t) => mse(p, t),
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h, data) => {
        const phases: readonly FitPhase[] | undefined =
          h.solver === 'lbfgs' ? [{ name: 'lbfgs', lbfgs: { gradTol: h.tol }, steps: h.epochs }] : undefined
        return {
          learningRate: h.learningRate,
          epochs: h.epochs,
          batchSize: batchOf(h, data),
          ...(phases === undefined ? {} : { phases }),
          ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
          ...(h.steps === undefined || h.solver === 'lbfgs' ? {} : { steps: h.steps }),
          ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
          ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
        }
      },
      verbs: (model, state, _data, h) => {
        const { transform, inverseTransform } = halves(model, state, h)
        return {
          transform,
          inverseTransform,
          score: (d: LearnData) => -errorOf(d.x, inverseTransform(transform(d.x))),
          featureNamesOut: () => Array.from({ length: h.code }, (_, i) => `code${i}`),
        }
      },
      contract: (data, h): Contract<TrainState, AutoencoderPath> => {
        const model = network(widthOf(data), h, makeKey(0))
        // Rows spread over the data: enough to follow a training at a cost that does not grow with the data.
        const shown = referenceRows(asTensor(data.x) as Value, 256)
        return {
          ...described(model),
          'ae/error': derived<TrainState>({
            description: 'mean squared reconstruction error of up to 256 rows, inputs untouched',
            compute: (s) => {
              const { transform, inverseTransform } = halves(model, s, h)
              return errorOf(shown, inverseTransform(transform(shown)))
            },
          }),
          'ae/code': derived<TrainState>({
            description: 'the codes of the same rows',
            compute: (s) => halves(model, s, h).transform(shown),
          }),
        }
      },
      query: queryOf,
    },
    withDefaults(hyper),
  )
}
