/**
 * The autoencoder as an anomaly detector: a network is trained to rebuild the rows through a narrow code, and a row it
 * rebuilds badly is unlike the rows it saw. `reconstructionDetector` puts any of the library's autoencoders (plain,
 * denoising, variational, vector-quantised) behind the detector verbs, with its training stepped and watched as it is on
 * its own; `autoencoderDetector` is the plain one with its knobs. The score of a row is its mean squared reconstruction
 * error, and each feature's share of it says what broke.
 */

import type { Json } from '../base/index.ts'
import { type LearnData, matrixView } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import {
  AUTOENCODER_DEFAULTS,
  AUTOENCODER_FIT,
  type AutoencoderFitChannels,
  type AutoencoderHyper,
  autoencoder,
} from '../networks/autoencoder.ts'
import { VAE_FIT, VQ_VAE_FIT } from '../networks/vae.ts'
import type { TrainState } from '../nn/index.ts'
import { TRAINER_FIT, type TrainerFitChannels, type TrainerParams } from '../nn/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { asTensor, div, fromStorage, square, sub, sum, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { type ChannelTable, type Config, type Method, type Steps, stateToJson } from '../trace/index.ts'
import { fittedDetector, fromMethod } from './_fitted-detector.ts'
import { RECONSTRUCTION_PREDICT, type ReconstructionPredictChannels } from './channels.ts'
import { contaminationSpace, type FittedDetector } from './combine.ts'

/** An autoencoder of the library: fitted through its method, rebuilt from its parameters. */
export interface Reconstructor {
  readonly name: string
  method(data: LearnData): Method<TrainState, Config, string>
  revive(params: Json): {
    readonly transform: (x: TensorLike) => Tensor
    readonly inverseTransform: (z: TensorLike) => Tensor
  }
}

/** The fitted value of the autoencoder at a state of its training. */
const fitOf = (model: Reconstructor, data: LearnData) =>
  fromMethod<TrainState, TrainerParams>(model.method(data), (s) => ({
    params: stateToJson(s.params),
    buffers: stateToJson(s.buffers),
    d: asTensor(data.x).shape[1] ?? 1,
    classes: null,
    outputs: null,
  }))

/** The reconstruction of rows and what it misses, as steps. */
function reconstructionScore(model: Reconstructor, params: TrainerParams) {
  const rebuilt = model.revive(params)
  return (x: TensorLike, step: Steps) => {
    const rows = step('rows', () => {
      const view = matrixView(x, model.name, { nFeatures: params.d })
      return fromStorage(view.data, [view.n, view.d], 'float64')
    })
    const code = step('code', () => rebuilt.transform(rows()) as Tensor<'float64'>)
    const back = step('rebuild', () => rebuilt.inverseTransform(code()) as Tensor<'float64'>)
    const parts = step('parts', () => div(square(sub(rows(), back())), params.d) as Tensor<'float64'>)
    const scores = step('score', () => toFlat(sum(parts(), 1)) as readonly number[])
    return {
      scores,
      channels: { 'query/code': code, 'query/reconstruction': back, 'query/contributions': parts },
    }
  }
}

/** The fit channels of an autoencoder by its name (the trainer's for one the table does not know). */
const FIT_CHANNELS: Readonly<Record<string, ChannelTable<TrainerFitChannels>>> = {
  autoencoder: AUTOENCODER_FIT,
  variationalAutoencoder: VAE_FIT,
  vectorQuantisedAutoencoder: VQ_VAE_FIT,
}

/** The hyperparameters of {@link reconstructionDetector}. */
export interface ReconstructionDetectorHyper {
  /** The fraction of training rows flagged, which sets the threshold (default 0.1). */
  readonly contamination: number
}

/** The type of {@link reconstructionDetector}. */
export type ReconstructionDetector = FittedDetector<
  ReconstructionDetectorHyper,
  TrainState,
  TrainerParams,
  null,
  object,
  TrainerFitChannels,
  ReconstructionPredictChannels
>

/**
 * Any autoencoder of the library as an anomaly detector: `autoencoder` (denoising with `noise` or `masking`),
 * `variationalAutoencoder` or `vectorQuantisedAutoencoder`. The fit is the autoencoder's own training, so `session`
 * steps it, its channels (`train/loss`, `ae/error`, `vae/kl`, ...) are there to switch on, and `detector/scores`
 * follows the score of every training row as it trains. A row's score is its mean squared reconstruction error.
 *
 * @param model - The autoencoder, unfitted.
 * @param hyper - `contamination`.
 * @returns The estimator, of kind `outlier`.
 * @index function Turn any autoencoder into an anomaly detector.
 * @example
 * ```ts
 * import { reconstructionDetector } from 'omai-engine/anomaly'
 * import { variationalAutoencoder } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * const x = [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]]
 * const model = variationalAutoencoder({ latent: 1, hidden: [4], epochs: 3 })
 * reconstructionDetector(model).fit({ x }, { key: key(0) }).anomalyScores(x).shape // => [6]
 * ```
 */
export function reconstructionDetector(
  model: Reconstructor,
  hyper: Partial<ReconstructionDetectorHyper> = {},
): ReconstructionDetector {
  const full: ReconstructionDetectorHyper = { contamination: hyper.contamination ?? 0.1 }
  return fittedDetector<
    ReconstructionDetectorHyper,
    TrainState,
    TrainerParams,
    null,
    object,
    TrainerFitChannels,
    ReconstructionPredictChannels
  >(
    {
      name: 'reconstruction-detector',
      defaults: full,
      hyperSpace: (h) => dict({ contamination: contaminationSpace(h.contamination) }),
      channels: { fit: FIT_CHANNELS[model.name] ?? TRAINER_FIT, predict: RECONSTRUCTION_PREDICT },
      fit: (data) => fitOf(model, data),
      features: (data) => asTensor(data.x).shape[1] ?? 1,
      calibrate: () => null,
      score: (params) => reconstructionScore(model, params),
    },
    full,
  )
}

/** The hyperparameters of {@link autoencoderDetector}: the autoencoder's, and the contamination. */
export interface AutoencoderDetectorHyper extends AutoencoderHyper {
  /** The fraction of training rows flagged, which sets the threshold (default 0.1). */
  readonly contamination: number
}

/** The type of {@link autoencoderDetector}. */
export type AutoencoderDetector = FittedDetector<
  AutoencoderDetectorHyper,
  TrainState,
  TrainerParams,
  null,
  object,
  AutoencoderFitChannels,
  ReconstructionPredictChannels
>

/**
 * The autoencoder anomaly detector: an `autoencoder` trained on the rows, a row's score its mean squared
 * reconstruction error. A code narrower than the data forces the network to keep what the rows share; a row off that
 * structure is rebuilt badly. With `hidden: []` it is the linear autoencoder, whose score converges to the squared
 * residual of {@link pcaDetector} over the number of features.
 *
 * Features are used as given, so bring them to a common scale first.
 *
 * @param hyper - The knobs of `autoencoder` (`code`, `hidden`, `noise`, `epochs`, ...) and `contamination`.
 * @returns The estimator, of kind `outlier`.
 * @index estimator Autoencoder anomaly detector: reconstruction error as the score.
 * @example
 * ```ts
 * import { autoencoderDetector } from 'omai-engine/anomaly'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * // Points on the line y = 2x, which one number holds; (1, -2) does not lie on it.
 * const x = [[-2, -4], [-1, -2], [0, 0], [1, 2], [2, 4], [-1.5, -3], [0.5, 1], [1.5, 3]]
 * const detector = autoencoderDetector({ code: 1, hidden: [], solver: 'lbfgs' }).fit({ x }, { key: key(0) })
 * toFlat(detector.predict([[1, 2], [1, -2]])) // => [1, -1]
 * ```
 */
export function autoencoderDetector(hyper: Partial<AutoencoderDetectorHyper> = {}): AutoencoderDetector {
  checkOptions('autoencoder-detector', hyper, {
    contamination: 'number',
    code: 'number',
    hidden: 'any',
    activation: ['relu', 'tanh', 'logistic', 'identity'],
    noise: 'number',
    masking: 'number',
    solver: ['gradient', 'lbfgs'],
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    tol: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  const full: AutoencoderDetectorHyper = { ...AUTOENCODER_DEFAULTS, contamination: 0.1, ...hyper }
  const inner = (h: AutoencoderDetectorHyper) => {
    const { contamination: _, ...rest } = h
    return autoencoder(rest)
  }
  return fittedDetector<
    AutoencoderDetectorHyper,
    TrainState,
    TrainerParams,
    null,
    object,
    AutoencoderFitChannels,
    ReconstructionPredictChannels
  >(
    {
      name: 'autoencoder-detector',
      defaults: full,
      hyperSpace: (h) =>
        dict({
          code: int(1, 256, { default: h.code, label: 'code width' }),
          activation: choice(['relu', 'tanh', 'logistic', 'identity'], { default: h.activation, label: 'activation' }),
          noise: real(0, 10, { default: h.noise, label: 'input noise' }),
          solver: choice(['gradient', 'lbfgs'], { default: h.solver, label: 'solver' }),
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
          contamination: contaminationSpace(h.contamination),
        }),
      channels: { fit: AUTOENCODER_FIT, predict: RECONSTRUCTION_PREDICT },
      fit: (data, h) => fitOf(inner(h), data),
      features: (data) => asTensor(data.x).shape[1] ?? 1,
      calibrate: () => null,
      score: (params, _calibration, h) => reconstructionScore(inner(h), params),
    },
    full,
  )
}
