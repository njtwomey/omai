/**
 * Autoencoders whose code can be sampled or counted, on the trainer base: the variational autoencoder (Kingma and
 * Welling 2014, with the `beta` of Higgins et al. 2017) and the vector-quantised one (van den Oord et al. 2017). Each
 * has a way to go wrong that is worth watching. A large `beta` presses the posterior of a unit onto the prior and the
 * unit carries nothing (posterior collapse): `vae/klPerUnit` and `vae/activeUnits` show it. A codebook can end with a few
 * codes in use and the rest dead (codebook collapse): `vq/usage` and `vq/perplexity` show it. Both score how unlike the
 * fitted rows a query is by the error of rebuilding it (`anomalyScore`). Features are used as given, so bring them to a
 * common scale first.
 */

import { OmaiError } from '../base/index.ts'
import { normal as gaussian } from '../dists/index.ts'
import { gaussianKl, gaussianLogLikelihood, negativeElbo, vectorQuantise } from '../losses/index.ts'
import {
  type ApplyContext,
  Module,
  mlp,
  type Params,
  ReLU,
  Sequential,
  Sigmoid,
  Tanh,
  type TrainState,
} from '../nn/index.ts'
import { optimisers } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey, normal, permutation, uniform } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  asTensor,
  broadcastTo,
  concat,
  exp,
  greater,
  item,
  mean,
  mul,
  reshape,
  sliceAxis,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  type Value,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  type Contract,
  derived,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  tensor as tensorPath,
  valueTypes,
} from '../trace/index.ts'
import { errorOf, rowErrors } from './_autoencoding.ts'
import { described } from './_trainer-paths.ts'
import { heldOut } from './bases/_trainer.ts'
import type { RegressorAnswers } from './bases/observable.ts'
import {
  type ObservableTrainerEstimator,
  observableTrainer,
  REGRESSOR_TRAINER_FIT,
  type RegressorTrainerFitChannels,
} from './bases/observable-trainer.ts'
import type { LearnData } from './estimator.ts'
import { referenceRows } from './kan.ts'

/** The settings of the training the two share. */
export interface AutoencodingTraining {
  /** The hidden widths of the encoder, mirrored in the decoder (default `[64]`). */
  readonly hidden: readonly number[]
  /** The activation of the hidden layers: `relu` (default), `tanh` or `logistic`. */
  readonly activation: 'relu' | 'tanh' | 'logistic'
  /** The `optimisers` option (default Adam). */
  readonly optimiser: SpaceValue
  /** The learning rate (default 0.003). */
  readonly learningRate: number
  /** A `schedules` option shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  /** Passes over the rows (default 100). */
  readonly epochs: number
  /** Minibatches in all, instead of epochs. */
  readonly steps?: number
  /** The minibatch size (default `min(100, n)`). */
  readonly batchSize?: number
  /** Hold out this share of the rows to log `eval/loss` (default none). */
  readonly validationFraction?: number
  readonly clipNorm?: number
}

const TRAINING: AutoencodingTraining = {
  hidden: [64],
  activation: 'relu',
  optimiser: { kind: 'adam' },
  learningRate: 0.003,
  epochs: 100,
}

const activations = { relu: ReLU, tanh: Tanh, logistic: Sigmoid }

const widthOf = (data: LearnData): number => asTensor(data.x).shape[1] ?? 1

const positive = (v: number, name: string, who: string): number => {
  if (!(Number.isInteger(v) && v >= 1)) throw new OmaiError('value', `${who}: ${name} must be a positive whole number`)
  return v
}

/** The encoder to `out` numbers a row and the decoder back from `code` numbers. */
function mirrored(d: number, h: AutoencodingTraining, code: number, out: number, key: Key): [Sequential, Sequential] {
  const Activation = activations[h.activation]
  const activation = (): Module => new Activation()
  return [
    mlp([d, ...h.hidden, out], { activation, key: foldIn(key, 0) }),
    mlp([code, ...[...h.hidden].reverse(), d], { activation, key: foldIn(key, 1) }),
  ]
}

type State = Pick<TrainState, 'params' | 'buffers'>

/**
 * The encoder's layers, a middle layer and the decoder's layers as one `Sequential`, so that each is a layer on the
 * tape. The output of a row is its reconstruction followed by what the objective needs of the middle.
 */
abstract class Narrowed extends Sequential {
  /** The index of the middle layer. */
  readonly middle: number
  readonly d: number

  constructor(d: number, encoder: Sequential, middle: Module, decoder: Sequential) {
    super(...encoder.layers, middle, ...decoder.layers)
    this.middle = encoder.layers.length
    this.d = d
  }

  /** Layers `from` up to `to` applied to `x`; none of them (dense layers and activations) differs in training. */
  run(params: Params, x: Value, from: number, to: number): Value {
    return this.layers
      .slice(from, to)
      .reduce((h, layer, i) => layer.apply((params[String(from + i)] ?? {}) as Params, h, { train: false }), x)
  }

  /** What the decoder is given for the encoder's output, and what is appended to the rebuilt row. */
  protected abstract narrow(params: Params, encoded: Value, ctx: ApplyContext): { code: Value; extra: Value }

  override apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const encoded = this.run(params, x, 0, this.middle)
    const { code, extra } = this.narrow((params[String(this.middle)] ?? {}) as Params, encoded, ctx)
    return concat([this.run(params, code, this.middle + 1, this.layers.length), extra], 1)
  }
}

const settingsOf = (h: AutoencodingTraining, data: LearnData) => {
  const n = asTensor(data.x).shape[0] ?? 0
  return {
    learningRate: h.learningRate,
    epochs: h.epochs,
    batchSize: Math.min(h.batchSize ?? 100, n - heldOut(n, h.validationFraction)),
    ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
    ...(h.steps === undefined ? {} : { steps: h.steps }),
    ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
    ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
  }
}

/** `eval/rmse` of the rebuilt rows, the output of a network being wider than the rows. */
const metrics = () => ({
  rmse: (p: Value, t: Value): number => Math.sqrt(errorOf(t, sliceAxis(p, 1, 0, t.shape[1] ?? 1))),
})

// ----------------------------------------------------------------------------------------------------- variational

/** The hyperparameters of {@link variationalAutoencoder}. */
export interface VaeHyper extends AutoencodingTraining {
  /** The number of latent units (default 8). */
  readonly latent: number
  /** The weight of the KL term; 1 is the evidence lower bound, larger values press units onto the prior (default 1). */
  readonly beta: number
  /** The standard deviation of the Gaussian that the decoder's output is the mean of (default 0.25). */
  readonly outputNoise: number
}

/** The defaults of {@link variationalAutoencoder}. */
export const VAE_DEFAULTS: VaeHyper = { ...TRAINING, latent: 8, beta: 1, outputNoise: 0.25 }

/** The KL in nats above which a unit counts as carrying something. */
const ACTIVE = 0.01

/** A draw of the Gaussian that the encoder's output describes (means, then log variances) in training, else its mean. */
class Posterior extends Module {
  readonly kind = 'Posterior'
  readonly latent: number

  constructor(latent: number) {
    super()
    this.latent = latent
  }

  apply(_params: Params, stats: Value, ctx: ApplyContext = {}): Value {
    const at = sliceAxis(stats, 1, 0, this.latent)
    if (ctx.train === false || ctx.key === undefined) return at
    const logVariance = sliceAxis(stats, 1, this.latent, 2 * this.latent)
    return gaussian(at, exp(mul(logVariance, 0.5))).rsample(ctx.key)
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape.slice(0, -1), this.latent]
  }
}

/** Encoder, posterior and decoder. The posterior's means and log variances are appended to the rebuilt row. */
class VaeNetwork extends Narrowed {
  override readonly kind = 'VariationalAutoencoder'
  readonly latent: number

  constructor(d: number, latent: number, encoder: Sequential, decoder: Sequential) {
    super(d, encoder, new Posterior(latent), decoder)
    this.latent = latent
  }

  protected narrow(params: Params, stats: Value, ctx: ApplyContext): { code: Value; extra: Value } {
    return { code: (this.layers[this.middle] as Module).apply(params, stats, ctx) as Value, extra: stats }
  }

  override outputShape(inputShape: readonly number[]): number[] {
    return [inputShape[0] ?? 1, this.d + 2 * this.latent]
  }
}

function vaeNetwork(d: number, h: VaeHyper, key: Key): VaeNetwork {
  const who = 'variationalAutoencoder'
  const k = positive(h.latent, 'latent', who)
  if (!(h.beta >= 0 && h.outputNoise > 0)) throw new OmaiError('value', `${who}: beta must be >= 0 and outputNoise > 0`)
  return new VaeNetwork(d, k, ...mirrored(d, h, k, 2 * k, key))
}

/** The posterior of each row. */
function posteriorOf(model: VaeNetwork, state: State, x: TensorLike): { mean: Tensor; logVariance: Tensor } {
  const stats = model.run(state.params, asTensor(x), 0, model.middle)
  return {
    mean: sliceAxis(stats, 1, 0, model.latent) as Tensor,
    logVariance: sliceAxis(stats, 1, model.latent, 2 * model.latent) as Tensor,
  }
}

/** The rows that codes decode to. */
const decoded = (model: Narrowed, state: State, z: TensorLike): Tensor =>
  model.run(state.params, asTensor(z), model.middle + 1, model.layers.length) as Tensor

/** What a training of a variational autoencoder can report beside its training curves. */
export interface VaeFitChannels extends RegressorTrainerFitChannels {
  /** The mean squared error of rebuilding up to 256 of the rows from their posterior means. */
  readonly 'vae/reconstruction': RealSteps
  /** The KL of the posteriors of the same rows from the prior, summed over the units. */
  readonly 'vae/kl': RealSteps
  /** The same KL unit by unit `[units]`: a unit at zero has collapsed. */
  readonly 'vae/klPerUnit': TensorSteps<'float64'>
  /** How many units have a KL above 0.01 nats. */
  readonly 'vae/activeUnits': RealSteps
}

/** The fit channels of {@link variationalAutoencoder}. */
export const VAE_FIT: ChannelTable<VaeFitChannels> = {
  ...REGRESSOR_TRAINER_FIT,
  'vae/reconstruction': stepChannels.real('mean squared reconstruction error of up to 256 rows', 'lower'),
  'vae/kl': stepChannels.real('KL of their posteriors from the prior, in nats', 'lower'),
  'vae/klPerUnit': stepChannels.float64('the same KL of each latent unit', 'units'),
  'vae/activeUnits': stepChannels.real('latent units with a KL above 0.01 nats', 'higher'),
}

/** What lies behind the reconstruction of a query of a variational autoencoder. */
export interface VaePredictChannels {
  /** The posterior mean of each query `[queries, units]`, what `transform` returns. */
  readonly 'query/mean': Tensor<'float64'>
  /** The posterior log variance of each query `[queries, units]`. */
  readonly 'query/logVariance': Tensor<'float64'>
  /** The mean squared reconstruction error of each query `[queries]`, its anomaly score. */
  readonly 'query/error': Tensor<'float64'>
}

/** The predict channels of {@link variationalAutoencoder}. */
export const VAE_PREDICT: ChannelTable<VaePredictChannels> = {
  'query/mean': onceChannel('the posterior mean of each query', valueTypes.float64(['queries', 'units'])),
  'query/logVariance': onceChannel(
    'the posterior log variance of each query',
    valueTypes.float64(['queries', 'units']),
  ),
  'query/error': onceChannel('the mean squared reconstruction error of each query', valueTypes.float64(['queries'])),
}

/** The paths a variational autoencoder adds to the trainer base's. */
export type VaePath = 'vae/reconstruction' | 'vae/kl' | 'vae/klPerUnit' | 'vae/activeUnits'

/** What the two autoencoders do beside `predict`, which rebuilds rows. */
export interface GenerativeVerbs {
  /** Each row rebuilt from its code `[m, d]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** Minus the mean squared error of rebuilding the rows. */
  readonly score: (data: LearnData) => number
  /** The code of each row `[m, code]`. */
  readonly transform: (x: TensorLike) => Tensor
  /** The rows that codes `[m, code]` decode to `[m, d]`. */
  readonly inverseTransform: (z: TensorLike) => Tensor
  /** The mean squared error of rebuilding each row `[m]`: large for a row unlike those fitted. */
  readonly anomalyScore: (x: TensorLike) => Tensor<'float64'>
}

/** What a fitted variational autoencoder does beside `predict`. */
export interface VaeVerbs extends GenerativeVerbs {
  /** `n` new rows, decoded from draws of the prior. */
  readonly sample: (n: number, options?: { readonly key?: Key }) => Tensor
}

/** {@link variationalAutoencoder} with typed observables. */
export type VaeEstimator = ObservableTrainerEstimator<
  VaeHyper,
  VaePath,
  VaeVerbs,
  RegressorAnswers,
  VaeFitChannels,
  VaePredictChannels
>

/**
 * A variational autoencoder: the encoder gives each row a Gaussian over `latent` numbers, the decoder rebuilds the row
 * from a draw of it, and the two are trained on the negative evidence lower bound, the squared error over
 * `2 outputNoise^2` plus `beta` times the KL from a standard normal prior. `fit` takes the rows of `x` and returns
 * `transform` (the posterior means), `inverseTransform`, `predict` (rebuilt rows), `sample`, `anomalyScore` and
 * `score` (minus the mean squared error).
 *
 * @param hyper - Changes to {@link VAE_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Variational autoencoder (beta-VAE) on the trainer base.
 * @example
 * ```ts
 * import { variationalAutoencoder } from 'omai-engine/learn'
 * const x = [[0, 0], [0.5, 0.5], [1, 1], [0.2, 0.2], [0.8, 0.8], [0.4, 0.4]]
 * const model = variationalAutoencoder({ latent: 2, hidden: [8], epochs: 5 }).fit({ x })
 * model.transform(x).shape // => [6, 2]
 * model.sample(3).shape // => [3, 2]
 * ```
 */
export function variationalAutoencoder(hyper: Partial<VaeHyper> = {}): VaeEstimator {
  const complete = (h: Partial<VaeHyper>): VaeHyper => ({
    ...VAE_DEFAULTS,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? VAE_DEFAULTS.optimiser),
  })
  return observableTrainer<VaeHyper, VaePath, VaeVerbs, RegressorAnswers, VaeFitChannels, VaePredictChannels>(
    {
      name: 'variationalAutoencoder',
      kind: 'transformer',
      defaults: VAE_DEFAULTS,
      channels: { fit: VAE_FIT, predict: VAE_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          latent: int(1, 256, { default: h.latent, label: 'latent units' }),
          beta: real(0, 100, { default: h.beta, label: 'beta' }),
          outputNoise: real(0.01, 10, { log: true, default: h.outputNoise, label: 'output noise' }),
          activation: choice(['relu', 'tanh', 'logistic'], { default: h.activation, label: 'activation' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      model: (data, h, key) => vaeNetwork(widthOf(data), h, key),
      source: (data) => ({ x: data.x }),
      objective: (h, data) => {
        const d = widthOf(data)
        const logVariance = 2 * Math.log(h.outputNoise)
        return (p, t) => {
          const at = sliceAxis(p, 1, d, d + h.latent)
          const spread = sliceAxis(p, 1, d + h.latent, d + 2 * h.latent)
          return negativeElbo(
            gaussianLogLikelihood(sliceAxis(p, 1, 0, d), t, { logVariance }),
            gaussianKl(at, spread, { reduction: 'none' }),
            { beta: h.beta },
          )
        }
      },
      metrics,
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h, data) => settingsOf(h, data),
      verbs: (model, state, _data, h) => {
        const network = model as VaeNetwork
        const decode = (z: TensorLike): Tensor => decoded(network, state, z)
        const transform = (x: TensorLike): Tensor => posteriorOf(network, state, x).mean
        const predict = (x: TensorLike): Tensor => decode(transform(x))
        return {
          predict,
          transform,
          inverseTransform: decode,
          anomalyScore: (x: TensorLike) => rowErrors(x, predict(x)),
          sample: (n: number, options: { readonly key?: Key } = {}) =>
            decode(normal(options.key ?? makeKey(0), [n, h.latent])),
          score: (rows: LearnData) => -errorOf(rows.x, predict(rows.x)),
          featureNamesOut: () => Array.from({ length: h.latent }, (_, i) => `latent${i}`),
        }
      },
      contract: (data, h): Contract<TrainState, VaePath> => {
        const model = vaeNetwork(widthOf(data), h, makeKey(0))
        const shown = referenceRows(asTensor(data.x) as Value, 256)
        const perUnit = (s: State): Tensor => {
          const q = posteriorOf(model, s, shown)
          return gaussianKl(q.mean, q.logVariance, { perDimension: true }) as Tensor
        }
        return {
          ...described(model),
          'vae/reconstruction': derived<TrainState>({
            description: 'mean squared reconstruction error of up to 256 rows',
            compute: (s) => errorOf(shown, decoded(model, s, posteriorOf(model, s, shown).mean)),
          }),
          'vae/kl': derived<TrainState>({
            description: 'KL of their posteriors from the prior, in nats',
            compute: (s) => item(sum(perUnit(s))),
          }),
          'vae/klPerUnit': derived<TrainState>({ description: 'the same KL of each latent unit', compute: perUnit }),
          'vae/activeUnits': derived<TrainState>({
            description: 'latent units with a KL above 0.01 nats',
            compute: (s) => item(sum(greater(perUnit(s), ACTIVE))),
          }),
        }
      },
      query: (model, state) => (x, step) => {
        const network = model as VaeNetwork
        const q = step('posterior', () => posteriorOf(network, state, x))
        return {
          'query/mean': step('query/mean', () => q().mean as Tensor<'float64'>),
          'query/logVariance': step('query/logVariance', () => q().logVariance as Tensor<'float64'>),
          'query/error': step('query/error', () => rowErrors(x, decoded(network, state, q().mean))),
        }
      },
    },
    complete(hyper),
  )
}

// ------------------------------------------------------------------------------------------------- vector-quantised

/** The hyperparameters of {@link vectorQuantisedAutoencoder}. */
export interface VqVaeHyper extends AutoencodingTraining {
  /** The number of code vectors in the codebook (default 32). */
  readonly codes: number
  /** How many codes a row is written with (default 4). */
  readonly slots: number
  /** The width of a code vector (default 4). */
  readonly codeWidth: number
  /** The weight of the commitment loss, which keeps the encoder near its codes (default 0.25). */
  readonly commitment: number
  /**
   * Where the codes start: `data` (default), at what the untrained encoder makes of rows drawn at random; `uniform`,
   * uniformly in `[-1 / codes, 1 / codes]` as in the paper, where most codes are never anyone's nearest.
   */
  readonly start: 'data' | 'uniform'
}

/** The defaults of {@link vectorQuantisedAutoencoder}. */
export const VQ_VAE_DEFAULTS: VqVaeHyper = {
  ...TRAINING,
  codes: 32,
  slots: 4,
  codeWidth: 4,
  commitment: 0.25,
  start: 'data',
}

/** The codebook `[codes, width]`: each slot of a row is replaced by the nearest code. */
class Codebook extends Module {
  readonly kind = 'Codebook'
  readonly slots: number
  readonly width: number
  private readonly first: Tensor

  constructor(slots: number, codebook: Tensor) {
    super({ weight: codebook })
    this.slots = slots
    this.width = codebook.shape[1] ?? 1
    this.first = codebook
  }

  /** The quantiser's view of rows: every slot of every row as a latent of its own. */
  quantise(params: Params, encoded: Value, commitment = 0.25): ReturnType<typeof vectorQuantise> {
    return vectorQuantise(reshape(encoded, [-1, this.width]), params['weight'] as Value, { beta: commitment })
  }

  apply(params: Params, encoded: Value): Value {
    return reshape(this.quantise(params, encoded).quantised, [-1, this.slots * this.width])
  }

  override initParams(): Params {
    return { weight: this.first }
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }
}

/** Encoder, codebook and decoder. The quantiser's loss on the batch is appended to the rebuilt row. */
class VqNetwork extends Narrowed {
  override readonly kind = 'VectorQuantisedAutoencoder'
  readonly book: Codebook
  readonly commitment: number

  constructor(d: number, commitment: number, encoder: Sequential, book: Codebook, decoder: Sequential) {
    super(d, encoder, book, decoder)
    this.book = book
    this.commitment = commitment
  }

  protected narrow(params: Params, encoded: Value): { code: Value; extra: Value } {
    const n = encoded.shape[0] ?? 0
    const vq = this.book.quantise(params, encoded, this.commitment)
    return {
      code: reshape(vq.quantised, [n, this.book.slots * this.book.width]),
      extra: broadcastTo(reshape(vq.loss, [1, 1]), [n, 1]),
    }
  }

  override outputShape(inputShape: readonly number[]): number[] {
    return [inputShape[0] ?? 1, this.d + 1]
  }
}

function vqNetwork(data: LearnData, h: VqVaeHyper, key: Key): VqNetwork {
  const who = 'vectorQuantisedAutoencoder'
  const d = widthOf(data)
  const codes = positive(h.codes, 'codes', who)
  const code = positive(h.slots, 'slots', who) * positive(h.codeWidth, 'codeWidth', who)
  const [encoder, decoder] = mirrored(d, h, code, code, key)
  let codebook: Tensor
  if (h.start === 'uniform')
    codebook = uniform(foldIn(key, 2), [codes, h.codeWidth], { low: -1 / codes, high: 1 / codes })
  else {
    const x = asTensor(data.x)
    const rows = x.shape[0] ?? 0
    // The slots the untrained encoder makes of the rows, a draw of them as the codes.
    const drawn = take(x, permutation(foldIn(key, 2), rows), 0) as Value
    const made = reshape(encoder.apply(encoder.params, drawn), [-1, h.codeWidth]) as Tensor
    const m = made.shape[0] ?? 0
    const order = permutation(foldIn(key, 3), m)
    // Too few slots for the codes (a handful of rows, or the one-row stand-in of `revive`): the rest start uniformly.
    codebook =
      m >= codes
        ? (take(made, sliceAxis(order, 0, 0, codes), 0) as Tensor)
        : (concat(
            [made, uniform(foldIn(key, 2), [codes - m, h.codeWidth], { low: -1 / codes, high: 1 / codes })],
            0,
          ) as Tensor)
  }
  return new VqNetwork(d, h.commitment, encoder, new Codebook(h.slots, codebook), decoder)
}

/** What a training of a vector-quantised autoencoder can report beside its training curves. */
export interface VqVaeFitChannels extends RegressorTrainerFitChannels {
  /** The mean squared error of rebuilding up to 256 of the rows. */
  readonly 'vq/reconstruction': RealSteps
  /** The mean squared distance of their latents from the codes they are written with. */
  readonly 'vq/commitment': RealSteps
  /** The share of their slots that each code takes `[codes]`. */
  readonly 'vq/usage': TensorSteps<'float64'>
  /** The number of codes effectively in use, the exponential of the entropy of the usage. */
  readonly 'vq/perplexity': RealSteps
}

/** The fit channels of {@link vectorQuantisedAutoencoder}. */
export const VQ_VAE_FIT: ChannelTable<VqVaeFitChannels> = {
  ...REGRESSOR_TRAINER_FIT,
  'vq/reconstruction': stepChannels.real('mean squared reconstruction error of up to 256 rows', 'lower'),
  'vq/commitment': stepChannels.real('mean squared distance of latents from their codes', 'lower'),
  'vq/usage': stepChannels.float64('the share of the slots that each code takes', 'codes'),
  'vq/perplexity': stepChannels.real('codes effectively in use', 'higher'),
}

/** What lies behind the reconstruction of a query of a vector-quantised autoencoder. */
export interface VqVaePredictChannels {
  /** The codes each query is written with `[queries, slots]`. */
  readonly 'query/codes': Tensor<'int32'>
  /** The mean squared reconstruction error of each query `[queries]`, its anomaly score. */
  readonly 'query/error': Tensor<'float64'>
}

/** The predict channels of {@link vectorQuantisedAutoencoder}. */
export const VQ_VAE_PREDICT: ChannelTable<VqVaePredictChannels> = {
  'query/codes': onceChannel('the codes of each query', valueTypes.int32(['queries', 'slots'])),
  'query/error': onceChannel('the mean squared reconstruction error of each query', valueTypes.float64(['queries'])),
}

/** The paths a vector-quantised autoencoder adds to the trainer base's. */
export type VqVaePath = 'vq/reconstruction' | 'vq/commitment' | 'vq/usage' | 'vq/perplexity'

/** What a fitted vector-quantised autoencoder does beside `predict`. */
export interface VqVaeVerbs extends GenerativeVerbs {
  /** The codes each row is written with `[m, slots]`. */
  readonly codes: (x: TensorLike) => Tensor<'int32'>
}

/** {@link vectorQuantisedAutoencoder} with typed observables. */
export type VqVaeEstimator = ObservableTrainerEstimator<
  VqVaeHyper,
  VqVaePath,
  VqVaeVerbs,
  RegressorAnswers,
  VqVaeFitChannels,
  VqVaePredictChannels
>

/** The quantiser's result for rows. */
const quantised = (model: VqNetwork, state: State, x: TensorLike): ReturnType<typeof vectorQuantise> =>
  model.book.quantise(
    (state.params[String(model.middle)] ?? {}) as Params,
    model.run(state.params, asTensor(x), 0, model.middle),
    model.commitment,
  )

/**
 * A vector-quantised autoencoder: the encoder gives each row `slots` latent vectors, each is replaced by the nearest of
 * `codes` code vectors, and the decoder rebuilds the row from those, so a row is kept as `slots` whole numbers. It is
 * trained on the squared reconstruction error plus the quantiser's codebook and commitment losses, with the decoder's
 * gradient passed straight through the quantiser. `transform` gives the chosen code vectors side by side, `codes` their
 * numbers.
 *
 * @param hyper - Changes to {@link VQ_VAE_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Vector-quantised autoencoder (VQ-VAE) on the trainer base.
 * @example
 * ```ts
 * import { vectorQuantisedAutoencoder } from 'omai-engine/learn'
 * const x = [[0, 0], [0.5, 0.5], [1, 1], [0.2, 0.2], [0.8, 0.8], [0.4, 0.4]]
 * const model = vectorQuantisedAutoencoder({ codes: 4, slots: 2, codeWidth: 2, hidden: [8], epochs: 5 }).fit({ x })
 * model.codes(x).shape // => [6, 2]
 * ```
 */
export function vectorQuantisedAutoencoder(hyper: Partial<VqVaeHyper> = {}): VqVaeEstimator {
  const complete = (h: Partial<VqVaeHyper>): VqVaeHyper => ({
    ...VQ_VAE_DEFAULTS,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? VQ_VAE_DEFAULTS.optimiser),
  })
  return observableTrainer<VqVaeHyper, VqVaePath, VqVaeVerbs, RegressorAnswers, VqVaeFitChannels, VqVaePredictChannels>(
    {
      name: 'vectorQuantisedAutoencoder',
      kind: 'transformer',
      defaults: VQ_VAE_DEFAULTS,
      channels: { fit: VQ_VAE_FIT, predict: VQ_VAE_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          codes: int(1, 1024, { default: h.codes, label: 'codes' }),
          slots: int(1, 64, { default: h.slots, label: 'codes per row' }),
          codeWidth: int(1, 64, { default: h.codeWidth, label: 'code width' }),
          commitment: real(0, 10, { default: h.commitment, label: 'commitment' }),
          start: choice(['data', 'uniform'], { default: h.start, label: 'codes start' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      model: (data, h, key) => vqNetwork(data, h, key),
      source: (data) => ({ x: data.x }),
      objective: (_h, data) => {
        const d = widthOf(data)
        // The quantiser's loss rides in the last column of the output, the same for every row.
        return (p, t) => add(mean(square(sub(sliceAxis(p, 1, 0, d), t))), mean(sliceAxis(p, 1, d, d + 1)))
      },
      metrics,
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h, data) => settingsOf(h, data),
      verbs: (model, state, _data, h) => {
        const network = model as VqNetwork
        const decode = (z: TensorLike): Tensor => decoded(network, state, z)
        const codes = (x: TensorLike): Tensor<'int32'> =>
          reshape(quantised(network, state, x).indices, [-1, h.slots]) as Tensor<'int32'>
        const transform = (x: TensorLike): Tensor =>
          reshape(quantised(network, state, x).quantised, [-1, h.slots * h.codeWidth]) as Tensor
        const predict = (x: TensorLike): Tensor => decode(transform(x))
        return {
          predict,
          transform,
          inverseTransform: decode,
          codes,
          anomalyScore: (x: TensorLike) => rowErrors(x, predict(x)),
          score: (rows: LearnData) => -errorOf(rows.x, predict(rows.x)),
          featureNamesOut: () => Array.from({ length: h.slots * h.codeWidth }, (_, i) => `code${i}`),
        }
      },
      contract: (data, h): Contract<TrainState, VqVaePath> => {
        const model = vqNetwork(data, h, makeKey(0))
        const shown = referenceRows(asTensor(data.x) as Value, 256)
        return {
          ...described(model),
          [`layer/${model.middle}/weights`]: tensorPath({
            role: 'param',
            shape: ['codes', 'width'],
            description: 'the codebook (summarised unless asked in full)',
          }),
          'vq/reconstruction': derived<TrainState>({
            description: 'mean squared reconstruction error of up to 256 rows',
            compute: (s) =>
              errorOf(
                shown,
                decoded(model, s, reshape(quantised(model, s, shown).quantised, [-1, h.slots * h.codeWidth])),
              ),
          }),
          'vq/commitment': derived<TrainState>({
            description: 'mean squared distance of latents from their codes',
            compute: (s) => item(quantised(model, s, shown).commitmentLoss as Tensor),
          }),
          'vq/usage': derived<TrainState>({
            description: 'the share of the slots that each code takes',
            compute: (s) => quantised(model, s, shown).usage as Tensor,
          }),
          'vq/perplexity': derived<TrainState>({
            description: 'codes effectively in use',
            compute: (s) => item(quantised(model, s, shown).perplexity as Tensor),
          }),
        }
      },
      query: (model, state, _data, h) => (x, step) => {
        const network = model as VqNetwork
        const vq = step('quantise', () => quantised(network, state, x))
        return {
          'query/codes': step('query/codes', () => reshape(vq().indices, [-1, h.slots]) as Tensor<'int32'>),
          'query/error': step('query/error', () =>
            rowErrors(x, decoded(network, state, reshape(vq().quantised, [-1, h.slots * h.codeWidth]))),
          ),
        }
      },
    },
    complete(hyper),
  )
}
