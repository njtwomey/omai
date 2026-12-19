/**
 * What the autoencoders (`autoencoder.ts`, `vae.ts`, `conditional-vae.ts`) say alike: the settings of their training,
 * the encoder and decoder as one `Sequential` with a layer between them, the draw of a Gaussian posterior, and the
 * reconstruction error of rows.
 */

import { OmaiError } from '../base/index.ts'
import { normal as gaussian } from '../dists/index.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { gaussianKl, gaussianLogLikelihood, negativeElbo } from '../losses/index.ts'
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
import { heldOutRows } from '../nn/trainer/rows.ts'
import type { TrainerSettings } from '../nn/trainer/trainer.ts'
import { foldIn, type Key } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  asTensor,
  concat,
  exp,
  item,
  mean,
  mul,
  sliceAxis,
  square,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
} from '../tensor/index.ts'

/** The mean squared reconstruction error of the rows of `x`, over every entry. */
export const errorOf = (x: TensorLike, rebuilt: TensorLike): number =>
  item(mean(square(sub(asTensor(x), asTensor(rebuilt)))))

/** The mean squared reconstruction error of each row `[m]`: large for a row unlike those fitted. */
export const rowErrors = (x: TensorLike, rebuilt: TensorLike): Tensor<'float64'> =>
  mean(square(sub(asTensor(x), asTensor(rebuilt))), 1) as Tensor<'float64'>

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

export const TRAINING: AutoencodingTraining = {
  hidden: [64],
  activation: 'relu',
  optimiser: { kind: 'adam' },
  learningRate: 0.003,
  epochs: 100,
}

export const activations: Readonly<Record<'relu' | 'tanh' | 'logistic', new () => Module>> = {
  relu: ReLU,
  tanh: Tanh,
  logistic: Sigmoid,
}

export const widthOf = (data: LearnData): number => asTensor(data.x).shape[1] ?? 1

export const positive = (v: number, name: string, who: string): number => {
  if (!(Number.isInteger(v) && v >= 1)) throw new OmaiError('value', `${who}: ${name} must be a positive whole number`)
  return v
}

/**
 * The encoder to `out` numbers a row (it reads `encoderInput` numbers, the row's `d` by default) and the decoder back
 * from `code` numbers to the row.
 */
export function mirrored(
  d: number,
  h: AutoencodingTraining,
  code: number,
  out: number,
  key: Key,
  encoderInput: number = d,
): [Sequential, Sequential] {
  const Activation = activations[h.activation]
  const activation = (): Module => new Activation()
  return [
    mlp([encoderInput, ...h.hidden, out], { activation, key: foldIn(key, 0) }),
    mlp([code, ...[...h.hidden].reverse(), d], { activation, key: foldIn(key, 1) }),
  ]
}

export type State = Pick<TrainState, 'params' | 'buffers'>

/** The KL in nats above which a latent unit counts as carrying something. */
export const ACTIVE = 0.01

/** The means and the log variances (`latent` each) that an encoder's output `stats` holds for each row. */
export function posteriorFrom(stats: Value, latent: number): { mean: Tensor; logVariance: Tensor } {
  return {
    mean: sliceAxis(stats, 1, 0, latent) as Tensor,
    logVariance: sliceAxis(stats, 1, latent, 2 * latent) as Tensor,
  }
}

/** The posterior of each row of a network that has an encoder, its means and log variances over the units. */
export function posteriorOf(
  model: Narrowed & { readonly latent: number },
  state: State,
  x: TensorLike,
): { mean: Tensor; logVariance: Tensor } {
  return posteriorFrom(model.run(state.params, asTensor(x), 0, model.middle), model.latent)
}

/** The rows that what the decoder is given (`z`, with whatever goes beside it) decodes to. */
export const decoded = (model: Narrowed, state: State, z: TensorLike): Tensor =>
  model.run(state.params, asTensor(z), model.middle + 1, model.layers.length) as Tensor

/**
 * The negative evidence lower bound of a network whose output is the rebuilt row (`d` numbers) followed by the posterior's
 * means and log variances (`latent` each): the squared error over `2 outputNoise^2` plus `beta` times the KL from a standard
 * normal.
 */
export const elbo =
  (d: number, h: { readonly latent: number; readonly beta: number; readonly outputNoise: number }) =>
  (p: Value, t: Value): Value => {
    const logVariance = 2 * Math.log(h.outputNoise)
    return negativeElbo(
      gaussianLogLikelihood(sliceAxis(p, 1, 0, d), t, { logVariance }),
      gaussianKl(sliceAxis(p, 1, d, d + h.latent), sliceAxis(p, 1, d + h.latent, d + 2 * h.latent), {
        reduction: 'none',
      }),
      { beta: h.beta },
    )
  }

/**
 * The encoder's layers, a middle layer and the decoder's layers as one `Sequential`, so that each is a layer on the
 * tape. The output of a row is its reconstruction followed by what the objective needs of the middle.
 */
export abstract class Narrowed extends Sequential {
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

export const settingsOf = (h: AutoencodingTraining, data: LearnData): TrainerSettings => {
  const n = asTensor(data.x).shape[0] ?? 0
  return {
    learningRate: h.learningRate,
    epochs: h.epochs,
    batchSize: Math.min(h.batchSize ?? 100, n - heldOutRows(n, h.validationFraction)),
    ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
    ...(h.steps === undefined ? {} : { steps: h.steps }),
    ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
    ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
  }
}

/** `eval/rmse` of the rebuilt rows, the output of a network being wider than the rows. */
export const metrics = (): Readonly<Record<string, (prediction: Value, target: Value) => number>> => ({
  rmse: (p: Value, t: Value): number => Math.sqrt(errorOf(t, sliceAxis(p, 1, 0, t.shape[1] ?? 1))),
})

/** A draw of the Gaussian that the encoder's output describes (means, then log variances) in training, else its mean. */
export class Posterior extends Module {
  readonly kind: string = 'Posterior'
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
