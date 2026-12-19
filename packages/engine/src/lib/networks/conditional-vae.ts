/**
 * The conditional variational autoencoder (Sohn, Lee and Yan 2015): a variational autoencoder whose encoder and
 * decoder are both told a condition, the class of a row or a few numbers about it. The code then only has to hold what
 * the condition does not say, so a draw of the prior decoded under a condition is a new row that follows it. A model
 * that ignores its condition is the failure to watch for, `cvae/conditionEffect` (how far the rebuilt rows move when
 * they are rebuilt under another row's condition) and `cvae/classAccuracy` (how often a classifier of the real rows
 * puts a sample in the class it was asked for) show it. It is built on the same network and objective as
 * `variationalAutoencoder`; the condition is appended to the row on the way in and to the code on the way to the decoder.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { RegressorAnswers, TransformerAnswers } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { referenceRows } from '../learn/kan.ts'
import { nearestCentroid } from '../learn/neighbours.ts'
import { gaussianKl } from '../losses/index.ts'
import { type ApplyContext, Module, type Params, Sequential, type TrainState } from '../nn/index.ts'
import {
  type ObservableTrainerEstimator,
  observableTrainer,
  REGRESSOR_TRAINER_FIT,
  type RegressorTrainerFitChannels,
} from '../nn/trainer/observable-trainer.ts'
import { optimisers } from '../optim/index.ts'
import { type Key, key as makeKey, normal } from '../random/index.ts'
import { choice, completeOption, dict, int, real } from '../space/index.ts'
import {
  arange,
  asTensor,
  cast,
  concat,
  div,
  equal,
  floor,
  greater,
  item,
  max,
  mean,
  min,
  mod,
  oneHot,
  primalOf,
  repeat,
  reshape,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  type Contract,
  derived,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import {
  ACTIVE,
  decoded,
  elbo,
  errorOf,
  metrics,
  mirrored,
  Narrowed,
  Posterior,
  positive,
  posteriorOf,
  rowErrors,
  type State,
  settingsOf,
  widthOf,
} from './_autoencoding.ts'
import { described } from './_trainer-paths.ts'
import { VAE_DEFAULTS, type VaeHyper } from './vae.ts'

const WHO = 'conditionalVariationalAutoencoder'

const tensorOf = (x: TensorLike): Tensor => asTensor(x) as Tensor

/** The hyperparameters of {@link conditionalVariationalAutoencoder}: those of the variational autoencoder, and one more. */
export interface CvaeHyper extends VaeHyper {
  /** The draws of the prior per condition that `cvae/classAccuracy` decodes and classifies (default 16). */
  readonly probeDraws: number
}

/** The defaults of {@link conditionalVariationalAutoencoder}. */
export const CVAE_DEFAULTS: CvaeHyper = { ...VAE_DEFAULTS, probeDraws: 16 }

/** A condition for new rows: one class label for all of them, a label for each row, or a matrix of values `[rows, width]`. */
export type ConditionInput = number | TensorLike

/** The most distinct conditions the classifier probe is made for; beyond them a condition is a continuous value. */
const MOST_GROUPS = 64

// ------------------------------------------------------------------------------------------------------ conditions

/** The width of the condition of fitted rows: the largest label plus one for labels, the columns for a matrix. */
function widthOfCondition(y: TensorLike | undefined): number {
  if (y === undefined)
    throw new OmaiError('value', `${WHO}: fit needs y, the condition of each row (labels, or a matrix of values)`)
  const t = tensorOf(y)
  if (t.shape.length === 2) return t.shape[1] ?? 1
  if (t.shape.length !== 1) throw new OmaiError('shape', `${WHO}: y is labels [rows] or values [rows, width]`)
  checkLabels(t)
  return Math.round(item(max(t))) + 1
}

/** Labels are whole numbers from 0, since the condition of a label is its one-hot row. */
function checkLabels(t: Tensor, width?: number): void {
  const low = item(min(t))
  const high = item(max(t))
  if (!(low >= 0 && Number.isInteger(low) && Number.isInteger(high) && item(sum(sub(t, floor(t)))) === 0))
    throw new OmaiError(
      'value',
      `${WHO}: class labels must be whole numbers from 0 (use a matrix for other conditions)`,
    )
  if (width !== undefined && high >= width)
    throw new OmaiError('value', `${WHO}: label ${high} is outside the ${width} conditions it was fitted with`)
}

/**
 * The condition as numbers `[rows, width]`: a label (a number, or a vector with one per row) as its one-hot row, a
 * matrix as it is, a matrix of one row repeated for `rows` rows.
 */
function conditionRows(condition: ConditionInput, width: number, rows?: number): Tensor {
  const t = typeof condition === 'number' ? tensor([condition]) : tensorOf(condition)
  const n = rows ?? t.shape[0] ?? 1
  let out: Tensor
  if (t.shape.length === 2) {
    if (t.shape[1] !== width)
      throw new OmaiError('shape', `${WHO}: a condition has ${width} columns, got [${t.shape.join(', ')}]`)
    out = t
  } else if (t.shape.length === 1) {
    checkLabels(t, width)
    out = oneHot(t, width) as Tensor
  } else throw new OmaiError('shape', `${WHO}: a condition is a label, labels [rows] or values [rows, width]`)
  const m = out.shape[0] ?? 1
  if (m === n) return out
  if (m === 1) return take(out, cast(zeros([n]), 'int32'), 0) as Tensor
  throw new OmaiError('shape', `${WHO}: ${m} conditions for ${n} rows`)
}

/** The rows with their condition appended: what the network reads. */
const joinedRows = (x: TensorLike, condition: ConditionInput, width: number): Tensor => {
  const rows = tensorOf(x)
  return concat([rows, conditionRows(condition, width, rows.shape[0] ?? 1)], 1) as Tensor
}

/** The distinct conditions of fitted rows (rows of a matrix), and the index of each row's among them. */
function groupsOf(conditions: Tensor): { readonly rows: Tensor; readonly index: Tensor<'int32'> } | undefined {
  const [n, k] = [conditions.shape[0] ?? 0, conditions.shape[1] ?? 1]
  const flat = toFlat(conditions)
  const seen = new Map<string, number>()
  const firsts: number[] = []
  // The number of the group each row's condition falls in, in the order the groups first appear.
  const index = toFlat(arange(n)).map((r) => {
    const key = flat.slice(r * k, (r + 1) * k).join(',')
    let g = seen.get(key)
    if (g === undefined) {
      g = seen.size
      seen.set(key, g)
      firsts.push(r)
    }
    return g
  })
  if (seen.size > MOST_GROUPS) return undefined
  return {
    rows: take(conditions, tensor(firsts, { dtype: 'int32' }), 0) as Tensor,
    index: tensor(index, { dtype: 'int32' }) as Tensor<'int32'>,
  }
}

// ---------------------------------------------------------------------------------------------------------- network

/**
 * A layer of the encoder that hands the condition on. The first reads the row and its condition; each of the others
 * reads what the one before made (the columns before the condition) and appends the condition to what it makes, so that
 * the encoder's output is its means and log variances followed by the condition, and the layers still follow one
 * another as a chain. The parameters are the wrapped layer's own.
 */
class Carrying extends Module {
  readonly kind = 'Carrying'
  readonly inner: Module
  readonly width: number
  readonly first: boolean

  constructor(inner: Module, width: number, first: boolean) {
    super(inner.params, inner.buffers)
    this.inner = inner
    this.width = width
    this.first = first
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const columns = x.shape[1] ?? this.width
    const read = this.first ? x : sliceAxis(x, 1, 0, columns - this.width)
    return concat([this.inner.apply(params, read, ctx), sliceAxis(x, 1, columns - this.width, columns)], 1)
  }

  outputShape(inputShape: readonly number[]): number[] {
    const columns = inputShape[inputShape.length - 1] ?? this.width
    const made = this.inner.outputShape([...inputShape.slice(0, -1), this.first ? columns : columns - this.width])
    return [...made.slice(0, -1), (made[made.length - 1] ?? 0) + this.width]
  }

  override initParams(key: Key): Params {
    return this.inner.initParams(key)
  }

  override initBuffers(): Params {
    return this.inner.initBuffers()
  }

  override extraRepr(): string {
    return `condition=${this.width}`
  }
}

/** The draw of the posterior, from the encoder's output followed by the condition, followed on by the condition. */
class ConditionedPosterior extends Posterior {
  override readonly kind = 'ConditionedPosterior'
  readonly width: number

  constructor(latent: number, width: number) {
    super(latent)
    this.width = width
  }

  override apply(params: Params, stats: Value, ctx: ApplyContext = {}): Value {
    const columns = stats.shape[1] ?? this.width
    return concat([super.apply(params, stats, ctx), sliceAxis(stats, 1, columns - this.width, columns)], 1)
  }

  override outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape.slice(0, -1), this.latent + this.width]
  }
}

/**
 * The encoder that is told the condition, the draw of the posterior, and the decoder that is given the code and the
 * condition, as one chain of layers. The output of a row is its reconstruction followed by the posterior's means and
 * log variances.
 */
class CvaeNetwork extends Narrowed {
  override readonly kind = 'ConditionalVariationalAutoencoder'
  readonly latent: number
  /** The width of the condition the network was made for. */
  readonly width: number

  constructor(d: number, latent: number, width: number, encoder: Sequential, decoder: Sequential) {
    super(
      d,
      new Sequential(...encoder.layers.map((layer, i) => new Carrying(layer, width, i === 0))),
      new ConditionedPosterior(latent, width),
      decoder,
    )
    this.latent = latent
    this.width = width
  }

  protected narrow(params: Params, encoded: Value, ctx: ApplyContext): { code: Value; extra: Value } {
    const code = (this.layers[this.middle] as Module).apply(params, encoded, ctx) as Value
    return { code, extra: sliceAxis(encoded, 1, 0, 2 * this.latent) }
  }

  override outputShape(inputShape: readonly number[]): number[] {
    return [inputShape[0] ?? 1, this.d + 2 * this.latent]
  }
}

function cvaeNetwork(d: number, k: number, h: CvaeHyper, key: Key): CvaeNetwork {
  const latent = positive(h.latent, 'latent', WHO)
  positive(h.probeDraws, 'probeDraws', WHO)
  if (!(h.beta >= 0 && h.outputNoise > 0)) throw new OmaiError('value', `${WHO}: beta must be >= 0 and outputNoise > 0`)
  return new CvaeNetwork(d, latent, k, ...mirrored(d, h, latent + k, 2 * latent, key, d + k))
}

/** The width of the condition a fitted network was made with: its encoder reads the row and the condition. */
const conditionWidthOf = (state: State, d: number): number =>
  (((state.params['0'] as Params)['weight'] as Tensor).shape[1] ?? d) - d

/**
 * The network of a fitted state: the model as made, or when it was made without the data (a revived one cannot know the
 * width of a label's condition) a network of the width the parameters have.
 */
const networkFor = (model: Module, width: number, d: number, h: CvaeHyper): CvaeNetwork =>
  (model as CvaeNetwork).width === width ? (model as CvaeNetwork) : cvaeNetwork(d, width, h, makeKey(0))

// ---------------------------------------------------------------------------------------------------------- channels

/** What a training of a conditional variational autoencoder can report beside its training curves. */
export interface CvaeFitChannels extends RegressorTrainerFitChannels {
  /** The mean squared error of rebuilding up to 256 of the rows from their posterior means, under their own condition. */
  readonly 'cvae/reconstruction': RealSteps
  /** The KL of the posteriors of the same rows from the prior, summed over the units. */
  readonly 'cvae/kl': RealSteps
  /** The same KL unit by unit `[units]`: a unit at zero carries nothing. */
  readonly 'cvae/klPerUnit': TensorSteps<'float64'>
  /** How many units have a KL above 0.01 nats. */
  readonly 'cvae/activeUnits': RealSteps
  /** The posterior mean of each of those rows `[rows, units]`: the latent codes, to be drawn or compared by condition. */
  readonly 'cvae/latent': TensorSteps<'float64'>
  /** How far the rebuilt rows move, as a mean squared difference, when each is rebuilt under another row's condition. */
  readonly 'cvae/conditionEffect': RealSteps
  /**
   * For each distinct condition `[conditions]`, the share of its decoded prior draws that a nearest-class-mean
   * classifier of the real rows puts in that condition's own class. Empty when there are over 64 distinct conditions.
   */
  readonly 'cvae/classAccuracy': TensorSteps<'float64'>
  /** The mean of `cvae/classAccuracy` (not a number when there are over 64 distinct conditions). */
  readonly 'cvae/accuracy': RealSteps
}

/** The fit channels of {@link conditionalVariationalAutoencoder}. */
export const CVAE_FIT: ChannelTable<CvaeFitChannels> = {
  ...REGRESSOR_TRAINER_FIT,
  'cvae/reconstruction': stepChannels.real(
    'mean squared error of rebuilding up to 256 rows under their condition',
    'lower',
  ),
  'cvae/kl': stepChannels.real('KL of their posteriors from the prior, in nats', 'lower'),
  'cvae/klPerUnit': stepChannels.float64('the same KL of each latent unit', 'units'),
  'cvae/activeUnits': stepChannels.real('latent units with a KL above 0.01 nats', 'higher'),
  'cvae/latent': stepChannels.float64('posterior means of up to 256 rows', 'rows', 'units'),
  'cvae/conditionEffect': stepChannels.real('how far rebuilt rows move under another row’s condition', 'higher'),
  'cvae/classAccuracy': stepChannels.float64(
    'share of decoded prior draws a classifier of real rows puts in their own class',
    'conditions',
  ),
  'cvae/accuracy': stepChannels.real('mean class accuracy of decoded prior draws', 'higher'),
}

/** What lies behind the reconstruction of a query of a conditional variational autoencoder. */
export interface CvaePredictChannels {
  /** The posterior mean of each query `[queries, units]`, what `transform` returns. */
  readonly 'query/mean': Tensor<'float64'>
  /** The posterior log variance of each query `[queries, units]`. */
  readonly 'query/logVariance': Tensor<'float64'>
  /** The mean squared error of rebuilding each query under its condition `[queries]`, its anomaly score. */
  readonly 'query/error': Tensor<'float64'>
}

/** The predict channels of {@link conditionalVariationalAutoencoder}. */
export const CVAE_PREDICT: ChannelTable<CvaePredictChannels> = {
  'query/mean': onceChannel('the posterior mean of each query', valueTypes.float64(['queries', 'units'])),
  'query/logVariance': onceChannel(
    'the posterior log variance of each query',
    valueTypes.float64(['queries', 'units']),
  ),
  'query/error': onceChannel('the mean squared error of rebuilding each query', valueTypes.float64(['queries'])),
}

/** The paths a conditional variational autoencoder adds to the trainer base's. */
export type CvaePath =
  | 'cvae/reconstruction'
  | 'cvae/kl'
  | 'cvae/klPerUnit'
  | 'cvae/activeUnits'
  | 'cvae/latent'
  | 'cvae/conditionEffect'
  | 'cvae/classAccuracy'
  | 'cvae/accuracy'
  | 'model/embedding'

/** How often samples under each condition fall in their own class, by a classifier given as a function. */
export interface SampleAccuracy {
  /** The mean over the conditions. */
  readonly accuracy: number
  /** The share of the samples of each condition that the classifier puts in that condition's class `[conditions]`. */
  readonly perCondition: Tensor<'float64'>
}

/** What a fitted conditional variational autoencoder does beside `predict`. */
export interface CvaeVerbs {
  /** The rows with their condition appended `[m, d + width]`, which is what `query` is given. */
  readonly withCondition: (x: TensorLike, condition: ConditionInput) => Tensor
  /** Each row rebuilt from its posterior mean under its condition `[m, d]`; without a condition, `x` carries it. */
  readonly predict: (x: TensorLike, condition?: ConditionInput) => Tensor
  /** Minus the mean squared error of rebuilding `data.x` under the condition `data.y`. */
  readonly score: (data: LearnData) => number
  /** The posterior mean of each row under its condition `[m, units]`. */
  readonly transform: (x: TensorLike, condition?: ConditionInput) => Tensor
  /** The rows that codes `[m, units]` decode to under a condition `[m, d]`; without one, `z` carries it. */
  readonly inverseTransform: (z: TensorLike, condition?: ConditionInput) => Tensor
  /** The mean squared error of rebuilding each row under its condition `[m]`. */
  readonly anomalyScore: (x: TensorLike, condition?: ConditionInput) => Tensor<'float64'>
  /**
   * `n` new rows, decoded from draws of the prior under a condition; by default the classes `0 .. width - 1` in turn.
   */
  readonly sample: (n: number, options?: { readonly condition?: ConditionInput; readonly key?: Key }) => Tensor
  /**
   * How well samples follow their condition under a classifier `classify` (rows to class numbers, which are the
   * rows of `conditions`, by default the classes `0 .. width - 1`) trained on real rows: `perCondition` draws from the prior
   * are decoded under each.
   */
  readonly sampleAccuracy: (
    classify: (rows: Tensor) => TensorLike,
    options?: { readonly perCondition?: number; readonly conditions?: TensorLike; readonly key?: Key },
  ) => SampleAccuracy
}

/** {@link conditionalVariationalAutoencoder} with typed observables. */
export type CvaeEstimator = ObservableTrainerEstimator<
  CvaeHyper,
  CvaePath,
  CvaeVerbs,
  RegressorAnswers & TransformerAnswers,
  CvaeFitChannels,
  CvaePredictChannels
>

/**
 * A conditional variational autoencoder: the encoder gives each row, told its condition, a Gaussian over `latent`
 * numbers; the decoder rebuilds the row from a draw of it and the same condition; both are trained on the negative
 * evidence lower bound as in `variationalAutoencoder`. `fit` takes the rows `x` and their condition `y`: class labels
 * (whole numbers from 0), which become one-hot rows, or a matrix of values used as given. The verbs take the condition
 * beside the rows: `sample(n, { condition })` draws new rows of a class, `predict(x, condition)`, `transform` and
 * `anomalyScore` read rows under theirs, `sampleAccuracy(classify)` says how often a classifier of the real rows
 * agrees that samples are of the class asked for. `query` is given `withCondition(x, condition)`.
 *
 * @param hyper - Changes to {@link CVAE_DEFAULTS}.
 * @returns The estimator.
 * @reference K. Sohn, H. Lee and X. Yan, Learning structured output representation using deep conditional generative
 * models, NeurIPS (2015).
 * @index estimator Conditional variational autoencoder: samples that follow a class or values.
 * @example
 * ```ts
 * import { conditionalVariationalAutoencoder } from 'omai-engine/networks'
 * const x = [[0, 0], [0.2, 0.1], [1, 1], [0.9, 1.1], [0.1, 0.2], [1.1, 0.9]]
 * const y = [0, 0, 1, 1, 0, 1]
 * const model = conditionalVariationalAutoencoder({ latent: 2, hidden: [8], epochs: 5 }).fit({ x, y })
 * model.sample(3, { condition: 1 }).shape // => [3, 2]
 * model.transform(x, y).shape // => [6, 2]
 * ```
 */
export function conditionalVariationalAutoencoder(hyper: Partial<CvaeHyper> = {}): CvaeEstimator {
  checkOptions('conditionalVariationalAutoencoder', hyper, {
    probeDraws: 'number',
    latent: 'number',
    beta: 'number',
    outputNoise: 'number',
    hidden: 'any',
    activation: ['relu', 'tanh', 'logistic'],
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  const complete = (h: Partial<CvaeHyper>): CvaeHyper => ({
    ...CVAE_DEFAULTS,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? CVAE_DEFAULTS.optimiser),
  })
  return observableTrainer<
    CvaeHyper,
    CvaePath,
    CvaeVerbs,
    RegressorAnswers & TransformerAnswers,
    CvaeFitChannels,
    CvaePredictChannels
  >(
    {
      name: WHO,
      kind: 'transformer',
      defaults: CVAE_DEFAULTS,
      channels: { fit: CVAE_FIT, predict: CVAE_PREDICT },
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
      model: (data, h, key) => cvaeNetwork(widthOf(data), widthOfCondition(data.y), h, key),
      // The network reads each row with its condition and rebuilds the row.
      source: (data) => {
        const k = widthOfCondition(data.y)
        return { x: joinedRows(data.x, data.y as TensorLike, k), y: asTensor(data.x) }
      },
      objective: (h, data) => elbo(widthOf(data), h),
      metrics,
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h, data) => settingsOf(h, data),
      verbs: (model, state, data, h) => {
        const d = widthOf(data)
        const k = conditionWidthOf(state, d)
        const network = networkFor(model, k, d, h)
        // Rows with their condition: given beside them, or already appended.
        const rowsOf = (x: TensorLike, condition?: ConditionInput): Tensor => {
          if (condition !== undefined) return joinedRows(x, condition, k)
          const rows = tensorOf(x)
          if (rows.shape[1] !== d + k)
            throw new OmaiError(
              'shape',
              `${WHO}: give the condition, or rows of ${d + k} columns (${d} features and its ${k})`,
            )
          return rows
        }
        const featuresOf = (x: TensorLike, condition?: ConditionInput): Tensor =>
          sliceAxis(rowsOf(x, condition), 1, 0, d) as Tensor
        const transform = (x: TensorLike, condition?: ConditionInput): Tensor =>
          posteriorOf(network, state, rowsOf(x, condition)).mean
        const decodeUnder = (z: TensorLike, condition?: ConditionInput): Tensor => {
          const codes = tensorOf(z)
          if (condition === undefined) return decoded(network, state, codes)
          return decoded(network, state, concat([codes, conditionRows(condition, k, codes.shape[0] ?? 1)], 1))
        }
        const predict = (x: TensorLike, condition?: ConditionInput): Tensor => {
          const rows = rowsOf(x, condition)
          return decoded(
            network,
            state,
            concat([posteriorOf(network, state, rows).mean, sliceAxis(rows, 1, d, d + k)], 1),
          )
        }
        const sample = (
          n: number,
          options: { readonly condition?: ConditionInput; readonly key?: Key } = {},
        ): Tensor => {
          const classes = options.condition ?? (primalOf(cast(mod(arange(n), k), 'int32')) as Tensor)
          return decodeUnder(normal(resolveKey(options, 'conditionalVariationalAutoencoder'), [n, h.latent]), classes)
        }
        const sampleAccuracy: CvaeVerbs['sampleAccuracy'] = (classify, options = {}) => {
          const conditions = tensorOf(options.conditions ?? oneHot(arange(k), k))
          const g = conditions.shape[0] ?? 0
          const per = options.perCondition ?? h.probeDraws
          const asked = cast(floor(div(arange(g * per), per)), 'float64')
          const rows = decodeUnder(
            normal(resolveKey(options, 'conditionalVariationalAutoencoder'), [g * per, h.latent]),
            repeat(conditions, per, 0),
          )
          const hits = cast(equal(classify(rows), asked), 'float64')
          const perCondition = mean(reshape(hits, [g, per]), 1) as Tensor<'float64'>
          return { accuracy: item(mean(perCondition)), perCondition }
        }
        return {
          withCondition: (x: TensorLike, condition: ConditionInput) => joinedRows(x, condition, k),
          predict,
          transform,
          inverseTransform: decodeUnder,
          anomalyScore: (x: TensorLike, condition?: ConditionInput) =>
            rowErrors(featuresOf(x, condition), predict(x, condition)),
          sample,
          score: (rows: LearnData) => -errorOf(rows.x, predict(rows.x, rows.y as TensorLike)),
          sampleAccuracy,
          featureNamesOut: () => toFlat(arange(h.latent)).map((i) => `latent${i}`),
        }
      },
      contract: (data, h): Contract<TrainState, CvaePath> => {
        const d = widthOf(data)
        const k = widthOfCondition(data.y)
        const model = cvaeNetwork(d, k, h, makeKey(0))
        const conditions = conditionRows(data.y as TensorLike, k)
        const joined = joinedRows(data.x, conditions, k)
        const shown = referenceRows(joined as Value, 256)
        const shownX = sliceAxis(shown, 1, 0, d)
        const shownC = sliceAxis(shown, 1, d, d + k)
        const rows = shown.shape[0] ?? 1
        // The condition of each shown row moved to the next row's, for what the decoder does with it.
        const other = concat([sliceAxis(shownC, 0, 1, rows), sliceAxis(shownC, 0, 0, 1)], 0)
        const meanOf = (s: State): Tensor => posteriorOf(model, s, shown).mean
        const perUnit = (s: State): Tensor => {
          const q = posteriorOf(model, s, shown)
          return gaussianKl(q.mean, q.logVariance, { perDimension: true }) as Tensor
        }
        const groups = groupsOf(conditions)
        // A classifier of the real rows by condition, and one fixed set of prior draws decoded under each condition.
        const classify =
          groups === undefined
            ? undefined
            : nearestCentroid().fit({ x: data.x, y: groups.index }, { explain: false, key: makeKey(2) })
        const groupCount = groups?.rows.shape[0] ?? 0
        const per = h.probeDraws
        const drawn = normal(makeKey(1), [groupCount * per, h.latent])
        const asked = cast(floor(div(arange(groupCount * per), per)), 'float64')
        const classAccuracy = (s: State): Tensor => {
          if (groups === undefined || classify === undefined) return zeros([0])
          const made = decoded(model, s, concat([drawn, repeat(groups.rows, per, 0)], 1))
          const hits = cast(equal(classify.predict(made), asked), 'float64')
          return mean(reshape(hits, [groupCount, per]), 1) as Tensor
        }
        return {
          ...described(model),
          'cvae/reconstruction': derived<TrainState>({
            description: 'mean squared error of rebuilding up to 256 rows under their condition',
            compute: (s) => errorOf(shownX, decoded(model, s, concat([meanOf(s), shownC], 1))),
          }),
          'cvae/kl': derived<TrainState>({
            description: 'KL of their posteriors from the prior, in nats',
            compute: (s) => item(sum(perUnit(s))),
          }),
          'cvae/klPerUnit': derived<TrainState>({ description: 'the same KL of each latent unit', compute: perUnit }),
          'cvae/activeUnits': derived<TrainState>({
            description: 'latent units with a KL above 0.01 nats',
            compute: (s) => item(sum(greater(perUnit(s), ACTIVE))),
          }),
          'cvae/latent': derived<TrainState>({ description: 'posterior means of up to 256 rows', compute: meanOf }),
          'cvae/conditionEffect': derived<TrainState>({
            description: 'how far rebuilt rows move under another row’s condition',
            compute: (s) =>
              errorOf(
                decoded(model, s, concat([meanOf(s), shownC], 1)),
                decoded(model, s, concat([meanOf(s), other], 1)),
              ),
          }),
          'cvae/classAccuracy': derived<TrainState>({
            description: 'share of decoded prior draws a classifier of real rows puts in their own class',
            compute: classAccuracy,
          }),
          // The embedding of the training rows is read under their own condition, which `transform(data.x)` cannot know.
          'model/embedding': derived<TrainState>({
            description: 'the training rows mapped forwards under their condition',
            cost: 'dear',
            compute: (s) => toArray(posteriorOf(model, s, joined).mean) as Json,
          }),
          'cvae/accuracy': derived<TrainState>({
            description: 'mean class accuracy of decoded prior draws',
            compute: (s) => (groups === undefined ? Number.NaN : item(mean(classAccuracy(s)))),
          }),
        }
      },
      query: (model, state, data, h) => (x, step) => {
        const d = widthOf(data)
        const network = networkFor(model, conditionWidthOf(state, d), d, h)
        const q = step('posterior', () => posteriorOf(network, state, x))
        const rows = asTensor(x)
        return {
          'query/mean': step('query/mean', () => q().mean as Tensor<'float64'>),
          'query/logVariance': step('query/logVariance', () => q().logVariance as Tensor<'float64'>),
          'query/error': step('query/error', () =>
            rowErrors(
              sliceAxis(rows, 1, 0, d),
              decoded(network, state, concat([q().mean, sliceAxis(rows, 1, d, rows.shape[1] ?? d)], 1)),
            ),
          ),
        }
      },
    },
    complete(hyper),
  )
}
