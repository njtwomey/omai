/**
 * Encoders learnt without labels, on the trainer base: SimCLR (Chen et al. 2020), BYOL (Grill et al. 2020) and, as BYOL
 * without its moving average, SimSiam (Chen and He 2021). Two corrupted views of each row (`viewMakers`) go through the
 * same encoder and a small projector, and the encoder learns to give them alike projections. SimCLR also pushes apart the
 * projections of different rows. BYOL has no other rows: a predictor on one side and a stop of the gradient on the other,
 * whose weights are a moving average of the trained ones, is all that keeps the codes apart. The way all of them can fail
 * is collapse, every row getting the same code, which satisfies the loss: `ssl/spread` and `ssl/effectiveRank` show it.
 * The encoder is the part to keep (`transform`); the projector is thrown away, as the codes before it serve later tasks
 * better than the projections do. A linear model fitted on the codes (a linear probe) says what was learnt.
 */

import { stopGradient } from '../autodiff/index.ts'
import { OmaiError, range } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { RegressorAnswers, TransformerAnswers } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { alignment, effectiveRank, uniformity } from '../learn/representation.ts'
import { cosineEmbedding, ntXent } from '../losses/index.ts'
import {
  type ApplyContext,
  BatchNorm1d,
  type ChildScope,
  childScope,
  concreteTree,
  emaUpdate,
  LayerNorm,
  Linear,
  type Module,
  mlp,
  type Params,
  ReLU,
  Sequential,
  Sigmoid,
  Tanh,
  type TrainState,
} from '../nn/index.ts'
import {
  type NetworkSteps,
  type ObservableTrainerEstimator,
  observableTrainer,
  TRAINER_FIT,
  type TrainerFitChannels,
} from '../nn/trainer/observable-trainer.ts'
import { heldOutRows } from '../nn/trainer/rows.ts'
import { optimisers } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey } from '../random/index.ts'
import { bool, choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  asTensor,
  cast,
  concat,
  div,
  equal,
  eye,
  floor,
  matmul,
  maximum,
  mean,
  mul,
  oneHot,
  reshape,
  searchsorted,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  topk,
  transpose,
  treePaths,
  type Value,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  type Contract,
  derived,
  onceChannel,
  onlyWhen,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { described } from './_trainer-paths.ts'
import { type ViewOfRows, viewMakers } from './views.ts'

/**
 * What the encoders learnt without labels are set by.
 *
 * @example
 * ```ts
 * import { SIMCLR_DEFAULTS } from 'omai-engine/networks'
 * SIMCLR_DEFAULTS.code // => 128
 * ```
 */
export interface SelfSupervisedHyper {
  /** The width of the code, what `transform` returns (default 128). */
  readonly code: number
  /** The hidden widths of the encoder (default `[256]`). */
  readonly hidden: readonly number[]
  /** The width of the hidden layer of the projector, and of the predictor (default 128). */
  readonly projectionHidden: number
  /** The width of the projection, where the loss is taken (default 64). */
  readonly projection: number
  /** The activation of the hidden layers and of the code: `relu` (default), `tanh` or `logistic`. */
  readonly activation: 'relu' | 'tanh' | 'logistic'
  /**
   * The normalisation in the projector and the predictor: over the batch (`batch`), over each row (`layer`) or none.
   * BYOL and SimSiam without negatives need `batch`: without it every row soon gets the same code.
   */
  readonly normalisation: 'batch' | 'layer' | 'none'
  /** A `viewMakers` option: what two views of a row are (default `tabular`; pictures want `{ kind: 'image' }`). */
  readonly views: SpaceValue
  /** The `optimisers` option (default Adam). */
  readonly optimiser: SpaceValue
  /** The learning rate (default 0.003). */
  readonly learningRate: number
  /** A `schedules` option shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  /** Passes over the rows (default 15). */
  readonly epochs: number
  /** Minibatches in all, instead of epochs. */
  readonly steps?: number
  /** The minibatch size (default `min(128, n)`); the other rows of a batch are SimCLR's negatives. */
  readonly batchSize?: number
  /** Hold out this share of the rows to log `eval/loss` (default none). */
  readonly validationFraction?: number
  readonly clipNorm?: number
}

/** The hyperparameters of {@link simclr}. */
export interface SimclrHyper extends SelfSupervisedHyper {
  /** The temperature of the NT-Xent loss: the smaller, the more the nearest other rows count (default 0.5). */
  readonly temperature: number
}

/** The hyperparameters of {@link byol}. */
export interface ByolHyper extends SelfSupervisedHyper {
  /**
   * The share of the target's weights kept at each step, the rest taken from the trained ones (default 0.95; runs of
   * thousands of steps usually take 0.99 or more). 0 makes the target the trained network itself, its gradient still
   * stopped: SimSiam.
   */
  readonly momentum: number
  /** Whether a predictor stands between the projections of one view and the target of the other (default true). */
  readonly predictor: boolean
  /** Whether the target's side passes no gradient (default true). Without it, and without a predictor, codes collapse. */
  readonly stopGradient: boolean
}

const SHARED: SelfSupervisedHyper = {
  code: 128,
  hidden: [256],
  projectionHidden: 128,
  projection: 64,
  activation: 'relu',
  normalisation: 'batch',
  views: { kind: 'tabular' },
  optimiser: { kind: 'adam' },
  learningRate: 0.003,
  epochs: 15,
}

/** The defaults of {@link simclr}. */
export const SIMCLR_DEFAULTS: SimclrHyper = { ...SHARED, temperature: 0.5 }

/** The defaults of {@link byol}. */
export const BYOL_DEFAULTS: ByolHyper = { ...SHARED, momentum: 0.95, predictor: true, stopGradient: true }

const activations = { relu: ReLU, tanh: Tanh, logistic: Sigmoid }

const normalisations = {
  batch: (width: number): Module[] => [new BatchNorm1d(width)],
  layer: (width: number): Module[] => [new LayerNorm(width)],
  none: (): Module[] => [],
}

type State = Pick<TrainState, 'params' | 'buffers'>

/** The parameters of the layers `from` up to `to`, under their positions. */
const layersBetween = (params: Params, from: number, to: number): Params =>
  Object.fromEntries(Object.entries(params).filter(([name]) => Number(name) >= from && Number(name) < to)) as Params

/** Rows scaled to unit length (a row of zeros stays zero). */
const unit = (z: Value): Value => div(z, sqrt(maximum(sum(square(z), -1, true), 1e-24)))

/**
 * Encoder, projector and predictor in one `Sequential`, so each is a layer on the tape. What the loss is taken on is
 * more than one pass: the output of a batch is the projections of two views of it, side by side. The views are drawn
 * from the step's key, or from a fixed one outside training, so the validation loss is taken on the same views. The two
 * views go through the layers as one batch, so batch statistics are those of both.
 */
abstract class JointEmbedding extends Sequential {
  /** The number of layers up to the code. */
  readonly codeDepth: number
  /** The number of layers up to the projection. */
  readonly projectionDepth: number
  readonly view: ViewOfRows

  constructor(layers: readonly (readonly Module[])[], view: ViewOfRows) {
    super(...layers.flat())
    this.codeDepth = layers[0]?.length ?? 0
    this.projectionDepth = this.codeDepth + (layers[1]?.length ?? 0)
    this.view = view
  }

  /** Layers `from` up to `to` applied to `x`, each with its share of the buffers in `scope`. */
  protected through(params: Params, x: Value, from: number, to: number, scope: ChildScope): Value {
    return this.layers
      .slice(from, to)
      .reduce(
        (h, layer, i) =>
          layer.apply((params[String(from + i)] ?? {}) as Params, h, scope.child(String(from + i), from + i)),
        x,
      )
  }

  /** Layers `from` up to `to` applied to `x` as they answer: batch statistics are the running ones. */
  run(state: State, x: Value, from: number, to: number): Value {
    return this.through(state.params, x, from, to, childScope({ train: false, buffers: state.buffers }, this.buffers))
  }

  /** The codes of rows. */
  codes(state: State, x: TensorLike): Tensor<'float64'> {
    return this.run(state, asTensor(x), 0, this.codeDepth) as Tensor<'float64'>
  }

  /** The projections of rows, each of unit length. */
  projections(state: State, x: TensorLike): Tensor<'float64'> {
    return unit(this.run(state, asTensor(x), 0, this.projectionDepth)) as Tensor<'float64'>
  }

  /** The two views of a batch, one after the other: from the key of the step, or a fixed key outside training. */
  protected viewsOf(x: Value, ctx: ApplyContext): Value {
    const key = ctx.key ?? makeKey(0)
    return concat([this.view(x, foldIn(key, 0)), this.view(x, foldIn(key, 1))], 0)
  }

  override outputShape(inputShape: readonly number[]): number[] {
    return [inputShape[0] ?? 1, this.layers.reduce<number[]>((s, l) => l.outputShape(s), [...inputShape]).at(-1) ?? 1]
  }
}

/** The two halves of the rows of a matrix, side by side. */
const sideBySide = (z: Value): Value => {
  const n = (z.shape[0] ?? 0) / 2
  return concat([sliceAxis(z, 0, 0, n), sliceAxis(z, 0, n, 2 * n)], 1)
}

/** The network of SimCLR: the output is `[n, 2 p]`, the projections of the two views. */
class Contrastive extends JointEmbedding {
  override readonly kind = 'Contrastive'

  override apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const scope = childScope(ctx, this.buffers)
    const projected = this.through(params, this.viewsOf(x, ctx), 0, this.projectionDepth, scope)
    scope.done()
    return sideBySide(projected)
  }
}

/**
 * The network of BYOL: the output is `[n, 4 p]`, the predictions of the two views and then their targets. The target's
 * weights are a buffer, moved towards the trained ones before each training pass.
 */
class Bootstrap extends JointEmbedding {
  override readonly kind = 'Bootstrap'
  readonly momentum: number
  readonly stop: boolean

  constructor(layers: readonly (readonly Module[])[], view: ViewOfRows, momentum: number, stop: boolean) {
    super(layers, view)
    this.momentum = momentum
    this.stop = stop
    if (momentum > 0 && stop)
      this.buffers = { ...this.buffers, target: layersBetween(this.params, 0, this.projectionDepth) }
  }

  /** The target's weights: the moving average, moved on towards `params` when training. */
  private target(params: Params, ctx: ApplyContext): Params {
    const held = (ctx.buffers ?? this.buffers)['target'] as Params
    if (ctx.train === false) return held
    return emaUpdate(held, concreteTree(layersBetween(params, 0, this.projectionDepth)), this.momentum)
  }

  override apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    let updated: Params | undefined
    const { onBuffers, ...rest } = ctx
    const scope = childScope(
      onBuffers === undefined ? rest : { ...rest, onBuffers: (b) => (updated = b) },
      this.buffers,
    )
    const views = this.viewsOf(x, ctx)
    const projected = this.through(params, views, 0, this.projectionDepth, scope)
    const predicted = this.through(params, projected, this.projectionDepth, this.layers.length, scope)
    scope.done()
    // Without the stop the two sides are the same network with its gradient: nothing keeps the codes apart.
    let target = projected
    let moved: Params | undefined
    if (this.stop && this.momentum > 0) {
      moved = this.target(params, ctx)
      // The target's pass takes the statistics of the batch as the trained one does, and keeps none.
      target = this.through(moved, views, 0, this.projectionDepth, childScope(rest, this.buffers))
    } else if (this.stop) target = stopGradient(projected)
    if (onBuffers !== undefined && (updated !== undefined || moved !== undefined))
      onBuffers({ ...(updated ?? ctx.buffers ?? this.buffers), ...(moved === undefined ? {} : { target: moved }) })
    return concat([sideBySide(predicted), sideBySide(target)], 1)
  }
}

const positive = (v: number, name: string, who: string): number => {
  if (!(Number.isInteger(v) && v >= 1)) throw new OmaiError('value', `${who}: ${name} must be a positive whole number`)
  return v
}

/** The layers of the encoder, the projector and, for BYOL, the predictor. */
function layersFor(data: LearnData, h: SelfSupervisedHyper, predictor: boolean, key: Key, who: string): Module[][] {
  const d = asTensor(data.x).shape[1] ?? 1
  const code = positive(h.code, 'code', who)
  const hidden = positive(h.projectionHidden, 'projectionHidden', who)
  const p = positive(h.projection, 'projection', who)
  const Activation = activations[h.activation]
  const activation = (): Module => new Activation()
  const norm = normalisations[h.normalisation]
  const head = (from: number, at: number): Module[] => [
    new Linear(from, hidden, { key: foldIn(key, at) }),
    ...norm(hidden),
    activation(),
    new Linear(hidden, p, { key: foldIn(key, at + 1) }),
  ]
  return [
    [...mlp([d, ...h.hidden, code], { activation, key: foldIn(key, 0) }).layers, activation()],
    head(code, 1),
    predictor ? head(p, 3) : [],
  ]
}

const viewOf = (data: LearnData, h: SelfSupervisedHyper): ViewOfRows => viewMakers.make(h.views)(data.x)

/** The minibatch: the one asked for, else 128, and no more than the training rows. */
const batchOf = (h: SelfSupervisedHyper, data: LearnData, who: string): number => {
  const n = asTensor(data.x).shape[0] ?? 0
  const batch = Math.min(h.batchSize ?? 128, n - heldOutRows(n, h.validationFraction))
  if (batch < 2)
    throw new OmaiError('value', `${who}: two views of at least two rows are needed, got a batch of ${batch}`)
  return batch
}

/** NT-Xent between the two halves of the output: each view's one positive is the other view of its row. */
const contrastiveLoss =
  (temperature: number) =>
  (output: Value): Value => {
    const n = output.shape[0] ?? 0
    const p = (output.shape[1] ?? 0) / 2
    const rows = arange(n)
    return ntXent(concat([sliceAxis(output, 1, 0, p), sliceAxis(output, 1, p, 2 * p)], 0), concat([rows, rows], 0), {
      temperature,
    })
  }

/** One minus the cosine of each view's prediction with the other view's target, summed over the two directions. */
const bootstrapLoss = (output: Value): Value => {
  const n = output.shape[0] ?? 0
  const p = (output.shape[1] ?? 0) / 4
  const at = (i: number): Value => sliceAxis(output, 1, i * p, (i + 1) * p)
  const ones = reshape(cast(equal(arange(n), arange(n)), 'float64'), [n])
  return add(cosineEmbedding(at(0), at(3), ones), cosineEmbedding(at(1), at(2), ones))
}

/** What a training without labels can report beside its training curves. */
export interface SelfSupervisedFitChannels extends TrainerFitChannels {
  /**
   * The standard deviation, over up to 256 rows, of each entry of the unit-length projections, averaged over the
   * entries and multiplied by the square root of their number: near 1 when the rows point all over the sphere, 0 when
   * they all point one way (collapse).
   */
  readonly 'ssl/spread': RealSteps
  /** The effective rank of the codes of the same rows about their mean: how many directions they use. */
  readonly 'ssl/effectiveRank': RealSteps
  /** The mean squared distance between the projections of the two views of a row (Wang and Isola's alignment). */
  readonly 'ssl/alignment': RealSteps
  /** Wang and Isola's uniformity of the projections of the rows: 0 when they coincide, lower when spread. */
  readonly 'ssl/uniformity': RealSteps
  /**
   * With a class label (a whole number from 0) on every row given to `fit`, used for nothing else: the share of the
   * rows whose 5 nearest other rows, by the cosine of their codes, hold mostly their own label.
   */
  readonly 'ssl/knnAccuracy': RealSteps
  /** The codes of the same rows `[rows, code]`. */
  readonly 'ssl/code': TensorSteps<'float64'>
}

const sharedFit: ChannelTable<SelfSupervisedFitChannels> = {
  ...TRAINER_FIT,
  'ssl/spread': stepChannels.real('spread of the unit projections: 1 over the sphere, 0 collapsed', 'higher'),
  'ssl/effectiveRank': stepChannels.real('effective rank of the codes about their mean', 'higher'),
  'ssl/alignment': stepChannels.real('mean squared distance between the two views’ projections', 'lower'),
  'ssl/uniformity': stepChannels.real('uniformity of the projections: lower is more spread', 'lower'),
  'ssl/knnAccuracy': onlyWhen(
    'with labels',
    stepChannels.real('5-nearest-neighbour accuracy of the codes, leave one out', 'higher'),
  ),
  'ssl/code': stepChannels.float64('the codes of the reference rows', 'rows', 'code'),
}

/**
 * The fit channels of {@link simclr}. Those of its own cost forward passes over their rows at each step they are kept;
 * thin them with `Log({ every: 10 })` on a long training.
 *
 * @example
 * ```ts
 * import { SIMCLR_FIT } from 'omai-engine/networks'
 * SIMCLR_FIT['ssl/spread'].written // => 'perStep'
 * ```
 */
export const SIMCLR_FIT: ChannelTable<SelfSupervisedFitChannels> = sharedFit

/** {@link SelfSupervisedFitChannels} of BYOL, with the distance of the target from the trained network. */
export interface ByolFitChannels extends SelfSupervisedFitChannels {
  /** The length of the difference between the target's weights and the trained ones, over that of the trained ones. */
  readonly 'byol/targetGap': RealSteps
}

/**
 * The fit channels of {@link byol}.
 *
 * @example
 * ```ts
 * import { BYOL_FIT } from 'omai-engine/networks'
 * BYOL_FIT['byol/targetGap'].written // => 'perStep'
 * ```
 */
export const BYOL_FIT: ChannelTable<ByolFitChannels> = {
  ...sharedFit,
  'byol/targetGap': stepChannels.real('distance of the target’s weights from the trained ones, relative'),
}

/** What lies behind the code of a query. */
export interface SelfSupervisedPredictChannels {
  /** The code of each query `[queries, code]`, what `transform` returns. */
  readonly 'query/code': Tensor<'float64'>
  /** The unit-length projection of each query `[queries, projection]`, where the training loss was taken. */
  readonly 'query/projection': Tensor<'float64'>
}

/**
 * The predict channels of {@link simclr} and {@link byol}.
 *
 * @example
 * ```ts
 * import { SELF_SUPERVISED_PREDICT } from 'omai-engine/networks'
 * Object.keys(SELF_SUPERVISED_PREDICT) // => ['query/code', 'query/projection']
 * ```
 */
export const SELF_SUPERVISED_PREDICT: ChannelTable<SelfSupervisedPredictChannels> = {
  'query/code': onceChannel('the code of each query', valueTypes.float64(['queries', 'code'])),
  'query/projection': onceChannel(
    'the unit-length projection of each query',
    valueTypes.float64(['queries', 'projection']),
  ),
}

/** The paths SimCLR adds to the trainer base's. */
export type SimclrPath =
  | 'ssl/spread'
  | 'ssl/effectiveRank'
  | 'ssl/alignment'
  | 'ssl/uniformity'
  | 'ssl/knnAccuracy'
  | 'ssl/code'

/** The paths BYOL adds to the trainer base's. */
export type ByolPath = SimclrPath | 'byol/targetGap'

/** What a fitted encoder does. */
export interface SelfSupervisedVerbs {
  /** The code of each row `[m, code]`. */
  readonly transform: (x: TensorLike) => Tensor
  /** The same codes (a transformer's `predict`). */
  readonly predict: (x: TensorLike) => Tensor
  /** The unit-length projection of each row `[m, projection]`. */
  readonly project: (x: TensorLike) => Tensor
  /**
   * Two views of each row, as the training drew them (from `key`, with the spread and the column values taken from
   * `rows`, else from `x`): what the encoder is told is the same thing.
   */
  readonly views: (x: TensorLike, options?: { readonly key?: Key; readonly rows?: TensorLike }) => [Tensor, Tensor]
}

/** {@link simclr} with typed observables. */
export type SimclrEstimator = ObservableTrainerEstimator<
  SimclrHyper,
  SimclrPath,
  SelfSupervisedVerbs,
  RegressorAnswers & TransformerAnswers,
  SelfSupervisedFitChannels,
  SelfSupervisedPredictChannels
>

/** {@link byol} with typed observables. */
export type ByolEstimator = ObservableTrainerEstimator<
  ByolHyper,
  ByolPath,
  SelfSupervisedVerbs,
  RegressorAnswers & TransformerAnswers,
  ByolFitChannels,
  SelfSupervisedPredictChannels
>

/** The leave-one-out accuracy of a vote of the 5 nearest rows by cosine. */
function neighbourAccuracy(codes: Value, labels: Value, classes: number): number {
  const n = codes.shape[0] ?? 0
  const z = unit(codes)
  const similarity = sub(matmul(z, transpose(z)), mul(eye(n), 1e9))
  const near = topk(similarity, Math.min(5, n - 1)).indices
  const votes = sum(oneHot(take(labels, near, 0), classes), 1)
  return Number(toFlat(mean(cast(equal(argmax(votes, 1), labels), 'float64')))[0])
}

/** What the channels of a training read from a state, computed once for each. */
function monitor(model: JointEmbedding, data: LearnData) {
  const x = asTensor(data.x) as Value
  const n = x.shape[0] ?? 0
  const m = Math.min(n, 256)
  // Rows spread over the data: enough to follow a training at a cost that does not grow with the data.
  const at = cast(floor(div(mul(arange(m), n), m)), 'int32')
  const shown = take(x, at, 0)
  const [first, second] = [model.view(shown, makeKey(1)), model.view(shown, makeKey(2))]
  // A monitor of the codes only: it needs a class label on every row, a whole number from 0 (-1 marks no label).
  const given = data.y === undefined ? undefined : asTensor(data.y)
  const y =
    given !== undefined && given.shape.length === 1 && toFlat(given).every((c) => Number.isInteger(c) && c >= 0)
      ? given
      : undefined
  const classes = y === undefined ? [] : [...new Set(toFlat(y))].sort((a, b) => a - b)
  const labels = y === undefined ? undefined : cast(asTensor(searchsorted(classes, take(y, at, 0))), 'int32')
  const made = new WeakMap<Params, { codes: Tensor<'float64'>; z: Tensor<'float64'> }>()
  const of = (s: State) => {
    const known = made.get(s.params)
    if (known !== undefined) return known
    const value = { codes: model.codes(s, shown), z: model.projections(s, shown) }
    made.set(s.params, value)
    return value
  }
  return {
    codes: (s: State): Tensor<'float64'> => of(s).codes,
    spread: (s: State): number => {
      const { z } = of(s)
      const deviation = sqrt(mean(square(sub(z, mean(z, 0, true))), 0))
      return Number(toFlat(mean(deviation))[0]) * Math.sqrt(z.shape[1] ?? 1)
    },
    effectiveRank: (s: State): number => effectiveRank(of(s).codes, { centre: true, varianceFloor: 1e-10 }),
    alignment: (s: State): number => alignment(model.projections(s, first), model.projections(s, second)),
    uniformity: (s: State): number => uniformity(of(s).z),
    knnAccuracy:
      labels === undefined ? undefined : (s: State) => neighbourAccuracy(of(s).codes, labels, classes.length),
  }
}

/** The channels the two methods share, over the network and the data given to `fit`. */
function sharedContract(model: JointEmbedding, data: LearnData): Contract<TrainState> {
  const read = monitor(model, data)
  const scalar = (description: string, compute: (s: State) => number) => derived<TrainState>({ description, compute })
  const { knnAccuracy } = read
  return {
    ...described(model),
    'ssl/spread': scalar('spread of the unit projections: 1 over the sphere, 0 collapsed', read.spread),
    'ssl/effectiveRank': scalar('effective rank of the codes about their mean', read.effectiveRank),
    'ssl/alignment': scalar('mean squared distance between the two views’ projections', read.alignment),
    'ssl/uniformity': scalar('uniformity of the projections: lower is more spread', read.uniformity),
    ...(knnAccuracy === undefined
      ? {}
      : { 'ssl/knnAccuracy': scalar('5-nearest-neighbour accuracy of the codes, leave one out', knnAccuracy) }),
    'ssl/code': derived<TrainState>({ description: 'the codes of the reference rows', compute: read.codes }),
  }
}

/** The verbs of a fitted encoder. */
function verbsOf(model: JointEmbedding, state: State, h: SelfSupervisedHyper) {
  const transform = (x: TensorLike): Tensor => model.codes(state, x)
  return {
    transform,
    predict: transform,
    project: (x: TensorLike): Tensor => model.projections(state, x),
    views: (x: TensorLike, options: { readonly key?: Key; readonly rows?: TensorLike } = {}): [Tensor, Tensor] => {
      const view = viewMakers.make(h.views)(options.rows ?? x)
      const key = resolveKey(options, 'selfSupervised')
      return [view(x, foldIn(key, 0)), view(x, foldIn(key, 1))]
    },
    featureNamesOut: () => range(h.code).map((i) => `code${i}`),
  }
}

const queryOf =
  (model: Module, state: State): NetworkSteps<SelfSupervisedPredictChannels> =>
  (x, step) => ({
    'query/code': step('query/code', () => (model as JointEmbedding).codes(state, x)),
    'query/projection': step('query/projection', () => (model as JointEmbedding).projections(state, x)),
  })

const completed = <H extends SelfSupervisedHyper>(h: H): H => ({
  ...h,
  views: completeOption(viewMakers, h.views),
  optimiser: completeOption(optimisers, h.optimiser),
})

const knobs = (h: SelfSupervisedHyper) => ({
  code: int(1, 1024, { default: h.code, label: 'code width' }),
  projection: int(1, 1024, { default: h.projection, label: 'projection width' }),
  activation: choice(['relu', 'tanh', 'logistic'], { default: h.activation, label: 'activation' }),
  normalisation: choice(['batch', 'layer', 'none'], { default: h.normalisation, label: 'normalisation' }),
  views: viewMakers.space,
  optimiser: optimisers.space,
  learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
  epochs: int(1, 1000, { default: h.epochs, label: 'epochs' }),
})

const settingsOf = (h: SelfSupervisedHyper, data: LearnData, who: string) => ({
  learningRate: h.learningRate,
  epochs: h.epochs,
  batchSize: batchOf(h, data, who),
  ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
  ...(h.steps === undefined ? {} : { steps: h.steps }),
  ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
  ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
})

/**
 * SimCLR on the trainer base: an encoder learnt from rows alone. Two views of each row of a batch go through the encoder
 * and a projector, and the NT-Xent loss asks each view to find its partner among all the others of the batch. `fit`
 * takes the rows of `x` (labels, if given, only feed the `ssl/knnAccuracy` monitor) and returns `transform` (the
 * codes), `project` and `views`; `session` steps the training. Fit it on all the rows you have, then fit a classifier
 * on the codes of the few you have labels for. Features are used as given, so bring them to a common scale first.
 *
 * @param hyper - Changes to {@link SIMCLR_DEFAULTS}.
 * @returns The estimator.
 * @reference Chen, Kornblith, Norouzi and Hinton (2020), A simple framework for contrastive learning of visual
 *   representations.
 * @concept self-supervised-learning
 * @index estimator SimCLR: an encoder learnt without labels from two views of each row.
 * @example
 * ```ts
 * import { simclr } from 'omai-engine/networks'
 * const x = [[0, 0], [0.1, 0], [1, 1], [0.9, 1], [0, 1], [0.1, 0.9], [1, 0], [0.9, 0.1]]
 * const model = simclr({ code: 4, hidden: [8], projection: 3, epochs: 2 }).fit({ x })
 * model.transform(x).shape // => [8, 4]
 * model.project(x).shape // => [8, 3]
 * ```
 */
export function simclr(hyper: Partial<SimclrHyper> = {}): SimclrEstimator {
  checkOptions('simclr', hyper, {
    temperature: 'number',
    code: 'number',
    hidden: 'any',
    projectionHidden: 'number',
    projection: 'number',
    activation: ['relu', 'tanh', 'logistic'],
    normalisation: ['none', 'batch', 'layer'],
    views: 'any',
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  const complete = (h: Partial<SimclrHyper>): SimclrHyper => completed({ ...SIMCLR_DEFAULTS, ...h })
  return observableTrainer<
    SimclrHyper,
    SimclrPath,
    SelfSupervisedVerbs,
    RegressorAnswers & TransformerAnswers,
    SelfSupervisedFitChannels,
    SelfSupervisedPredictChannels
  >(
    {
      name: 'simclr',
      kind: 'transformer',
      defaults: SIMCLR_DEFAULTS,
      channels: { fit: SIMCLR_FIT, predict: SELF_SUPERVISED_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          ...knobs(h),
          temperature: real(0.01, 10, { log: true, default: h.temperature, label: 'temperature' }),
        }),
      model: (data, h, key) => new Contrastive(layersFor(data, h, false, key, 'simclr'), viewOf(data, h)),
      source: (data) => ({ x: data.x }),
      objective: (h) => contrastiveLoss(h.temperature),
      metrics: () => ({}),
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h, data) => settingsOf(h, data, 'simclr'),
      verbs: (model, state, _data, h) => verbsOf(model as JointEmbedding, state, h),
      // The accuracy of the neighbours is declared only when the data has labels.
      contract: (data, h) =>
        sharedContract(
          new Contrastive(layersFor(data, h, false, makeKey(0), 'simclr'), viewOf(data, h)),
          data,
        ) as Contract<TrainState, SimclrPath>,
      query: queryOf,
    },
    complete(hyper),
  )
}

/**
 * BYOL on the trainer base, and SimSiam with `momentum: 0`: an encoder learnt from rows alone, with no other rows to
 * push against. Two views of each row go through the encoder and a projector; a predictor must say from one view's
 * projection what the target network gives the other view, and no gradient passes through the target, whose weights
 * are a moving average of the trained ones. Take those away (`predictor: false, stopGradient: false`) and the codes
 * collapse, which `ssl/spread` shows as it happens. `fit`, `transform`, `project`, `views` and `session` as for
 * {@link simclr}.
 *
 * @param hyper - Changes to {@link BYOL_DEFAULTS}.
 * @returns The estimator.
 * @reference Grill et al. (2020), Bootstrap your own latent; Chen and He (2021), Exploring simple Siamese
 *   representation learning.
 * @concept self-supervised-learning
 * @index estimator BYOL and SimSiam: an encoder learnt without labels and without negatives.
 * @example
 * ```ts
 * import { byol } from 'omai-engine/networks'
 * const x = [[0, 0], [0.1, 0], [1, 1], [0.9, 1], [0, 1], [0.1, 0.9], [1, 0], [0.9, 0.1]]
 * const model = byol({ code: 4, hidden: [8], projection: 3, epochs: 2 }).fit({ x })
 * model.transform(x).shape // => [8, 4]
 * ```
 */
export function byol(hyper: Partial<ByolHyper> = {}): ByolEstimator {
  checkOptions('byol', hyper, {
    momentum: 'number',
    predictor: 'boolean',
    stopGradient: 'boolean',
    code: 'number',
    hidden: 'any',
    projectionHidden: 'number',
    projection: 'number',
    activation: ['relu', 'tanh', 'logistic'],
    normalisation: ['none', 'batch', 'layer'],
    views: 'any',
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  const complete = (h: Partial<ByolHyper>): ByolHyper => completed({ ...BYOL_DEFAULTS, ...h })
  const network = (data: LearnData, h: ByolHyper, key: Key): Bootstrap => {
    if (!(h.momentum >= 0 && h.momentum <= 1)) throw new OmaiError('value', 'byol: momentum must be in [0, 1]')
    return new Bootstrap(layersFor(data, h, h.predictor, key, 'byol'), viewOf(data, h), h.momentum, h.stopGradient)
  }
  return observableTrainer<
    ByolHyper,
    ByolPath,
    SelfSupervisedVerbs,
    RegressorAnswers & TransformerAnswers,
    ByolFitChannels,
    SelfSupervisedPredictChannels
  >(
    {
      name: 'byol',
      kind: 'transformer',
      defaults: BYOL_DEFAULTS,
      channels: { fit: BYOL_FIT, predict: SELF_SUPERVISED_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          ...knobs(h),
          momentum: real(0, 1, { default: h.momentum, label: 'target momentum' }),
          predictor: bool({ default: h.predictor, label: 'predictor' }),
          stopGradient: bool({ default: h.stopGradient, label: 'stop gradient' }),
        }),
      model: network,
      source: (data) => ({ x: data.x }),
      objective: () => bootstrapLoss,
      metrics: () => ({}),
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h, data) => settingsOf(h, data, 'byol'),
      verbs: (model, state, _data, h) => verbsOf(model as JointEmbedding, state, h),
      contract: (data, h): Contract<TrainState, ByolPath> => {
        const model = network(data, h, makeKey(0))
        return {
          ...sharedContract(model, data),
          'byol/targetGap': derived<TrainState>({
            description: 'distance of the target’s weights from the trained ones, relative',
            compute: (s) => targetGap(model, s),
          }),
        } as Contract<TrainState, ByolPath>
      },
      query: queryOf,
    },
    complete(hyper),
  )
}

/** The relative distance of the target's weights from the trained ones; 0 without a moving average. */
function targetGap(model: Bootstrap, s: State): number {
  const held = (s.buffers['target'] ?? undefined) as Params | undefined
  if (held === undefined) return 0
  const online = layersBetween(s.params, 0, model.projectionDepth)
  const a = Object.values(treePaths(online))
  const b = Object.values(treePaths(held))
  let gap = 0
  let size = 0
  for (let i = 0; i < a.length; i++) {
    gap += Number(toFlat(sum(square(sub(a[i] as Value, b[i] as Value))))[0])
    size += Number(toFlat(sum(square(a[i] as Value)))[0])
  }
  return Math.sqrt(gap / Math.max(size, 1e-300))
}
