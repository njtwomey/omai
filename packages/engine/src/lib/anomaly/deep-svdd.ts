/**
 * Deep support vector data description (Ruff et al., 2018): a network maps the rows into a space where the training rows
 * sit as close to one centre as it can make them, and the distance to that centre is the anomaly score. It is
 * `svdd` with the kernel replaced by a learnt map. The network has no bias terms and no bounded activation, and the
 * centre is kept away from the origin, which are the conditions that stop it from mapping every row onto the centre.
 * `deepSvddAlgorithm` is the training, a step per minibatch; `deepSvdd` is the detector.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { xy } from '../data/index.ts'
import { type LearnData, matrixView } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import {
  concreteTree,
  type FitObjective,
  fitAlgorithm,
  LeakyReLU,
  type Module,
  mlp,
  type Params,
  ReLU,
  type TrainState,
} from '../nn/index.ts'
import { adam, type GradientTransformation } from '../optim/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { quantile } from '../stats/index.ts'
import {
  add,
  asTensor,
  div,
  fromStorage,
  max,
  maximum,
  mean,
  min,
  mul,
  ones,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  treeLeaves,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  decodeState,
  derived,
  encodeState,
  type Steps,
  stateFromJson,
  stateToJson,
} from '../trace/index.ts'
import { vector } from './_chains.ts'
import { type DetectorFit, fittedDetector } from './_fitted-detector.ts'
import { DEEP_SVDD_FIT, DEEP_SVDD_PREDICT, type DeepSvddFitChannels, type DeepSvddPredictChannels } from './channels.ts'
import { contaminationSpace, type FittedDetector } from './combine.ts'

/** What is minimised: every row drawn to the centre, or a sphere that leaves the share `nu` of the rows outside. */
export type SvddObjective = 'one-class' | 'soft-boundary'

/** The options of {@link deepSvddAlgorithm}. */
export interface DeepSvddOptions {
  /** The map, from features to the output space; give it no bias terms and no bounded activation. */
  readonly model: Module
  /** The optimiser (default Adam at 1e-3). */
  readonly optimizer?: GradientTransformation
  /** Passes over the data. */
  readonly epochs: number
  /** Rows of a minibatch (default all of them). */
  readonly batchSize?: number
  /** Default `one-class`. */
  readonly objective?: SvddObjective
  /** The share of rows the soft boundary leaves outside, in (0, 1] (default 0.1). */
  readonly nu?: number
  /** The weight `lambda` of `lambda / 2 * sum(W^2)` (default 1e-6). */
  readonly weightDecay?: number
  /** A coordinate of the centre nearer 0 than this is moved out to it (default 0.1). */
  readonly centreEps?: number
  /** Shuffling keys derive from this (default key(0)). */
  readonly key?: Key
}

/** The state of a deep SVDD training: the network's, and the centre it is drawn to. */
export type DeepSvddState = TrainState & { readonly centre: readonly number[] }

/** The squared distance of each output to the centre `[rows]`. */
const distances = (z: TensorLike, centre: Tensor): Tensor => sum(square(sub(z, centre)), 1) as Tensor

/** The centre: the mean output of the untrained network, each coordinate at least `eps` from 0. */
function centreOf(model: Module, x: Tensor, eps: number): number[] {
  const out = model.apply(model.params, x, { train: false, buffers: model.buffers }) as Tensor
  return toFlat(mean(out, 0) as Tensor).map((v) => (Math.abs(v) >= eps ? v : v < 0 ? -eps : eps))
}

/**
 * The training of deep SVDD as an algorithm: one step per minibatch, `loss` the objective at that step. The centre is
 * the mean output of the untrained network over the rows and does not move. With `soft-boundary` the squared radius is
 * set at every step to the `1 - nu` quantile of the batch's squared distances, its minimiser for fixed weights.
 *
 * @param x - The training rows `[n, d]`.
 * @param options - The network and the knobs.
 * @returns The algorithm; its state holds the parameters and the centre.
 * @throws OmaiError `value` when `nu` is outside (0, 1].
 * @index algorithm Train deep SVDD: rows drawn to a centre by a network.
 * @example
 * ```ts
 * import { deepSvddAlgorithm } from 'omai-engine/anomaly'
 * import { mlp } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = mlp([2, 4, 1], { key: key(0), bias: false })
 * const training = deepSvddAlgorithm([[0, 1], [1, 0], [1, 1], [0, 0]], { model, epochs: 5 })
 * const { state, steps } = runAlgorithm(training, { maxSteps: 100 })
 * ;[steps, state.centre.length] // => [5, 1]
 * ```
 */
export function deepSvddAlgorithm(x: TensorLike, options: DeepSvddOptions): Algorithm<DeepSvddState> {
  const kind = options.objective ?? 'one-class'
  const nu = options.nu ?? 0.1
  if (!(nu > 0 && nu <= 1)) throw new OmaiError('value', `deepSvddAlgorithm: nu must be in (0, 1], got ${nu}`)
  const decay = options.weightDecay ?? 1e-6
  const rows = asTensor(x) as Tensor
  const centre = centreOf(options.model, rows, options.centreEps ?? 0.1)
  const c = vector(centre)
  const objective: FitObjective = (params, batch, scope) => {
    const d2 = distances(scope.apply(params, batch.x), c)
    if (kind === 'one-class') return mean(d2)
    const radius2 = quantile(concreteTree(d2) as Tensor, 1 - nu)
    return add(radius2, div(mean(maximum(sub(d2, radius2), 0)), nu))
  }
  const inner = fitAlgorithm(options.model, xy(rows, rows), {
    objective,
    optimizer: options.optimizer ?? adam({ learningRate: 1e-3 }),
    epochs: options.epochs,
    ...(options.batchSize === undefined ? {} : { batchSize: options.batchSize }),
    ...(options.key === undefined ? {} : { key: options.key }),
    penalty: (params: Params) =>
      mul(
        decay / 2,
        treeLeaves(params).reduce((total, w) => add(total, sum(square(w))), sum(0)),
      ),
  }) as unknown as Algorithm<TrainState>
  return {
    ...(inner as unknown as Algorithm<DeepSvddState>),
    name: 'deepSvdd',
    init: (k, watching) => ({ ...inner.init(k, watching), centre }),
    step: (s, ctx) => ({ ...inner.step(s, ctx), centre: s.centre }),
    serialise: (s) => ({ state: encodeState(inner, s), centre: [...s.centre] }),
    deserialise: (j) => {
      const saved = j as { readonly state: Json; readonly centre: number[] }
      return { ...decodeState(inner, saved.state), centre: saved.centre }
    },
  }
}

/** The hyperparameters of {@link deepSvdd}. */
export interface DeepSvddHyper {
  /** Coordinates of the output space (default 2). */
  readonly code: number
  /** Widths of the hidden layers (default `[16, 8]`; `[]` is a linear map). */
  readonly hidden: readonly number[]
  readonly activation: 'leaky-relu' | 'relu'
  /** Default `one-class`. */
  readonly objective: SvddObjective
  /** The share of rows the soft boundary leaves outside (default 0.1). */
  readonly nu: number
  /** Default 1e-6. */
  readonly weightDecay: number
  /** Default 100. */
  readonly epochs: number
  /** Default 32. */
  readonly batchSize: number
  /** Adam's (default 1e-3). */
  readonly learningRate: number
  /** `minmax` (default) brings each feature to [0, 1] by the training range first; `none` takes rows as they are. */
  readonly scale: 'minmax' | 'none'
  /** The fraction of training rows flagged, which sets the threshold (default 0.1). */
  readonly contamination: number
  /** `radius` flags what is outside the sphere of the soft boundary instead (default `contamination`). */
  readonly threshold: 'contamination' | 'radius'
}

const DEFAULTS: DeepSvddHyper = {
  code: 2,
  hidden: [16, 8],
  activation: 'leaky-relu',
  objective: 'one-class',
  nu: 0.1,
  weightDecay: 1e-6,
  epochs: 100,
  batchSize: 32,
  learningRate: 1e-3,
  scale: 'minmax',
  contamination: 0.1,
  threshold: 'contamination',
}

/** The fitted network of a {@link deepSvdd}. */
export type DeepSvddModel = {
  readonly network: Json
  readonly features: number
  readonly centre: number[]
  /** A row goes into the network as `(row - lower) / range`, feature by feature. */
  readonly lower: number[]
  readonly range: number[]
}

/** The squared radius the soft-boundary scores are measured from (0 for the one-class objective). */
export type DeepSvddCalibration = {
  readonly radius2: number
}

const WHO = 'deepSvdd'

/** The network of the hyperparameters: linear layers without bias terms. */
function network(d: number, h: DeepSvddHyper, key: Key): Module {
  const activation = h.activation === 'relu' ? () => new ReLU() : () => new LeakyReLU()
  return mlp([d, ...h.hidden, h.code], { activation, key, bias: false }) as unknown as Module
}

const rowsOf = (x: TensorLike, features?: number): Tensor => {
  const view = matrixView(x, WHO, features === undefined ? { minSamples: 2 } : { nFeatures: features })
  return fromStorage(view.data, [view.n, view.d], 'float64') as Tensor
}

/** The shift and width that bring the training rows into the network (nothing for `scale: 'none'`). */
function scalingOf(rows: Tensor, h: DeepSvddHyper): { readonly lower: number[]; readonly range: number[] } {
  const d = rows.shape[1] ?? 1
  if (h.scale === 'none') return { lower: toFlat(zeros([d])), range: toFlat(ones([d])) }
  const lower = min(rows, 0) as Tensor
  // A constant feature has no range to divide by.
  const range = toFlat(sub(max(rows, 0), lower) as Tensor).map((w) => (w > 0 ? w : 1))
  return { lower: toFlat(lower), range }
}

const scaled = (rows: Tensor, by: { readonly lower: number[]; readonly range: number[] }): Tensor =>
  div(sub(rows, vector(by.lower)), vector(by.range)) as Tensor

/** Where a fitted network puts rows. */
function embedding(model: DeepSvddModel, h: DeepSvddHyper): (rows: Tensor) => Tensor {
  const net = network(model.features, h, makeKey(0))
  const params = stateFromJson(model.network) as Params
  return (rows) => net.apply(params, scaled(rows, model), { train: false, buffers: net.buffers }) as Tensor
}

const radius2Of = (d2: Tensor, h: DeepSvddHyper): number =>
  h.objective === 'soft-boundary' ? quantile(d2, 1 - h.nu) : 0

/** The detector's fit: the training, what it writes and the model a state holds. */
function fitOf(data: LearnData, h: DeepSvddHyper): DetectorFit<DeepSvddState, DeepSvddModel> {
  const given = rowsOf(data.x)
  const scaling = scalingOf(given, h)
  const rows = scaled(given, scaling)
  const d = rows.shape[1] ?? 1
  const seen = new WeakMap<object, { z: Tensor; d2: Tensor }>()
  let shape: Module | undefined
  const outputs = (s: DeepSvddState): { z: Tensor; d2: Tensor } => {
    const known = seen.get(s)
    if (known !== undefined) return known
    shape ??= network(d, h, makeKey(0))
    const z = shape.apply(s.params, rows, { train: false, buffers: s.buffers }) as Tensor
    const made = { z, d2: distances(z, vector(s.centre)) }
    seen.set(s, made)
    return made
  }
  return {
    algorithm: (key) =>
      deepSvddAlgorithm(rows, {
        model: network(d, h, key),
        optimizer: adam({ learningRate: h.learningRate }),
        epochs: h.epochs,
        batchSize: h.batchSize,
        objective: h.objective,
        nu: h.nu,
        weightDecay: h.weightDecay,
        key,
      }),
    contract: () => ({
      'svdd/meanDistance': derived<DeepSvddState>({
        description: DEEP_SVDD_FIT['svdd/meanDistance'].description,
        compute: (s) => Number(toFlat(mean(outputs(s).d2) as Tensor)[0]),
      }),
      'svdd/radius2': derived<DeepSvddState>({
        description: DEEP_SVDD_FIT['svdd/radius2'].description,
        compute: (s) => radius2Of(outputs(s).d2, h),
      }),
      'svdd/embedding': derived<DeepSvddState>({
        description: DEEP_SVDD_FIT['svdd/embedding'].description,
        cost: 'dear',
        compute: (s) => outputs(s).z,
      }),
    }),
    model: (s) => ({ network: stateToJson(s.params), features: d, centre: [...s.centre], ...scaling }),
  }
}

/** The type of {@link deepSvdd}. */
export type DeepSvdd = FittedDetector<
  DeepSvddHyper,
  DeepSvddState,
  DeepSvddModel,
  DeepSvddCalibration,
  object,
  DeepSvddFitChannels,
  DeepSvddPredictChannels
>

/**
 * Deep SVDD as an outlier detector. The score of a row is its squared distance to the centre in the output space
 * (`one-class`), or that distance less the squared radius (`soft-boundary`, positive outside the sphere).
 *
 * Each feature is brought to [0, 1] by the training range first, as the paper does with pixels. A network without bias
 * terms keeps the origin where it is, so rows centred on 0 cannot all be drawn to one centre; `scale: 'none'` takes
 * the rows as they are. Trained long on data with no structure, the map can collapse towards the centre: watch
 * `svdd/meanDistance` and `detector/scores`. The paper's pretraining of the network as an autoencoder is not done.
 *
 * @param hyper - The knobs; see {@link DeepSvddHyper}.
 * @returns The estimator, of kind `outlier`.
 * @throws OmaiError `value` for a bad `contamination`, or `threshold: 'radius'` without the soft boundary.
 * @index estimator Deep SVDD: distance to a centre under a learnt map.
 * @example
 * ```ts
 * import { deepSvdd } from 'omai-engine/anomaly'
 * import { key } from 'omai-engine/random'
 * const x = [[0, 1], [1, 0], [1, 1], [0, 0], [0.5, 0.5], [0.2, 0.8]]
 * const detector = deepSvdd({ epochs: 20, contamination: 0.2 }).fit({ x }, { key: key(0) })
 * detector.anomalyScores([[0.5, 0.5], [9, -9]]).shape // => [2]
 * ```
 */
export function deepSvdd(hyper: Partial<DeepSvddHyper> = {}): DeepSvdd {
  checkOptions('deep-svdd', hyper, {
    code: 'number',
    hidden: 'any',
    activation: ['relu', 'leaky-relu'],
    objective: ['one-class', 'soft-boundary'],
    nu: 'number',
    weightDecay: 'number',
    epochs: 'number',
    batchSize: 'number',
    learningRate: 'number',
    scale: ['minmax', 'none'],
    contamination: 'number',
    threshold: ['contamination', 'radius'],
  })
  const full: DeepSvddHyper = { ...DEFAULTS, ...hyper }
  if (full.threshold === 'radius' && full.objective !== 'soft-boundary')
    throw new OmaiError('value', "deepSvdd: threshold 'radius' needs objective 'soft-boundary'")
  return fittedDetector<
    DeepSvddHyper,
    DeepSvddState,
    DeepSvddModel,
    DeepSvddCalibration,
    object,
    DeepSvddFitChannels,
    DeepSvddPredictChannels
  >(
    {
      name: 'deep-svdd',
      defaults: full,
      hyperSpace: (h) =>
        dict({
          code: int(1, 64, { default: h.code, label: 'output width' }),
          activation: choice(['leaky-relu', 'relu'], { default: h.activation, label: 'activation' }),
          objective: choice(['one-class', 'soft-boundary'], { default: h.objective, label: 'objective' }),
          nu: real(0.01, 1, { default: h.nu, label: 'nu' }),
          epochs: int(1, 1000, { default: h.epochs }),
          batchSize: int(1, 1024, { default: h.batchSize, label: 'batch size' }),
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
          contamination: contaminationSpace(h.contamination),
        }),
      channels: { fit: DEEP_SVDD_FIT, predict: DEEP_SVDD_PREDICT },
      fit: fitOf,
      maxSteps: () => 1_000_000,
      features: (data) => asTensor(data.x).shape[1] ?? 1,
      calibrate: (model, data, h) => ({
        radius2: radius2Of(distances(embedding(model, h)(rowsOf(data.x)), vector(model.centre)), h),
      }),
      score: (model, calibration, h) => {
        const embed = embedding(model, h)
        const centre = vector(model.centre)
        return (x: TensorLike, step: Steps) => {
          const rows = step('rows', () => rowsOf(x, model.features))
          const z = step('embed', () => embed(rows()) as Tensor<'float64'>)
          const d2 = step('distance', () => distances(z(), centre) as Tensor<'float64'>)
          const scores = step('score', () => toFlat(d2()).map((v) => v - calibration.radius2))
          return { scores, channels: { 'query/embedding': z, 'query/distance': d2 } }
        }
      },
      ...(full.threshold === 'radius' ? { threshold: () => 0 } : {}),
      evidence: (model, _calibration, data, h) => ({
        name: 'squared distance to the centre',
        values: toFlat(distances(embedding(model, h)(rowsOf(data.x)), vector(model.centre))),
      }),
    },
    full,
  )
}
