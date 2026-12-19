/**
 * A metric learnt with a network: rows of one class are to lie close and rows of different classes apart, so that the
 * nearest neighbours of a new row, even of a class never seen in training, are rows like it. Each step draws a batch with
 * several rows of each of several classes and takes the `loss` slot (`metricLosses`): a triplet loss on mined triplets
 * (all, batch-hard or semi-hard), the supervised contrastive loss, or a proxy loss (ProxyNCA, Proxy-Anchor), in which
 * each training class is a learnt vector and nothing is mined. How it goes wrong: mining too hard can collapse every
 * row to one point (`metric/spread`), mining too easy leaves nothing to learn (`metric/active` near 0), and a code that
 * only separates the classes it saw does not carry over (compare `recall` on held-out classes).
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError, range } from '../base/index.ts'
import { type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import {
  classBalancedBatch,
  type MiningStrategy,
  minedTripletLoss,
  mineTriplets,
  proxyAnchor,
  proxyNca,
  supervisedContrastive,
  tripletViolations,
} from '../losses/index.ts'
import { hitRate } from '../metrics/index.ts'
import { mlp, type Params, ReLU, Tanh } from '../nn/index.ts'
import { cdist } from '../numerics/geometry/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import {
  bool,
  choice,
  completeOption,
  dict,
  int,
  type Option,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../space/index.ts'
import {
  arange,
  asTensor,
  cast,
  div,
  equal,
  eye,
  floor,
  greater,
  item,
  maximum,
  mean,
  mul,
  reshape,
  searchsorted,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  topk,
  unique,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  onceChannel,
  onlyWhen,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const WHO = 'metricEncoder'

/** One way of training a metric on a batch. */
export interface MetricLoss {
  /** Whether each training class has a learnt vector of its own. */
  readonly proxies: boolean
  /** The triplets it mines and their margin, for a triplet loss. */
  readonly mining?: { readonly strategy: MiningStrategy; readonly margin: number }
  /** The loss of a batch's codes `[b, code]` with their classes `[b]`, and the classes' vectors when it has them. */
  readonly loss: (codes: Value, labels: Tensor, proxies?: Value) => Value
}

/** What a kind of metric loss asks of the run. */
export interface MetricLossProperties {
  readonly proxies: boolean
}

const margin = () => ({ margin: real(0, 2, { default: 0.2, label: 'margin' }) })

const tripletOption = (description: string, strategy: MiningStrategy): Option<MetricLoss, MetricLossProperties> => ({
  description,
  properties: { proxies: false },
  space: dict(margin()),
  make: (k) => {
    const mining = { strategy, margin: Number(k['margin']) }
    // The encoder has already made the codes unit vectors, or been told not to.
    return { proxies: false, mining, loss: (z, y) => minedTripletLoss(z, y, { ...mining, normalise: false }) }
  },
})

const supervisedContrastiveOption: Option<MetricLoss, MetricLossProperties> = {
  description: 'each row finds the others of its class among the whole batch',
  properties: { proxies: false },
  space: dict({ temperature: real(0.01, 5, { log: true, default: 0.1, label: 'temperature' }) }),
  make: (k) => {
    const temperature = Number(k['temperature'])
    return {
      proxies: false,
      loss: (z, y) => supervisedContrastive(z, y, { temperature, baseTemperature: temperature }),
    }
  },
}

const proxyNcaOption: Option<MetricLoss, MetricLossProperties> = {
  description: 'classify each row among one learnt vector per class',
  properties: { proxies: true },
  space: dict({ scale: real(0.1, 100, { log: true, default: 9, label: 'scale' }) }),
  make: (k) => ({ proxies: true, loss: (z, y, p) => proxyNca(z, p as Value, y, { scale: Number(k['scale']) }) }),
}

const proxyAnchorOption: Option<MetricLoss, MetricLossProperties> = {
  description: 'each class vector pulls its rows in and pushes all others out, the hardest most',
  properties: { proxies: true },
  space: dict({
    scale: real(0.1, 100, { log: true, default: 32, label: 'scale' }),
    margin: real(0, 2, { default: 0.1, label: 'margin' }),
  }),
  make: (k) => ({
    proxies: true,
    loss: (z, y, p) => proxyAnchor(z, p as Value, y, { scale: Number(k['scale']), margin: Number(k['margin']) }),
  }),
}

/**
 * The losses a metric is learnt with: `semiHard` (default), `batchHard` and `batchAll` (triplet losses with those
 * miners), `supervisedContrastive`, `proxyNca` and `proxyAnchor`.
 *
 * @index table Metric losses: mined triplets, supervised contrastive, ProxyNCA, Proxy-Anchor.
 * @example
 * ```ts
 * import { metricLosses } from 'omai-engine/networks'
 * metricLosses.names // => ['semiHard', 'batchHard', 'batchAll', 'supervisedContrastive', 'proxyNca', 'proxyAnchor']
 * metricLosses.make({ kind: 'proxyNca', scale: 3 }).proxies // => true
 * ```
 */
export const metricLosses: OptionTable<MetricLoss, MetricLossProperties> = optionTable(
  {
    semiHard: tripletOption('triplets whose negative lies just beyond the positive', 'semiHard'),
    batchHard: tripletOption('each anchor with its farthest positive and nearest negative', 'hard'),
    batchAll: tripletOption('every triplet of the batch that breaks the margin', 'all'),
    supervisedContrastive: supervisedContrastiveOption,
    proxyNca: proxyNcaOption,
    proxyAnchor: proxyAnchorOption,
  },
  { default: 'semiHard', label: 'metric loss' },
)

/**
 * The share of rows that find one of their own class among their `k` nearest other rows, by the Euclidean distance of
 * their codes: recall at k as metric learning reports it.
 *
 * @param codes - One code per row `[n, d]`.
 * @param labels - The class of each row `[n]`.
 * @param k - How many neighbours (default 1).
 * @returns The share, in [0, 1].
 * @concept metric-learning
 * @index function Retrieval recall at k of codes, leaving each row out in turn.
 * @example
 * ```ts
 * import { retrievalRecall } from 'omai-engine/networks'
 * retrievalRecall([[0], [1], [5], [1.5]], [0, 0, 1, 1]) // => 0.5
 * ```
 */
export function retrievalRecall(codes: TensorLike, labels: TensorLike, k = 1): number {
  const z = asTensor(codes, 'float64') as Tensor
  const n = z.shape[0] ?? 0
  const y = asTensor(labels) as Tensor
  if (z.shape.length !== 2 || y.shape.length !== 1 || y.shape[0] !== n)
    throw new OmaiError('shape', 'retrievalRecall: codes [n, d] and one label for each row')
  const others = sub(1, eye(n))
  const alike = mul(cast(equal(reshape(y, [n, 1]), reshape(y, [1, n])), 'float64'), others)
  // A row is not its own neighbour: it is ranked behind all the others.
  const closeness = where(greater(others, 0), mul(cdist(z, z), -1), -1e300)
  return hitRate(alike as Tensor, closeness as Tensor, { k }).estimate.value
}

/** The hyperparameters of {@link metricEncoder}. */
export interface MetricEncoderHyper {
  /** A `metricLosses` option (default semi-hard triplets). */
  readonly loss: SpaceValue
  /** The width of the code (default 16). */
  readonly code: number
  /** The hidden widths (default `[64]`). */
  readonly hidden: readonly number[]
  readonly activation: 'relu' | 'tanh'
  /** Whether codes are scaled to unit length, as the losses compare them (default true). */
  readonly normalise: boolean
  /** Classes in each batch (default 8; all of them if there are fewer). */
  readonly classesPerBatch: number
  /** Rows of each of those classes (default 8). */
  readonly perClass: number
  /** Gradient steps (default 300). */
  readonly steps: number
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/**
 * The defaults of {@link metricEncoder}.
 *
 * @example
 * ```ts
 * import { METRIC_ENCODER_DEFAULTS } from 'omai-engine/networks'
 * METRIC_ENCODER_DEFAULTS.code // => 16
 * ```
 */
export const METRIC_ENCODER_DEFAULTS: MetricEncoderHyper = {
  loss: { kind: 'semiHard' },
  code: 16,
  hidden: [64],
  activation: 'relu',
  normalise: true,
  classesPerBatch: 8,
  perClass: 8,
  steps: 300,
  optimiser: { kind: 'adam' },
  learningRate: 0.003,
}

/** What a metric's training can report. The reference rows are up to 256 spread over the training data. */
export interface MetricEncoderFitChannels {
  /** The loss of the step's batch. */
  readonly 'metric/loss': RealSteps
  /** The share of the step's mined triplets that break the margin (triplet losses only). */
  readonly 'metric/active': RealSteps
  /** Recall at 1 of the reference rows, each left out in turn. */
  readonly 'metric/recall1': RealSteps
  /** The mean distance between the codes of reference rows of one class, and of different classes. */
  readonly 'metric/positiveDistance': RealSteps
  readonly 'metric/negativeDistance': RealSteps
  /** The root mean squared distance of the reference codes from their mean: 0 when all coincide. */
  readonly 'metric/spread': RealSteps
  /** The codes of the reference rows `[rows, code]`. */
  readonly 'metric/embeddings': TensorSteps<'float64'>
  /** The vector of each training class `[classes, code]` (proxy losses only). */
  readonly 'metric/proxies': TensorSteps<'float64'>
}

/** The fit channels of {@link metricEncoder}. */
export const METRIC_ENCODER_FIT: ChannelTable<MetricEncoderFitChannels> = {
  'metric/loss': stepChannels.real('metric loss of the batch', 'lower'),
  'metric/active': onlyWhen('a triplet loss', stepChannels.real('share of the mined triplets that break the margin')),
  'metric/recall1': stepChannels.real('recall at 1 of the reference rows', 'higher'),
  'metric/positiveDistance': stepChannels.real('mean distance between rows of one class', 'lower'),
  'metric/negativeDistance': stepChannels.real('mean distance between rows of different classes', 'higher'),
  'metric/spread': stepChannels.real('spread of the reference codes about their mean'),
  'metric/embeddings': stepChannels.float64('codes of the reference rows', 'rows', 'code'),
  'metric/proxies': onlyWhen(
    'a proxy loss',
    stepChannels.float64('the vector of each training class', 'classes', 'code'),
  ),
}

/** What lies behind a query. */
export interface MetricEncoderPredictChannels {
  /** The code of each query `[queries, code]`. */
  readonly 'query/code': Tensor<'float64'>
}

/** The predict channels of {@link metricEncoder}. */
export const METRIC_ENCODER_PREDICT: ChannelTable<MetricEncoderPredictChannels> = {
  'query/code': onceChannel('the code of each query', valueTypes.float64(['queries', 'code'])),
}

/** A fitted metric as data. */
export type MetricEncoderParams = {
  readonly weights: Json
  readonly widths: number[]
  readonly activation: 'relu' | 'tanh'
  readonly normalise: boolean
}

/** What a fitted metric does. */
export interface MetricEncoderVerbs extends Verbs {
  /** The code of each row `[m, code]`. */
  readonly transform: (x: TensorLike) => Tensor
  readonly predict: (x: TensorLike) => Tensor
  /** For each query, the rows of the gallery nearest to it by their codes, nearest first `[queries, k]`. */
  readonly retrieve: (queries: TensorLike, gallery: TensorLike, k?: number) => Tensor
  /** {@link retrievalRecall} of the codes of labelled rows. */
  readonly recall: (data: LearnData, k?: number) => number
  /** Recall at 1. */
  readonly score: (data: LearnData) => number
}

/** The state of a training. */
export interface MetricEncoderState {
  readonly params: { readonly layers: Params; readonly proxies?: Tensor }
  readonly memory: unknown
  readonly step: number
}

/** {@link metricEncoder} with typed observables. */
export type MetricEncoder = ObservableEstimator<
  MetricEncoderHyper,
  MetricEncoderState,
  MetricEncoderParams,
  MetricEncoderVerbs,
  string,
  { readonly predicted: Tensor },
  MetricEncoderFitChannels,
  MetricEncoderPredictChannels
>

const activations = { relu: ReLU, tanh: Tanh }

const networkOf = (widths: readonly number[], activation: 'relu' | 'tanh', key?: Key) => {
  const Activation = activations[activation]
  return mlp(widths, { activation: () => new Activation(), ...(key === undefined ? {} : { key }) })
}

const unit = (z: Value): Value => div(z, sqrt(maximum(sum(square(z), 1, true), 1e-24)))

function read(data: LearnData) {
  const x = asTensor(data.x, 'float64') as Tensor
  if (x.shape.length !== 2) throw new OmaiError('shape', `${WHO}: the rows must be a matrix [n, d]`)
  const y = asTensor(requireTargets(data, WHO)) as Tensor
  if (y.shape.length !== 1 || y.shape[0] !== x.shape[0]) throw new OmaiError('shape', `${WHO}: one label a row [n]`)
  const classes = unique(y).values as Tensor
  if ((classes.shape[0] ?? 0) < 2) throw new OmaiError('value', `${WHO}: needs rows of at least two classes`)
  return { x, classes, labels: asTensor(searchsorted(classes, y), 'int32') as Tensor }
}

/** The mean of the entries of `d` where `mask` is 1. */
const meanWhere = (d: Value, mask: Value): number =>
  item(sum(mul(d, mask)) as Tensor) / Math.max(1, item(sum(mask) as Tensor))

/**
 * A network that learns a metric from labelled rows. `fit` takes the rows in `x` and their classes in `y`; it returns
 * `transform` (the codes), `retrieve` (the nearest rows of a gallery) and `recall`; `session` steps the training. The
 * test of a learnt metric is on classes held out of training, against the recall of the raw rows
 * (`retrievalRecall(x, y)`) on the same rows.
 *
 * @param hyper - Changes to {@link METRIC_ENCODER_DEFAULTS}.
 * @returns The estimator.
 * @concept metric-learning
 * @index estimator Metric learning with a network: mined triplets or proxy losses.
 * @example
 * ```ts
 * import { metricEncoder, retrievalRecall } from 'omai-engine/networks'
 * // The class is the sign of the first column; the second is noise three times as wide.
 * const x = [[-1, 3], [-1.1, -3], [-0.9, 1], [-1, -1], [1, 3], [1.1, -3], [0.9, 1], [1, -1]]
 * const y = [0, 0, 0, 0, 1, 1, 1, 1]
 * const fitted = metricEncoder({ code: 2, hidden: [], steps: 100, learningRate: 0.1 }).fit({ x, y })
 * retrievalRecall(x, y) // => 0.25
 * fitted.recall({ x, y }) // => 1
 * ```
 */
export function metricEncoder(hyper: Partial<MetricEncoderHyper> = {}): MetricEncoder {
  checkOptions('metricEncoder', hyper, {
    loss: 'any',
    code: 'number',
    hidden: 'any',
    activation: ['relu', 'tanh'],
    normalise: 'boolean',
    classesPerBatch: 'number',
    perClass: 'number',
    steps: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  const complete = (h: Partial<MetricEncoderHyper>): MetricEncoderHyper => {
    const all = { ...METRIC_ENCODER_DEFAULTS, ...h }
    return {
      ...all,
      loss: completeOption(metricLosses, all.loss),
      optimiser: completeOption(optimisers, all.optimiser),
    }
  }
  return observable<
    MetricEncoderHyper,
    MetricEncoderState,
    MetricEncoderParams,
    MetricEncoderVerbs,
    string,
    { readonly predicted: Tensor },
    MetricEncoderFitChannels,
    MetricEncoderPredictChannels
  >(
    {
      name: WHO,
      kind: 'transformer',
      defaults: METRIC_ENCODER_DEFAULTS,
      channels: { fit: METRIC_ENCODER_FIT, predict: METRIC_ENCODER_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          loss: metricLosses.space,
          code: int(1, 1024, { default: h.code, label: 'code width' }),
          activation: choice(['relu', 'tanh'], { default: h.activation, label: 'activation' }),
          normalise: bool({ default: h.normalise, label: 'unit codes' }),
          classesPerBatch: int(2, 1024, { default: h.classesPerBatch, label: 'classes per batch' }),
          perClass: int(1, 1024, { default: h.perClass, label: 'rows per class' }),
          steps: int(1, 100_000, { default: h.steps, label: 'steps' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      algorithm: (data, h, key) => {
        const { x, classes, labels } = read(data)
        const k = classes.shape[0] ?? 0
        const n = x.shape[0] ?? 0
        const widths = [x.shape[1] ?? 0, ...h.hidden, h.code]
        const net = networkOf(widths, h.activation, foldIn(key, 0))
        const method = metricLosses.make(h.loss)
        const tx: GradientTransformation = optimisers.make(h.optimiser)(h.learningRate)
        const codes = (p: MetricEncoderState['params'], rows: Value): Value => {
          const out = net.apply(p.layers, rows)
          return h.normalise ? unit(out) : out
        }
        const count = Math.min(n, 256)
        const shown = cast(floor(div(mul(arange(count), n), count)), 'int32') as Tensor
        const reference = take(x, shown, 0) as Tensor
        const referenceLabels = take(labels, shown, 0) as Tensor
        const alike = cast(equal(reshape(referenceLabels, [count, 1]), reshape(referenceLabels, [1, count])), 'float64')
        const apart = sub(1, alike)
        const together = mul(alike, sub(1, eye(count)))
        const report = Object.keys(METRIC_ENCODER_FIT)
        return {
          name: 'metric-encoder',
          config: { loss: h.loss as Json, rows: n, classes: k },
          init: () => {
            const params = {
              layers: net.params,
              ...(method.proxies ? { proxies: normal(foldIn(key, 1), [k, h.code]) as Tensor } : {}),
            }
            return { params, memory: tx.init(params), step: 0 }
          },
          step: (s, ctx) => {
            const batch = classBalancedBatch(labels, {
              classes: h.classesPerBatch,
              perClass: h.perClass,
              key: foldIn(ctx.key, 2),
            })
            const rows = take(x, batch, 0) as Tensor
            const truth = take(labels, batch, 0) as Tensor
            const lossOf = (p: MetricEncoderState['params']): Value => method.loss(codes(p, rows), truth, p.proxies)
            const { value, grad } = valueAndGrad(lossOf)(s.params)
            const u = tx.update(grad, s.memory, s.params)
            const params = applyUpdates(s.params, u.updates) as MetricEncoderState['params']
            if (report.some((path) => ctx.wants(path))) {
              if (ctx.wants('metric/loss')) ctx.log('metric/loss', item(value as Tensor))
              if (ctx.wants('metric/active') && method.mining !== undefined) {
                const z = codes(s.params, rows)
                const mined = mineTriplets(z, truth, method.mining)
                const broken = greater(tripletViolations(z, mined, method.mining.margin), 0)
                const total = mined.anchor.shape[0] ?? 0
                ctx.log('metric/active', total === 0 ? 0 : item(mean(cast(broken, 'float64')) as Tensor))
              }
              const z = codes(params, reference) as Tensor
              if (ctx.wants('metric/recall1')) ctx.log('metric/recall1', retrievalRecall(z, referenceLabels))
              const d = cdist(z, z)
              if (ctx.wants('metric/positiveDistance')) ctx.log('metric/positiveDistance', meanWhere(d, together))
              if (ctx.wants('metric/negativeDistance')) ctx.log('metric/negativeDistance', meanWhere(d, apart))
              if (ctx.wants('metric/spread')) {
                const centred = square(sub(z, mean(z, 0, true)))
                ctx.log('metric/spread', Math.sqrt(item(mean(sum(centred, 1)) as Tensor)))
              }
              if (ctx.wants('metric/embeddings')) ctx.log('metric/embeddings', z)
              if (ctx.wants('metric/proxies') && params.proxies !== undefined) ctx.log('metric/proxies', params.proxies)
            }
            return { params, memory: u.state, step: s.step + 1 }
          },
        }
      },
      maxSteps: (h) => h.steps,
      contract: () => ({
        'metric/loss': scalar({ description: 'metric loss of the batch', quantity: 'objective', direction: 'lower' }),
      }),
      params: (s, data, h) => ({
        weights: stateToJson(s.params.layers),
        widths: [read(data).x.shape[1] ?? 0, ...h.hidden, h.code],
        activation: h.activation,
        normalise: h.normalise,
      }),
      chain: (p) => {
        const net = networkOf(p.widths, p.activation)
        const weights = stateFromJson(p.weights) as Params
        return (x, step) => {
          const codes = step('query/code', () => {
            const rows = asTensor(x, 'float64') as Tensor
            if (rows.shape.length !== 2 || rows.shape[1] !== p.widths[0])
              throw new OmaiError('shape', `${WHO}: the rows must be [m, ${p.widths[0]}]`)
            const out = net.apply(weights, rows)
            return (p.normalise ? unit(out) : out) as Tensor<'float64'>
          })
          return { answers: { predicted: step('predicted', () => codes()) }, channels: { 'query/code': codes } }
        }
      },
      verbs: (p, _h, chain) => {
        const transform = (x: TensorLike): Tensor => chain(x).answers.predicted()
        const recall = (data: LearnData, k = 1): number =>
          retrievalRecall(transform(data.x), requireTargets(data, WHO), k)
        const width = p.widths.at(-1) as number
        return {
          nFeaturesIn: p.widths[0] as number,
          transform,
          predict: transform,
          featureNamesOut: () => range(width).map((i) => `code${i}`),
          retrieve: (queries: TensorLike, gallery: TensorLike, k = 1): Tensor =>
            topk(mul(cdist(transform(queries), transform(gallery)), -1), k).indices as Tensor,
          recall,
          score: (data: LearnData): number => recall(data, 1),
        }
      },
      records: () => [],
    },
    complete(hyper),
  )
}
