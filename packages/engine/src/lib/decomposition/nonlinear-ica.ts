/**
 * Nonlinear independent component analysis by contrastive learning: a network is trained to tell something that is
 * only possible if it has undone the mixing. Time-contrastive learning classifies which segment of a nonstationary
 * series each row came from; permutation-contrastive learning tells a pair of neighbouring rows from a pair of rows
 * drawn at random; generalised contrastive learning tells a row with its own auxiliary variable from a row with
 * another's. The features of the network are then the sources, up to what the theory leaves open.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import {
  type Chain,
  matrixView,
  type ObservableEstimator,
  observable,
  type TransformerAnswers,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { adam, applyUpdates } from '../optim/index.ts'
import { foldIn, type Key, normal, randint } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  abs,
  add,
  argmax,
  asTensor,
  cast,
  div,
  equal,
  fromStorage,
  greater,
  item,
  less,
  logSoftmax,
  matmul,
  max,
  maximum,
  mean,
  mul,
  neg,
  primalOf,
  reshape,
  softplus,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  takeAlongAxis,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channelSchema,
  divergedIfNotFinite,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'
import { fastIca } from './ica.ts'

/** Which contrast the network learns. */
export type ContrastiveTask = 'time' | 'permutation' | 'auxiliary'

/** The data of a contrastive fit. */
export interface ContrastiveData {
  /** The observations `[n, d]`, in time order for the time and permutation contrasts. */
  readonly x: TensorLike
  /**
   * For `time`, the segment of each row `[n]`; for `auxiliary`, the auxiliary variable `[n]` or `[n, q]`; for
   * `permutation`, unused.
   */
  readonly u?: TensorLike | undefined
}

/** The options of {@link contrastiveIcaAlgorithm}. */
export interface ContrastiveIcaOptions {
  readonly task?: ContrastiveTask
  /** The number of features, one per source (default the number of columns). */
  readonly components?: number | undefined
  /** The widths of the hidden layers (default two of `4 d`). */
  readonly hidden?: readonly number[] | undefined
  /** Adam steps (default 1500). */
  readonly steps?: number
  /** Rows per step (default 256). */
  readonly batchSize?: number
  /** Adam's learning rate (default 0.01). */
  readonly learningRate?: number
}

type Layer = { readonly w: Tensor; readonly b: Tensor }
type Net = { readonly layers: Layer[]; readonly head: Tensor[] }

/** The state of {@link contrastiveIcaAlgorithm}. */
export interface ContrastiveIcaState {
  readonly net: Net
  readonly optimiser: unknown
  /** The loss of the last batch. */
  readonly loss: number
  /** The share of the last batch the network told apart correctly. */
  readonly accuracy: number
  /** The norm of the loss's gradient on the last batch. */
  readonly gradNorm: number
  readonly iteration: number
  /** The key of the linear ICA that unmixes the learned features at the end, drawn from the init key. */
  readonly unmix: Key
}

/** What every step of {@link contrastiveIcaAlgorithm} can report. */
export interface ContrastiveIcaChannels {
  readonly loss: RealSteps
  readonly accuracy: RealSteps
  readonly gradNorm: RealSteps
  readonly features: TensorSteps<'float64'>
}

/**
 * The channels of {@link contrastiveIcaAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { contrastiveIcaChannels } from 'omai-engine/decomposition'
 * Object.keys(contrastiveIcaChannels) // => ['loss', 'accuracy', 'gradNorm', 'features']
 * ```
 */
export const contrastiveIcaChannels: ChannelTable<ContrastiveIcaChannels> = {
  loss: stepChannels.real('cross-entropy of the contrast on the batch', 'lower', 'objective'),
  accuracy: stepChannels.real('share of the batch told apart correctly', 'higher'),
  gradNorm: stepChannels.real('norm of the gradient of the loss on the batch', 'lower', 'stationarity'),
  features: withRole('state', stepChannels.float64('the features of every row', 'rows', 'components')),
}

/** Rows through the layers, with a leaky rectifier between them. */
function encode(layers: readonly { readonly w: Value; readonly b: Value }[], x: Value): Value {
  let h = x
  for (const [l, { w, b }] of layers.entries()) {
    h = add(matmul(h, w), b)
    if (l < layers.length - 1) h = maximum(h, mul(h, 0.2))
  }
  return h
}

/** Standardised columns, with the centre and spread that made them. */
function standardise(x: TensorLike, who: string): { x: Tensor; centre: Tensor; spread: Tensor; n: number; d: number } {
  const m = matrixView(x, who, { minSamples: 4 })
  const raw = fromStorage(m.data, [m.n, m.d], 'float64') as Tensor
  const centre = mean(raw, 0) as Tensor
  // Taken relative to the largest deviation first, so that squaring cannot overflow.
  const off = sub(raw, centre) as Tensor
  const largest = item(max(abs(off))) || 1
  const deviation = mul(sqrt(mean(square(div(off, largest)), 0)), largest) as Tensor
  // A constant column is only centred.
  const spread = where(equal(deviation, 0) as Tensor, 1, deviation) as Tensor
  return { x: div(sub(raw, centre), spread) as Tensor, centre, spread, n: m.n, d: m.d }
}

/**
 * Contrastive learning of a nonlinear ICA as an {@link Algorithm}: each step draws a batch, forms the contrast of the
 * task and takes an Adam step on its cross-entropy. The features of all rows are a channel, so their approach to the
 * sources can be watched.
 *
 * With `task: 'time'` the features are absolute values and a linear layer classifies the segment (Hyvarinen and Morioka
 * 2016): they recover `|s|` up to a linear map, which {@link fastIca} then undoes. With `'permutation'` the score of a
 * pair `(x_t, x_{t-1})` is `sum_i -|a_i h_i(x_t) + b_i h_i(x_{t-1}) + c_i|` (Hyvarinen and Morioka 2017). With
 * `'auxiliary'` the score of `(x, u)` is `sum_i h_i(x) (W u)_i + |h_i(x)| (V u)_i + v' u` (Hyvarinen, Sasaki and Turner
 * 2019).
 *
 * @param data - The observations and, for the time and auxiliary contrasts, the segment or auxiliary variable.
 * @param options - See {@link ContrastiveIcaOptions}.
 * @returns The algorithm.
 * @throws OmaiError `value` for a task without what it contrasts, or sizes below 1.
 * @index algorithm Nonlinear ICA by time, permutation or auxiliary-variable contrastive learning.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { nonstationaryMixture } from 'omai-engine/datasets'
 * import { contrastiveIcaAlgorithm } from 'omai-engine/decomposition'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const { data } = generate(nonstationaryMixture, { knobs: { n: 256, segments: 4 } })
 * const run = runAlgorithm(contrastiveIcaAlgorithm({ x: data.x, u: data.y }, { steps: 50 }), { maxSteps: 60, seed: 0 })
 * run.state.loss < Math.log(4) // => true
 * ```
 */
export function contrastiveIcaAlgorithm(
  data: ContrastiveData,
  options: ContrastiveIcaOptions = {},
): Algorithm<ContrastiveIcaState, keyof ContrastiveIcaChannels> {
  const task = options.task ?? 'time'
  const who = 'contrastiveIca'
  const view = standardise(data.x, who)
  const { n, d } = view
  const m = options.components ?? d
  const hidden = options.hidden ?? [4 * d, 4 * d]
  const steps = options.steps ?? 1500
  const batch = Math.min(options.batchSize ?? 256, n)
  if (![m, batch, steps, ...hidden].every((v) => Number.isInteger(v) && v >= 1))
    throw new OmaiError('value', `${who}: the sizes and the number of steps are positive integers`)
  if (task !== 'permutation' && data.u === undefined)
    throw new OmaiError('value', `${who}: the ${task} contrast needs u`)

  const u = task === 'permutation' ? undefined : (asTensor(data.u as TensorLike) as Tensor)
  if (u !== undefined && u.shape[0] !== n) throw new OmaiError('shape', `${who}: u needs one entry per row`)
  // The time contrast reads u as labels 0..T-1; the auxiliary one as a matrix.
  const labels = task === 'time' ? (cast(u as Tensor, 'int32') as Tensor) : undefined
  const classes = labels === undefined ? 0 : Math.max(...(toFlat(labels) as number[])) + 1
  const aux =
    task === 'auxiliary'
      ? standardise(u?.shape.length === 1 ? (reshape(u as Tensor, [n, 1]) as Tensor) : (u as Tensor), who).x
      : undefined
  const q = aux?.shape[1] ?? 0

  const optimiser = adam({ learningRate: options.learningRate ?? 0.01 })
  const widths = [d, ...hidden, m]
  const initial = (seed: Key): Net => {
    const layers = widths.slice(1).map((out, l) => {
      const into = widths[l] as number
      return {
        w: mul(normal(foldIn(seed, l), [into, out]), Math.sqrt(2 / into)) as Tensor,
        b: zeros([out]) as Tensor,
      }
    })
    const draw = (i: number, shape: number[]): Tensor => mul(normal(foldIn(seed, 100 + i), shape), 0.1) as Tensor
    const head =
      task === 'time'
        ? [draw(0, [m, classes]), zeros([classes]) as Tensor]
        : task === 'permutation'
          ? [draw(0, [m]), draw(1, [m]), draw(2, [m]), zeros([1]) as Tensor]
          : [draw(0, [q, m]), draw(1, [q, m]), draw(2, [m]), draw(3, [m]), draw(4, [q, 1]), zeros([1]) as Tensor]
    return { layers, head }
  }

  /** The loss and accuracy of one batch: rows `at`, and for the paired contrasts the rows `other` they are set against. */
  const contrast = (net: Net, at: Tensor, other: Tensor): { loss: Value; accuracy: number } => {
    const h = encode(net.layers, take(view.x, at, 0) as Tensor)
    if (task === 'time') {
      const [a, c] = net.head as [Tensor, Tensor]
      const scores = add(matmul(abs(h), a), c)
      const truth = take(labels as Tensor, at, 0) as Tensor<'int32'>
      const chosen = takeAlongAxis(logSoftmax(scores, 1) as Tensor, reshape(truth, [batch, 1]) as Tensor<'int32'>, 1)
      const right = item(mean(where(equal(argmax(primalOf(scores), 1) as Tensor, truth) as Tensor, 1, 0)))
      return { loss: neg(mean(chosen)), accuracy: right }
    }
    let real_: Value
    let fake: Value
    if (task === 'permutation') {
      const [a, b, c, bias] = net.head as [Tensor, Tensor, Tensor, Tensor]
      // Row t with row t - 1, against row t with a row drawn at random.
      const before = encode(net.layers, take(view.x, sub(at, 1) as Tensor<'int32'>, 0) as Tensor)
      const random = encode(net.layers, take(view.x, other, 0) as Tensor)
      const score = (partner: Value): Value => sub(bias, sum(abs(add(add(mul(h, a), mul(partner, b)), c)), 1))
      real_ = score(before)
      fake = score(random)
    } else {
      const [w, v, c, e, f, bias] = net.head as [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
      const score = (rows: Tensor): Value => {
        const given = take(aux as Tensor, rows, 0) as Tensor
        const linear = sum(mul(h, add(matmul(given, w), c)), 1)
        const size = sum(mul(abs(h), add(matmul(given, v), e)), 1)
        return add(add(add(linear, size), reshape(matmul(given, f), [batch])), bias)
      }
      real_ = score(at)
      fake = score(other)
    }
    // Logistic regression of "real" against "fake" on the score.
    const loss = mul(add(mean(softplus(neg(real_))), mean(softplus(fake))), 0.5)
    const share = (holds: Value): number => item(mean(where(holds as Tensor, 1, 0)))
    return { loss, accuracy: 0.5 * (share(greater(primalOf(real_), 0)) + share(less(primalOf(fake), 0))) }
  }

  const stepWith = (s: ContrastiveIcaState, key: Key): ContrastiveIcaState => {
    // The permutation contrast needs the row before, so it never draws row 0.
    const at = randint(foldIn(key, 0), [batch], task === 'permutation' ? 1 : 0, n)
    const other = randint(foldIn(key, 1), [batch], 0, n)
    let seen = { loss: Number.NaN, accuracy: Number.NaN }
    const { grad } = valueAndGrad<Net>((net) => {
      const out = contrast(net, at, other)
      seen = { loss: item(primalOf(out.loss)), accuracy: out.accuracy }
      return out.loss
    })(s.net)
    const move = optimiser.update(grad, s.optimiser as never, s.net)
    const parts = [...grad.layers.flatMap((l) => [l.w, l.b]), ...grad.head]
    return {
      net: applyUpdates(s.net, move.updates) as Net,
      optimiser: move.state,
      ...seen,
      gradNorm: Math.sqrt(parts.reduce((total, g) => total + item(sum(square(g))), 0)),
      iteration: s.iteration + 1,
      unmix: s.unmix,
    }
  }

  return {
    name: 'contrastive-ica',
    config: { task, components: m, hidden: [...hidden], steps, batchSize: batch } as Json,
    schema: channelSchema(contrastiveIcaChannels),
    init: (key) => {
      const net = initial(foldIn(key, 0))
      const unseen = { loss: Number.NaN, accuracy: Number.NaN, gradNorm: Number.NaN }
      return { net, optimiser: optimiser.init(net), ...unseen, iteration: 0, unmix: foldIn(key, 1) }
    },
    step: (s, ctx) => stepWith(s, foldIn(ctx.key, s.iteration)),
    done: (s) =>
      (s.iteration > 0 ? divergedIfNotFinite(s.loss) : undefined) ?? (s.iteration >= steps ? 'completed' : undefined),
    reason: (s) => (s.iteration >= steps ? 'the steps are used up' : undefined),
    observe: (s) => ({
      metrics: s.iteration === 0 ? {} : { loss: s.loss, accuracy: s.accuracy, gradNorm: s.gradNorm },
      tensors: { features: { role: 'state', value: features(s.net, view.x, task) } },
    }),
  }
}

const features = (net: Net, x: Tensor, task: ContrastiveTask): Tensor => {
  const h = encode(net.layers, x) as Tensor
  return (task === 'time' ? abs(h) : h) as Tensor
}

/** The hyperparameters of the contrastive estimators. */
export interface ContrastiveIcaHyper {
  readonly components: number | undefined
  readonly hidden: readonly number[] | undefined
  readonly steps: number
  readonly batchSize: number
  readonly learningRate: number
  /** Whether to unmix the network's features linearly by FastICA. */
  readonly unmix: boolean
}

/** The fitted parameters of the contrastive estimators: plain JSON. */
export type ContrastiveIcaParams = {
  readonly centre: number[]
  readonly spread: number[]
  readonly layers: { readonly w: number[][]; readonly b: number[] }[]
  /** The linear unmixing of the features: their centre and the rows that make each source (empty when not unmixed). */
  readonly mean: number[]
  readonly components: number[][]
  readonly task: ContrastiveTask
}

/** What a fitted contrastive estimator offers. */
export interface ContrastiveIcaVerbs {
  /** The recovered sources of rows `[m, k]`. */
  readonly transform: (x: TensorLike) => Tensor
  /** The network's features of rows before the linear unmixing `[m, k]`. */
  readonly features: (x: TensorLike) => Tensor
}

/** The fit channels of the contrastive estimators. */
export interface ContrastiveIcaFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/accuracy': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/features': TensorSteps<'float64'>
}

/** The predict channels of the contrastive estimators. */
export interface ContrastiveIcaPredictChannels {
  readonly 'query/features': Tensor<'float64'>
}

const FIT: ChannelTable<ContrastiveIcaFitChannels> = {
  'solver/loss': contrastiveIcaChannels.loss,
  'solver/accuracy': contrastiveIcaChannels.accuracy,
  'solver/gradNorm': contrastiveIcaChannels.gradNorm,
  'solver/features': contrastiveIcaChannels.features,
}

const PREDICT: ChannelTable<ContrastiveIcaPredictChannels> = {
  'query/features': onceChannel('the features of each query, before unmixing', valueTypes.float64(['queries', 'm'])),
}

type Contrastive = ObservableEstimator<
  ContrastiveIcaHyper,
  ContrastiveIcaState,
  ContrastiveIcaParams,
  ContrastiveIcaVerbs,
  never,
  TransformerAnswers,
  ContrastiveIcaFitChannels,
  ContrastiveIcaPredictChannels
>

const contrastive = (task: ContrastiveTask, name: string, unmix: boolean): Contrastive =>
  observable<
    ContrastiveIcaHyper,
    ContrastiveIcaState,
    ContrastiveIcaParams,
    ContrastiveIcaVerbs,
    never,
    TransformerAnswers,
    ContrastiveIcaFitChannels,
    ContrastiveIcaPredictChannels
  >({
    name,
    kind: 'transformer',
    defaults: {
      components: undefined,
      hidden: undefined,
      steps: 1500,
      batchSize: 256,
      learningRate: 0.01,
      unmix,
    },
    hyperSpace: (h) =>
      dict({
        steps: int(1, Math.max(5000, h.steps), { default: h.steps, label: 'steps' }),
        learningRate: real(1e-4, 0.1, { default: h.learningRate, log: true, label: 'learning rate' }),
      }),
    algorithm: (data, h) =>
      contrastiveIcaAlgorithm(
        { x: data.x, u: data.y },
        {
          task,
          components: h.components,
          hidden: h.hidden,
          steps: h.steps,
          batchSize: h.batchSize,
          learningRate: h.learningRate,
        },
      ),
    maxSteps: (h) => h.steps + 1,
    params: (s, data, h): ContrastiveIcaParams => {
      const view = standardise(data.x, name)
      const base = {
        centre: toFlat(view.centre) as number[],
        spread: toFlat(view.spread) as number[],
        layers: s.net.layers.map(({ w, b }) => ({ w: toArray(w) as number[][], b: toFlat(b) as number[] })),
        task,
      }
      if (!h.unmix) return { ...base, mean: [], components: [] }
      const ica = fastIca().fit({ x: features(s.net, view.x, task) }, { key: s.unmix }).params
      return { ...base, mean: ica.mean, components: ica.components }
    },
    channels: { fit: FIT, predict: PREDICT },
    chain: (p) => {
      const layers = p.layers.map(({ w, b }) => ({ w: tensor(w) as Tensor, b: tensor(b) as Tensor }))
      const chain: Chain<TransformerAnswers, ContrastiveIcaPredictChannels> = (x, step) => {
        const made = step('query/features', () => {
          const m = matrixView(x, name, { nFeatures: p.centre.length })
          const rows = fromStorage(m.data, [m.n, m.d], 'float64') as Tensor
          const scaled = div(sub(rows, tensor(p.centre)), tensor(p.spread)) as Tensor
          return features({ layers, head: [] }, scaled, p.task) as Tensor<'float64'>
        })
        const transformed = step('transformed', () =>
          p.components.length === 0
            ? made()
            : (matmul(sub(made(), tensor(p.mean)), transpose(tensor(p.components))) as Tensor),
        )
        return { answers: { transformed }, channels: { 'query/features': made } }
      }
      return chain
    },
    verbs: (_p, _h, chain) => ({
      transform: (x) => chain(x).answers.transformed(),
      features: (x) => chain(x).channels['query/features'](),
    }),
  })

/**
 * Time-contrastive learning (Hyvarinen and Morioka 2016), a nonlinear ICA for sources whose variance changes over time:
 * `fit` takes the series as `x` and the segment of each row as `y`, trains a network to say which segment a row is from,
 * and unmixes its absolute-valued features by FastICA. `transform` gives `|s|` up to order, sign, scale and shift.
 *
 * @index estimator Nonlinear ICA of nonstationary sources by time-contrastive learning.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { nonstationaryMixture } from 'omai-engine/datasets'
 * import { timeContrastiveLearning } from 'omai-engine/decomposition'
 * const { data } = generate(nonstationaryMixture, { knobs: { n: 256, segments: 4 } })
 * const fitted = timeContrastiveLearning({ steps: 100 }).fit({ x: data.x, y: data.y })
 * fitted.transform(data.x).shape // => [256, 2]
 * ```
 */
export const timeContrastiveLearning: EstimatorFactory<Contrastive> = estimatorFactory(
  contrastive('time', 'decomposition/time-contrastive', true),
  {
    components: 'number',
    hidden: 'any',
    steps: 'number',
    batchSize: 'number',
    learningRate: 'number',
    unmix: 'boolean',
  },
)

/**
 * Permutation-contrastive learning (Hyvarinen and Morioka 2017), a nonlinear ICA for sources that depend on their past:
 * `fit` takes the series as `x` (no `y`) and trains a network to tell a row with the row before it from a row with a row
 * drawn at random. Its features are the sources, each up to its own monotone distortion.
 *
 * @index estimator Nonlinear ICA of autocorrelated sources by permutation-contrastive learning.
 * @example
 * ```ts
 * import { permutationContrastiveLearning } from 'omai-engine/decomposition'
 * import { key, normal } from 'omai-engine/random'
 * const x = normal(key(0), [64, 2])
 * permutationContrastiveLearning({ steps: 20 }).fit({ x }).transform(x).shape // => [64, 2]
 * ```
 */
export const permutationContrastiveLearning: EstimatorFactory<Contrastive> = estimatorFactory(
  contrastive('permutation', 'decomposition/permutation-contrastive', false),
  {
    components: 'number',
    hidden: 'any',
    steps: 'number',
    batchSize: 'number',
    learningRate: 'number',
    unmix: 'boolean',
  },
)

/**
 * Generalised contrastive learning (Hyvarinen, Sasaki and Turner 2019), a nonlinear ICA for sources that are
 * independent given an observed auxiliary variable: `fit` takes that variable as `y` `[n]` or `[n, q]` (a time index, a
 * one-hot segment, another view) and trains a network to tell a row with its own `y` from a row with another's.
 *
 * @index estimator Nonlinear ICA with an auxiliary variable by generalised contrastive learning.
 * @example
 * ```ts
 * import { generalisedContrastiveLearning } from 'omai-engine/decomposition'
 * import { key, normal } from 'omai-engine/random'
 * const x = normal(key(0), [64, 2])
 * const fitted = generalisedContrastiveLearning({ steps: 20 }).fit({ x, y: normal(key(1), [64]) })
 * fitted.transform(x).shape // => [64, 2]
 * ```
 */
export const generalisedContrastiveLearning: EstimatorFactory<Contrastive> = estimatorFactory(
  contrastive('auxiliary', 'decomposition/generalised-contrastive', false),
  {
    components: 'number',
    hidden: 'any',
    steps: 'number',
    batchSize: 'number',
    learningRate: 'number',
    unmix: 'boolean',
  },
)
