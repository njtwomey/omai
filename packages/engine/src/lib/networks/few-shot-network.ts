/**
 * A network trained to tell new classes apart from a few examples of each, by episodes: every step draws some classes, a
 * few rows of each to stand for them (the support) and more rows to be classified (the queries), and lowers the error of
 * the queries. The `method` slot (`fewShotMethods`) says how a query is compared with the support: with the mean code of
 * each class (prototypical networks, Snell et al. 2017) or with every support row through an attention (matching
 * networks, Vinyals et al. 2016). The test is on classes no episode drew. How it goes wrong: the codes can learn the
 * training classes alone (`fewshot/accuracy` near 1, `evaluate` on held-out classes low), or collapse
 * (`fewshot/spread` near 0).
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError, range } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import {
  classBalancedBatch,
  crossEntropy,
  matchingPrediction,
  type PrototypeMetric,
  prototypeDistances,
} from '../losses/index.ts'
import { mlp, type Params, ReLU, Tanh } from '../nn/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  choice,
  completeOption,
  dict,
  int,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../space/index.ts'
import {
  arange,
  argmax,
  asTensor,
  cast,
  div,
  equal,
  exp,
  item,
  logSoftmax,
  matmul,
  mean,
  min,
  mul,
  oneHot,
  repeat,
  reshape,
  searchsorted,
  sliceAxis,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  transpose,
  unique,
  type Value,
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

const WHO = 'fewShotNetwork'

/** What a method makes of an episode's codes. */
export interface EpisodeReading {
  /** The logarithm of each query's class probabilities `[q, ways]`. */
  readonly logProbabilities: Value
  /** The mean code of each class `[ways, code]` (prototypical networks). */
  readonly prototypes?: Value
  /** The attention of each query over the support rows `[q, support]` (matching networks). */
  readonly attention?: Value
}

/** One way of classifying queries from the support codes. */
export interface FewShotMethod {
  readonly read: (support: Value, supportLabels: Tensor, ways: number, queries: Value) => EpisodeReading
}

/** What a kind of few-shot method keeps of the support set. */
export interface FewShotMethodProperties {
  /** Whether each class is summed up in one mean code. */
  readonly prototypes: boolean
}

const comparison = (metric: PrototypeMetric, scale: number) => ({
  metric: choice(['sqeuclidean', 'cosine'], { default: metric, label: 'distance' }),
  scale: real(0.01, 100, { log: true, default: scale, label: 'scale' }),
})

/**
 * The few-shot methods: `prototypical` (default: squared distance to each class's mean code) and `matching` (attention
 * over every support row by scaled cosine).
 *
 * @index table Few-shot methods: prototypical and matching networks.
 * @example
 * ```ts
 * import { fewShotMethods } from 'omai-engine/networks'
 * fewShotMethods.names // => ['prototypical', 'matching']
 * ```
 */
export const fewShotMethods: OptionTable<FewShotMethod, FewShotMethodProperties> = optionTable(
  {
    prototypical: {
      description: 'compare each query with the mean code of each class',
      properties: { prototypes: true },
      space: dict(comparison('sqeuclidean', 1)),
      make: (k): FewShotMethod => {
        const metric = k['metric'] as PrototypeMetric
        const scale = Number(k['scale'])
        return {
          read: (support, supportLabels, ways, queries) => {
            const member = oneHot(supportLabels, ways)
            const prototypes = div(matmul(transpose(member), support), transpose(sum(member, 0, true)))
            const logits = mul(prototypeDistances(queries, prototypes, metric), -scale)
            return { logProbabilities: logSoftmax(logits, 1) as Value, prototypes }
          },
        }
      },
    },
    matching: {
      description: 'attend to every support row and take the class weights gathered',
      properties: { prototypes: false },
      space: dict(comparison('cosine', 10)),
      make: (k): FewShotMethod => {
        const metric = k['metric'] as PrototypeMetric
        const scale = Number(k['scale'])
        return {
          read: (support, supportLabels, ways, queries) =>
            matchingPrediction(support, supportLabels, ways, queries, { metric, scale }),
        }
      },
    },
  },
  { default: 'prototypical', label: 'few-shot method' },
)

/** The hyperparameters of {@link fewShotNetwork}. */
export interface FewShotNetworkHyper {
  /** A `fewShotMethods` option (default prototypical). */
  readonly method: SpaceValue
  /** The width of the code (default 16). */
  readonly code: number
  /** The hidden widths (default `[64]`). */
  readonly hidden: readonly number[]
  readonly activation: 'relu' | 'tanh'
  /** Classes per episode (default 5; all of them if there are fewer). */
  readonly ways: number
  /** Support rows per class (default 5). */
  readonly shots: number
  /** Query rows per class (default 10). */
  readonly queries: number
  /** Gradient steps, one episode each (default 300). */
  readonly steps: number
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/**
 * The defaults of {@link fewShotNetwork}.
 *
 * @example
 * ```ts
 * import { FEW_SHOT_NETWORK_DEFAULTS } from 'omai-engine/networks'
 * FEW_SHOT_NETWORK_DEFAULTS.ways // => 5
 * ```
 */
export const FEW_SHOT_NETWORK_DEFAULTS: FewShotNetworkHyper = {
  method: { kind: 'prototypical' },
  code: 16,
  hidden: [64],
  activation: 'relu',
  ways: 5,
  shots: 5,
  queries: 10,
  steps: 300,
  optimiser: { kind: 'adam' },
  learningRate: 0.003,
}

/** What a few-shot training can report: the episode of each step, read before the step's update. */
export interface FewShotFitChannels {
  /** The cross-entropy of the episode's queries. */
  readonly 'fewshot/loss': RealSteps
  /** The share of the episode's queries given their class. */
  readonly 'fewshot/accuracy': RealSteps
  /** The root mean squared distance of the episode's codes from their mean: 0 when all coincide. */
  readonly 'fewshot/spread': RealSteps
  /** The classes of the episode, as positions among the training classes in ascending order `[ways]`. */
  readonly 'fewshot/classes': TensorSteps<'int32'>
  /** The codes of the support rows `[support, code]` and of the query rows `[queries, code]`, class by class. */
  readonly 'fewshot/supportCodes': TensorSteps<'float64'>
  readonly 'fewshot/queryCodes': TensorSteps<'float64'>
  /** The class probabilities of each query `[queries, ways]`. */
  readonly 'fewshot/probabilities': TensorSteps<'float64'>
  /** The mean code of each class of the episode `[ways, code]` (prototypical networks). */
  readonly 'fewshot/prototypes': TensorSteps<'float64'>
  /** The attention of each query over the support rows `[queries, support]` (matching networks). */
  readonly 'fewshot/attention': TensorSteps<'float64'>
}

/** The fit channels of {@link fewShotNetwork}. */
export const FEW_SHOT_FIT: ChannelTable<FewShotFitChannels> = {
  'fewshot/loss': stepChannels.real('cross-entropy of the episode', 'lower'),
  'fewshot/accuracy': stepChannels.real('accuracy of the episode', 'higher'),
  'fewshot/spread': stepChannels.real('spread of the codes about their mean'),
  'fewshot/classes': stepChannels.int32('the classes of the episode', 'ways'),
  'fewshot/supportCodes': stepChannels.float64('codes of the support rows', 'support', 'code'),
  'fewshot/queryCodes': stepChannels.float64('codes of the query rows', 'queries', 'code'),
  'fewshot/probabilities': stepChannels.float64('class probabilities of the queries', 'queries', 'ways'),
  'fewshot/prototypes': onlyWhen(
    'prototypical networks',
    stepChannels.float64('the mean code of each class', 'ways', 'code'),
  ),
  'fewshot/attention': onlyWhen(
    'matching networks',
    stepChannels.float64('attention of each query over the support rows', 'queries', 'support'),
  ),
}

/** What lies behind a query. */
export interface FewShotPredictChannels {
  /** The code of each query `[queries, code]`. */
  readonly 'query/code': Tensor<'float64'>
}

/** The predict channels of {@link fewShotNetwork}. */
export const FEW_SHOT_PREDICT: ChannelTable<FewShotPredictChannels> = {
  'query/code': onceChannel('the code of each query', valueTypes.float64(['queries', 'code'])),
}

/** A fitted embedding and the method it was trained for. */
export type FewShotParams = {
  readonly weights: Json
  readonly widths: number[]
  readonly activation: 'relu' | 'tanh'
}

/** How few-shot accuracy is measured. */
export interface EvaluationOptions {
  /** Classes per episode (default the training ways, or all the classes if there are fewer). */
  readonly ways?: number
  /** Support rows per class (default the training shots). */
  readonly shots?: number
  /** Query rows per class (default the training queries). */
  readonly queries?: number
  /** Episodes to average over (default 200). */
  readonly episodes?: number
  /** The key the episodes are drawn with (default `key(0)`). */
  readonly key?: Key
}

/** Accuracy over episodes. */
export interface Evaluation {
  /** The mean accuracy of the episodes. */
  readonly accuracy: number
  /** The standard error of that mean. */
  readonly standardError: number
  /** The accuracy of each episode `[episodes]`. */
  readonly accuracies: Tensor
  readonly ways: number
  readonly shots: number
}

/** What a fitted few-shot network does. */
export interface FewShotVerbs extends Verbs {
  /** The code of each row `[m, code]`. */
  readonly transform: (x: TensorLike) => Tensor
  readonly predict: (x: TensorLike) => Tensor
  /** The class of each row of `x`, one of the support's classes, from the support examples alone. */
  readonly classify: (support: LearnData, x: TensorLike) => Tensor
  /** The class probabilities of each row `[m, classes]`, the classes of the support in ascending order. */
  readonly classProbabilities: (support: LearnData, x: TensorLike) => Tensor
  /** Accuracy on episodes drawn from labelled rows, of classes seen in training or not. */
  readonly evaluate: (data: LearnData, options?: EvaluationOptions) => Evaluation
  /** The mean accuracy of {@link FewShotVerbs.evaluate}. */
  readonly score: (data: LearnData) => number
}

/** The state of a training. */
export interface FewShotState {
  readonly params: Params
  readonly memory: unknown
  readonly step: number
}

/** {@link fewShotNetwork} with typed observables. */
export type FewShotNetwork = ObservableEstimator<
  FewShotNetworkHyper,
  FewShotState,
  FewShotParams,
  FewShotVerbs,
  string,
  { readonly predicted: Tensor },
  FewShotFitChannels,
  FewShotPredictChannels
>

const activations = { relu: ReLU, tanh: Tanh }

const networkOf = (widths: readonly number[], activation: 'relu' | 'tanh', key?: Key) => {
  const Activation = activations[activation]
  return mlp(widths, { activation: () => new Activation(), ...(key === undefined ? {} : { key }) })
}

function matrix(x: TensorLike, width?: number): Tensor {
  const rows = asTensor(x, 'float64') as Tensor
  if (rows.shape.length !== 2 || (width !== undefined && rows.shape[1] !== width))
    throw new OmaiError('shape', `${WHO}: the rows must be a matrix [n, ${width ?? 'd'}]`)
  return rows
}

function labelled(data: LearnData, width?: number) {
  const x = matrix(data.x, width)
  const y = asTensor(requireTargets(data, WHO)) as Tensor
  if (y.shape.length !== 1 || y.shape[0] !== x.shape[0]) throw new OmaiError('shape', `${WHO}: one label a row [n]`)
  const classes = unique(y).values as Tensor
  const labels = asTensor(searchsorted(classes, y), 'int32') as Tensor
  return { x, classes, labels, count: classes.shape[0] ?? 0 }
}

/** One episode as rows of the data: `ways` classes, the support rows of each and its query rows, class by class. */
function episodeRows(labels: Tensor, ways: number, shots: number, queries: number, key: Key) {
  const perClass = shots + queries
  const rows = reshape(classBalancedBatch(labels, { classes: ways, perClass, key }), [ways, perClass]) as Tensor
  return {
    support: reshape(sliceAxis(rows, 1, 0, shots), [-1]) as Tensor,
    supportLabels: repeat(arange(ways), shots) as Tensor,
    query: reshape(sliceAxis(rows, 1, shots, perClass), [-1]) as Tensor,
    queryLabels: repeat(arange(ways), queries) as Tensor,
    classes: take(labels, reshape(sliceAxis(rows, 1, 0, 1), [-1]) as Tensor, 0) as Tensor,
  }
}

/** Each class of `labels` (0 to count - 1) must have rows enough for a support set and queries that do not overlap. */
function checkRows(labels: Tensor, count: number, shots: number, queries: number): void {
  const fewest = item(min(sum(oneHot(labels, count), 0)) as Tensor)
  if (fewest < shots + queries)
    throw new OmaiError('value', `${WHO}: a class has ${fewest} rows, fewer than ${shots} shots + ${queries} queries`)
}

/** The share of queries whose most probable class is theirs. */
const hits = (logProbabilities: Value, truth: Tensor): Tensor =>
  mean(cast(equal(argmax(logProbabilities as Tensor, 1), truth), 'float64')) as Tensor

/**
 * An embedding trained by episodes to tell apart classes from a few examples of each. `fit` takes labelled rows of the
 * training classes; it returns `classify(support, x)` for new classes, `evaluate` (accuracy over episodes) and
 * `transform` (the codes); `session` steps the training. Judge it on classes held out of training, against the same
 * episodes read from the raw rows (`scoreEpisode`).
 *
 * @param hyper - Changes to {@link FEW_SHOT_NETWORK_DEFAULTS}.
 * @returns The estimator.
 * @concept few-shot-learning
 * @index estimator Few-shot learning by episodes: prototypical and matching networks.
 * @example
 * ```ts
 * import { fewShotNetwork } from 'omai-engine/networks'
 * import { toFlat } from 'omai-engine/tensor'
 * // Four training classes in two columns; the third column is noise.
 * const x = [[0, 0, 5], [0.1, 0, -5], [1, 0, 4], [1.1, 0, -4], [0, 1, -5], [0, 1.1, 5], [1, 1, -4], [1, 1.1, 4]]
 * const y = [0, 0, 1, 1, 2, 2, 3, 3]
 * const fitted = fewShotNetwork({ code: 2, hidden: [], ways: 2, shots: 1, queries: 1, learningRate: 0.1 }).fit({ x, y })
 * // Two new classes, one example of each, and two rows to place.
 * const support = { x: [[0.5, 3, 5], [0.5, -3, -5]], y: [7, 8] }
 * toFlat(fitted.classify(support, [[0.5, 3, -5], [0.5, -3, 5]])) // => [7, 8]
 * ```
 */
export function fewShotNetwork(hyper: Partial<FewShotNetworkHyper> = {}): FewShotNetwork {
  checkOptions('fewShotNetwork', hyper, {
    method: 'any',
    code: 'number',
    hidden: 'any',
    activation: ['relu', 'tanh'],
    ways: 'number',
    shots: 'number',
    queries: 'number',
    steps: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  const complete = (h: Partial<FewShotNetworkHyper>): FewShotNetworkHyper => {
    const all = { ...FEW_SHOT_NETWORK_DEFAULTS, ...h }
    return {
      ...all,
      method: completeOption(fewShotMethods, all.method),
      optimiser: completeOption(optimisers, all.optimiser),
    }
  }
  return observable<
    FewShotNetworkHyper,
    FewShotState,
    FewShotParams,
    FewShotVerbs,
    string,
    { readonly predicted: Tensor },
    FewShotFitChannels,
    FewShotPredictChannels
  >(
    {
      name: WHO,
      kind: 'transformer',
      defaults: FEW_SHOT_NETWORK_DEFAULTS,
      channels: { fit: FEW_SHOT_FIT, predict: FEW_SHOT_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          method: fewShotMethods.space,
          code: int(1, 1024, { default: h.code, label: 'code width' }),
          activation: choice(['relu', 'tanh'], { default: h.activation, label: 'activation' }),
          ways: int(2, 1000, { default: h.ways, label: 'ways' }),
          shots: int(1, 1000, { default: h.shots, label: 'shots' }),
          queries: int(1, 1000, { default: h.queries, label: 'queries per class' }),
          steps: int(1, 100_000, { default: h.steps, label: 'episodes' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      algorithm: (data, h, key) => {
        const { x, labels, count } = labelled(data)
        if (count < 2) throw new OmaiError('value', `${WHO}: needs rows of at least two classes`)
        const ways = Math.min(h.ways, count)
        checkRows(labels, count, h.shots, h.queries)
        const net = networkOf([x.shape[1] ?? 0, ...h.hidden, h.code], h.activation, foldIn(key, 0))
        const method = fewShotMethods.make(h.method)
        const tx: GradientTransformation = optimisers.make(h.optimiser)(h.learningRate)
        const report = Object.keys(FEW_SHOT_FIT)
        return {
          name: 'few-shot-network',
          config: { method: h.method as Json, rows: x.shape[0] ?? 0, ways, shots: h.shots },
          init: () => ({ params: net.params, memory: tx.init(net.params), step: 0 }),
          step: (s, ctx) => {
            const episode = episodeRows(labels, ways, h.shots, h.queries, foldIn(ctx.key, 1))
            const supportX = take(x, episode.support, 0) as Tensor
            const queryX = take(x, episode.query, 0) as Tensor
            const read = (p: Params) => {
              const support = net.apply(p, supportX)
              const queries = net.apply(p, queryX)
              return { support, queries, ...method.read(support, episode.supportLabels, ways, queries) }
            }
            let seen: ReturnType<typeof read> | undefined
            const lossOf = (p: Params): Value => {
              seen = read(p)
              return crossEntropy(seen.logProbabilities, episode.queryLabels)
            }
            const { value, grad } = valueAndGrad(lossOf)(s.params)
            const u = tx.update(grad, s.memory, s.params)
            const params = applyUpdates(s.params, u.updates) as Params
            if (report.some((path) => ctx.wants(path))) {
              const now = read(s.params)
              if (ctx.wants('fewshot/loss')) ctx.log('fewshot/loss', item(value as Tensor))
              if (ctx.wants('fewshot/accuracy'))
                ctx.log('fewshot/accuracy', item(hits(now.logProbabilities, episode.queryLabels)))
              if (ctx.wants('fewshot/spread')) {
                const all = now.queries as Tensor
                const centred = square(sub(all, mean(all, 0, true)))
                ctx.log('fewshot/spread', Math.sqrt(item(mean(sum(centred, 1)) as Tensor)))
              }
              if (ctx.wants('fewshot/classes')) ctx.log('fewshot/classes', episode.classes)
              if (ctx.wants('fewshot/supportCodes')) ctx.log('fewshot/supportCodes', now.support as Tensor)
              if (ctx.wants('fewshot/queryCodes')) ctx.log('fewshot/queryCodes', now.queries as Tensor)
              if (ctx.wants('fewshot/probabilities'))
                ctx.log('fewshot/probabilities', exp(now.logProbabilities) as Tensor)
              if (ctx.wants('fewshot/prototypes') && now.prototypes !== undefined)
                ctx.log('fewshot/prototypes', now.prototypes as Tensor)
              if (ctx.wants('fewshot/attention') && now.attention !== undefined)
                ctx.log('fewshot/attention', now.attention as Tensor)
            }
            return { params, memory: u.state, step: s.step + 1 }
          },
        }
      },
      maxSteps: (h) => h.steps,
      contract: () => ({
        'fewshot/loss': scalar({
          description: 'cross-entropy of the episode',
          quantity: 'objective',
          direction: 'lower',
        }),
      }),
      params: (s, data, h) => ({
        weights: stateToJson(s.params),
        widths: [matrix(data.x).shape[1] ?? 0, ...h.hidden, h.code],
        activation: h.activation,
      }),
      chain: (p) => {
        const net = networkOf(p.widths, p.activation)
        const weights = stateFromJson(p.weights) as Params
        return (x, step) => {
          const codes = step('query/code', () => net.apply(weights, matrix(x, p.widths[0])) as Tensor<'float64'>)
          return { answers: { predicted: step('predicted', () => codes()) }, channels: { 'query/code': codes } }
        }
      },
      verbs: (p, h, chain) => {
        const transform = (x: TensorLike): Tensor => chain(x).answers.predicted()
        const method = fewShotMethods.make(h.method)
        const width = p.widths.at(-1) as number
        /** The support's classes and the log probabilities of the rows of `x` among them. */
        const against = (support: LearnData, x: TensorLike) => {
          const given = labelled(support, p.widths[0])
          const reading = method.read(transform(given.x), given.labels, given.count, transform(x))
          return { classes: given.classes, logProbabilities: reading.logProbabilities }
        }
        const classify = (support: LearnData, x: TensorLike): Tensor => {
          const found = against(support, x)
          return take(found.classes, argmax(found.logProbabilities as Tensor, 1), 0) as Tensor
        }
        const evaluate = (data: LearnData, options: EvaluationOptions = {}): Evaluation => {
          const given = labelled(data, p.widths[0])
          const ways = Math.min(options.ways ?? h.ways, given.count)
          const shots = options.shots ?? h.shots
          const queries = options.queries ?? h.queries
          const episodes = options.episodes ?? 200
          const root = resolveKey(options, 'fewShotNetwork')
          // The codes of all rows once; an episode then only picks rows of them.
          const codes = transform(given.x)
          checkRows(given.labels, given.count, shots, queries)
          const each = range(episodes).map((i) => {
            const e = episodeRows(given.labels, ways, shots, queries, foldIn(root, i))
            const support = take(codes, e.support, 0) as Tensor
            const asked = take(codes, e.query, 0) as Tensor
            return hits(method.read(support, e.supportLabels, ways, asked).logProbabilities, e.queryLabels)
          })
          const accuracies = stack(each, 0) as Tensor
          const accuracy = item(mean(accuracies) as Tensor)
          const squares = item(sum(square(sub(accuracies, accuracy))) as Tensor)
          const standardError = Math.sqrt(squares / Math.max(1, episodes - 1) / episodes)
          return { accuracy, standardError, accuracies, ways, shots }
        }
        return {
          nFeaturesIn: p.widths[0] as number,
          transform,
          predict: transform,
          featureNamesOut: () => range(width).map((i) => `code${i}`),
          classify,
          classProbabilities: (support: LearnData, x: TensorLike): Tensor =>
            exp(against(support, x).logProbabilities) as Tensor,
          evaluate,
          score: (data: LearnData): number => evaluate(data).accuracy,
        }
      },
      records: () => [],
    },
    complete(hyper),
  )
}
