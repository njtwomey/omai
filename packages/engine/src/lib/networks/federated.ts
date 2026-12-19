/**
 * Federated averaging (McMahan et al. 2017) and FedProx (Li et al. 2020) over clients simulated in the tab. Each round
 * every client takes a few gradient steps from the shared weights on its own rows and the server averages what comes
 * back, weighted by the clients' sizes. When the clients hold different classes their weights pull apart (client drift)
 * and the average is worse for it; FedProx adds `mu / 2 |w - w_shared|^2` to each client's loss to hold them near.
 * `fed/drift` shows how far apart they are round by round.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { type TabularData, xy } from '../data/index.ts'
import { type ClassifierAnswers, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs, withDefaultScore } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { crossEntropy } from '../losses/index.ts'
import { fit, type Module, mergeModels, mlp, type Params } from '../nn/index.ts'
import { type GradientTransformation, optimisers } from '../optim/index.ts'
import { dirichlet, foldIn, type Key, permutation, uniform } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  argsort,
  asTensor,
  cumsum,
  div,
  equal,
  floor,
  full,
  item,
  less,
  mean,
  min,
  minimum,
  mod,
  mul,
  reshape,
  searchsorted,
  sliceAxis,
  softmax,
  split,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  unique,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  onceChannel,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { parameterVector } from './_parameters.ts'

/** How rows are dealt to the clients. */
export type ClientSplit = 'uniform' | 'shards' | 'dirichlet'

/** How often each of the classes `0 .. k - 1` occurs in `c` `[k]`. */
const classCounts = (c: TensorLike, k: number): Tensor =>
  sum(equal(reshape(c, [-1, 1]), reshape(arange(k), [1, k])), 0) as Tensor

/**
 * Deal rows to clients. `uniform` shuffles them into equal parts; `shards` sorts them by label, cuts that into two
 * shards a client and deals the shards out, so a client sees only a class or two; `dirichlet` divides each class among
 * the clients in proportions drawn from a symmetric Dirichlet, more uneven the smaller `alpha`.
 *
 * @param labels - The class of each row `[n]`.
 * @param clients - The number of clients.
 * @param options - The `split` (default `shards`), the Dirichlet `alpha` (default 0.5) and the `key`.
 * @returns The client of each row `[n]`.
 * @index function Deal rows to federated clients, evenly or by label skew.
 * @example
 * ```ts
 * import { splitClients } from 'omai-engine/networks'
 * import { toFlat } from 'omai-engine/tensor'
 * const of = toFlat(splitClients([0, 0, 0, 0, 1, 1, 1, 1], 2, { split: 'shards' }))
 * of.filter((c) => c === 0).length // => 4
 * ```
 */
export function splitClients(
  labels: TensorLike,
  clients: number,
  options: { readonly split?: ClientSplit; readonly alpha?: number; readonly key?: Key } = {},
): Tensor<'int32'> {
  const y = asTensor(labels)
  const n = y.shape[0] ?? 0
  if (!(Number.isInteger(clients) && clients >= 1 && clients <= n))
    throw new OmaiError('value', `splitClients: clients must be between 1 and the ${n} rows`)
  const key = resolveKey(options, 'splitClients')
  const split = options.split ?? 'shards'
  const at = permutation(foldIn(key, 0), n)
  if (split === 'uniform') return mod(at, clients) as Tensor<'int32'>
  const classes = unique(y).values
  const c = searchsorted(classes, y)
  // The place of each row in an order by class, ties shuffled.
  const order = argsort(add(c, uniform(foldIn(key, 1), [n])) as Tensor)
  const rank = argsort(order as Tensor) as Tensor
  if (split === 'shards') {
    const shard = floor(div(mul(rank, 2 * clients), n))
    const dealt = take(permutation(foldIn(key, 2), 2 * clients), asTensor(shard, 'int32'), 0)
    return asTensor(floor(div(dealt, 2)), 'int32') as Tensor<'int32'>
  }
  const alpha = options.alpha ?? 0.5
  if (!(alpha > 0)) throw new OmaiError('value', `splitClients: alpha must be positive, got ${alpha}`)
  const k = classes.shape[0] ?? 1
  const counts = classCounts(c, k)
  const starts = sub(cumsum(counts, 0), counts)
  // Where the row falls within its class, in (0, 1), against the cumulative proportions of the class.
  const where = div(add(sub(rank, take(starts as Tensor, c, 0)), 0.5), take(counts, c, 0))
  const bounds = cumsum(dirichlet(foldIn(key, 3), full([clients], alpha), k), 1) as Tensor
  const below = sum(less(take(bounds, c, 0), reshape(where, [n, 1])), 1)
  return asTensor(minimum(below, clients - 1), 'int32') as Tensor<'int32'>
}

const roundSchema = channels({
  tensors: {
    'fed/drift': {
      role: 'output',
      description: 'distance of each client’s weights from their average',
      shape: ['clients'],
    },
  },
})

/** What {@link federatedAveragingAlgorithm} works on. */
export interface FederatedProblem {
  /** The network; its parameters are replaced at every client step. */
  readonly model: Module
  /** The shared weights before the first round. */
  readonly start: Params
  /** Each client's rows, targets as class indices. */
  readonly clients: readonly TabularData[]
  /** The number of classes, the width of the network's output. */
  readonly classes: number
  /** The optimiser of one client in one round (a fresh one each time). */
  readonly optimiser: () => GradientTransformation
  readonly localSteps: number
  readonly batchSize?: number
  /** The weight of the proximal term; 0 is plain federated averaging. */
  readonly mu: number
}

/** The state after a round: the shared weights and what each client sent. */
export interface FederatedState {
  readonly params: Params
  /** Each client's weights before they were averaged (the start, before the first round). */
  readonly locals: readonly Params[]
  /** The distance of each client's weights from their average `[clients]`. */
  readonly drift: Tensor
  /** How many rows of each class each client holds `[clients, classes]`. */
  readonly counts: Tensor
  readonly round: number
}

/** `mu / 2 |w - anchor|^2` over every leaf. */
const proximal = (anchor: Params, mu: number): ((params: Params) => Value) => {
  const fixed = parameterVector(anchor)
  return (params) => mul(sum(square(sub(parameterVector(params), fixed))), mu / 2)
}

/**
 * Federated averaging as an algorithm: a step is one round. It logs `fed/drift` as it goes.
 *
 * @param problem - The network, the clients and what each does in a round.
 * @returns The algorithm.
 * @index algorithm Federated averaging and FedProx, one round a step.
 * @example
 * ```ts
 * import { federatedAveragingAlgorithm } from 'omai-engine/networks'
 * import { xy } from 'omai-engine/data'
 * import { Linear } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = new Linear(1, 2, { key: key(0) })
 * const clients = [xy([[-1], [-2]], [0, 0]), xy([[1], [2]], [1, 1])]
 * const optimiser = () => sgd({ learningRate: 0.5 })
 * const problem = { model, start: model.params, clients, classes: 2, optimiser, localSteps: 2, mu: 0 }
 * runAlgorithm(federatedAveragingAlgorithm(problem), { maxSteps: 3 }).state.round // => 3
 * ```
 */
export function federatedAveragingAlgorithm(problem: FederatedProblem): Algorithm<FederatedState> {
  const { model, clients, localSteps, mu } = problem
  const sizes = clients.map((data) => (data.x as Tensor).shape[0] ?? 0)
  return {
    name: 'federated-averaging',
    schema: roundSchema,
    config: { clients: clients.length, localSteps, mu },
    init: () => ({
      params: problem.start,
      locals: clients.map(() => problem.start),
      drift: full([clients.length], 0),
      counts: stack(clients.map((data) => classCounts(data.y as Tensor, problem.classes))) as Tensor,
      round: 0,
    }),
    step: (s, ctx) => {
      const locals = clients.map((data, c) => {
        model.setParams(s.params)
        return fit(model, data, {
          loss: crossEntropy,
          phases: [{ optimizer: problem.optimiser(), steps: localSteps }],
          ...(problem.batchSize === undefined ? {} : { batchSize: problem.batchSize }),
          ...(mu > 0 ? { penalty: proximal(s.params, mu) } : {}),
          key: foldIn(ctx.key, c),
        }).params
      })
      const { merged } = mergeModels<Params>(null, locals, { method: 'average', weights: sizes })
      const centre = parameterVector(merged)
      const drift = sqrt(sum(square(sub(stack(locals.map(parameterVector)), centre)), 1)) as Tensor
      if (ctx.wants('fed/drift')) ctx.log('fed/drift', drift)
      return { ...s, params: merged, locals, drift, round: s.round + 1 }
    },
  }
}

/** The hyperparameters of {@link federatedClassifier}. */
export interface FederatedHyper {
  /** The number of clients (default 5). */
  readonly clients: number
  /** How the rows are dealt to them (default `shards`, a class or two each). */
  readonly split: ClientSplit
  /** The concentration of the `dirichlet` split (default 0.5). */
  readonly alpha: number
  /** Rounds of communication (default 20). */
  readonly rounds: number
  /** Gradient steps each client takes in a round (default 10). */
  readonly localSteps: number
  /** The minibatch of a client's step (default all of its rows). */
  readonly batchSize?: number
  /** The hidden widths of the network (default none: multinomial logistic regression). */
  readonly hidden: readonly number[]
  /** The `optimisers` option of the clients (default SGD). */
  readonly optimiser: SpaceValue
  /** The learning rate (default 0.5). */
  readonly learningRate: number
  /** The weight of the FedProx term; 0 is federated averaging (default 0). */
  readonly mu: number
}

/** The defaults of {@link federatedClassifier}. */
export const FEDERATED_DEFAULTS: FederatedHyper = {
  clients: 5,
  split: 'shards',
  alpha: 0.5,
  rounds: 20,
  localSteps: 10,
  hidden: [],
  optimiser: { kind: 'sgd' },
  learningRate: 0.5,
  mu: 0,
}

/** What a federated training can report round by round. */
export interface FederatedFitChannels {
  /** The cross-entropy of the shared network on all the rows. */
  readonly 'fed/loss': RealSteps
  /** Its accuracy on all the rows. */
  readonly 'fed/accuracy': RealSteps
  /** The distance of each client's weights from their average `[clients]`. */
  readonly 'fed/drift': TensorSteps<'float64'>
  /** The accuracy of each client's own weights, before averaging, on all the rows `[clients]`. */
  readonly 'fed/localAccuracy': TensorSteps<'float64'>
}

/** The fit channels of {@link federatedClassifier}. */
export const FEDERATED_FIT: ChannelTable<FederatedFitChannels> = {
  'fed/loss': stepChannels.real('cross-entropy of the shared network on all rows', 'lower'),
  'fed/accuracy': stepChannels.real('accuracy of the shared network on all rows', 'higher'),
  'fed/drift': stepChannels.float64('distance of each client’s weights from their average', 'clients'),
  'fed/localAccuracy': stepChannels.float64('accuracy of each client’s weights on all rows', 'clients'),
}

/** What lies behind a query of a federated classifier. */
export interface FederatedPredictChannels {
  /** The output of the network `[queries, classes]`. */
  readonly 'query/logits': Tensor<'float64'>
}

/** The predict channels of {@link federatedClassifier}. */
export const FEDERATED_PREDICT: ChannelTable<FederatedPredictChannels> = {
  'query/logits': onceChannel('the output of the network', valueTypes.float64(['queries', 'classes'])),
}

/** A fitted federated classifier as data. */
export type FederatedParams = {
  readonly weights: Json
  readonly d: number
  readonly hidden: number[]
  readonly classes: number[]
  /** How many rows of each class each client held `[clients][classes]`. */
  readonly clientCounts: Json
}

/** What a fitted federated classifier does. */
export interface FederatedVerbs extends Verbs {
  readonly classes: readonly number[]
  /** How many rows of each class each client held `[clients, classes]`. */
  readonly clientCounts: Tensor<'int32'>
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

/** {@link federatedClassifier} with typed observables. */
export type FederatedClassifier = ObservableEstimator<
  FederatedHyper,
  FederatedState,
  FederatedParams,
  FederatedVerbs,
  string,
  ClassifierAnswers,
  FederatedFitChannels,
  FederatedPredictChannels
>

/** The sorted classes of the rows, each row's class index and the width of a row. */
function read(data: LearnData) {
  const who = 'federatedClassifier'
  const x = asTensor(data.x)
  const labels = asTensor(requireTargets(data, who))
  const classes = unique(labels).values
  const k = classes.shape[0] ?? 0
  if (k < 2) throw new OmaiError('value', `${who}: needs at least two classes`)
  return { x, labels, classes, k, y: searchsorted(classes, labels), d: x.shape[1] ?? 1 }
}

/** The clients' rows and the network of a training. */
function problemOf(data: LearnData, h: FederatedHyper, key: Key) {
  const { x, labels, k, y, d } = read(data)
  const of = splitClients(labels, h.clients, { split: h.split, alpha: h.alpha, key: foldIn(key, 1) })
  const sizes = classCounts(of, h.clients)
  if (item(min(sizes) as Tensor) === 0)
    throw new OmaiError('value', 'federatedClassifier: a client has no rows; use fewer clients')
  // The rows in the order of their clients, cut at each client's count.
  const order = argsort(of) as Tensor
  const cuts = toArray(sliceAxis(cumsum(sizes, 0), 0, 0, h.clients - 1)) as number[]
  const clients = split(order, cuts).map((rows) => xy(take(x, rows, 0) as Tensor, take(y, rows, 0) as Tensor))
  const model = mlp([d, ...h.hidden, k], { key: foldIn(key, 0) })
  return { x, y, k, clients, model }
}

/**
 * A classifier trained by federated averaging: the rows are dealt to `clients` (`splitClients`), every round each takes
 * `localSteps` gradient steps from the shared weights on its own rows, and the shared weights become the average of what
 * comes back. `mu > 0` makes it FedProx. The network is linear unless `hidden` widths are given. With one client it is
 * plain gradient descent. Bring features to a common scale first.
 *
 * @param hyper - Changes to {@link FEDERATED_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Federated averaging and FedProx classifier on simulated clients.
 * @example
 * ```ts
 * import { federatedClassifier } from 'omai-engine/networks'
 * const x = [[-2], [-1.5], [-1], [1], [1.5], [2]]
 * const y = [0, 0, 0, 1, 1, 1]
 * const fitted = federatedClassifier({ clients: 2, split: 'uniform', rounds: 5 }).fit({ x, y })
 * fitted.score({ x, y }) // => 1
 * ```
 */
export function federatedClassifier(hyper: Partial<FederatedHyper> = {}): FederatedClassifier {
  checkOptions('federatedClassifier', hyper, {
    clients: 'number',
    split: ['uniform', 'shards', 'dirichlet'],
    alpha: 'number',
    rounds: 'number',
    localSteps: 'number',
    batchSize: 'number',
    hidden: 'any',
    optimiser: 'any',
    learningRate: 'number',
    mu: 'number',
  })
  const complete = (h: Partial<FederatedHyper>): FederatedHyper => ({
    ...FEDERATED_DEFAULTS,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? FEDERATED_DEFAULTS.optimiser),
  })
  return observable<
    FederatedHyper,
    FederatedState,
    FederatedParams,
    FederatedVerbs,
    string,
    ClassifierAnswers,
    FederatedFitChannels,
    FederatedPredictChannels
  >(
    {
      name: 'federatedClassifier',
      kind: 'classifier',
      defaults: FEDERATED_DEFAULTS,
      channels: { fit: FEDERATED_FIT, predict: FEDERATED_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          clients: int(1, 100, { default: h.clients, label: 'clients' }),
          split: choice(['uniform', 'shards', 'dirichlet'], { default: h.split, label: 'split' }),
          alpha: real(0.01, 100, { log: true, default: h.alpha, label: 'Dirichlet concentration' }),
          rounds: int(1, 500, { default: h.rounds, label: 'rounds' }),
          localSteps: int(1, 500, { default: h.localSteps, label: 'local steps' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 10, { log: true, default: h.learningRate, label: 'learning rate' }),
          mu: real(0, 100, { default: h.mu, label: 'proximal weight' }),
        }),
      algorithm: (data, h, key) => {
        const p = problemOf(data, h, key)
        const run = federatedAveragingAlgorithm({
          model: p.model,
          start: p.model.params,
          clients: p.clients,
          classes: p.k,
          optimiser: () => optimisers.make(h.optimiser)(h.learningRate),
          localSteps: h.localSteps,
          ...(h.batchSize === undefined ? {} : { batchSize: h.batchSize }),
          mu: h.mu,
        })
        const logitsOf = (params: Params): Tensor => p.model.apply(params, p.x, { train: false }) as Tensor
        const accuracyOf = (params: Params): number => item(mean(equal(argmax(logitsOf(params), 1), p.y)) as Tensor)
        return {
          ...run,
          step: (s, ctx) => {
            const next = run.step(s, ctx)
            if (ctx.wants('fed/loss')) ctx.log('fed/loss', item(crossEntropy(logitsOf(next.params), p.y) as Tensor))
            if (ctx.wants('fed/accuracy')) ctx.log('fed/accuracy', accuracyOf(next.params))
            if (ctx.wants('fed/localAccuracy')) ctx.log('fed/localAccuracy', tensor(next.locals.map(accuracyOf)))
            return next
          },
        }
      },
      maxSteps: (h) => h.rounds,
      // The shared loss is what the rounds are after: the clients' losses, weighted by their sizes.
      contract: () => ({
        'fed/loss': scalar({
          description: 'cross-entropy of the shared network on all rows',
          quantity: 'objective',
          direction: 'lower',
        }),
      }),
      params: (s, data, h) => {
        const { d, classes } = read(data)
        return {
          weights: stateToJson(s.params),
          d,
          hidden: [...h.hidden],
          classes: Array.from(toFlat(classes)),
          clientCounts: toArray(s.counts) as Json,
        }
      },
      chain: (p) => {
        const model = mlp([p.d, ...p.hidden, p.classes.length])
        const weights = stateFromJson(p.weights) as Params
        const classes = asTensor(p.classes, 'float64')
        return (x, step) => {
          const logits = step(
            'query/logits',
            () => model.apply(weights, asTensor(x), { train: false }) as Tensor<'float64'>,
          )
          return {
            answers: {
              predicted: step('predicted', () => take(classes, argmax(logits(), 1), 0) as Tensor),
              proba: step('proba', () => softmax(logits(), 1) as Tensor),
            },
            channels: { 'query/logits': logits },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const base = {
          classes: p.classes,
          nFeaturesIn: p.d,
          clientCounts: asTensor(p.clientCounts as number[][], 'int32') as Tensor<'int32'>,
          predictProba: (x: TensorLike): Tensor => chain(x).answers.proba(),
          predict: (x: TensorLike): Tensor => chain(x).answers.predicted(),
        }
        return { ...base, score: withDefaultScore('classifier', base).score ?? ((): number => Number.NaN) }
      },
      records: () => [],
    },
    complete(hyper),
  )
}
