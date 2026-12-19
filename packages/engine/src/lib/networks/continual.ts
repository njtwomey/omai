/**
 * Learning tasks one after another. A network trained on a new task overwrites what the last one needed (catastrophic
 * forgetting). Two remedies are set beside plain training: rehearsal keeps a few rows of each past task and replays them
 * beside the new ones, and elastic weight consolidation (Kirkpatrick et al. 2017) holds each weight near where the past
 * tasks left it, the harder the more those tasks' predictions depend on it (the diagonal of the Fisher information).
 * The tasks are made from one labelled dataset: the same classes with the features in another order (`permuted`), or a
 * few new classes at a time (`classes`), where holding weights still is not enough.
 */

import { grad, vmap } from '../autodiff/index.ts'
import { type Json, OmaiError, range } from '../base/index.ts'
import { type TabularData, xy } from '../data/index.ts'
import { type ClassifierAnswers, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs, withDefaultScore } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { crossEntropy } from '../losses/index.ts'
import { fit, type Module, mlp, type Params } from '../nn/index.ts'
import { type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key, permutation, randint } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  argsort,
  asTensor,
  concat,
  cumsum,
  div,
  equal,
  floor,
  greaterEqual,
  item,
  max,
  mean,
  minimum,
  mul,
  reshape,
  searchsorted,
  sliceAxis,
  softmax,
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
  treeMap,
  unique,
  unstack,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  onceChannel,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { parameterVector } from './_parameters.ts'

/** What is done against forgetting. */
export type ContinualStrategy = 'plain' | 'rehearsal' | 'ewc'

/** How one task differs from the next. */
export type TaskShift = 'permuted' | 'classes'

/**
 * The diagonal of the Fisher information of a classifier's weights at some rows: the mean over the rows, and over the
 * classes weighted by the predicted probabilities, of the squared gradient of the log probability. It is large for a
 * weight that the predictions on those rows depend on.
 *
 * @param model - A network that ends in one logit per class.
 * @param params - The weights to take it at.
 * @param x - Rows `[n, d]`.
 * @returns A tree shaped like `params`.
 * @index function Diagonal Fisher information of a classifier's weights.
 * @example
 * ```ts
 * import { fisherDiagonal } from 'omai-engine/networks'
 * import { Linear } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { type Tensor, toFlat, zeros } from 'omai-engine/tensor'
 * const model = new Linear(1, 2, { key: key(0) })
 * // Two classes at even odds: p (1 - p) = 1/4 for each bias, times x squared for each weight.
 * const fisher = fisherDiagonal(model, { weight: zeros([2, 1]), bias: zeros([2]) }, [[2]])
 * toFlat(fisher['bias'] as Tensor) // => [0.25, 0.25]
 * toFlat(fisher['weight'] as Tensor) // => [1, 1]
 * ```
 */
export function fisherDiagonal(model: Module, params: Params, x: TensorLike): Params {
  const rows = asTensor(x)
  const n = rows.shape[0] ?? 0
  const d = rows.shape[1] ?? 1
  const probabilities = softmax(model.apply(params, rows, { train: false }) as Tensor, 1) as Tensor
  const classes = probabilities.shape[1] ?? 0
  let total: Params | undefined
  for (let c = 0; c < classes; c++) {
    const target = asTensor([c], 'int32')
    const perRow = vmap((row: Value) =>
      grad((p: Params) => crossEntropy(model.apply(p, reshape(row, [1, d]), { train: false }) as Tensor, target))(
        params,
      ),
    )(rows) as Params
    const weight = sliceAxis(probabilities, 1, c, c + 1)
    const part = treeMap((g) => {
      const leaf = g as Tensor
      const size = leaf.shape.slice(1)
      const spread = reshape(weight, [n, ...size.map(() => 1)])
      return div(sum(mul(square(leaf), spread), 0), n)
    }, perRow) as Params
    total = total === undefined ? part : (treeMap((a, b) => add(a as Value, b as Value), total, part) as Params)
  }
  return total as Params
}

/** A task: the rows it is learnt from and the rows it is scored on, targets as class indices. */
export interface ContinualTask {
  readonly train: TabularData
  readonly test: TabularData
}

const continualSchema = channels({
  metrics: {
    'cl/average': { description: 'mean accuracy on the tasks learnt so far', direction: 'higher' },
    'cl/forgetting': { description: 'mean accuracy lost on earlier tasks', direction: 'lower' },
  },
  tensors: {
    'cl/accuracy': { role: 'output', description: 'accuracy on every task', shape: ['tasks'] },
    'cl/curve': { role: 'output', description: 'accuracy on every task during training', shape: ['readings', 'tasks'] },
  },
})

/** What {@link continualAlgorithm} works on. */
export interface ContinualProblem {
  readonly model: Module
  /** The weights before the first task. */
  readonly start: Params
  readonly tasks: readonly ContinualTask[]
  readonly strategy: ContinualStrategy
  readonly optimiser: () => GradientTransformation
  /** Gradient steps on each task. */
  readonly steps: number
  readonly batchSize: number
  /** Rows of each past task that rehearsal keeps. */
  readonly memory: number
  /** The weight of the elastic penalty. */
  readonly lambda: number
  /**
   * The largest pull on one weight: `lambda F` is held below it (default none). A gradient step of size `r` overshoots
   * and grows once `lambda F` passes `2 / r`.
   */
  readonly stiffest?: number
  /** Rows the Fisher diagonal is taken over. */
  readonly fisherRows: number
  /** Gradient steps between the readings of `cl/curve`. */
  readonly every: number
}

/** The state after some tasks. */
export interface ContinualState {
  readonly params: Params
  /** The accuracy on every task after each task learnt `[tasks]` each. */
  readonly accuracy: readonly Tensor[]
  /** Rehearsal's rows of each past task. */
  readonly memory: readonly TabularData[]
  /** The summed Fisher diagonal of the past tasks, and the weights after the last (EWC). */
  readonly fisher?: Params
  readonly anchor?: Params
}

/**
 * How much the earlier tasks have lost: the mean over them of the best accuracy they had after any task so far, less the
 * accuracy they have now (Chaudhry et al. 2018).
 *
 * @param accuracy - The accuracy on every task after each task learnt, in order.
 * @returns The forgetting; 0 after one task.
 * @index function Average forgetting of earlier tasks.
 * @example
 * ```ts
 * import { forgetting } from 'omai-engine/networks'
 * forgetting([[0.9, 0.1], [0.5, 0.8]]) // => 0.4
 * ```
 */
export function forgetting(accuracy: readonly TensorLike[]): number {
  const i = accuracy.length - 1
  if (i < 1) return 0
  const table = stack(accuracy.map((row) => asTensor(row, 'float64'))) as Tensor
  const tasks = table.shape[1] ?? 0
  const past = sliceAxis(sliceAxis(table, 0, 0, i), 1, 0, i) as Tensor
  // A task's best counts from when it was learnt.
  const learnt = greaterEqual(reshape(arange(i), [i, 1]), reshape(arange(i), [1, i]))
  const best = max(where(learnt, past, 0), 0)
  const now = sliceAxis(sliceAxis(table, 0, i, i + 1), 1, 0, Math.min(i, tasks))
  return item(mean(sub(best, reshape(now, [i]))) as Tensor)
}

const accuracyOn = (scores: Value, y: TensorLike): number => item(mean(equal(argmax(scores, 1), y)) as Tensor)

/** `sum k (w - w*)^2 / 2` with `k = min(lambda F, stiffest)` for each weight. */
const elastic = (fisher: Params, anchor: Params, lambda: number, stiffest: number): ((params: Params) => Value) => {
  const k = minimum(mul(parameterVector(fisher), lambda), stiffest)
  const a = parameterVector(anchor)
  return (params) => mul(sum(mul(k, square(sub(parameterVector(params), a)))), 0.5)
}

/**
 * Tasks learnt in turn: a step is one task, trained for `steps` gradient steps with a fresh optimiser and then every
 * task scored. It logs `cl/accuracy`, `cl/average`, `cl/forgetting` and `cl/curve`.
 *
 * @param problem - The network, the tasks and what is done against forgetting.
 * @returns The algorithm.
 * @index algorithm Learn tasks in turn: plain, rehearsal or elastic weight consolidation.
 * @example
 * ```ts
 * import { continualAlgorithm } from 'omai-engine/networks'
 * import { xy } from 'omai-engine/data'
 * import { Linear } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = new Linear(1, 2, { key: key(0) })
 * const rows = xy([[-1], [1]], [0, 1])
 * const problem = { model, start: model.params, tasks: [{ train: rows, test: rows }], strategy: 'plain' as const,
 *   optimiser: () => sgd({ learningRate: 0.5 }), steps: 5, batchSize: 2, memory: 0, lambda: 0, fisherRows: 2, every: 5 }
 * runAlgorithm(continualAlgorithm(problem), { maxSteps: 1 }).state.accuracy.length // => 1
 * ```
 */
export function continualAlgorithm(problem: ContinualProblem): Algorithm<ContinualState> {
  const { model, tasks, strategy } = problem
  return {
    name: 'continual-learning',
    schema: continualSchema,
    config: { tasks: tasks.length, strategy, steps: problem.steps },
    init: () => ({ params: problem.start, accuracy: [], memory: [] }),
    done: (s) => (s.accuracy.length >= tasks.length ? 'completed' : undefined),
    reason: () => 'every task has been learnt',
    step: (s, ctx) => {
      const t = s.accuracy.length
      const task = tasks[t]
      if (task === undefined) throw new OmaiError('value', 'continualAlgorithm: no task left')
      const held = s.memory.length === 0 ? undefined : joined(s.memory)
      const scoreAll = (apply: (x: Value) => Value): number[] => tasks.map((k) => accuracyOn(apply(k.test.x), k.test.y))
      model.setParams(s.params)
      const curve = ctx.wants('cl/curve')
      const trained = fit(model, task.train, {
        objective: (params, batch, scope) => {
          const now = crossEntropy(scope.apply(params, batch.x), batch.y)
          if (held === undefined) return now
          // A batch of the rows kept from past tasks beside the batch of this one.
          const rows = (held.y as Tensor).shape[0] ?? 0
          const pick = randint(scope.key, [problem.batchSize], 0, rows)
          const past = scope.apply(params, take(held.x as Tensor, pick, 0))
          return add(now, crossEntropy(past, take(held.y as Tensor, pick, 0)))
        },
        phases: [{ optimizer: problem.optimiser(), steps: problem.steps }],
        batchSize: problem.batchSize,
        ...(s.fisher === undefined || s.anchor === undefined
          ? {}
          : { penalty: elastic(s.fisher, s.anchor, problem.lambda, problem.stiffest ?? Number.POSITIVE_INFINITY) }),
        ...(curve
          ? {
              readouts: {
                curve: { every: problem.every, read: (_p, scope) => tensor(scoreAll((x) => scope.apply(x))) },
              },
            }
          : {}),
        key: foldIn(ctx.key, 0),
      })
      const params = trained.params
      const now = tensor(scoreAll((x) => model.apply(params, x, { train: false }) as Value))
      const accuracy = [...s.accuracy, now]
      if (curve) ctx.log('cl/curve', stack((trained.readouts['curve'] ?? []).map((r) => r.value as Tensor)) as Tensor)
      if (ctx.wants('cl/accuracy')) ctx.log('cl/accuracy', now)
      if (ctx.wants('cl/average')) ctx.log('cl/average', item(mean(sliceAxis(now, 0, 0, t + 1)) as Tensor))
      if (ctx.wants('cl/forgetting')) ctx.log('cl/forgetting', forgetting(accuracy))
      if (strategy === 'rehearsal') {
        const rows = (task.train.y as Tensor).shape[0] ?? 0
        const keep = sliceAxis(permutation(foldIn(ctx.key, 1), rows), 0, 0, Math.min(problem.memory, rows))
        const kept = xy(
          take(task.train.x as Tensor, keep, 0) as Tensor,
          take(task.train.y as Tensor, keep, 0) as Tensor,
        )
        return { params, accuracy, memory: [...s.memory, kept] }
      }
      if (strategy === 'ewc') {
        const rows = (task.train.y as Tensor).shape[0] ?? 0
        const at = sliceAxis(permutation(foldIn(ctx.key, 2), rows), 0, 0, Math.min(problem.fisherRows, rows))
        const fresh = fisherDiagonal(model, params, take(task.train.x as Tensor, at, 0))
        const fisher =
          s.fisher === undefined ? fresh : (treeMap((a, b) => add(a as Value, b as Value), s.fisher, fresh) as Params)
        return { params, accuracy, memory: s.memory, fisher, anchor: params }
      }
      return { params, accuracy, memory: s.memory }
    },
  }
}

/** Several sets of rows as one. */
const joined = (parts: readonly TabularData[]): TabularData =>
  xy(
    concat(
      parts.map((p) => p.x as Tensor),
      0,
    ) as Tensor,
    concat(
      parts.map((p) => p.y as Tensor),
      0,
    ) as Tensor,
  )

/** The hyperparameters of {@link continualClassifier}. */
export interface ContinualHyper {
  /** What is done against forgetting (default `plain`). */
  readonly strategy: ContinualStrategy
  /** How a task differs from the last (default `permuted`). */
  readonly shift: TaskShift
  /** The number of tasks (default 4). */
  readonly tasks: number
  /** The hidden widths of the network (default `[64]`). */
  readonly hidden: readonly number[]
  /** Gradient steps on each task (default 200). */
  readonly steps: number
  readonly batchSize: number
  /** The `optimisers` option (default SGD). */
  readonly optimiser: SpaceValue
  readonly learningRate: number
  /** Rows of each past task that rehearsal keeps (default 40). */
  readonly memory: number
  /** The weight of the elastic penalty of `ewc`, on each weight at most `1 / learningRate` (default 10). */
  readonly lambda: number
  /** Rows the Fisher diagonal is taken over (default 200). */
  readonly fisherRows: number
  /** Gradient steps between the readings of `cl/curve` (default 20). */
  readonly every: number
  /** The share of the rows kept aside to score the tasks on (default 0.25). */
  readonly testFraction: number
}

/** The defaults of {@link continualClassifier}. */
export const CONTINUAL_DEFAULTS: ContinualHyper = {
  strategy: 'plain',
  shift: 'permuted',
  tasks: 4,
  hidden: [64],
  steps: 200,
  batchSize: 32,
  optimiser: { kind: 'sgd' },
  learningRate: 0.1,
  memory: 40,
  lambda: 10,
  fisherRows: 200,
  every: 20,
  testFraction: 0.25,
}

/** What a training on tasks in turn can report. */
export interface ContinualFitChannels {
  /** The accuracy on every task after the task just learnt `[tasks]`. */
  readonly 'cl/accuracy': TensorSteps<'float64'>
  /** The mean accuracy over the tasks learnt so far. */
  readonly 'cl/average': RealSteps
  /** How much the earlier tasks have lost from their best. */
  readonly 'cl/forgetting': RealSteps
  /** The accuracy on every task during the training on one `[readings, tasks]`. */
  readonly 'cl/curve': TensorSteps<'float64'>
}

/** The fit channels of {@link continualClassifier}. */
export const CONTINUAL_FIT: ChannelTable<ContinualFitChannels> = {
  'cl/accuracy': stepChannels.float64('accuracy on every task after the one just learnt', 'tasks'),
  'cl/average': stepChannels.real('mean accuracy over the tasks learnt so far', 'higher'),
  'cl/forgetting': stepChannels.real('accuracy the earlier tasks have lost from their best', 'lower'),
  'cl/curve': stepChannels.float64('accuracy on every task while one is learnt', 'readings', 'tasks'),
}

/** What lies behind a query of a continual classifier. */
export interface ContinualPredictChannels {
  /** The output of the network `[queries, classes]`. */
  readonly 'query/logits': Tensor<'float64'>
}

/** The predict channels of {@link continualClassifier}. */
export const CONTINUAL_PREDICT: ChannelTable<ContinualPredictChannels> = {
  'query/logits': onceChannel('the output of the network', valueTypes.float64(['queries', 'classes'])),
}

/** A fitted continual classifier as data. */
export type ContinualParams = {
  readonly weights: Json
  readonly d: number
  readonly hidden: number[]
  readonly classes: number[]
  readonly accuracy: Json
}

/** What a fitted continual classifier does. */
export interface ContinualVerbs extends Verbs {
  readonly classes: readonly number[]
  /** The accuracy on task `j` after learning task `i` `[tasks, tasks]`. */
  readonly taskAccuracy: Tensor<'float64'>
  /** Accuracy the earlier tasks lost by the end, from their best. */
  readonly forgetting: number
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

/** {@link continualClassifier} with typed observables. */
export type ContinualClassifier = ObservableEstimator<
  ContinualHyper,
  ContinualState,
  ContinualParams,
  ContinualVerbs,
  string,
  ClassifierAnswers,
  ContinualFitChannels,
  ContinualPredictChannels
>

/** The sorted classes of the rows, each row's class index and the width of a row. */
function read(data: LearnData) {
  const who = 'continualClassifier'
  const x = asTensor(data.x)
  const labels = asTensor(requireTargets(data, who))
  const classes = unique(labels).values
  const k = classes.shape[0] ?? 0
  if (k < 2) throw new OmaiError('value', `${who}: needs at least two classes`)
  return { x, classes, k, y: searchsorted(classes, labels), d: x.shape[1] ?? 1 }
}

/** The tasks a dataset is turned into. */
function tasksOf(data: LearnData, h: ContinualHyper, key: Key): ContinualTask[] {
  const who = 'continualClassifier'
  const { x, y, k, d } = read(data)
  const n = x.shape[0] ?? 0
  const t = h.tasks
  if (!(Number.isInteger(t) && t >= 1)) throw new OmaiError('value', `${who}: tasks must be a positive whole number`)
  if (h.shift === 'classes' && t > k) throw new OmaiError('value', `${who}: more tasks than classes`)
  const aside = Math.round(h.testFraction * n)
  if (!(aside >= 1 && aside < n)) throw new OmaiError('value', `${who}: testFraction leaves no rows on one side`)
  const order = permutation(foldIn(key, 0), n)
  const part = (from: number, to: number) => {
    const at = sliceAxis(order, 0, from, to)
    return { x: take(x, at, 0) as Tensor, y: take(y, at, 0) as Tensor }
  }
  const train = part(aside, n)
  const test = part(0, aside)
  if (h.shift === 'permuted') {
    return range(t).map((i) => {
      // The first task is the features as they are.
      const to = i === 0 ? asTensor(arange(d), 'int32') : permutation(foldIn(key, i), d)
      const moved = (rows: { x: Tensor; y: Tensor }) => xy(take(rows.x, to, 1) as Tensor, rows.y)
      return { train: moved(train), test: moved(test) }
    })
  }
  // The classes in order, shared out among the tasks.
  const taskOf = (rows: { y: Tensor }): Tensor => asTensor(floor(div(mul(rows.y, t), k)), 'int32') as Tensor
  const ofTask = (rows: { x: Tensor; y: Tensor }) => {
    const group = taskOf(rows)
    const sorted = argsort(group) as Tensor
    const counts = sum(equal(reshape(group, [-1, 1]), reshape(arange(t), [1, t])), 0) as Tensor
    const ends = cumsum(counts, 0) as Tensor
    return (i: number): TabularData => {
      const end = item(take(ends, i, 0) as Tensor)
      const count = item(take(counts, i, 0) as Tensor)
      if (count === 0) throw new OmaiError('value', `${who}: a task has no rows`)
      const at = sliceAxis(sorted, 0, end - count, end) as Tensor
      return xy(take(rows.x, at, 0) as Tensor, take(rows.y, at, 0) as Tensor)
    }
  }
  const trainOf = ofTask(train)
  const testOf = ofTask(test)
  return range(t).map((i) => ({ train: trainOf(i), test: testOf(i) }))
}

/**
 * A classifier that learns a sequence of tasks made from one dataset, with plain training, rehearsal or elastic weight
 * consolidation. `fit` returns the network after the last task, the accuracy on every task after each
 * (`taskAccuracy`) and how much was forgotten; `predict` reads features in their first order. Bring features to a
 * common scale first.
 *
 * @param hyper - Changes to {@link CONTINUAL_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Continual learning: forgetting, rehearsal and elastic weight consolidation.
 * @example
 * ```ts
 * import { continualClassifier } from 'omai-engine/networks'
 * const x = [[0, 1], [0, 0.9], [1, 0], [0.9, 0], [0.1, 1], [1, 0.1], [0, 0.8], [0.8, 0]]
 * const y = [0, 0, 1, 1, 0, 1, 0, 1]
 * const fitted = continualClassifier({ tasks: 2, hidden: [4], steps: 20, batchSize: 4 }).fit({ x, y })
 * fitted.taskAccuracy.shape // => [2, 2]
 * ```
 */
export function continualClassifier(hyper: Partial<ContinualHyper> = {}): ContinualClassifier {
  checkOptions('continualClassifier', hyper, {
    strategy: ['plain', 'rehearsal', 'ewc'],
    shift: ['permuted', 'classes'],
    tasks: 'number',
    hidden: 'any',
    steps: 'number',
    batchSize: 'number',
    optimiser: 'any',
    learningRate: 'number',
    memory: 'number',
    lambda: 'number',
    fisherRows: 'number',
    every: 'number',
    testFraction: 'number',
  })
  const complete = (h: Partial<ContinualHyper>): ContinualHyper => ({
    ...CONTINUAL_DEFAULTS,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? CONTINUAL_DEFAULTS.optimiser),
  })
  return observable<
    ContinualHyper,
    ContinualState,
    ContinualParams,
    ContinualVerbs,
    string,
    ClassifierAnswers,
    ContinualFitChannels,
    ContinualPredictChannels
  >(
    {
      name: 'continualClassifier',
      kind: 'classifier',
      defaults: CONTINUAL_DEFAULTS,
      channels: { fit: CONTINUAL_FIT, predict: CONTINUAL_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          strategy: choice(['plain', 'rehearsal', 'ewc'], { default: h.strategy, label: 'against forgetting' }),
          shift: choice(['permuted', 'classes'], { default: h.shift, label: 'shift between tasks' }),
          tasks: int(1, 50, { default: h.tasks, label: 'tasks' }),
          steps: int(1, 10_000, { default: h.steps, label: 'steps per task' }),
          batchSize: int(1, 1024, { default: h.batchSize, label: 'batch size' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 10, { log: true, default: h.learningRate, label: 'learning rate' }),
          memory: int(0, 10_000, { default: h.memory, label: 'rows kept per task' }),
          lambda: real(0, 1e6, { default: h.lambda, label: 'elastic weight' }),
          fisherRows: int(1, 10_000, { default: h.fisherRows, label: 'rows for the Fisher' }),
          every: int(1, 10_000, { default: h.every, label: 'steps between readings' }),
          testFraction: real(0.05, 0.9, { default: h.testFraction, label: 'share kept aside' }),
        }),
      algorithm: (data, h, key) => {
        const tasks = tasksOf(data, h, foldIn(key, 1))
        const { d, k } = read(data)
        const model = mlp([d, ...h.hidden, k], { key: foldIn(key, 0) })
        return continualAlgorithm({
          model,
          start: model.params,
          tasks,
          strategy: h.strategy,
          optimiser: () => optimisers.make(h.optimiser)(h.learningRate),
          steps: h.steps,
          batchSize: h.batchSize,
          memory: h.memory,
          lambda: h.lambda,
          stiffest: 1 / h.learningRate,
          fisherRows: h.fisherRows,
          every: h.every,
        })
      },
      maxSteps: (h) => h.tasks,
      params: (s, data, h) => {
        const { d, classes } = read(data)
        return {
          weights: stateToJson(s.params),
          d,
          hidden: [...h.hidden],
          classes: Array.from(toFlat(classes)),
          accuracy: s.accuracy.length === 0 ? [] : (toArray(stack(s.accuracy)) as Json),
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
        const table = asTensor(p.accuracy as number[][], 'float64') as Tensor<'float64'>
        const base = {
          classes: p.classes,
          nFeaturesIn: p.d,
          taskAccuracy: table,
          forgetting: forgetting(unstack(table, 0)),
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
