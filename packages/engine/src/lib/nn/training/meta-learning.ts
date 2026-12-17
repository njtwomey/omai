/**
 * Learning to adapt: the meta-learning loops over a model whose parameters are a starting point for fast fitting on a
 * new task. `adapt` takes a few gradient steps on a task's support set and is differentiable in the starting point
 * (it uses `grad`, which nests), so the second-order MAML gradient is the gradient of the query loss through it;
 * `metaLearnAlgorithm` and `metaLearn` run the outer loop over tasks drawn from a sampler: MAML (the query loss after
 * the inner steps, differentiated through them), first-order MAML (the query gradient at the adapted weights, applied to
 * the starting point), ANIL (MAML with only the last layer adapted in the inner loop) and Reptile (the starting point
 * moves towards the mean adapted weights, by a step epsilon that may follow a schedule).
 */

import { grad, valueAndGrad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { mse } from '../../losses/index.ts'
import {
  adam,
  applyUpdates,
  type GradientTransformation,
  globalNorm,
  type LearningRate,
  sgd,
} from '../../optim/index.ts'
import { foldIn, type Key, key as makeKey } from '../../random/index.ts'
import {
  add,
  asTensor,
  div,
  item,
  mul,
  primalOf,
  sub,
  type TensorLike,
  treeFlatten,
  treeMap,
  treePaths,
  treeUnflatten,
  type Value,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type ObservationOf,
  onlyWhen,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TraceSchema,
  valueTypes,
  withContract,
} from '../../trace/index.ts'
import type { Module, Params } from '../module/module.ts'

/** Inputs and targets of a set of examples of one task. */
export interface MetaSet {
  readonly x: TensorLike
  readonly y: TensorLike
}

/** One task: the examples the model adapts on (the support set) and those that score the adapted model (the query set). */
export interface MetaTask {
  readonly support: MetaSet
  readonly query: MetaSet
}

/** The outer-loop rules of {@link metaLearn}. */
export type MetaMethod = 'maml' | 'fomaml' | 'reptile' | 'anil'

/** A loss of predictions and targets, a scalar (default: mean squared error). */
export type MetaLoss = (prediction: Value, target: Value) => Value

/**
 * Which parameters a step may move: a predicate on parameter paths (`'4.weight'`, as `treePaths` names them), or a list
 * of path prefixes (`['4']` is every parameter of the module at key 4).
 */
export type ParamSelector = readonly string[] | ((path: string) => boolean)

const defaultLoss: MetaLoss = (prediction, target) => mse(prediction, target)

function selects(selector: ParamSelector | undefined): (path: string) => boolean {
  if (selector === undefined) return () => true
  if (typeof selector === 'function') return selector
  return (path) => selector.some((p) => path === p || path.startsWith(`${p}.`) || path.startsWith(`${p}[`))
}

/** Options of {@link adapt}. */
export interface AdaptOptions {
  /** Gradient steps on the support set (default 1). */
  readonly steps?: number
  /** The step size (default 0.01, the inner rate of Finn et al.). */
  readonly rate?: number
  /** The loss (default mean squared error). */
  readonly loss?: MetaLoss
  /** The parameters the steps move (default all); the others stay as they are. */
  readonly only?: ParamSelector
}

/**
 * Adapt a model to a task: `steps` plain gradient steps of size `rate` on the loss of the support set, starting from
 * `params`. The steps are written with `grad`, so called inside a `grad` the result is differentiable in `params`
 * (the gradient of a gradient: the second-order term of MAML); `only` moves some parameters and holds the rest, and the
 * gradient is taken with respect to the moving ones alone.
 *
 * @param model - The module.
 * @param params - The starting parameters.
 * @param support - The support set.
 * @param options - Steps, rate, loss and which parameters move.
 * @returns The adapted parameters, in the structure of `params`.
 * @concept meta-learning
 * @index function Adapt a model to a task by gradient steps on its support set; differentiable.
 * @example
 * ```ts
 * import { adapt, Linear } from 'omai-engine/nn'
 * import { item, tensor, type Value } from 'omai-engine/tensor'
 * const model = new Linear(1, 1, { bias: false })
 * // One step on x = 1, y = 1: w = 0 - 0.25 * d/dw (w - 1)^2 = 0.5.
 * item(adapt(model, { weight: tensor([[0]]) }, { x: [[1]], y: [[1]] }, { rate: 0.25 }).weight as Value) // => 0.5
 * ```
 */
export function adapt(
  model: Module<Value, Value>,
  params: Params,
  support: MetaSet,
  options: AdaptOptions = {},
): Params {
  const steps = options.steps ?? 1
  const rate = options.rate ?? 0.01
  const loss = options.loss ?? defaultLoss
  const x = asTensor(support.x)
  const y = asTensor(support.y)
  const { leaves, def } = treeFlatten(params)
  const moves = Object.keys(treePaths(params)).map(selects(options.only))
  const moving = leaves.map((_, i) => i).filter((i) => moves[i] === true)
  let current: Value[] = [...leaves]
  const build = (movingLeaves: readonly Value[]): Params => {
    const all = [...current]
    moving.forEach((at, k) => {
      all[at] = movingLeaves[k] as Value
    })
    return treeUnflatten(def, all) as Params
  }
  for (let s = 0; s < steps; s++) {
    const start = moving.map((i) => current[i] as Value)
    const g = grad((m: Value[]) => loss(model.apply(build(m), x), y))(start)
    const next = [...current]
    moving.forEach((at, k) => {
      next[at] = sub(start[k] as Value, mul(g[k] as Value, rate))
    })
    current = next
  }
  return treeUnflatten(def, current) as Params
}

/**
 * The parameters of the last top-level entry of a parameter tree (the output layer of a `Sequential`), as a prefix list
 * for {@link ParamSelector}: the head that ANIL adapts.
 *
 * @param params - The parameter tree.
 * @returns A selector of the last entry's parameters.
 * @throws OmaiError with code `value` when the tree has no entries.
 * @example
 * ```ts
 * import { lastLayer, mlp } from 'omai-engine/nn'
 * lastLayer(mlp([1, 4, 4, 1]).params) // => ['4']
 * ```
 */
export function lastLayer(params: Params): readonly string[] {
  const keys = Object.keys(params)
  const last = keys[keys.length - 1]
  if (last === undefined) throw new OmaiError('value', 'lastLayer: the parameter tree is empty')
  return [last]
}

/** One iteration of a meta-learning run. */
export interface MetaHistoryEntry {
  readonly iteration: number
  /** The mean query loss of the adapted parameters over the iteration's tasks. */
  readonly queryLoss: number
  /** The mean support loss before adapting. */
  readonly supportLoss: number
  /** The norm of the outer gradient (for Reptile, of the direction theta minus the mean adapted weights). */
  readonly gradNorm: number
  /** Reptile's step epsilon at this iteration (NaN for the other methods). */
  readonly epsilon: number
}

/** The state of a meta-learning run. */
export interface MetaState {
  readonly params: Params
  readonly optState: unknown
  readonly iteration: number
  readonly history: readonly MetaHistoryEntry[]
}

/** The paths a meta-learning run logs. */
export type MetaPath = 'meta/queryLoss' | 'meta/supportLoss' | 'meta/gradNorm' | 'meta/epsilon'

/** What a meta-learning run logs. */
export const metaContract: Contract<MetaState, MetaPath> = defineContract({
  'meta/queryLoss': scalar({
    description: 'the mean loss on the query sets after adapting on the support sets',
    direction: 'lower',
  }),
  'meta/supportLoss': scalar({ description: 'the mean loss on the support sets before adapting', direction: 'lower' }),
  'meta/gradNorm': scalar({
    description: 'the norm of the outer gradient (Reptile: of theta minus the mean adapted weights)',
    direction: 'lower',
    quantity: 'stationarity',
  }),
  'meta/epsilon': scalar({
    description: 'Reptile’s outer step epsilon',
    declared: onlyWhen('the method is reptile', stepChannel('Reptile’s outer step epsilon', valueTypes.real())),
  }),
})

// The channels of a run outside a session: the two losses `observe` writes and the contract's paths.
/** What {@link metaLearnAlgorithm} writes. */
export interface MetaLearnChannels {
  readonly queryLoss: RealSteps
  readonly supportLoss: RealSteps
  readonly 'meta/queryLoss': RealSteps
  readonly 'meta/supportLoss': RealSteps
  readonly 'meta/gradNorm': RealSteps
  readonly 'meta/epsilon': RealSteps
}

/**
 * The channels of {@link metaLearnAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { metaLearnChannels } from 'omai-engine/nn/training'
 * Object.keys(metaLearnChannels).length // => 6
 * ```
 */
export const metaLearnChannels: ChannelTable<MetaLearnChannels> = {
  queryLoss: stepChannels.real('the mean loss on the query sets after adapting', 'lower'),
  supportLoss: stepChannels.real('the mean loss on the support sets before adapting', 'lower'),
  'meta/queryLoss': stepChannels.real(metaContract['meta/queryLoss'].description, 'lower'),
  'meta/supportLoss': stepChannels.real(metaContract['meta/supportLoss'].description, 'lower'),
  'meta/gradNorm': stepChannels.real(metaContract['meta/gradNorm'].description, 'lower'),
  'meta/epsilon': stepChannels.real(metaContract['meta/epsilon'].description),
}

const metaSchema = (method: MetaMethod): TraceSchema => {
  const own = channels({
    metrics: {
      queryLoss: { description: metaLearnChannels.queryLoss.description, direction: 'lower' },
      supportLoss: { description: metaLearnChannels.supportLoss.description, direction: 'lower' },
    },
  })
  const schema = withContract(own, metaContract)
  if (method === 'reptile') return schema
  const { 'meta/epsilon': _, ...metrics } = schema.metrics
  return { ...schema, metrics }
}

/** Options of {@link metaLearn} and {@link metaLearnAlgorithm}. */
export interface MetaLearnOptions {
  /** The network; its parameters are the starting point (unless `params` is given). */
  readonly model: Module<Value, Value>
  /** A task from a key: the support and query sets. */
  readonly sampleTask: (key: Key) => MetaTask
  /** The outer-loop rule (default 'maml'). */
  readonly method?: MetaMethod
  /** Inner gradient steps per task (default 1). */
  readonly innerSteps?: number
  /** The inner step size (default 0.01). */
  readonly innerRate?: number
  /** Outer iterations. */
  readonly iterations: number
  /** Tasks per outer iteration (default 4). */
  readonly metaBatch?: number
  /**
   * The outer optimiser (default Adam at 1e-3; for Reptile, plain gradient descent at the step `epsilon`, so the update is
   * epsilon times the move towards the mean adapted weights).
   */
  readonly outerOptimiser?: GradientTransformation
  /** Reptile's step epsilon, a number or a schedule of the iteration (default: 1 annealed linearly to 0). */
  readonly epsilon?: LearningRate
  /** Drop the second-order terms of MAML and ANIL (their gradient at the adapted weights, applied to the start). */
  readonly firstOrder?: boolean
  /** The parameters ANIL adapts (default: the last top-level entry, {@link lastLayer}). */
  readonly head?: ParamSelector
  /** The loss (default mean squared error). */
  readonly loss?: MetaLoss
  /** Start from these parameters instead of the model's own. */
  readonly params?: Params
  /** The key of the run (default `key(0)`). */
  readonly key?: Key
}

const meanTrees = (trees: readonly Params[]): Params =>
  treeMap(
    (...ls) =>
      div(
        ls.reduce((a, b) => add(a, b)),
        ls.length,
      ),
    ...(trees as [Params, ...Params[]]),
  )

/**
 * The outer loop of meta-learning as an algorithm; one step is one outer iteration over `metaBatch` tasks. For MAML the
 * outer gradient is that of the mean query loss after `innerSteps` steps from the current parameters, through the steps;
 * with `firstOrder` (and for 'fomaml') it is the mean of the query gradients at the adapted weights. ANIL adapts only the
 * head in the inner loop. Reptile's direction is the starting point minus the mean adapted weights, stepped by the outer
 * optimiser (plain descent at epsilon by default). Logs the query and support losses, the outer gradient's norm and
 * epsilon.
 *
 * @param options - Model, task sampler, method and its knobs.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a non-positive meta-batch or iteration count.
 * @concept meta-learning
 * @index algorithm Meta-learning loop: MAML, first-order MAML, ANIL and Reptile over a task sampler.
 * @example
 * ```ts
 * import { Linear, metaLearnAlgorithm } from 'omai-engine/nn'
 * metaLearnAlgorithm({ model: new Linear(1, 1), sampleTask: () => ({ support: { x: [[1]], y: [[1]] }, query: { x: [[1]], y: [[1]] } }), iterations: 3 }).name // => 'maml'
 * ```
 */
export function metaLearnAlgorithm(options: MetaLearnOptions): Algorithm<MetaState, keyof MetaLearnChannels> {
  const method = options.method ?? 'maml'
  const batch = options.metaBatch ?? 4
  if (batch < 1 || options.iterations < 1) {
    throw new OmaiError('value', 'metaLearnAlgorithm: the meta-batch and the iterations must be at least 1')
  }
  const model = options.model
  const loss = options.loss ?? defaultLoss
  const inner = { steps: options.innerSteps ?? 1, rate: options.innerRate ?? 0.01, loss }
  const epsilon: LearningRate = options.epsilon ?? ((i) => 1 - i / options.iterations)
  const rate = (i: number): number => (typeof epsilon === 'number' ? epsilon : epsilon(i))
  const firstOrder = options.firstOrder === true || method === 'fomaml'
  const optimiser: GradientTransformation =
    options.outerOptimiser ??
    (method === 'reptile' ? sgd({ learningRate: (i: number) => rate(i) }) : adam({ learningRate: 1e-3 }))
  const queryLoss = (p: Params, t: MetaTask): Value => loss(model.apply(p, asTensor(t.query.x)), asTensor(t.query.y))
  const supportLoss = (p: Params, t: MetaTask): number =>
    item(primalOf(loss(model.apply(p, asTensor(t.support.x)), asTensor(t.support.y))))
  const innerOptions = (p: Params) => ({
    ...inner,
    ...(method === 'anil' ? { only: options.head ?? lastLayer(p) } : {}),
  })

  return {
    name: method,
    config: {
      method,
      innerSteps: inner.steps,
      innerRate: inner.rate,
      metaBatch: batch,
      iterations: options.iterations,
      firstOrder,
    },
    init: () => {
      const params = options.params ?? model.params
      return { params, optState: optimiser.init(params), iteration: 0, history: [] }
    },
    step: (s, ctx) => {
      const tasks = Array.from({ length: batch }, (_, b) => options.sampleTask(foldIn(ctx.key, b)))
      const before = tasks.reduce((a, t) => a + supportLoss(s.params, t), 0) / batch
      const adaptOn = (p: Params, t: MetaTask): Params => adapt(model, p, t.support, innerOptions(s.params))
      let direction: Params
      let after: number
      let eps = Number.NaN
      if (method === 'reptile') {
        eps = rate(s.iteration)
        const adapted = tasks.map((t) => adaptOn(s.params, t))
        direction = treeMap((p, a) => sub(p, a), s.params, meanTrees(adapted))
        after = adapted.reduce((a, p, b) => a + item(primalOf(queryLoss(p, tasks[b] as MetaTask))), 0) / batch
      } else if (firstOrder) {
        const parts = tasks.map((t) => valueAndGrad((r: Params) => queryLoss(r, t))(adaptOn(s.params, t)))
        direction = meanTrees(parts.map((p) => p.grad as Params))
        after = parts.reduce((a, p) => a + item(primalOf(p.value)), 0) / batch
      } else {
        const r = valueAndGrad((p: Params) =>
          div(
            tasks.map((t) => queryLoss(adaptOn(p, t), t)).reduce((a, b) => add(a, b)),
            batch,
          ),
        )(s.params)
        direction = r.grad as Params
        after = item(primalOf(r.value))
      }
      const u = optimiser.update(direction, s.optState, s.params)
      const entry: MetaHistoryEntry = {
        iteration: s.iteration,
        queryLoss: after,
        supportLoss: before,
        gradNorm: item(globalNorm(direction)),
        epsilon: eps,
      }
      ctx.log('meta/queryLoss', after)
      ctx.log('meta/supportLoss', before)
      ctx.log('meta/gradNorm', entry.gradNorm)
      if (method === 'reptile') ctx.log('meta/epsilon', eps)
      return {
        params: applyUpdates(s.params, u.updates) as Params,
        optState: u.state,
        iteration: s.iteration + 1,
        history: [...s.history, entry],
      }
    },
    done: (s) => {
      const last = s.history[s.history.length - 1]
      const lost = last === undefined ? undefined : divergedIfNotFinite(last.queryLoss, last.supportLoss, last.gradNorm)
      return lost ?? (s.iteration >= options.iterations ? 'completed' : undefined)
    },
    reason: (_s, _t, status) => (status === 'completed' ? `all ${options.iterations} meta-iterations done` : undefined),
    schema: metaSchema(method),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as MetaState,
    observe: (s): ObservationOf<MetaLearnChannels> => {
      const last = s.history[s.history.length - 1]
      return { metrics: last === undefined ? {} : { queryLoss: last.queryLoss, supportLoss: last.supportLoss } }
    },
  }
}

/** The outcome of {@link metaLearn}. */
export interface MetaLearnResult {
  /** The meta-learned starting point. */
  readonly params: Params
  /** One entry per outer iteration. */
  readonly history: readonly MetaHistoryEntry[]
}

/**
 * Meta-learn a starting point for fast adaptation: runs {@link metaLearnAlgorithm} for `iterations` outer steps and
 * returns the parameters and the per-iteration history. {@link adapt} then fits the learned start to a new task.
 *
 * @param options - Model, task sampler, method and its knobs.
 * @returns The meta-learned parameters and the history of query and support losses.
 * @throws OmaiError with code `value` for a non-positive meta-batch or iteration count.
 * @concept meta-learning
 * @index function Meta-learn a model's starting point: MAML, first-order MAML, ANIL or Reptile.
 * @example
 * ```ts
 * import { Linear, metaLearn } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { item, tensor, type Value } from 'omai-engine/tensor'
 * // Every task is y = x. One step of size 0.25 from w = 0 reaches 0.5; the query gradient there is 2 (0.5 - 1) = -1,
 * // so one unit-rate outer step moves w to 1.
 * const r = metaLearn({
 *   model: new Linear(1, 1, { bias: false }),
 *   params: { weight: tensor([[0]]) },
 *   sampleTask: () => ({ support: { x: [[1]], y: [[1]] }, query: { x: [[1]], y: [[1]] } }),
 *   method: 'fomaml', innerRate: 0.25, iterations: 1, metaBatch: 1, outerOptimiser: sgd({ learningRate: 1 }),
 * })
 * item(r.params['weight'] as Value) // => 1
 * ```
 */
export function metaLearn(options: MetaLearnOptions): MetaLearnResult {
  const { state } = runAlgorithm(metaLearnAlgorithm(options), {
    maxSteps: options.iterations,
    key: options.key ?? makeKey(0),
  })
  return { params: state.params, history: state.history }
}
