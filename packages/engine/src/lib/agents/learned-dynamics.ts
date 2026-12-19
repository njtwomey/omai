/**
 * Learned dynamics for model-based control: an ensemble of fitted networks seen as a `ControlModel`, so that the planners
 * of `mpcAgent` (the cross-entropy method, MPPI, iLQR) plan in a model fitted from transitions with the known cost of the
 * task, and the fitting of such an ensemble from states, actions and next states (standardised inputs and targets, one
 * network per member, each on the same data or on its own bootstrap resample).
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { xy } from '../data/index.ts'
import type { ControlModel } from '../environments/index.ts'
import { type DirectValue, type ObservableDirectEstimator, observableEstimator } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { mse } from '../losses/index.ts'
import { fit, type Module, mlp, type Params, Tanh } from '../nn/index.ts'
import { adam } from '../optim/index.ts'
import { foldIn, type Key, randint } from '../random/index.ts'
import {
  add,
  asTensor,
  concat,
  div,
  maximum,
  mean,
  mul,
  oneHot,
  primalOf,
  reshape,
  sliceAxis,
  stack,
  std,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  channels,
  onceChannel,
  openRun,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TraceTarget,
  valueTypes,
} from '../trace/index.ts'

/** The input and target scaling a network was fitted with: inputs become `(x - inputMean) / inputScale`, outputs `y * outputScale + outputMean`. */
export interface DynamicsNormaliser {
  readonly inputMean: TensorLike
  readonly inputScale: TensorLike
  readonly outputMean: TensorLike
  readonly outputScale: TensorLike
}

/** How the networks' outputs become a step of the model. */
export interface NetworkDynamicsOptions {
  /** The model whose cost, sizes, bounds and time step the learned model takes (its own dynamics are replaced). */
  readonly base: ControlModel
  /**
   * The network's input from batches of states `[..., n]` and actions `[..., m]`, written with tensor operations
   * (default their concatenation). Put the features the network should see here (`cos` and `sin` of an angle, scaled velocities).
   */
  readonly encode?: (state: Value, action: Value) => Value
  /** Whether the networks predict the change of state (default true) or the next state. */
  readonly predictDelta?: boolean
  /**
   * How the members are combined: `'mean'` (default) averages them; `'sample'` draws one member for every row of a
   * batch at every call (trajectory sampling, TS-1), from the model's key and a count of its calls, so the model
   * advances a counter and is not a pure function of its arguments.
   */
  readonly aggregate?: 'mean' | 'sample'
  /** The key `'sample'` draws members from (default `key(0)`). */
  readonly key?: Key
  /** The scaling the networks were fitted with (default none). */
  readonly normaliser?: DynamicsNormaliser
  /** The id of the model (default the base's id and `-learned`). */
  readonly id?: string
}

const asList = (nets: Module | readonly Module[]): readonly Module[] => ('apply' in nets ? [nets] : nets)

/**
 * A `ControlModel` whose dynamics are an ensemble of networks: the members' outputs on the encoded state and action,
 * combined by their mean (or one member per row), scaled back and added to the state. The cost, the bounds, the
 * time step and the sizes are the base model's, so a planner scores action sequences with the task's own cost in the
 * learned dynamics. It takes states and actions with any leading batch axes, so the batched rollouts of CEM and MPPI
 * make one pass of each network per step; the base model's equilibrium is not carried over.
 *
 * @param nets - The network of every member, or one network used by all (members differ in `params`).
 * @param params - The parameters of each member.
 * @param options - The base model, the input encoding, delta or next-state output, the combination and the scaling.
 * @returns The learned model.
 * @throws OmaiError with code `value` for no members and with code `shape` when the networks and parameters do not pair up.
 * @concept model-based-rl
 * @index function A control model whose dynamics are an ensemble of fitted networks.
 * @example
 * ```ts
 * import { controlModelFromNetworks } from 'omai-engine/agents'
 * import { doubleIntegratorModel } from 'omai-engine/environments'
 * import { Linear } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // An untrained linear network of the three inputs (position, velocity, force) to the two changes of state.
 * const net = new Linear(3, 2, { key: key(0) })
 * const model = controlModelFromNetworks(net, [net.params], { base: doubleIntegratorModel() })
 * toArray(model.dynamics(tensor([[0, 0]]), tensor([[0]]))).length // => 1
 * ```
 */
export function controlModelFromNetworks(
  nets: Module | readonly Module[],
  params: readonly Params[],
  options: NetworkDynamicsOptions,
): ControlModel {
  const list = asList(nets)
  if (params.length === 0) throw new OmaiError('value', 'controlModelFromNetworks: give at least one member')
  if (list.length !== 1 && list.length !== params.length)
    throw new OmaiError(
      'shape',
      `controlModelFromNetworks: ${list.length} networks for ${params.length} parameter sets`,
    )
  const { base, normaliser } = options
  const encode = options.encode ?? ((state: Value, action: Value): Value => concat([state, action], -1))
  const delta = options.predictDelta ?? true
  const aggregate = options.aggregate ?? 'mean'
  const k0 = resolveKey(options, 'controlModelFromNetworks')
  let calls = 0
  const members = (state: Value, action: Value): Value[] => {
    const features = encode(state, action)
    const x = normaliser === undefined ? features : div(sub(features, normaliser.inputMean), normaliser.inputScale)
    return params.map((p, i) => (list[list.length === 1 ? 0 : i] as Module).apply(p, x))
  }
  const combine = (outputs: readonly Value[], state: Value): Value => {
    if (aggregate === 'mean' || outputs.length === 1) {
      let total: Value = outputs[0] as Value
      for (const o of outputs.slice(1)) total = add(total, o)
      return div(total, outputs.length)
    }
    const size = state.shape[state.shape.length - 1] ?? 1
    const rows = state.shape.slice(0, -1).reduce((a, b) => a * b, 1)
    const drawn = randint(foldIn(k0, calls++), [rows], 0, outputs.length)
    // [members, rows, 1] selection weights against [members, rows, size] outputs.
    const weights = reshape(transpose(oneHot(drawn, outputs.length)), [outputs.length, rows, 1])
    const picked = sum(mul(reshape(stack(outputs), [outputs.length, rows, size]), weights), 0)
    return reshape(picked, state.shape)
  }
  const { equilibrium: _equilibrium, ...kept } = base
  return {
    ...kept,
    id: options.id ?? `${base.id}-learned`,
    dynamics: (state, action) => {
      const out = combine(members(state, action), state)
      const scaled = normaliser === undefined ? out : add(mul(out, normaliser.outputScale), normaliser.outputMean)
      return delta ? add(state, scaled) : scaled
    },
  }
}

/** Transitions to fit dynamics from: a batch of states, the actions taken and the states reached. */
export interface DynamicsTransitions {
  /** States `[N, n]`. */
  readonly states: TensorLike
  /** Actions `[N, m]`. */
  readonly actions: TensorLike
  /** The states that followed `[N, n]`. */
  readonly nextStates: TensorLike
}

/** Options of {@link fitDynamicsEnsemble}. */
export interface FitDynamicsOptions
  extends Pick<NetworkDynamicsOptions, 'base' | 'encode' | 'predictDelta' | 'aggregate' | 'key' | 'id'> {
  /** Ensemble size (default 5). */
  readonly members?: number
  /** Hidden widths of each network (default `[64, 64]`; none gives a linear model). */
  readonly hidden?: readonly number[]
  /** The hidden activation (default tanh). */
  readonly activation?: () => Module
  /** Adam steps per member (default 200). */
  readonly steps?: number
  readonly learningRate?: number
  /** Minibatch size (default 64). */
  readonly batchSize?: number
  /** Give each member its own bootstrap resample of the transitions (default false: they differ by initialisation and batches). */
  readonly bootstrap?: boolean
  /** Standardise the inputs and the targets with their mean and standard deviation (default true). */
  readonly normalise?: boolean
}

/** The ensemble {@link fitDynamicsEnsemble} fitted. */
export interface DynamicsEnsemble {
  /** The model to plan in. */
  readonly model: ControlModel
  readonly nets: readonly Module[]
  readonly params: readonly Params[]
  readonly normaliser: DynamicsNormaliser | undefined
  /** The loss of each member's last minibatch, in standardised units. */
  readonly losses: readonly number[]
}

const columnScale = (x: Value): Value => maximum(std(x, 0), 1e-6)

/**
 * Fit an ensemble of dynamics networks to transitions by regression (mean squared error, Adam) and wrap it as a
 * {@link ControlModel}: each member maps the standardised, encoded state and action to the standardised change of state,
 * and the planners of {@link mpcAgent} plan in the result. It is the supervised half of model-predictive control with
 * learned models; the known cost of the task comes from the base model.
 *
 * @param data - The transitions: states, actions and next states, one row each.
 * @param options - The base model, the ensemble size and architecture, the training schedule and the encoding.
 * @returns The model, the networks with their parameters, the scaling and each member's final loss.
 * @throws OmaiError with code `shape` for data of different lengths or of the wrong sizes for the base model, and with code `value` for fewer than two transitions or no members.
 * @concept model-based-rl
 * @index function Fit an ensemble of dynamics networks to transitions and return a control model.
 * @example
 * ```ts
 * import { fitDynamicsEnsemble } from 'omai-engine/agents'
 * import { doubleIntegratorModel } from 'omai-engine/environments'
 * import { key, normal } from 'omai-engine/random'
 * const base = doubleIntegratorModel()
 * const states = normal(key(0), [64, 2])
 * const actions = normal(key(1), [64, 1])
 * const nextStates = base.dynamics(states, actions)
 * const fitted = fitDynamicsEnsemble({ states, actions, nextStates }, { base, members: 2, hidden: [], steps: 200 })
 * fitted.params.length // => 2
 * ```
 */
export function fitDynamicsEnsemble(
  data: DynamicsTransitions,
  options: FitDynamicsOptions & TraceTarget,
): DynamicsEnsemble {
  return fitMembers(data, options)
}

// The work of `fitDynamicsEnsemble`; `onMember` hears each member's final loss as it is fitted.
function fitMembers(
  data: DynamicsTransitions,
  options: FitDynamicsOptions & TraceTarget,
  onMember?: (member: number, loss: number) => void,
): DynamicsEnsemble {
  const { base } = options
  const states = primalOf(asTensor(data.states))
  const actions = primalOf(asTensor(data.actions))
  const next = primalOf(asTensor(data.nextStates))
  const n = states.shape[0] ?? 0
  if ((actions.shape[0] ?? 0) !== n || (next.shape[0] ?? 0) !== n)
    throw new OmaiError('shape', 'fitDynamicsEnsemble: states, actions and nextStates differ in length')
  if (n < 2) throw new OmaiError('value', 'fitDynamicsEnsemble: need at least two transitions')
  if (states.shape[1] !== base.stateSize || next.shape[1] !== base.stateSize || actions.shape[1] !== base.actionSize)
    throw new OmaiError(
      'shape',
      `fitDynamicsEnsemble: expected states of size ${base.stateSize} and actions of size ${base.actionSize}`,
    )
  const members = options.members ?? 5
  if (!(Number.isInteger(members) && members >= 1))
    throw new OmaiError('value', 'fitDynamicsEnsemble: members must be a positive integer')
  const encode = options.encode ?? ((s: Value, a: Value): Value => concat([s, a], -1))
  const delta = options.predictDelta ?? true
  const features = primalOf(encode(states, actions))
  const targets = primalOf(delta ? sub(next, states) : next)
  const normalise = options.normalise ?? true
  const normaliser: DynamicsNormaliser | undefined = normalise
    ? {
        inputMean: mean(features, 0),
        inputScale: columnScale(features),
        outputMean: mean(targets, 0),
        outputScale: columnScale(targets),
      }
    : undefined
  const inputs = normaliser === undefined ? features : div(sub(features, normaliser.inputMean), normaliser.inputScale)
  const outputs = normaliser === undefined ? targets : div(sub(targets, normaliser.outputMean), normaliser.outputScale)
  const width = features.shape[features.shape.length - 1] ?? 1
  const k0 = resolveKey(options, 'fitMembers')
  const hidden = options.hidden ?? [64, 64]
  const nets: Module[] = []
  const params: Params[] = []
  const losses: number[] = []
  // One run for the ensemble, each member's training a child of it.
  const info = {
    name: 'fitDynamicsEnsemble',
    seed: null,
    config: { members, steps: options.steps ?? 200 },
    schema: channels({
      metrics: {
        memberLoss: { description: 'last training loss of the member', direction: 'lower', quantity: 'objective' },
      },
    }),
  }
  const run = openRun(options, info)
  for (let m = 0; m < members; m++) {
    const net = mlp([width, ...hidden, base.stateSize], {
      activation: options.activation ?? ((): Module => new Tanh()),
      key: foldIn(k0, 10 + m),
    })
    const rows = options.bootstrap === true ? randint(foldIn(k0, 500 + m), [n], 0, n) : undefined
    const x = rows === undefined ? inputs : take(inputs, rows, 0)
    const y = rows === undefined ? outputs : take(outputs, rows, 0)
    let result: ReturnType<typeof fit>
    try {
      result = fit(net, xy(x, y), {
        loss: (p, t) => mse(p, t),
        phases: [{ optimizer: adam({ learningRate: options.learningRate ?? 0.01 }), steps: options.steps ?? 200 }],
        batchSize: Math.min(options.batchSize ?? 64, n),
        key: foldIn(k0, 1000 + m),
        ...(run.enabled ? { parent: run } : {}),
      })
    } catch (error) {
      run.end('failed', m, {}, error instanceof Error ? error.message : String(error))
      throw error
    }
    nets.push(net)
    params.push(result.params)
    losses.push(result.losses[result.losses.length - 1] ?? Number.NaN)
    run.metric(m + 1, 'memberLoss', losses[m] as number)
    onMember?.(m + 1, losses[m] as number)
  }
  const finite = losses.every((l) => Number.isFinite(l))
  run.end(
    finite ? 'completed' : 'diverged',
    members,
    {},
    finite ? `all ${members} members are fitted` : 'the training loss of a member is not finite',
  )
  const model = controlModelFromNetworks(nets, params, {
    base,
    encode,
    predictDelta: delta,
    ...(options.aggregate === undefined ? {} : { aggregate: options.aggregate }),
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(normaliser === undefined ? {} : { normaliser }),
    ...(options.id === undefined ? {} : { id: options.id }),
  })
  return { model, nets, params, normaliser, losses }
}

/** What a fit of the dynamics ensemble reports. */
export interface DynamicsEnsembleFitChannels {
  /** Each member's last training loss, at the step of its number (from 1), in standardised units. */
  readonly 'solver/memberLoss': RealSteps
}

/** What lies behind a predicted next state: the members' disagreement is the model's uncertainty. */
export interface DynamicsEnsemblePredictChannels {
  /** Each member's predicted next state `[members, queries, n]`. */
  readonly 'query/members': Tensor<'float64'>
}

const ENSEMBLE_FIT: ChannelTable<DynamicsEnsembleFitChannels> = {
  'solver/memberLoss': stepChannels.real('last training loss of the member', 'lower'),
}

const ENSEMBLE_PREDICT: ChannelTable<DynamicsEnsemblePredictChannels> = {
  'query/members': onceChannel('the next state each member predicts', valueTypes.float64(['members', 'queries', 'n'])),
}

/** The answers of a fitted dynamics ensemble's query. */
export interface DynamicsAnswers {
  /** The next states `[queries, n]` of the combined model. */
  readonly predicted: Tensor
}

/** The learnt parameters of a dynamics ensemble, as JSON: the networks' tensors and the scaling. */
export type DynamicsEnsembleParams = {
  /** The width of a network's input, the encoded state and action. */
  readonly width: number
  /** The parameters of each member (tensors in the encoding of `stateToJson`). */
  readonly members: Json
  /** The scaling (in the same encoding), or null. */
  readonly normaliser: Json
  /** The loss of each member's last minibatch. */
  readonly losses: number[]
}

/** The verbs of a fitted dynamics ensemble. */
export interface DynamicsEnsembleVerbs extends Omit<DynamicsEnsemble, 'params'> {
  /** The parameters of each member's network (the fitted value's `params` are these as JSON). */
  readonly networks: readonly Params[]
  /** The next states of rows of `[state, action]`. */
  readonly predict: (x: TensorLike) => Tensor
}

/** A dynamics ensemble with observables. */
export type DynamicsEnsembleEstimator = ObservableDirectEstimator<
  FitDynamicsOptions,
  DirectValue<DynamicsEnsembleParams, DynamicsEnsembleVerbs>,
  DynamicsAnswers,
  DynamicsEnsembleFitChannels,
  DynamicsEnsemblePredictChannels
>

// The networks and the control model of stored parameters.
function ensembleOf(params: DynamicsEnsembleParams, options: FitDynamicsOptions): DynamicsEnsemble {
  const { base } = options
  const k0 = resolveKey(options, 'ensembleOf')
  const trees = stateFromJson(params.members) as Params[]
  const normaliser = params.normaliser === null ? undefined : (stateFromJson(params.normaliser) as DynamicsNormaliser)
  const nets = trees.map((_, m) =>
    mlp([params.width, ...(options.hidden ?? [64, 64]), base.stateSize], {
      activation: options.activation ?? ((): Module => new Tanh()),
      key: foldIn(k0, 10 + m),
    }),
  )
  const model = controlModelFromNetworks(nets, trees, modelOptions(options, normaliser))
  return { model, nets, params: trees, normaliser, losses: params.losses }
}

// How the fitted networks become a control model, from the options of a fit.
function modelOptions(options: FitDynamicsOptions, normaliser: DynamicsNormaliser | undefined): NetworkDynamicsOptions {
  return {
    base: options.base,
    encode: options.encode ?? ((s: Value, a: Value): Value => concat([s, a], -1)),
    predictDelta: options.predictDelta ?? true,
    ...(options.aggregate === undefined ? {} : { aggregate: options.aggregate }),
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(normaliser === undefined ? {} : { normaliser }),
    ...(options.id === undefined ? {} : { id: options.id }),
  }
}

// The states and actions of rows `[state, action]`.
function splitRows(x: TensorLike, base: ControlModel): { states: Value; actions: Value } {
  const rows = asTensor(x) as Value
  const width = base.stateSize + base.actionSize
  if (rows.shape.length !== 2 || rows.shape[1] !== width)
    throw new OmaiError('shape', `dynamicsEnsemble: rows must hold a state and an action, [n, ${width}]`)
  return {
    states: sliceAxis(rows, 1, 0, base.stateSize),
    actions: sliceAxis(rows, 1, base.stateSize, width),
  }
}

/**
 * The dynamics ensemble of {@link fitDynamicsEnsemble} as an estimator: the rows of `x` are a state followed by the
 * action taken in it, `y` the states that followed. It records each member's loss while fitting and, for a query, what
 * each member predicts. The fitted value holds the control model to plan in.
 *
 * @param options - The base model, the ensemble size and architecture, the training schedule and the encoding.
 * @returns The estimator.
 * @throws OmaiError with code `value` without targets, and the errors of {@link fitDynamicsEnsemble}.
 * @concept model-based-rl
 * @index estimator Ensemble of dynamics networks fitted to transitions, giving a control model.
 * @example
 * ```ts
 * import { dynamicsEnsemble } from 'omai-engine/agents'
 * import { doubleIntegratorModel } from 'omai-engine/environments'
 * import { key, normal } from 'omai-engine/random'
 * import { concat } from 'omai-engine/tensor'
 * const base = doubleIntegratorModel()
 * const states = normal(key(0), [16, 2])
 * const actions = normal(key(1), [16, 1])
 * const x = concat([states, actions], 1)
 * const fitted = dynamicsEnsemble({ base, members: 2, hidden: [], steps: 5 }).fit({ x, y: base.dynamics(states, actions) })
 * fitted.predict(x).shape // => [16, 2]
 * ```
 */
export function dynamicsEnsemble(options: FitDynamicsOptions): DynamicsEnsembleEstimator {
  checkOptions('agents/dynamics-ensemble', options, {
    members: 'number',
    hidden: 'any',
    activation: 'any',
    steps: 'number',
    learningRate: 'number',
    batchSize: 'number',
    bootstrap: 'boolean',
    normalise: 'boolean',
    base: 'any',
    encode: 'any',
    predictDelta: 'boolean',
    aggregate: ['mean', 'sample'],
    key: 'any',
    id: 'string',
  })
  return observableEstimator<
    FitDynamicsOptions,
    DynamicsEnsembleParams,
    DynamicsEnsembleVerbs,
    DynamicsAnswers,
    DynamicsEnsembleFitChannels,
    DynamicsEnsemblePredictChannels
  >(
    {
      name: 'agents/dynamics-ensemble',
      kind: 'regressor',
      defaults: options,
      channels: { fit: ENSEMBLE_FIT, predict: ENSEMBLE_PREDICT },
      fit: (data, h, fitOptions, report) => {
        if (data.y === undefined) throw new OmaiError('value', 'dynamicsEnsemble: y must hold the next states')
        const { states, actions } = splitRows(data.x, h.base)
        const { parent, key } = fitOptions
        const fitted = fitMembers(
          { states, actions, nextStates: data.y },
          {
            ...h,
            ...(key === undefined ? {} : { key }),
            ...(parent === undefined ? {} : { parent }),
          },
          (member, loss) => report.at(member)('solver/memberLoss', () => loss),
        )
        const encoded = (h.encode ?? ((s: Value, a: Value): Value => concat([s, a], -1)))(states, actions)
        return {
          width: encoded.shape[encoded.shape.length - 1] ?? 1,
          members: stateToJson(fitted.params),
          normaliser: fitted.normaliser === undefined ? null : stateToJson(fitted.normaliser),
          losses: [...fitted.losses],
        }
      },
      chain: (params, h) => {
        const built = ensembleOf(params, h)
        const each = built.params.map((p, m) =>
          controlModelFromNetworks(built.nets[m] as Module, [p], modelOptions(h, built.normaliser)),
        )
        return (x, step) => {
          const rows = step('rows', () => splitRows(x, h.base))
          return {
            answers: {
              predicted: step('predicted', () => built.model.dynamics(rows().states, rows().actions) as Tensor),
            },
            channels: {
              'query/members': step('query/members', () => {
                const { states, actions } = rows()
                return stack(each.map((m) => m.dynamics(states, actions) as Value)) as Tensor<'float64'>
              }),
            },
          }
        }
      },
      verbs: (params, h, chain) => {
        const { params: networks, ...built } = ensembleOf(params, h)
        return { ...built, networks, predict: (x) => chain(x).answers.predicted() }
      },
    },
    options,
  )
}
