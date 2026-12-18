/**
 * Stochastic vector field mixtures (SVFM; Twomey, Kozlowski and Santos-Rodriguez 2020): a neural ODE whose state is
 * pushed along one of K learnt vector fields, with the field chosen by mixing weights that depend on where the state is.
 * One field cannot take two points that start together to different places, cannot swap two points, and drags
 * every point the same distance; a mixture can, because each point follows the field of the component it belongs to. The
 * weights come from the start state (pick and stick: a point keeps its component) or are revised at each grid time by a
 * forward filter over learnt emissions and transitions (forward filtering), the component states being moment-matched
 * after each update. The objective is the mixture density loss of the end states with two optional regularisers, the
 * transport loss (how far each component moves in an interval, weighted by its probability) and the variance loss (how
 * much each component's field changes along its path).
 *
 * The units here are deterministic vector fields; the stochastic ones of the paper (a direction and a speed
 * distribution) are not built.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { odeSolver } from '../dynamics/ode/index.ts'
import { mixtureDensityNll } from '../losses/index.ts'
import { adam, applyUpdates, chain as chainOptimisers, clipByGlobalNorm, globalNorm } from '../optim/index.ts'
import { foldIn, type Key, permutation, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  concat,
  cumsum,
  div,
  equal,
  exp,
  expandDims,
  eye,
  fromStorage,
  item,
  lessEqual,
  linspace,
  log,
  logSoftmax,
  logsumexp,
  matmul,
  maximum,
  mean,
  minimum,
  mul,
  ones,
  primalOf,
  relu,
  reshape,
  sliceAxis,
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
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  onceChannel,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { type Chain, type ObservableEstimator, observable, type RegressorAnswers } from './bases/observable.ts'
import { matrixView } from './validation.ts'

const WHO = 'svfm'

/** How the component of a point is chosen: once, from the start state, or revised at every grid time by a filter. */
export type SvfmSelection = 'pick-and-stick' | 'forward-filtering'

/** Options of {@link svfmAlgorithm} and {@link svfm}. */
export interface SvfmOptions {
  /** The number of vector fields K (default 2; 1 is a plain neural ODE trained on the squared error). */
  readonly components?: number
  /** Pick and stick (default) or forward filtering; with one component the two are the same. */
  readonly selection?: SvfmSelection
  /** The weights of the two regularisers in the objective (default 0, off). */
  readonly losses?: { readonly transport?: number; readonly variance?: number }
  /** The width of the hidden layer of each field (default 32). */
  readonly hidden?: number
  /** The grid intervals of unit time, one RK4 step each (default 5). */
  readonly grid?: number
  /** The weight the transitions give to staying in a component at the start, under forward filtering (default 0.9). */
  readonly stickiness?: number
  /** A factor on the logits of the starting weights, so that the fields specialise before the weights commit (default 0.2). */
  readonly priorRate?: number
  /** The minibatch size (default 50, or all rows if fewer). */
  readonly batchSize?: number
  /** Minibatches (default 400). */
  readonly steps?: number
  /** The Adam learning rate (default 0.01). */
  readonly learningRate?: number
  /** The global norm the gradient is clipped to (default 1). */
  readonly clipNorm?: number
}

/** Hyperparameters of {@link svfm}: the options, all given. */
export interface SvfmHyper {
  readonly components: number
  readonly selection: SvfmSelection
  readonly losses: { readonly transport: number; readonly variance: number }
  readonly hidden: number
  readonly grid: number
  readonly stickiness: number
  readonly priorRate: number
  readonly batchSize: number
  readonly steps: number
  readonly learningRate: number
  readonly clipNorm: number
}

/**
 * The defaults of {@link svfm}: two fields of 32 hidden units, pick and stick, five grid intervals, no regularisers,
 * 400 Adam steps at 0.01 on minibatches of 50.
 *
 * @example
 * ```ts
 * import { SVFM_DEFAULTS } from 'omai-engine/learn'
 * SVFM_DEFAULTS.components // => 2
 * ```
 */
export const SVFM_DEFAULTS: SvfmHyper = {
  components: 2,
  selection: 'pick-and-stick',
  losses: { transport: 0, variance: 0 },
  hidden: 32,
  grid: 5,
  stickiness: 0.9,
  priorRate: 0.2,
  batchSize: 50,
  steps: 400,
  learningRate: 0.01,
  clipNorm: 1,
}

const settled = (o: SvfmOptions): SvfmHyper => ({
  ...SVFM_DEFAULTS,
  ...o,
  losses: { ...SVFM_DEFAULTS.losses, ...o.losses },
})

function check(h: SvfmHyper): void {
  const whole = (name: string, v: number, least: number): void => {
    if (!Number.isInteger(v) || v < least)
      throw new OmaiError('value', `${WHO}: ${name} must be an integer of at least ${least}, got ${v}`)
  }
  whole('components', h.components, 1)
  whole('hidden', h.hidden, 1)
  whole('grid', h.grid, 1)
  whole('batchSize', h.batchSize, 1)
  whole('steps', h.steps, 0)
  if (!(h.stickiness > 0 && h.stickiness < 1)) throw new OmaiError('value', `${WHO}: stickiness must lie in (0, 1)`)
  if (!(h.learningRate > 0)) throw new OmaiError('value', `${WHO}: learningRate must be positive`)
  if (!(h.priorRate > 0)) throw new OmaiError('value', `${WHO}: priorRate must be positive`)
  if (!(h.clipNorm > 0)) throw new OmaiError('value', `${WHO}: clipNorm must be positive`)
  if (!(h.losses.transport >= 0 && h.losses.variance >= 0))
    throw new OmaiError('value', `${WHO}: the loss weights must not be negative`)
}

/** K stacked layers: the weights [K, in, out] and the biases [K, 1, out]. */
interface Layer {
  weight: Value
  bias: Value
}

/** Everything that is trained. */
interface Params {
  /** The fields: a hidden layer and an output layer, K of each. */
  fields: Layer[]
  /** The logits of the starting weights, one layer from the start state; none for one component. */
  prior: Layer[]
  /** The filter's emissions, one layer; only under forward filtering. */
  emission: Layer[]
  /** The filter's transitions, one layer to K x K logits; only under forward filtering. */
  transition: Layer[]
  /** The log of the standard deviation every component's end state is given besides its own spread. */
  logNoise: Value
}

/** The model over the grid for a batch of start states [B, S]. */
interface Propagation {
  /** The component states after the update at each grid time [K, B, S]. */
  states: Value[]
  /** The states where each interval ended, before the update [K, B, S]. */
  arrived: Value[]
  /** The spread of each component [K, B] (zero without forward filtering). */
  spread: Value[]
  /** log of the mixing weights at each grid time [B, K]. */
  logWeights: Value[]
  /** The field at the arrived states [K, B, S]. */
  fields: Value[]
  /** The states at every solver time, for drawing paths: [K, B, S], one per sub-step of every interval. */
  frames: Value[]
}

const inputsOf = (z: Value, t: number): Value => concat([z, mul(ones([...z.shape.slice(0, -1), 1]), t)], -1)

/** K networks at once by batched products: inputs [K, B, in] or [B, in], outputs [K, B, out]. */
function stacked(layers: readonly Layer[], x: Value): Value {
  let h = x
  layers.forEach((l, i) => {
    h = add(matmul(h, l.weight), l.bias)
    if (i < layers.length - 1) h = relu(h)
  })
  return h
}

function layer(k: Key, count: number, inF: number, out: number, bound: number, bias?: Value): Layer {
  return { weight: uniform(k, [count, inF, out], { low: -bound, high: bound }), bias: bias ?? zeros([count, 1, out]) }
}

const he = (inF: number): number => Math.sqrt(6 / inF)
const xavier = (inF: number, out: number, gain: number): number => gain * Math.sqrt(6 / (inF + out))

/** The model of K fields on S-dimensional states, as functions of the parameters. */
function svfmModel(K: number, S: number, h: SvfmHyper) {
  const T = h.grid
  const inF = S + 1
  const filtering = h.selection === 'forward-filtering' && K > 1
  const fixedEye = eye(K)
  const gridTimes = toFlat(linspace(0, 1, T + 1))

  const init = (key: Key): Params => {
    const stay = Math.log((h.stickiness * Math.max(1, K - 1)) / (1 - h.stickiness))
    return {
      fields: [
        layer(foldIn(key, 0), K, inF, h.hidden, he(inF)),
        layer(foldIn(key, 1), K, h.hidden, S, xavier(h.hidden, S, 0.5)),
      ],
      prior: K === 1 ? [] : [layer(foldIn(key, 2), 1, inF, K, xavier(inF, K, 1))],
      emission: filtering ? [layer(foldIn(key, 3), 1, inF, K, xavier(inF, K, 0.1))] : [],
      transition: filtering
        ? [layer(foldIn(key, 4), 1, inF, K * K, xavier(inF, K * K, 0.1), reshape(mul(fixedEye, stay), [1, 1, K * K]))]
        : [],
      logNoise: tensor(Math.log(0.1)),
    }
  }

  const field = (p: Params, t: number, z: Value): Value => stacked(p.fields, inputsOf(z, t))

  const prior = (p: Params, x: Value): Value => {
    const B = x.shape[0] ?? 0
    if (K === 1) return zeros([B, 1])
    return logSoftmax(reshape(mul(stacked(p.prior, inputsOf(x, 0)), h.priorRate), [B, K]), -1)
  }

  /** Forward filtering at a grid time (eq. 5): the new log weights, and the moment-matched states and spreads. */
  const filter = (p: Params, t: number, logW: Value, states: Value, spread: Value) => {
    if (!filtering) return { logW, states, spread }
    const B = states.shape[1] ?? 0
    const x = reshape(inputsOf(states, t), [K * B, inF])
    // log psi_j at the state reached under component j: [K(j), B].
    const logPsi = sum(
      mul(reshape(logSoftmax(stacked(p.emission, x), -1), [K, B, K]), reshape(fixedEye, [K, 1, K])),
      -1,
    )
    // Row j of log Psi at the state reached under j: [K(j), B, K(k)].
    const logRow = sum(
      mul(logSoftmax(reshape(stacked(p.transition, x), [K, B, K, K]), -1), reshape(fixedEye, [K, 1, K, 1])),
      2,
    )
    const logJoint = add(add(expandDims(transpose(logW, [1, 0]), -1), expandDims(logPsi, -1)), logRow)
    const logUnnorm = logsumexp(logJoint, 0) // [B, K]
    const next = sub(logUnnorm, expandDims(logsumexp(logUnnorm, -1), -1))
    // omega_jk = P(j at the last grid time | k now), [B, K(k), K(j)].
    const omega = exp(transpose(sub(logJoint, expandDims(logUnnorm, 0)), [1, 2, 0]))
    const m = transpose(states, [1, 0, 2]) // [B, K(j), S]
    const mixed = matmul(omega, m) // [B, K(k), S]
    const second = add(square(transpose(spread, [1, 0])), div(sum(square(m), -1), S)) // [B, K(j)]
    const mixedSecond = reshape(matmul(omega, expandDims(second, -1)), [B, K])
    const v = sub(mixedSecond, div(sum(square(mixed), -1), S))
    return {
      logW: next,
      states: transpose(mixed, [1, 0, 2]),
      spread: transpose(sqrt(add(maximum(v, 0), 1e-12)), [1, 0]),
    }
  }

  /** The states at the grid times, each interval taking sub RK4 steps (training takes one). */
  const propagate = (p: Params, x: Value, sub = 1): Propagation => {
    const B = x.shape[0] ?? 0
    const start = mul(expandDims(x, 0), ones([K, 1, 1]))
    let logW = prior(p, x)
    const out: Propagation = {
      states: [start],
      arrived: [start],
      spread: [zeros([K, B])],
      logWeights: [logW],
      fields: [field(p, 0, start)],
      frames: [start],
    }
    const solve = odeSolver('RK4', { dt: 1 / (T * sub) })
    const f = (t: number, z: Value): Value => field(p, t, z)
    if (!filtering) {
      // Without the filter the components do not interact: one solve over every sub-step, and the spread stays zero.
      const ys = solve(f, start, toFlat(linspace(0, 1, T * sub + 1)))
      out.frames = ys
      for (let i = 1; i <= T; i++) {
        const m = ys[i * sub] ?? start
        out.states.push(m)
        out.arrived.push(m)
        out.spread.push(zeros([K, B]))
        out.logWeights.push(logW)
        out.fields.push(field(p, gridTimes[i] ?? 1, m))
      }
      return out
    }
    let m = start
    let r: Value = zeros([K, B])
    for (let i = 1; i <= T; i++) {
      const ys = solve(f, m, toFlat(linspace(gridTimes[i - 1] ?? 0, gridTimes[i] ?? 1, sub + 1)))
      for (let j = 1; j <= sub; j++) out.frames.push(ys[j] ?? m)
      const arrived = ys[sub] ?? m
      out.arrived.push(arrived)
      out.fields.push(field(p, gridTimes[i] ?? 1, arrived))
      const next = filter(p, gridTimes[i] ?? 1, logW, arrived, r)
      logW = next.logW
      m = next.states
      r = next.spread
      out.states.push(m)
      out.spread.push(r)
      out.logWeights.push(logW)
    }
    return out
  }

  /** TLoss (eq. 8): the weighted squared distance each component travels per interval, averaged over intervals. */
  const transportLoss = (q: Propagation): Value => {
    let total: Value = tensor(0)
    for (let i = 1; i <= T; i++) {
      const step = sum(square(sub(q.arrived[i] ?? 0, q.states[i - 1] ?? 0)), -1) // [K, B]
      total = add(total, mean(sum(mul(transpose(exp(q.logWeights[i - 1] ?? 0), [1, 0]), step), 0)))
    }
    return div(total, T)
  }

  /** VLoss (eq. 9): the weighted spread of each component's field about its mean along the path. */
  const varianceLoss = (q: Propagation): Value => {
    let avg: Value = tensor(0)
    for (let i = 1; i <= T; i++) avg = add(avg, div(q.fields[i] ?? 0, T))
    let total: Value = tensor(0)
    for (let i = 1; i <= T; i++) {
      const dev = sum(square(sub(q.fields[i] ?? 0, avg)), -1)
      total = add(total, mean(sum(mul(transpose(exp(q.logWeights[i] ?? 0), [1, 0]), dev), 0)))
    }
    return div(total, T)
  }

  /** The predictive loss at the last time: the squared error of one field, else the mixture density loss (eq. 10). */
  const predictive = (p: Params, q: Propagation, y: Value): Value => {
    const B = y.shape[0] ?? 0
    const ends = transpose(q.states[T] ?? 0, [1, 0, 2]) // [B, K, S]
    if (K === 1) return mean(square(sub(reshape(ends, [B, S]), y)))
    const sd = sqrt(add(square(transpose(q.spread[T] ?? 0, [1, 0])), exp(mul(p.logNoise, 2)))) // [B, K]
    if (S === 1) return mixtureDensityNll(q.logWeights[T] ?? 0, reshape(ends, [B, K]), sd, reshape(y, [B]))
    return mixtureDensityNll(q.logWeights[T] ?? 0, ends, mul(expandDims(sd, -1), ones([1, 1, S])), y)
  }

  /** The mixture mean at the last time [B, S]. */
  const meanOf = (q: Propagation): Value =>
    sum(mul(expandDims(transpose(exp(q.logWeights[T] ?? 0), [1, 0]), -1), q.states[T] ?? 0), 0)

  return {
    init,
    field,
    prior,
    filter,
    propagate,
    transportLoss,
    varianceLoss,
    predictive,
    meanOf,
    filtering,
    T,
    gridTimes,
  }
}

type Model = ReturnType<typeof svfmModel>

/** The state of {@link svfmAlgorithm}. */
export interface SvfmState {
  readonly params: Params
  readonly optimiser: unknown
  /** The order of the rows in this pass over them. */
  readonly order: Tensor<'int32'>
  readonly iteration: number
  /** The objective on the last minibatch. */
  readonly loss: number
  /** The predictive part of it: the mixture density loss, or the squared error for one component. */
  readonly predictive: number
  readonly transport: number
  readonly variance: number
  readonly gradNorm: number
  /** The standard deviation added to every component at the end. */
  readonly noise: number
  /** The mixing weights at the start, over all rows [rows, components]. */
  readonly prior: Tensor
  /** The mixing weights at the end [rows, components]. */
  readonly weights: Tensor
  /** Where each component ends [components, rows, state]. */
  readonly means: Tensor
}

/** What {@link svfmAlgorithm} writes. */
export interface SvfmChannels {
  readonly loss: RealSteps
  readonly predictive: RealSteps
  readonly transport: RealSteps
  readonly variance: RealSteps
  readonly gradNorm: RealSteps
  readonly noise: RealSteps
  readonly prior: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
  readonly means: TensorSteps<'float64'>
}

/**
 * The channels of {@link svfmAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { svfmChannels } from 'omai-engine/learn'
 * Object.keys(svfmChannels).length // => 9
 * ```
 */
export const svfmChannels: ChannelTable<SvfmChannels> = {
  loss: stepChannels.real('the objective on the minibatch: predictive loss plus the weighted regularisers', 'lower'),
  predictive: stepChannels.real(
    'the mixture density loss of the end states (squared error for one component)',
    'lower',
  ),
  transport: stepChannels.real('the transport loss: probability-weighted squared distance moved per interval', 'lower'),
  variance: stepChannels.real('the variance loss: spread of each field along its path, probability-weighted', 'lower'),
  gradNorm: stepChannels.real('the global norm of the gradient before clipping', 'lower'),
  noise: stepChannels.real('the standard deviation every component is given at the end'),
  prior: stepChannels.float64('the mixing weights at the start, per row', 'rows', 'components'),
  weights: stepChannels.float64('the mixing weights at the end, per row', 'rows', 'components'),
  means: stepChannels.float64('where each component takes each row', 'components', 'rows', 'state'),
}

interface Known {
  readonly x: Tensor<'float64'>
  readonly y: Tensor<'float64'>
}

function read(data: { readonly x: TensorLike; readonly y: TensorLike }): Known {
  const m = matrixView(data.x, WHO)
  const x = fromStorage(m.data, [m.n, m.d], 'float64')
  const y = asTensor(data.y) as Tensor<'float64'>
  if ((y.shape[0] ?? 0) !== m.n || toFlat(y).length !== m.n * m.d)
    throw new OmaiError(
      'shape',
      `${WHO}: y must hold one end state, as long as a start state, for each of the ${m.n} rows`,
    )
  return { x, y: reshape(y, [m.n, m.d]) as Tensor<'float64'> }
}

/**
 * Training of a stochastic vector field mixture as a traced algorithm: Adam on minibatches of the objective, with the
 * gradient flowing through the RK4 steps of every field and, under forward filtering, through the filter. A step
 * records the objective with its parts, the gradient norm, and for every row the mixing weights at the start and at the
 * end and where each component takes it.
 *
 * @param data - The start states `x` `[rows, state]` and the end states `y` after unit time (`[rows]` for one coordinate).
 * @param options - The fields, the weights, the regularisers and the training.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for options out of range and `shape` unless y has a state for every row.
 * @concept neural-ode
 * @index algorithm Train a stochastic vector field mixture, recording the mixing weights and component paths.
 * @example
 * ```ts
 * import { svfmAlgorithm } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // Two points start together and end at opposite places: no single field can do that.
 * const data = { x: [[0], [0], [0], [0]], y: [1, -1, 1, -1] }
 * const run = runAlgorithm(svfmAlgorithm(data, { steps: 3, hidden: 4 }), { maxSteps: 3 })
 * [run.status, run.state.iteration] // => ['completed', 3]
 * ```
 */
export function svfmAlgorithm(
  data: { readonly x: TensorLike; readonly y: TensorLike },
  options: SvfmOptions = {},
): Algorithm<SvfmState, keyof SvfmChannels> {
  const h = settled(options)
  check(h)
  const known = read(data)
  const rows = known.x.shape[0] ?? 0
  const S = known.x.shape[1] ?? 1
  const K = h.components
  const model = svfmModel(K, S, h)
  const batch = Math.min(h.batchSize, rows)
  const perPass = Math.ceil(rows / batch)
  const optimiser = chainOptimisers(clipByGlobalNorm(h.clipNorm), adam({ learningRate: h.learningRate }))

  const objective = (p: Params, x: Value, y: Value) => {
    const q = model.propagate(p, x)
    const predictive = model.predictive(p, q, y)
    const transport = model.transportLoss(q)
    const variance = model.varianceLoss(q)
    let total = predictive
    if (h.losses.transport > 0) total = add(total, mul(transport, h.losses.transport))
    if (h.losses.variance > 0) total = add(total, mul(variance, h.losses.variance))
    return { total, predictive, transport, variance }
  }

  /** The weights and the component ends over every row, with no graph. */
  const everywhere = (p: Params) => {
    const q = model.propagate(p, known.x)
    return {
      prior: exp(q.logWeights[0] ?? 0) as Tensor,
      weights: exp(q.logWeights[model.T] ?? 0) as Tensor,
      means: q.states[model.T] as Tensor,
    }
  }

  const schema = channels({
    metrics: {
      loss: { description: svfmChannels.loss.description, direction: 'lower', quantity: 'objective' },
      predictive: { description: svfmChannels.predictive.description, direction: 'lower' },
      transport: { description: svfmChannels.transport.description, direction: 'lower' },
      variance: { description: svfmChannels.variance.description, direction: 'lower' },
      gradNorm: { description: svfmChannels.gradNorm.description, direction: 'lower', quantity: 'stationarity' },
      noise: { description: svfmChannels.noise.description },
    },
    tensors: {
      prior: { role: 'state', description: svfmChannels.prior.description, shape: ['rows', 'components'] },
      weights: { role: 'output', description: svfmChannels.weights.description, shape: ['rows', 'components'] },
      means: { role: 'output', description: svfmChannels.means.description, shape: ['components', 'rows', 'state'] },
    },
  })

  return {
    name: 'svfm',
    config: {
      components: K,
      selection: h.selection,
      transportWeight: h.losses.transport,
      varianceWeight: h.losses.variance,
      hidden: h.hidden,
      grid: h.grid,
      batchSize: batch,
      steps: h.steps,
      learningRate: h.learningRate,
    },
    schema,
    init: (k) => {
      const params = model.init(foldIn(k, 0))
      return {
        params,
        optimiser: optimiser.init(params),
        order: permutation(foldIn(k, 1), rows),
        iteration: 0,
        loss: Number.NaN,
        predictive: Number.NaN,
        transport: Number.NaN,
        variance: Number.NaN,
        gradNorm: Number.NaN,
        noise: Math.exp(item(params.logNoise as Tensor) as number),
        ...everywhere(params),
      }
    },
    step: (state, ctx) => {
      const t = state.iteration
      const within = t % perPass
      const order = within === 0 && t > 0 ? permutation(ctx.key, rows) : state.order
      const chosen = sliceAxis(order, 0, within * batch, Math.min((within + 1) * batch, rows))
      const x = take(known.x, chosen, 0)
      const y = take(known.y, chosen, 0)
      let seen: ReturnType<typeof objective> | undefined
      const { grad } = valueAndGrad((p: Params) => {
        seen = objective(p, x, y)
        return seen.total
      })(state.params)
      const last = seen as ReturnType<typeof objective>
      const move = optimiser.update(grad, state.optimiser as never, state.params)
      const params = applyUpdates(state.params, move.updates) as Params
      return {
        params,
        optimiser: move.state,
        order,
        iteration: t + 1,
        loss: item(primalOf(last.total) as Tensor) as number,
        predictive: item(primalOf(last.predictive) as Tensor) as number,
        transport: item(primalOf(last.transport) as Tensor) as number,
        variance: item(primalOf(last.variance) as Tensor) as number,
        gradNorm: item(primalOf(globalNorm(grad)) as Tensor) as number,
        noise: Math.exp(item(params.logNoise as Tensor) as number),
        ...everywhere(params),
      }
    },
    done: (state) => {
      const broken = state.iteration > 0 ? divergedIfNotFinite(state.loss) : undefined
      if (broken !== undefined) return broken
      return state.iteration >= h.steps ? 'completed' : undefined
    },
    reason: (state) => (state.iteration >= h.steps ? 'the steps are used up' : undefined),
    observe: (state) => ({
      metrics: {
        noise: state.noise,
        ...(state.iteration > 0
          ? {
              loss: state.loss,
              predictive: state.predictive,
              transport: state.transport,
              variance: state.variance,
              gradNorm: state.gradNorm,
            }
          : {}),
      },
      tensors: {
        prior: { role: 'state' as const, value: state.prior },
        weights: { role: 'output' as const, value: state.weights },
        means: { role: 'output' as const, value: state.means },
      },
    }),
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as SvfmState,
  }
}

/** The layers of a fitted {@link svfm}, as nested arrays. */
type StoredLayer = {
  readonly weight: number[][][]
  readonly bias: number[][][]
}

/** What a fitted {@link svfm} stores. */
export type SvfmParams = {
  readonly fields: readonly StoredLayer[]
  readonly prior: readonly StoredLayer[]
  readonly emission: readonly StoredLayer[]
  readonly transition: readonly StoredLayer[]
  readonly logNoise: number
  /** The dimension of the state. */
  readonly state: number
}

/** The paths of every component, and the weights along them. */
export interface SvfmPaths {
  /** The times of the frames, from 0 to 1. */
  readonly times: Tensor<'float64'>
  /** The grid times, where the weights are given. */
  readonly gridTimes: Tensor<'float64'>
  /** The state of every component at every frame `[frames, components, rows, state]`. */
  readonly paths: Tensor<'float64'>
  /** The mixing weights at the grid times `[grid + 1, rows, components]`. */
  readonly weights: Tensor<'float64'>
}

/** Paths drawn from the model: each row follows one component, chosen at random from the weights. */
export interface SvfmSample {
  readonly times: Tensor<'float64'>
  /** The state of every row at every frame `[frames, rows, state]`. */
  readonly paths: Tensor<'float64'>
  /** The component each row follows in each grid interval `[grid, rows]`. */
  readonly components: Tensor<'int32'>
}

/** Where a fitted mixture takes the rows. */
export interface SvfmComponents {
  /** The mixing weights at the end `[rows, components]`. */
  readonly weights: Tensor<'float64'>
  /** The mixing weights at the start `[rows, components]`. */
  readonly prior: Tensor<'float64'>
  /** Where each component ends `[components, rows, state]`. */
  readonly means: Tensor<'float64'>
  /** The standard deviation of each component at the end `[components, rows]`. */
  readonly spread: Tensor<'float64'>
}

/** The verbs of a fitted {@link svfm}. */
export interface SvfmVerbs {
  /** The mean of the mixture at the end `[rows]` (`[rows, state]` for a state of more than one coordinate). */
  predict(x: TensorLike): Tensor
  /** The mixing weights, the component ends and their spreads. */
  components(x: TensorLike): SvfmComponents
  /** The path of every component over unit time, `frames` frames per grid interval (default 4). */
  paths(x: TensorLike, options?: { readonly frames?: number }): SvfmPaths
  /** One path for each row: a component drawn from the weights, and redrawn at each grid time under forward filtering. */
  sample(x: TensorLike, key: Key, options?: { readonly frames?: number }): SvfmSample
  /** The coefficient of determination of the mixture mean against `data.y`. */
  score(data: { readonly x: TensorLike; readonly y?: TensorLike }): number
}

interface PredictChannels {
  readonly 'query/prior': Tensor
  readonly 'query/weights': Tensor
  readonly 'query/means': Tensor
}

type FitChannels = { readonly [K in keyof SvfmChannels as `solver/${K}`]: SvfmChannels[K] }

const FIT: ChannelTable<FitChannels> = {
  'solver/loss': svfmChannels.loss,
  'solver/predictive': svfmChannels.predictive,
  'solver/transport': svfmChannels.transport,
  'solver/variance': svfmChannels.variance,
  'solver/gradNorm': svfmChannels.gradNorm,
  'solver/noise': svfmChannels.noise,
  'solver/prior': svfmChannels.prior,
  'solver/weights': svfmChannels.weights,
  'solver/means': svfmChannels.means,
}

const PREDICT: ChannelTable<PredictChannels> = {
  'query/prior': onceChannel(
    'the mixing weights at the start of each query',
    valueTypes.float64(['queries', 'components']),
  ),
  'query/weights': onceChannel(
    'the mixing weights at the end of each query',
    valueTypes.float64(['queries', 'components']),
  ),
  'query/means': onceChannel(
    'where each component takes each query',
    valueTypes.float64(['components', 'queries', 'state']),
  ),
}

const store = (l: Layer): StoredLayer => ({
  weight: toArray(l.weight as Tensor) as number[][][],
  bias: toArray(l.bias as Tensor) as number[][][],
})

const load = (l: StoredLayer): Layer => ({ weight: tensor(l.weight) as Tensor, bias: tensor(l.bias) as Tensor })

const fromStored = (p: SvfmParams): Params => ({
  fields: p.fields.map(load),
  prior: p.prior.map(load),
  emission: p.emission.map(load),
  transition: p.transition.map(load),
  logNoise: tensor(p.logNoise) as Tensor,
})

/** Frame times and the component paths of a model, with the weights at the grid times. */
function pathsOf(model: Model, params: Params, x: Tensor, frames: number): SvfmPaths {
  const q = model.propagate(params, x, frames)
  return {
    times: linspace(0, 1, model.T * frames + 1) as Tensor<'float64'>,
    gridTimes: tensor(model.gridTimes) as Tensor<'float64'>,
    paths: stack(q.frames, 0) as Tensor<'float64'>,
    weights: stack(
      q.logWeights.map((w) => exp(w)),
      0,
    ) as Tensor<'float64'>,
  }
}

/** The rows' components: the first index at which the cumulative weights pass the draw [rows]. */
function pick(weights: Value, draw: Value, K: number): Value {
  return minimum(sum(cast(lessEqual(cumsum(weights, 1), expandDims(draw, -1)), 'float64'), 1), K - 1)
}

/** One-hot rows [rows, K] of component indices [rows]. */
const oneHot = (index: Value, K: number): Value => cast(equal(expandDims(index, -1), arange(K)), 'float64')

function sampleOf(model: Model, params: Params, x: Tensor, k: Key, frames: number, K: number): SvfmSample {
  const T = model.T
  const q = model.propagate(params, x, frames)
  const n = x.shape[0] ?? 0
  const draws = uniform(k, [T + 1, n])
  const draw = (i: number): Value => reshape(sliceAxis(draws, 0, i, i + 1), [n])
  const chosen: Value[] = [pick(exp(q.logWeights[0] ?? 0), draw(0), K)]
  for (let i = 1; i < T; i++) {
    const before = chosen[i - 1] as Value
    if (!model.filtering) {
      chosen.push(before)
      continue
    }
    const stay = log(maximum(oneHot(before, K), 1e-300))
    const given = model.filter(params, model.gridTimes[i] ?? 1, stay, q.arrived[i] as Value, q.spread[i - 1] as Value)
    chosen.push(pick(exp(given.logW), draw(i), K))
  }
  const states: Value[] = [q.frames[0] as Value]
  const first = reshape(sliceAxis(q.frames[0] as Tensor, 0, 0, 1), [n, x.shape[1] ?? 1])
  states[0] = first
  for (let f = 1; f < q.frames.length; f++) {
    const which = oneHot(chosen[Math.floor((f - 1) / frames)] as Value, K) // [n, K]
    states.push(sum(mul(q.frames[f] ?? 0, expandDims(transpose(which, [1, 0]), -1)), 0))
  }
  return {
    times: linspace(0, 1, T * frames + 1) as Tensor<'float64'>,
    paths: stack(states, 0) as Tensor<'float64'>,
    components: cast(stack(chosen, 0), 'int32') as Tensor<'int32'>,
  }
}

/**
 * A stochastic vector field mixture on the iterative base: `fit` takes start states and the states they reach
 * after unit time, `predict` gives the mean of the mixture, and the verbs give what is inside it: the weights, where
 * each component takes each row, the path of every component, and paths drawn at random. One field cannot split (two
 * rows that start together and end apart), cross (two rows that swap places) or scale (rows that go the same way for
 * different distances); two or three can. The weights are a function of the start state (`'pick-and-stick'`) or are
 * filtered along the grid (`'forward-filtering'`). A fit records the objective with its parts, the gradient norm and
 * the weights, and a query records the weights and where the components take it.
 *
 * @param hyper - Changes to the defaults (two fields of 32 units, pick and stick, 400 Adam steps at 0.01).
 * @returns The estimator.
 * @concept neural-ode
 * @index estimator Stochastic vector field mixture: a neural ODE with several fields chosen by weights.
 * @example
 * ```ts
 * import { svfm } from 'omai-engine/learn'
 * import { key } from 'omai-engine/random'
 * // Two points start at the same place and end at +1 and -1.
 * const data = { x: [[0], [0], [0], [0]], y: [1, -1, 1, -1] }
 * const fitted = svfm({ steps: 3, hidden: 4 }).fit(data, { key: key(0) })
 * fitted.components(data.x).means.shape // => [2, 4, 1]
 * fitted.paths(data.x, { frames: 2 }).times.shape // => [11]
 * ```
 */
export function svfm(
  hyper: SvfmOptions = {},
): ObservableEstimator<
  SvfmHyper,
  SvfmState,
  SvfmParams,
  SvfmVerbs,
  never,
  RegressorAnswers,
  FitChannels,
  PredictChannels
> {
  const given = settled(hyper)
  check(given)
  return observable<SvfmHyper, SvfmState, SvfmParams, SvfmVerbs, never, RegressorAnswers, FitChannels, PredictChannels>(
    {
      name: 'learn/svfm',
      kind: 'regressor',
      defaults: given,
      update: (current, changes) => ({ ...current, ...changes, losses: { ...current.losses, ...changes.losses } }),
      hyperSpace: (c) =>
        dict({
          components: int(1, 8, { default: c.components, label: 'components' }),
          selection: choice(['pick-and-stick', 'forward-filtering'], {
            default: c.selection,
            label: 'component selection',
          }),
          steps: int(1, 5000, { default: c.steps, label: 'Adam steps' }),
          learningRate: real(1e-4, 0.1, { default: c.learningRate, log: true, label: 'learning rate' }),
        }),
      algorithm: (data, c) => svfmAlgorithm({ x: data.x, y: data.y ?? [] }, c),
      maxSteps: (c) => c.steps + 1,
      params: (s): SvfmParams => ({
        fields: s.params.fields.map(store),
        prior: s.params.prior.map(store),
        emission: s.params.emission.map(store),
        transition: s.params.transition.map(store),
        logNoise: item(s.params.logNoise as Tensor) as number,
        state: s.means.shape[2] ?? 1,
      }),
      channels: { fit: FIT, predict: PREDICT },
      chain: (p, c) => {
        const S = p.state
        const model = svfmModel(c.components, S, c)
        const params = fromStored(p)
        const rowsOf = (x: TensorLike): Tensor => {
          const m = matrixView(x, WHO, { nFeatures: S })
          return fromStorage(m.data, [m.n, m.d], 'float64')
        }
        const chain: Chain<RegressorAnswers, PredictChannels> = (x, step) => {
          const q = step('propagate', () => model.propagate(params, rowsOf(x)))
          const expected = step('predicted', () => {
            const m = model.meanOf(q()) as Tensor
            return S === 1 ? (reshape(m, [m.shape[0] ?? 0]) as Tensor) : m
          })
          return {
            answers: { predicted: expected },
            channels: {
              'query/prior': step('query/prior', () => exp(q().logWeights[0] ?? 0) as Tensor),
              'query/weights': step('query/weights', () => exp(q().logWeights[model.T] ?? 0) as Tensor),
              'query/means': step('query/means', () => (q().states[model.T] ?? zeros([0])) as Tensor),
            },
          }
        }
        return chain
      },
      verbs: (p, c, chain) => {
        const S = p.state
        const model = svfmModel(c.components, S, c)
        const params = fromStored(p)
        const rows = (x: TensorLike): Tensor => {
          const m = matrixView(x, WHO, { nFeatures: S })
          return fromStorage(m.data, [m.n, m.d], 'float64')
        }
        const framesOf = (o?: { readonly frames?: number }): number => {
          const f = o?.frames ?? 4
          if (!Number.isInteger(f) || f < 1) throw new OmaiError('value', `${WHO}: frames must be a positive integer`)
          return f
        }
        return {
          predict: (x) => chain(x).answers.predicted(),
          components: (x) => {
            const q = model.propagate(params, rows(x))
            return {
              weights: exp(q.logWeights[model.T] ?? 0) as Tensor<'float64'>,
              prior: exp(q.logWeights[0] ?? 0) as Tensor<'float64'>,
              means: q.states[model.T] as Tensor<'float64'>,
              spread: sqrt(add(square(q.spread[model.T] ?? 0), exp(mul(params.logNoise, 2)))) as Tensor<'float64'>,
            }
          },
          paths: (x, o) => pathsOf(model, params, rows(x), framesOf(o)),
          sample: (x, k, o) => sampleOf(model, params, rows(x), k, framesOf(o), c.components),
          score: (data) => {
            const truth = reshape(asTensor(data.y ?? []), [-1]) as Tensor
            const predicted = reshape(chain(data.x).answers.predicted(), [-1]) as Tensor
            const missed = item(sum(square(sub(truth, predicted)))) as number
            const total = item(sum(square(sub(truth, mean(truth))))) as number
            return total === 0 ? 0 : 1 - missed / total
          },
        }
      },
    },
    given,
  )
}
