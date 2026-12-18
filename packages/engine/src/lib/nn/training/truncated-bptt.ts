/**
 * Truncated backpropagation through time (Williams and Peng 1990), BPTT(k1, k2): a recurrent model reads a long
 * sequence once, carrying its state from step to step; every k1 steps the parameters are updated with the gradient of the
 * losses since the last update, backpropagated through the last k2 states only (the state before that window is a
 * constant). With k1 = k2 = T it is full backpropagation through time; with k1 = k2 = k, the usual chunks of k steps;
 * with k2 above k1 the windows overlap; with k2 below k1 the earliest losses of an update reach no state in its window and
 * send no gradient. `truncatedBpttGradients` gives the gradients of every update for fixed parameters,
 * `truncatedBpttAlgorithm` and `truncatedBptt` train with them, `recurrentStepper` runs the library's RNN, LSTM and GRU
 * modules under the scheme, and `gradientByLag` measures what the truncation cuts: the size of the signal from each loss
 * to each earlier state.
 */

import { valueAndGrad, vjp } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { applyUpdates, type GradientTransformation, globalNorm, sgd } from '../../optim/index.ts'
import type { Key } from '../../random/index.ts'
import {
  add,
  arange,
  cast,
  ceil,
  concat,
  div,
  expandDims,
  full,
  greaterEqual,
  item,
  lessEqual,
  logicalAnd,
  maximum,
  minimum,
  mul,
  norm,
  oneHot,
  sliceAxis,
  squeeze,
  stack,
  sub,
  sum,
  type Tensor,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  metricSeries,
  type RealSteps,
  recorder,
  runAlgorithm,
  scalar,
  stepChannels,
  withContract,
} from '../../trace/index.ts'
import { concreteTree, type Module, type Params } from '../module/module.ts'
import type { RecurrentInput, RecurrentOutput } from '../module/recurrent.ts'

/** The two lengths of truncated backpropagation through time. */
export interface TruncateOptions {
  /** Update the parameters every this many steps. */
  readonly k1: number
  /** Backpropagate through at most this many of the latest states. */
  readonly k2: number
}

function checkTruncate(truncate: TruncateOptions, who: string): void {
  for (const [name, v] of [
    ['k1', truncate.k1],
    ['k2', truncate.k2],
  ] as const)
    if (!Number.isInteger(v) || v < 1)
      throw new OmaiError('value', `${who}: ${name} must be a positive integer, got ${v}`)
}

/**
 * The earliest state that the loss at step `t` backpropagates to under BPTT(k1, k2) over `T` steps (1-based): the loss
 * belongs to the update at the next multiple of k1 (or at T), whose window holds the last k2 states. A loss that
 * falls before its update's window (k2 below k1) reaches no state at all: the answer is then `t + 1`.
 *
 * @param t - The loss step, from 1 to T.
 * @param T - The length of the sequence.
 * @param truncate - `k1` and `k2`.
 * @returns The first state step (1-based) the loss reaches, or `t + 1` when it reaches none.
 * @throws OmaiError with code `value` for a non-integer or non-positive k1 or k2.
 * @concept recurrent-networks
 * @example
 * ```ts
 * import { truncationStart } from 'omai-engine/nn'
 * truncationStart(7, 20, { k1: 5, k2: 8 }) // => 3
 * truncationStart(6, 20, { k1: 10, k2: 4 }) // => 7
 * ```
 */
export function truncationStart(t: number, T: number, truncate: TruncateOptions): number {
  checkTruncate(truncate, 'truncationStart')
  const update = Math.min(T, Math.ceil(t / truncate.k1) * truncate.k1)
  const start = Math.max(1, update - truncate.k2 + 1)
  return t >= start ? start : t + 1
}

/**
 * The size of the signal from each loss to each earlier state of a recurrent cell along one trajectory:
 * `‖∂L_t/∂h_k‖` for every loss step t and state step k ≤ t (0-based), from the reverse-mode pullbacks of the cell (so it
 * holds for the cell given, not for a formula written beside it). Shows how fast the gradient vanishes or explodes with
 * the lag t - k, and so what truncation cuts.
 *
 * @param cell - One step: input row and previous state to the new state.
 * @param inputs - The inputs `[T, ...]`, one row per step.
 * @param h0 - The state before the first step.
 * @param lossGrad - `∂L_t/∂h_t` for the loss at step t (0-based) given its state, of the state's shape.
 * @returns A tensor `[T, T]` whose entry `[t, k]` is `‖∂L_t/∂h_k‖`, NaN above the diagonal (k > t).
 * @throws OmaiError with code `value` for an empty sequence.
 * @concept recurrent-networks
 * @index function Norm of the gradient from each loss to each earlier state of a recurrent cell.
 * @example
 * ```ts
 * import { gradientByLag } from 'omai-engine/nn'
 * import { mul, ones, tensor, toArray } from 'omai-engine/tensor'
 * // h_t = 0.5 h_{t-1} + x_t: the signal halves with every step back.
 * const cell = (x: never, h: never) => mul(h, 0.5)
 * toArray(gradientByLag(cell, ones([3, 1]), tensor([0]), () => tensor([1]))) // => [[1, NaN, NaN], [0.5, 1, NaN], [0.25, 0.5, 1]]
 * ```
 */
export function gradientByLag(
  cell: (x: Value, h: Value) => Value,
  inputs: Value,
  h0: Value,
  lossGrad: (t: number, h: Value) => Value,
): Tensor {
  const T = inputs.shape[0] ?? 0
  if (T < 1) throw new OmaiError('value', 'gradientByLag: need at least one step')
  const rowOf = (k: number): Value => squeeze(sliceAxis(inputs, 0, k, k + 1), 0)
  // The state after each step and the pullback of each step: a cotangent of its state to one of the previous state.
  let h = h0
  const states: Value[] = []
  const pullbacks: ((v: Value) => Value)[] = []
  for (let k = 0; k < T; k++) {
    const x = rowOf(k)
    const { out, pullback } = vjp((s: Value) => cell(x, s), h)
    states.push(out as Value)
    pullbacks.push((v) => pullback(v) as Value)
    h = out as Value
  }
  const rows: Value[] = []
  for (let t = 0; t < T; t++) {
    let v = lossGrad(t, states[t] as Value)
    const back: Value[] = [norm(v)]
    for (let k = t - 1; k >= 0; k--) {
      v = (pullbacks[k + 1] as (v: Value) => Value)(v)
      back.push(norm(v))
    }
    // The norms were taken from lag 0 upwards; the row lists the states in time order, then NaN for the future.
    rows.push(concat([stack(back.reverse()), full([T - 1 - t], Number.NaN)]))
  }
  return stack(rows) as Tensor
}

/** What {@link lagProfile} reports, each a tensor `[T]` over the lags 0 to T - 1. */
export interface LagProfile {
  /** Mean over the loss steps of the signal at this lag. */
  readonly full: Tensor
  /** The same mean with the terms truncated BPTT drops counted as zero. */
  readonly truncated: Tensor
  /** The share of the loss steps whose term at this lag truncated BPTT keeps. */
  readonly kept: Tensor
}

/**
 * The mean signal per lag under full and under truncated backpropagation: from the table of {@link gradientByLag}, the
 * mean over loss steps of `‖∂L_t/∂h_{t-ℓ}‖` at each lag ℓ, the same mean with the terms that BPTT(k1, k2) does not reach set
 * to zero, and the share of those terms it keeps.
 *
 * @param norms - The table `[T, T]` of {@link gradientByLag}.
 * @param truncate - `k1` and `k2`.
 * @returns `full`, `truncated` and `kept`, each `[T]` by lag.
 * @throws OmaiError with code `value` for k1 or k2 not positive integers and `shape` for a table that is not square.
 * @concept recurrent-networks
 * @index function Gradient signal per lag under full and truncated backpropagation.
 * @example
 * ```ts
 * import { lagProfile } from 'omai-engine/nn'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * const norms = tensor([[1, Number.NaN], [0.5, 1]])
 * toArray(lagProfile(norms, { k1: 1, k2: 1 }).kept) // => [1, 0]
 * ```
 */
export function lagProfile(norms: Value, truncate: TruncateOptions): LagProfile {
  checkTruncate(truncate, 'lagProfile')
  const [T = 0, cols = 0] = norms.shape
  if (norms.shape.length !== 2 || T !== cols)
    throw new OmaiError('shape', `lagProfile: need a square table, got [${norms.shape.join(', ')}]`)
  const t1 = arange(1, T + 1)
  const k1 = arange(1, T + 1)
  // The rule of truncationStart over all loss steps at once: the update each loss belongs to and its window's start.
  const update = minimum(mul(ceil(div(t1, truncate.k1)), truncate.k1), T)
  const window = maximum(sub(add(update, 1), truncate.k2), 1)
  const start = where(greaterEqual(t1, window), window, add(t1, 1))
  const lower = lessEqual(expandDims(k1, 0), expandDims(t1, 1))
  const reached = logicalAnd(lower, greaterEqual(expandDims(k1, 0), expandDims(start, 1)))
  // Entries by lag: lag = t - k on and below the diagonal, selected with a one-hot over the lags.
  const lag = where(lower, sub(expandDims(t1, 1), expandDims(k1, 0)), 0)
  const bins = oneHot(cast(lag, 'int32'), T)
  const clean = where(lower, norms, 0)
  const counts = sum(mul(expandDims(cast(lower, 'float64'), -1), bins), [0, 1])
  const bylag = (m: Value): Value => div(sum(mul(expandDims(m, -1), bins), [0, 1]), counts)
  return {
    full: bylag(clean) as Tensor,
    truncated: bylag(where(reached, clean, 0)) as Tensor,
    kept: bylag(cast(reached, 'float64')) as Tensor,
  }
}

/** One step of a recurrent model: an input row and the state before it to the output at this step and the new state. */
export type Stepper<S> = (params: Params, x: Value, state: S) => { readonly output: Value; readonly state: S }

/** The state of a recurrent module: hidden states of every layer and, for an LSTM, cell states. */
export interface RecurrentState {
  readonly h: Value
  readonly c?: Value
}

/**
 * A recurrent module (`RNN`, `LSTM`, `GRU`) as a {@link Stepper}: each step runs the module on a sequence of length one
 * from the carried state. The input row is `[B, F]` (or `[F]` for one sequence) and the output `[B, H]`; the state is
 * the module's hidden (and cell) states.
 *
 * @param module - A recurrent module in sequence-first layout.
 * @returns The stepper, and the initial state `zeros` for a batch is the module's own default (pass `undefined`).
 * @throws OmaiError with code `value` for a batch-first module.
 * @concept recurrent-networks
 * @example
 * ```ts
 * import { GRU, recurrentStepper } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * const gru = new GRU(2, 3, { key: key(0) })
 * recurrentStepper(gru)(gru.params, zeros([1, 2]), undefined).output.shape // => [1, 3]
 * ```
 */
export function recurrentStepper(module: Module<RecurrentInput, RecurrentOutput>): Stepper<RecurrentState | undefined> {
  if ((module as { batchFirst?: boolean }).batchFirst === true)
    throw new OmaiError('value', 'recurrentStepper: use a sequence-first module')
  return (params, x, state) => {
    const input = expandDims(x, 0)
    const result = module.apply(params, {
      input,
      ...(state === undefined ? {} : { h0: state.h, ...(state.c === undefined ? {} : { c0: state.c }) }),
    })
    return {
      output: squeeze(result.output as Value, 0),
      state: { h: result.h, ...(result.c === undefined ? {} : { c: result.c }) },
    }
  }
}

/** Options of {@link truncatedBpttGradients}, {@link truncatedBpttAlgorithm} and {@link truncatedBptt}. */
export interface TruncatedBpttOptions<S> {
  /** BPTT(k1, k2). */
  readonly truncate: TruncateOptions
  /** The loss of the output at one step against its target row (a scalar); the update takes the mean over its steps. */
  readonly loss: (output: Value, target: Value) => Value
  /** The state before the first step. */
  readonly state0: S
}

/** The gradient of one update of truncated backpropagation through time. */
export interface BpttUpdate<S> {
  /** The step the update is taken after (1-based): k1, 2 k1, ... and the length of the sequence. */
  readonly end: number
  /** The first step of the window the gradient runs through (1-based). */
  readonly start: number
  /** The mean of the losses of the update's steps that the window reaches, over the update's steps. */
  readonly loss: number
  /** The gradient with respect to the parameters. */
  readonly grad: Params
  /** The states after the window's steps (index 0 is the step `start`). */
  readonly states: readonly S[]
}

// The states from the window's start to its end and the gradient of the update's loss through them.
function windowGradient<S>(
  stepper: Stepper<S>,
  params: Params,
  inputs: Value,
  targets: Value,
  options: TruncatedBpttOptions<S>,
  carried: readonly S[],
  end: number,
  previousEnd: number,
): BpttUpdate<S> {
  const T = inputs.shape[0] ?? 0
  const u = Math.min(T, end)
  const w = Math.max(0, u - options.truncate.k2)
  const first = Math.max(previousEnd, w) + 1
  const rowOf = (v: Value, i: number): Value => squeeze(sliceAxis(v, 0, i, i + 1), 0)
  const start = carried[w] as S
  const f = (p: Params): readonly [Value, unknown] => {
    let state = start
    let total: Value = zeros([])
    const seen: S[] = []
    for (let s = w + 1; s <= u; s++) {
      const r = stepper(p, rowOf(inputs, s - 1), state)
      state = r.state
      seen.push(concreteTree(state))
      if (s >= first) total = add(total, options.loss(r.output, rowOf(targets, s - 1)))
    }
    return [div(total, u - previousEnd), seen]
  }
  const { value, grad, aux } = valueAndGrad(f, { hasAux: true, arena: false })(params)
  return { end: u, start: w + 1, loss: item(value), grad, states: aux as S[] }
}

/**
 * The gradients truncated backpropagation through time takes along a sequence, for fixed parameters: for each update,
 * the gradient of the mean of the losses since the previous update through the window of the last k2 states, the state
 * before the window held constant. The state is carried across the whole sequence; with the parameters fixed it is the
 * exact state of the unrolled model. Gradients with k1 = k2 = T equal those of the unrolled loss.
 *
 * @param stepper - One step of the model.
 * @param params - The parameters.
 * @param inputs - Inputs `[T, ...]`, one row per step.
 * @param targets - Targets `[T, ...]`, one row per step.
 * @param options - `truncate`, `loss` and `state0`.
 * @returns One {@link BpttUpdate} per update, in order.
 * @throws OmaiError with code `value` for k1 or k2 not positive integers, and `shape` for inputs and targets of different lengths.
 * @concept recurrent-networks
 * @index function The parameter gradients of every update of truncated BPTT along a sequence.
 * @example
 * ```ts
 * import { truncatedBpttGradients } from 'omai-engine/nn'
 * import { add, mul, ones, tensor, toArray, type Value } from 'omai-engine/tensor'
 * // h_t = a h_{t-1} + x_t read through the loss h_t: with k1 = k2 = 1 each step's gradient is h_{t-1}.
 * const stepper = (p: { a: Value }, x: Value, h: Value) => ({ output: add(mul(p.a, h), x), state: add(mul(p.a, h), x) })
 * const options = { truncate: { k1: 1, k2: 1 }, loss: (o: Value) => o, state0: tensor(0) }
 * const updates = truncatedBpttGradients(stepper, { a: tensor(0.5) }, ones([3]), ones([3]), options)
 * updates.map((u) => toArray(u.grad.a)) // => [0, 1, 1.5]
 * ```
 */
export function truncatedBpttGradients<S>(
  stepper: Stepper<S>,
  params: Params,
  inputs: Value,
  targets: Value,
  options: TruncatedBpttOptions<S>,
): BpttUpdate<S>[] {
  checkTruncate(options.truncate, 'truncatedBpttGradients')
  const T = inputs.shape[0] ?? 0
  if ((targets.shape[0] ?? 0) !== T)
    throw new OmaiError('shape', `truncatedBpttGradients: ${T} input rows and ${targets.shape[0] ?? 0} target rows`)
  const { k1 } = options.truncate
  const out: BpttUpdate<S>[] = []
  let carried: S[] = [options.state0]
  for (let previousEnd = 0; previousEnd < T; previousEnd += k1) {
    const end = Math.min(T, previousEnd + k1)
    carried = extend(stepper, params, inputs, carried, Math.max(0, end - options.truncate.k2))
    const update = windowGradient(stepper, params, inputs, targets, options, carried, end, previousEnd)
    carried = [...carried.slice(0, update.start), ...update.states]
    out.push(update)
  }
  return out
}

// Carry the state forward, without a gradient, until the state `upTo` is known.
function extend<S>(stepper: Stepper<S>, params: Params, inputs: Value, carried: readonly S[], upTo: number): S[] {
  const out = [...carried]
  for (let s = out.length; s <= upTo; s++) {
    const x = squeeze(sliceAxis(inputs, 0, s - 1, s), 0)
    out.push(concreteTree(stepper(params, x, out[s - 1] as S).state))
  }
  return out
}

/** The state of {@link truncatedBpttAlgorithm}. */
export interface TruncatedBpttState<S> {
  readonly params: Params
  readonly optimizerState: unknown
  /** Updates taken. */
  readonly update: number
  /** The mean loss of the steps of the last update (NaN before the first). */
  readonly loss: number
  /** The carried states: entry i is the state after step i of the current pass (entry 0 the initial state). */
  readonly states: readonly S[]
}

/** The paths a truncated BPTT run logs. */
export type TruncatedBpttPath = 'bptt/loss' | 'bptt/gradNorm' | 'bptt/windowStart' | 'bptt/windowEnd'

/** What a truncated BPTT run logs. */
export const truncatedBpttContract: Contract<TruncatedBpttState<unknown>, TruncatedBpttPath> = defineContract({
  'bptt/loss': scalar({
    description: 'the mean loss of the steps of the update',
    direction: 'lower',
    quantity: 'objective',
  }),
  'bptt/gradNorm': scalar({
    description: 'the norm of the update’s gradient',
    direction: 'lower',
    quantity: 'stationarity',
  }),
  'bptt/windowStart': scalar({ description: 'the first step the update backpropagates to (1-based)' }),
  'bptt/windowEnd': scalar({ description: 'the step the update is taken after (1-based)', quantity: 'progress' }),
})

/** Options of {@link truncatedBpttAlgorithm} and {@link truncatedBptt}. */
export interface TruncatedBpttTrainOptions<S> extends TruncatedBpttOptions<S> {
  /** The optimiser, applied to every update's gradient (default plain gradient descent at 0.1). */
  readonly optimizer?: GradientTransformation
  /** Passes over the sequence; the state restarts from `state0` each pass (default 1). */
  readonly epochs?: number
}

/** What {@link truncatedBpttAlgorithm} writes. */
export interface TruncatedBpttChannels {
  readonly 'bptt/loss': RealSteps
  readonly 'bptt/gradNorm': RealSteps
  readonly 'bptt/windowStart': RealSteps
  readonly 'bptt/windowEnd': RealSteps
}

/**
 * The channels of {@link truncatedBpttAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { truncatedBpttChannels } from 'omai-engine/nn/training'
 * Object.keys(truncatedBpttChannels).length // => 4
 * ```
 */
export const truncatedBpttChannels: ChannelTable<TruncatedBpttChannels> = {
  'bptt/loss': stepChannels.real(truncatedBpttContract['bptt/loss'].description, 'lower'),
  'bptt/gradNorm': stepChannels.real(truncatedBpttContract['bptt/gradNorm'].description, 'lower'),
  'bptt/windowStart': stepChannels.real(truncatedBpttContract['bptt/windowStart'].description),
  'bptt/windowEnd': stepChannels.real(truncatedBpttContract['bptt/windowEnd'].description),
}

/**
 * Truncated BPTT as an algorithm: one step is one update. It carries the state along the sequence (computed with the
 * parameters of the time), takes the window's gradient, steps the optimiser and logs the loss, the gradient norm and the
 * window.
 *
 * @param stepper - One step of the model.
 * @param params - The initial parameters.
 * @param inputs - Inputs `[T, ...]`.
 * @param targets - Targets `[T, ...]`.
 * @param options - `truncate`, `loss`, `state0`, `optimizer` and `epochs`.
 * @returns The algorithm; run it for `epochs * ceil(T / k1)` steps.
 * @throws OmaiError with code `value` for k1, k2 or epochs not positive integers.
 * @concept recurrent-networks
 * @index algorithm Truncated backpropagation through time, an update every k1 steps through k2 states.
 * @example
 * ```ts
 * import { truncatedBpttAlgorithm } from 'omai-engine/nn'
 * import { add, mul, ones, tensor, type Value } from 'omai-engine/tensor'
 * const stepper = (p: { a: Value }, x: Value, h: Value) => ({ output: add(mul(p.a, h), x), state: add(mul(p.a, h), x) })
 * const options = { truncate: { k1: 2, k2: 4 }, loss: (o: Value) => o, state0: tensor(0) }
 * truncatedBpttAlgorithm(stepper, { a: tensor(0.5) }, ones([6]), ones([6]), options).name // => 'truncatedBptt'
 * ```
 */
export function truncatedBpttAlgorithm<S>(
  stepper: Stepper<S>,
  params: Params,
  inputs: Value,
  targets: Value,
  options: TruncatedBpttTrainOptions<S>,
): Algorithm<TruncatedBpttState<S>, TruncatedBpttPath> {
  checkTruncate(options.truncate, 'truncatedBpttAlgorithm')
  const epochs = options.epochs ?? 1
  if (!Number.isInteger(epochs) || epochs < 1)
    throw new OmaiError('value', `truncatedBpttAlgorithm: epochs must be a positive integer, got ${epochs}`)
  const T = inputs.shape[0] ?? 0
  const { k1, k2 } = options.truncate
  const perPass = Math.ceil(T / k1)
  const optimizer = options.optimizer ?? sgd({ learningRate: 0.1 })
  return {
    name: 'truncatedBptt',
    config: { k1, k2, epochs, steps: T },
    init: () => ({
      params,
      optimizerState: optimizer.init(params),
      update: 0,
      loss: Number.NaN,
      states: [options.state0],
    }),
    done: (s) =>
      (s.update > 0 ? divergedIfNotFinite(s.loss) : undefined) ??
      (s.update >= epochs * perPass ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'completed' ? `all ${epochs} epochs done (${epochs * perPass} updates)` : undefined,
    schema: withContract(channels({}), truncatedBpttContract),
    step: (s, ctx) => {
      const j = s.update % perPass
      const previousEnd = j * k1
      const end = Math.min(T, previousEnd + k1)
      const fresh = j === 0 ? [options.state0] : s.states
      const carried = extend(stepper, s.params, inputs, fresh, Math.max(0, end - k2))
      const update = windowGradient(stepper, s.params, inputs, targets, options, carried, end, previousEnd)
      const next = optimizer.update(update.grad, s.optimizerState as never, s.params)
      ctx.log('bptt/loss', update.loss)
      ctx.log('bptt/gradNorm', item(globalNorm(update.grad)))
      ctx.log('bptt/windowStart', update.start)
      ctx.log('bptt/windowEnd', update.end)
      return {
        params: applyUpdates(s.params, next.updates) as Params,
        optimizerState: next.state,
        update: s.update + 1,
        loss: update.loss,
        states: [...carried.slice(0, update.start), ...update.states],
      }
    },
  }
}

/** The result of {@link truncatedBptt}. */
export interface TruncatedBpttResult<S> {
  /** The trained parameters. */
  readonly params: Params
  /** The mean loss of each update, in order. */
  readonly losses: readonly number[]
  /** The step each update was taken after (1-based). */
  readonly ends: readonly number[]
  /** The carried state after the last update. */
  readonly state: S
}

/**
 * Train a recurrent model on one sequence by truncated BPTT(k1, k2): {@link truncatedBpttAlgorithm} run to the end.
 *
 * @param stepper - One step of the model.
 * @param params - The initial parameters.
 * @param inputs - Inputs `[T, ...]`.
 * @param targets - Targets `[T, ...]`.
 * @param options - `truncate`, `loss`, `state0`, `optimizer`, `epochs` and `key`.
 * @returns The parameters, the loss and end step of every update and the last carried state.
 * @throws OmaiError with code `value` for k1, k2 or epochs not positive integers.
 * @concept recurrent-networks
 * @index function Train a recurrent model on a sequence by truncated backpropagation through time.
 * @example
 * ```ts
 * import { truncatedBptt } from 'omai-engine/nn'
 * import { add, mul, ones, square, sub, tensor, type Value } from 'omai-engine/tensor'
 * const stepper = (p: { a: Value }, x: Value, h: Value) => ({ output: add(mul(p.a, h), x), state: add(mul(p.a, h), x) })
 * const loss = (o: Value, y: Value): Value => square(sub(o, y))
 * const fit = truncatedBptt(stepper, { a: tensor(0) }, ones([6]), mul(ones([6]), 2), {
 *   truncate: { k1: 3, k2: 3 }, loss, state0: tensor(0),
 * })
 * fit.ends // => [3, 6]
 * ```
 */
export function truncatedBptt<S>(
  stepper: Stepper<S>,
  params: Params,
  inputs: Value,
  targets: Value,
  options: TruncatedBpttTrainOptions<S> & { readonly key?: Key },
): TruncatedBpttResult<S> {
  const alg = truncatedBpttAlgorithm(stepper, params, inputs, targets, options)
  const T = inputs.shape[0] ?? 0
  const maxSteps = (options.epochs ?? 1) * Math.ceil(T / options.truncate.k1)
  const rec = recorder()
  const { state } = runAlgorithm(alg, { maxSteps, key: resolveKey(options, 'truncatedBptt'), tracer: rec })
  return {
    params: state.params,
    losses: metricSeries(rec.run(), 'bptt/loss').values,
    ends: metricSeries(rec.run(), 'bptt/windowEnd').values,
    state: state.states[state.states.length - 1] as S,
  }
}
