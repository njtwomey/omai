/**
 * The Gittins index of a Bernoulli arm with a Beta posterior (Gittins 1979): the rate of reward such that one is
 * indifferent between retiring on it for ever and playing the arm on, stopping whenever that rate looks better. Pulling
 * the arm with the largest index maximises the expected discounted reward of a bandit. It is found by bisection on the
 * retirement rate, each step solving the stopping problem by backward recursion over the posteriors ahead.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  concat,
  div,
  greater,
  item,
  max,
  maximum,
  min,
  mul,
  reshape,
  scatter,
  sliceAxis,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

/** The options of {@link gittinsIndex}. */
export interface GittinsOptions {
  /** The discount of a reward one step later, in [0, 1) (default 0.9). */
  readonly discount?: number
  /**
   * How many pulls ahead the recursion looks before it retires or keeps the posterior mean for ever (default: until the
   * discount is below 1e-6, at most 2000).
   */
  readonly horizon?: number
  /** Stop when the index is bracketed this tightly (default 1e-6). */
  readonly tol?: number
}

/** The state of {@link gittinsAlgorithm}. */
export interface GittinsState {
  /** The index lies between these. */
  readonly lower: number
  readonly upper: number
  /** The retirement rate tried in the last step, and what playing on was worth over retiring on it. */
  readonly rate: number
  readonly advantage: number
  /** 1 where, at that rate, the arm is still worth playing, by successes and failures ahead `[m, m]`; 0 elsewhere. */
  readonly playing: readonly number[]
}

/** What {@link gittinsAlgorithm} records at every bisection. */
export interface GittinsChannels {
  readonly rate: RealSteps
  readonly advantage: RealSteps
  readonly width: RealSteps
  readonly playing: TensorSteps
}

/** The channels of {@link gittinsAlgorithm}, for `observedRun`. */
export const gittinsChannels: ChannelTable<GittinsChannels> = {
  rate: stepChannels.real('the retirement rate tried'),
  advantage: stepChannels.real(
    'what playing on is worth over retiring at that rate; positive means the index is higher',
  ),
  width: stepChannels.real('the width of the bracket around the index', 'lower'),
  playing: stepChannels.float64('1 where the arm is still played, by successes and failures ahead', 'm', 'm'),
}

/** The successes and failures ahead for which the policy is recorded. */
const SHOWN = 20

const horizonFor = (discount: number): number =>
  discount === 0 ? 1 : Math.min(2000, Math.ceil(Math.log(1e-6) / Math.log(discount)))

/**
 * What playing the arm once and then choosing best is worth, less what retiring on `rate` a step is worth, for each
 * posterior `(alpha, beta)` `[m]` at its own rate: backward recursion over the posteriors reachable in `horizon`
 * pulls, one row per arm and one column per number of successes. With `shown` it also records, for the first arm, after
 * which successes and failures ahead (the first `shown` of each) the arm is still worth playing.
 */
function stoppingAdvantage(
  alpha: Tensor,
  beta: Tensor,
  rate: Tensor,
  discount: number,
  horizon: number,
  shown = 0,
): { readonly advantage: Tensor; readonly playing: number[] } {
  const m = alpha.shape[0] ?? 0
  const column = (x: Tensor): Tensor => reshape(x, [m, 1]) as Tensor
  const a = column(alpha)
  const total = column(add(alpha, beta) as Tensor)
  const retired = column(div(rate, 1 - discount) as Tensor)
  // After n more pulls, i of them successes, the mean is (alpha + i) / (alpha + beta + n).
  const means = (depth: number): Tensor => div(add(a, arange(0, depth + 1)), add(total, depth)) as Tensor
  const ahead = (p: Tensor, value: Tensor, depth: number): Tensor => {
    const up = sliceAxis(value, 1, 1, depth + 2)
    const down = sliceAxis(value, 1, 0, depth + 1)
    return add(p, mul(discount, add(down, mul(p, sub(up, down))))) as Tensor
  }
  // At the horizon the mean or the rate is kept for ever.
  let value = div(maximum(column(rate), means(horizon)), 1 - discount) as Tensor
  // Where the recorded states sit in the [shown, shown] table of successes by failures, and whether each is played.
  const places: Value[] = []
  const flags: Value[] = []
  let on = value
  for (let depth = horizon - 1; depth >= 0; depth--) {
    on = ahead(means(depth), value, depth)
    value = maximum(retired, on) as Tensor
    const low = Math.max(0, depth - shown + 1)
    const high = Math.min(depth, shown - 1)
    if (low <= high) {
      const these = arange(low, high + 1, 1, { dtype: 'int32' })
      const first = reshape(sliceAxis(on, 0, 0, 1), [depth + 1])
      places.push(add(mul(these, shown), sub(depth, these)))
      flags.push(cast(greater(take(first, these), sliceAxis(reshape(retired, [m]), 0, 0, 1)), 'float64'))
    }
  }
  const playing =
    places.length === 0
      ? []
      : (toFlat(scatter(zeros([shown * shown]), reshape(concat(places), [-1, 1]), concat(flags))) as number[])
  return { advantage: reshape(sub(on, retired), [m]) as Tensor, playing }
}

/**
 * The bisection for a Gittins index as a stepped {@link Algorithm}: each step solves the stopping problem at the middle of
 * the bracket and halves it. `playing` shows, for the rate tried, after which successes and failures the arm would still be
 * pulled.
 *
 * @param alpha - Successes of the Beta posterior, above 0.
 * @param beta - Failures of the Beta posterior, above 0.
 * @param options - The discount, the horizon and the tolerance.
 * @returns The algorithm; the index is the middle of the state's bracket.
 * @index algorithm Bisection for the Gittins index of a Bernoulli arm.
 * @example
 * ```ts
 * import { gittinsAlgorithm } from 'omai-engine/rl'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(gittinsAlgorithm(1, 1, { discount: 0.9 }), { maxSteps: 40 })
 * Number(((run.state.lower + run.state.upper) / 2).toFixed(4)) // => 0.7029
 * ```
 */
export function gittinsAlgorithm(
  alpha: number,
  beta: number,
  options: GittinsOptions = {},
): Algorithm<GittinsState, keyof GittinsChannels> {
  const discount = options.discount ?? 0.9
  const tol = options.tol ?? 1e-6
  if (!(alpha > 0 && beta > 0)) throw new OmaiError('value', 'gittinsIndex: alpha and beta must be positive')
  if (!(discount >= 0 && discount < 1)) throw new OmaiError('value', 'gittinsIndex: discount must lie in [0, 1)')
  if (!(tol > 0)) throw new OmaiError('value', 'gittinsIndex: tol must be positive')
  const horizon = options.horizon ?? horizonFor(discount)
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', 'gittinsIndex: horizon must be a positive integer')
  const shown = Math.min(SHOWN, horizon)
  return {
    name: 'gittins-index',
    config: { alpha, beta, discount, horizon, tol },
    schema: channels({
      metrics: {
        rate: { description: gittinsChannels.rate.description },
        advantage: { description: gittinsChannels.advantage.description },
        width: { description: gittinsChannels.width.description, direction: 'lower', quantity: 'change' },
      },
      tensors: { playing: { role: 'state', description: gittinsChannels.playing.description, shape: ['m', 'm'] } },
    }),
    init: () => ({
      // The index is at least the posterior mean and at most 1.
      lower: alpha / (alpha + beta),
      upper: 1,
      rate: alpha / (alpha + beta),
      advantage: 0,
      playing: [],
    }),
    step: (s) => {
      const rate = (s.lower + s.upper) / 2
      const one = (x: number): Tensor => asTensor([x], 'float64') as Tensor
      const found = stoppingAdvantage(one(alpha), one(beta), one(rate), discount, horizon, shown)
      const advantage = item(found.advantage) as number
      const playing = found.playing
      return {
        lower: advantage > 0 ? rate : s.lower,
        upper: advantage > 0 ? s.upper : rate,
        rate,
        advantage,
        playing,
      }
    },
    done: (s) => (s.upper - s.lower <= tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? `the bracket is ${s.upper - s.lower} wide, at most ${tol}`
        : `the bracket is still ${s.upper - s.lower} wide, more than ${tol}`,
    observe: (s): ObservationOf<GittinsChannels> =>
      s.playing.length === 0
        ? {}
        : {
            metrics: { rate: s.rate, advantage: s.advantage, width: s.upper - s.lower },
            tensors: { playing: { role: 'state', value: s.playing, shape: [shown, shown] } },
          },
  }
}

/**
 * The Gittins index of a Bernoulli arm with posterior Beta(alpha, beta): with nothing to discount it is the posterior
 * mean, and the more patient the player the further it lies above the mean, by what there is still to learn.
 *
 * @param alpha - Successes of the Beta posterior, above 0.
 * @param beta - Failures of the Beta posterior, above 0.
 * @param options - The discount, the horizon and the tolerance.
 * @returns The index, a rate of reward in [0, 1].
 * @index function The Gittins index of a Beta-Bernoulli bandit arm.
 * @example
 * ```ts
 * import { gittinsIndex } from 'omai-engine/rl'
 * // An arm tried once with each outcome is worth more than its mean of a half; one tried a hundred times each, hardly.
 * gittinsIndex(1, 1) > gittinsIndex(100, 100) // => true
 * ```
 */
export function gittinsIndex(alpha: number, beta: number, options: GittinsOptions = {}): number {
  const run = runAlgorithm(gittinsAlgorithm(alpha, beta, options), { maxSteps: 64 })
  return (run.state.lower + run.state.upper) / 2
}

/** The state of {@link gittinsIndicesAlgorithm}: the bracket on each arm's index. */
export interface GittinsIndicesState {
  /** The bracket on each arm's index `[m]`. */
  readonly lower: Tensor
  readonly upper: Tensor
  /** What playing on was worth over retiring on the middle of the last bracket `[m]`. */
  readonly advantage: Tensor
}

/** What {@link gittinsIndicesAlgorithm} records at every bisection. */
export interface GittinsIndicesChannels {
  readonly width: RealSteps
  readonly lower: TensorSteps
  readonly upper: TensorSteps
  readonly advantage: TensorSteps
}

/** The channels of {@link gittinsIndicesAlgorithm}, for `observedRun`. */
export const gittinsIndicesChannels: ChannelTable<GittinsIndicesChannels> = {
  width: stepChannels.real('the widest bracket left', 'lower'),
  lower: stepChannels.float64('the lower end of each arm’s bracket', 'm'),
  upper: stepChannels.float64('the upper end of each arm’s bracket', 'm'),
  advantage: stepChannels.float64('what playing on is worth over retiring on the middle of the bracket', 'm'),
}

/**
 * The bisection of {@link gittinsAlgorithm} for many arms at once: every step solves the stopping problem of every arm,
 * at the middle of its own bracket, in one backward recursion, and halves each bracket.
 *
 * @param alpha - Successes of each arm's Beta posterior, above 0 `[m]`.
 * @param beta - Failures of each arm's Beta posterior, above 0 `[m]`.
 * @param options - The discount, the horizon and the tolerance, shared by every arm.
 * @returns The algorithm; each arm's index lies in `[lower, upper]`.
 * @throws OmaiError `value` for a discount outside [0, 1), a parameter that is not positive, a horizon that is not a
 * positive integer or a tolerance that is not positive; `shape` for alpha and beta that are not vectors of one length.
 * @index algorithm Bisection for the Gittins indices of many Bernoulli arms at once.
 * @example
 * ```ts
 * import { gittinsIndicesAlgorithm } from 'omai-engine/rl'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { toFlat } from 'omai-engine/tensor'
 * const { state } = runAlgorithm(gittinsIndicesAlgorithm([1, 2], [1, 1]), { maxSteps: 40 })
 * toFlat(state.lower).map((x) => Math.round(x * 1e4) / 1e4) // => [0.7029, 0.8001]
 * ```
 */
export function gittinsIndicesAlgorithm(
  alpha: TensorLike,
  beta: TensorLike,
  options: GittinsOptions = {},
): Algorithm<GittinsIndicesState, keyof GittinsIndicesChannels> {
  const a = asTensor(alpha, 'float64') as Tensor
  const b = asTensor(beta, 'float64') as Tensor
  const discount = options.discount ?? 0.9
  const tol = options.tol ?? 1e-6
  const horizon = options.horizon ?? horizonFor(discount)
  if (!(discount >= 0 && discount < 1)) throw new OmaiError('value', 'gittinsIndices: discount must lie in [0, 1)')
  if (!(tol > 0)) throw new OmaiError('value', 'gittinsIndices: tol must be positive')
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', 'gittinsIndices: horizon must be a positive integer')
  if (a.shape.length !== 1 || a.shape[0] !== b.shape[0])
    throw new OmaiError('shape', 'gittinsIndices: alpha and beta must be vectors of one length')
  const m = a.shape[0] ?? 0
  if (m === 0 || item(min(concat([a, b]))) <= 0)
    throw new OmaiError('value', 'gittinsIndices: alpha and beta must be positive')
  const width = (s: GittinsIndicesState): number => item(max(sub(s.upper, s.lower))) as number
  return {
    name: 'gittins-indices',
    config: { discount, horizon, tol },
    schema: channels({
      metrics: {
        width: { description: gittinsIndicesChannels.width.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        lower: { role: 'state', description: gittinsIndicesChannels.lower.description, shape: ['m'] },
        upper: { role: 'state', description: gittinsIndicesChannels.upper.description, shape: ['m'] },
        advantage: { role: 'state', description: gittinsIndicesChannels.advantage.description, shape: ['m'] },
      },
    }),
    // The index is at least the posterior mean and at most 1.
    init: () => ({
      lower: div(a, add(a, b)) as Tensor,
      upper: add(zeros([m]), 1) as Tensor,
      advantage: zeros([m]) as Tensor,
    }),
    step: (s) => {
      const middle = mul(add(s.lower, s.upper), 0.5) as Tensor
      const { advantage } = stoppingAdvantage(a, b, middle, discount, horizon)
      const up = greater(advantage, 0)
      return { lower: where(up, middle, s.lower) as Tensor, upper: where(up, s.upper, middle) as Tensor, advantage }
    },
    done: (s) => (width(s) <= tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? `the widest bracket is ${width(s)} wide, at most ${tol}`
        : `the widest bracket is still ${width(s)} wide, more than ${tol}`,
    observe: (s): ObservationOf<GittinsIndicesChannels> => ({
      metrics: { width: width(s) },
      tensors: {
        lower: { role: 'state', value: s.lower },
        upper: { role: 'state', value: s.upper },
        advantage: { role: 'state', value: s.advantage },
      },
    }),
  }
}

/**
 * The Gittins indices of several Bernoulli arms at once: {@link gittinsIndex} of each pair (alpha_i, beta_i), the middle
 * of the brackets {@link gittinsIndicesAlgorithm} ends with.
 *
 * @param alpha - Successes of each arm's Beta posterior, above 0 `[m]`.
 * @param beta - Failures of each arm's Beta posterior, above 0 `[m]`.
 * @param options - The discount, the horizon and the tolerance, shared by every arm.
 * @returns The indices `[m]`: each at least the posterior mean, the more so the less is known.
 * @throws OmaiError as {@link gittinsIndicesAlgorithm} does.
 * @index function Gittins indices of many Beta-Bernoulli arms at once.
 * @example
 * ```ts
 * import { gittinsIndices } from 'omai-engine/rl'
 * import { toFlat } from 'omai-engine/tensor'
 * // Both arms have mean a half; the less explored one has the larger index.
 * const [fresh = 0, known = 0] = toFlat(gittinsIndices([1, 20], [1, 20]))
 * fresh > known && known > 0.5 // => true
 * ```
 */
export function gittinsIndices(alpha: TensorLike, beta: TensorLike, options: GittinsOptions = {}): Tensor {
  const run = runAlgorithm(gittinsIndicesAlgorithm(alpha, beta, options), { maxSteps: 64 })
  return mul(add(run.state.lower, run.state.upper), 0.5) as Tensor
}
