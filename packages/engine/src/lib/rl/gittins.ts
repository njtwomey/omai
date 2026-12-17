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
  maximum,
  mul,
  reshape,
  scatter,
  slice,
  sub,
  take,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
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

/**
 * The value of playing on, less the value of retiring, at the posterior `(a, b)` when retiring pays `rate` per step:
 * backward recursion over the number of pulls, one vector over the successes at each depth, with the policy of the first
 * few pulls.
 */
function solveStopping(
  a: number,
  b: number,
  discount: number,
  horizon: number,
  rate: number,
): { readonly advantage: number; readonly playing: number[] } {
  const retired = rate / (1 - discount)
  const shown = Math.min(SHOWN, horizon)
  const successes = arange(0, horizon + 1)
  // value[s] is the value after `depth` pulls of which s succeeded; at the horizon the mean or the rate is kept for ever.
  let value = div(maximum(div(add(successes, a), a + b + horizon), rate), 1 - discount)
  let root = 0
  // Where the recorded states sit in the [shown, shown] table of successes by failures, and whether each is played.
  const places: Value[] = []
  const flags: Value[] = []
  for (let depth = horizon - 1; depth >= 0; depth--) {
    const s = slice(successes, [0], [depth + 1])
    const p = div(add(s, a), a + b + depth)
    const won = add(1, mul(discount, slice(value, [1])))
    const lost = mul(discount, slice(value, [0], [-1]))
    const on = add(mul(p, won), mul(sub(1, p), lost))
    value = maximum(retired, on)
    if (depth === 0) root = (item(on) as number) - retired
    const low = Math.max(0, depth - shown + 1)
    const high = Math.min(depth, shown - 1)
    if (low <= high) {
      const these = arange(low, high + 1, 1, { dtype: 'int32' })
      places.push(add(mul(these, shown), sub(depth, these)))
      flags.push(cast(greater(take(on, these), retired), 'float64'))
    }
  }
  const playing = scatter(zeros([shown * shown]), reshape(concat(places), [-1, 1]), concat(flags))
  return { advantage: root, playing: toFlat(playing) as number[] }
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
  const enough = discount === 0 ? 1 : Math.ceil(Math.log(1e-6) / Math.log(discount))
  const horizon = options.horizon ?? Math.min(2000, enough)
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
      const { advantage, playing } = solveStopping(alpha, beta, discount, horizon, rate)
      return {
        lower: advantage > 0 ? rate : s.lower,
        upper: advantage > 0 ? s.upper : rate,
        rate,
        advantage,
        playing,
      }
    },
    done: (s) => (s.upper - s.lower <= tol ? 'converged' : undefined),
    reason: (s) => `the bracket is ${s.upper - s.lower} wide, at most ${tol}`,
    observe: (s): ObservationOf<GittinsChannels> =>
      s.playing.length === 0
        ? {}
        : {
            metrics: { rate: s.rate, advantage: s.advantage, width: s.upper - s.lower },
            tensors: { playing: { role: 'state', value: s.playing, shape: [shown, shown] } },
          },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as GittinsState,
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
