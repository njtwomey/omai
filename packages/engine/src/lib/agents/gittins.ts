/**
 * The Gittins index of a Bernoulli arm: the retirement reward per step that makes one indifferent between retiring on
 * it and going on playing the arm, under geometric discounting (Gittins 1979). Playing the arm of the largest index is
 * optimal for discounted bandits. The index is found by calibration: a bisection on the retirement reward, each step a
 * backward recursion over the arm's future posteriors.
 */

import { OmaiError } from '../base/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  div,
  greater,
  item,
  max,
  maximum,
  mul,
  reshape,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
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
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

/** Options of the Gittins calibration. */
export interface GittinsOptions {
  /** The discount per step, in [0, 1) (default 0.9). */
  readonly discount?: number
  /** How many further pulls the recursion looks ahead (default: until `discount^h < 1e-5`, at most 2000). */
  readonly horizon?: number
  /** The bracket width the bisection stops at (default 1e-5). */
  readonly tolerance?: number
}

/** Where the calibration of one or more states stands. */
export interface GittinsState {
  /** The bracket on each state's index `[m]`. */
  readonly lower: Tensor
  readonly upper: Tensor
  /** What going on is worth over retiring on the middle of the last bracket `[m]`. */
  readonly advantage: Tensor
}

/** What {@link gittinsAlgorithm} writes. */
export type GittinsChannels = {
  width: RealSteps
  lower: TensorSteps
  upper: TensorSteps
  advantage: TensorSteps
}

/** The channels of {@link gittinsAlgorithm}, for `observedRun`. */
export const gittinsChannels: ChannelTable<GittinsChannels> = {
  width: stepChannels.real('the widest bracket left', 'lower'),
  lower: stepChannels.float64('the lower end of each state’s bracket', 'm'),
  upper: stepChannels.float64('the upper end of each state’s bracket', 'm'),
  advantage: stepChannels.float64('what going on is worth over retiring on the middle of the bracket', 'm'),
}

const horizonFor = (discount: number): number =>
  discount === 0 ? 1 : Math.min(2000, Math.ceil(Math.log(1e-5) / Math.log(discount)))

/**
 * What playing the arm once and then choosing best is worth, less what retiring on `lambda` a step is worth, for each
 * state `(alpha, beta)` `[m]` at its own `lambda`: a backward recursion over the posteriors reachable in `horizon`
 * pulls, all states at once.
 */
function continuationAdvantage(alpha: Tensor, beta: Tensor, lambda: Tensor, discount: number, horizon: number): Tensor {
  const m = alpha.shape[0] ?? 0
  const column = (x: Tensor): Tensor => reshape(x, [m, 1]) as Tensor
  const [a, total] = [column(alpha), column(add(alpha, beta) as Tensor)]
  const retire = column(div(lambda, 1 - discount) as Tensor)
  // After n more pulls, i of them successes, the mean is (alpha + i) / (alpha + beta + n).
  const means = (n: number): Tensor => div(add(a, arange(0, n + 1)), add(total, n)) as Tensor
  const ahead = (p: Tensor, value: Tensor, n: number): Tensor => {
    const up = sliceAxis(value, 1, 1, n + 2)
    const down = sliceAxis(value, 1, 0, n + 1)
    return add(p, mul(discount, add(down, mul(p, sub(up, down))))) as Tensor
  }
  let value = div(maximum(column(lambda), means(horizon)), 1 - discount) as Tensor
  for (let n = horizon - 1; n >= 1; n--) value = maximum(retire, ahead(means(n), value, n)) as Tensor
  return reshape(sub(ahead(means(0), value, 0), retire), [m]) as Tensor
}

/**
 * The calibration of Gittins indices, one bisection step per step, for one or many states at once: at the middle of
 * each bracket, is it better to go on playing or to retire? The bracket moves accordingly.
 *
 * @param alpha - The successes of each state's Beta posterior (positive) `[m]`.
 * @param beta - Its failures `[m]`.
 * @param options - Discount, look-ahead and tolerance.
 * @returns The algorithm; each state's index lies in `[lower, upper]`.
 * @throws OmaiError `value` for a discount outside [0, 1) or a parameter that is not positive.
 * @index algorithm Gittins index of Bernoulli arms by bisection calibration.
 * @example
 * ```ts
 * import { gittinsAlgorithm } from 'omai-engine/agents'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { item } from 'omai-engine/tensor'
 * const { state } = runAlgorithm(gittinsAlgorithm([1], [1], { discount: 0.9 }), { maxSteps: 40 })
 * Math.round(item(state.lower) * 1000) / 1000 // => 0.703
 * ```
 */
export function gittinsAlgorithm(
  alpha: TensorLike,
  beta: TensorLike,
  options: GittinsOptions = {},
): Algorithm<GittinsState, keyof GittinsChannels> {
  const a = asTensor(alpha, 'float64') as Tensor
  const b = asTensor(beta, 'float64') as Tensor
  const discount = options.discount ?? 0.9
  const tolerance = options.tolerance ?? 1e-5
  const horizon = options.horizon ?? horizonFor(discount)
  if (!(discount >= 0 && discount < 1)) throw new OmaiError('value', 'gittinsAlgorithm: the discount is in [0, 1)')
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `gittinsAlgorithm: the horizon ${horizon} must be a positive integer`)
  if (!(tolerance > 0)) throw new OmaiError('value', `gittinsAlgorithm: the tolerance ${tolerance} must be positive`)
  if (a.shape.length !== 1 || a.shape[0] !== b.shape[0])
    throw new OmaiError('shape', 'gittinsAlgorithm: alpha and beta must be vectors of one length')
  const m = a.shape[0] ?? 0
  if (m === 0 || item(sum(where(greater(a, 0), 0, 1))) + item(sum(where(greater(b, 0), 0, 1))) > 0)
    throw new OmaiError('value', 'gittinsAlgorithm: alpha and beta must be positive')
  const width = (s: GittinsState): number => item(max(abs(sub(s.upper, s.lower))))
  return {
    name: 'gittins-calibration',
    config: { discount, horizon, tolerance },
    schema: channels({
      metrics: { width: { description: gittinsChannels.width.description, direction: 'lower', quantity: 'gap' } },
      tensors: {
        lower: { role: 'state', description: gittinsChannels.lower.description, shape: ['m'] },
        upper: { role: 'state', description: gittinsChannels.upper.description, shape: ['m'] },
        advantage: { role: 'state', description: gittinsChannels.advantage.description, shape: ['m'] },
      },
    }),
    // The index of a Bernoulli arm lies between 0 and 1: nobody retires on less than nothing or refuses more than 1.
    init: () => ({ lower: zeros([m]) as Tensor, upper: add(zeros([m]), 1) as Tensor, advantage: zeros([m]) as Tensor }),
    step: (s) => {
      const middle = mul(add(s.lower, s.upper), 0.5) as Tensor
      const advantage = continuationAdvantage(a, b, middle, discount, horizon)
      const up = greater(advantage, 0)
      return {
        lower: where(up, middle, s.lower) as Tensor,
        upper: where(up, s.upper, middle) as Tensor,
        advantage,
      }
    },
    done: (s) => (width(s) <= tolerance ? 'converged' : undefined),
    reason: () => `every index is bracketed to within ${tolerance}`,
    observe: (s): ObservationOf<GittinsChannels> => ({
      metrics: { width: width(s) },
      tensors: {
        lower: { role: 'state', value: s.lower },
        upper: { role: 'state', value: s.upper },
        advantage: { role: 'state', value: s.advantage },
      },
    }),
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as GittinsState,
  }
}

/**
 * The Gittins indices of Bernoulli arms with Beta posteriors: the middle of the bracket {@link gittinsAlgorithm} ends
 * with.
 *
 * @param alpha - Successes, prior included `[m]`.
 * @param beta - Failures, prior included `[m]`.
 * @param options - Discount, look-ahead and tolerance.
 * @returns The index of each state `[m]`: at least the posterior mean, the more so the less is known.
 * @index function Gittins indices of Beta-Bernoulli arms.
 * @example
 * ```ts
 * import { gittinsIndex } from 'omai-engine/agents'
 * import { toFlat } from 'omai-engine/tensor'
 * // Both arms have mean a half; the less explored one has the larger index.
 * const [fresh = 0, known = 0] = toFlat(gittinsIndex([1, 20], [1, 20]))
 * fresh > known && known > 0.5 // => true
 * ```
 */
export function gittinsIndex(alpha: TensorLike, beta: TensorLike, options: GittinsOptions = {}): Tensor {
  const run = runAlgorithm(gittinsAlgorithm(alpha, beta, options), { maxSteps: 60 })
  return mul(add(run.state.lower, run.state.upper), 0.5) as Tensor
}
