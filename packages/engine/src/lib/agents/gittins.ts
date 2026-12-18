/**
 * The Gittins index of a Bernoulli arm (Gittins and Jones, 1974). The arm's success probability has a Beta posterior and
 * rewards are discounted; the index is the reward per step of a sure arm that is exactly as good to stop at as the arm
 * is to go on with. Playing the arm of largest index is optimal for a discounted bandit with independent arms. It is
 * found by calibration: for a trial value of the sure arm, dynamic programming over the posteriors the arm can reach says
 * whether one more play and then the better of the two beats taking the sure arm, and bisection finds where they tie.
 * Many posteriors are calibrated at once, as rows of one table.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  arange,
  asTensor,
  div,
  greater,
  logicalAnd,
  logicalNot,
  max,
  maximum,
  mul,
  reshape,
  sliceAxis,
  sub,
  type Tensor,
  type TensorLike,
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
  type TraceSchema,
  type TraceTarget,
} from '../trace/index.ts'

/** Options of {@link gittinsAlgorithm} and {@link gittinsIndex}. */
export interface GittinsOptions {
  /** The discount of a reward per step of delay, in (0, 1) (default 0.9). */
  readonly discount?: number
  /**
   * The plays ahead that the dynamic programme looks, after which the arm is played or left for good on what is then
   * believed (default `ln(0.001) / ln(discount)`, at least 50 and at most 2000).
   */
  readonly horizon?: number
  /** Stop when every index is bracketed this closely (default 1e-5). */
  readonly tolerance?: number
}

/** The state of {@link gittinsAlgorithm}: the brackets of the indices, one per posterior. */
export interface GittinsState {
  readonly lower: Tensor<'float64'>
  readonly upper: Tensor<'float64'>
  /** The sure values tried in the last step. */
  readonly lambda: Tensor<'float64'>
  /** How much more going on with each arm is worth than taking the sure value tried, in discounted reward. */
  readonly advantage: Tensor<'float64'>
  readonly iteration: number
}

/** What {@link gittinsAlgorithm} writes. */
export interface GittinsChannels {
  readonly width: RealSteps
  readonly lambda: TensorSteps<'float64'>
  readonly advantage: TensorSteps<'float64'>
  readonly lower: TensorSteps<'float64'>
  readonly upper: TensorSteps<'float64'>
}

/**
 * The channels of {@link gittinsAlgorithm}, for `observedRun`: one entry per posterior.
 *
 * @example
 * ```ts
 * import { gittinsChannels } from 'omai-engine/agents'
 * Object.keys(gittinsChannels) // => ['width', 'lambda', 'advantage', 'lower', 'upper']
 * ```
 */
export const gittinsChannels: ChannelTable<GittinsChannels> = {
  width: stepChannels.real('the widest bracket of an index', 'lower'),
  lambda: stepChannels.float64('the sure reward per step tried for each arm', 'states'),
  advantage: stepChannels.float64('how much more playing each arm is worth than taking that sure reward', 'states'),
  lower: stepChannels.float64('the lower end of each bracket', 'states'),
  upper: stepChannels.float64('the upper end of each bracket', 'states'),
}

/** The schema for `k` posteriors. */
function schemaOf(k: number): TraceSchema {
  const vector = (name: 'lambda' | 'advantage' | 'lower' | 'upper') => ({
    role: 'state' as const,
    description: gittinsChannels[name].description,
    shape: [k],
  })
  return channels({
    metrics: { width: { description: gittinsChannels.width.description, direction: 'lower', quantity: 'gap' } },
    tensors: {
      lambda: vector('lambda'),
      advantage: vector('advantage'),
      lower: vector('lower'),
      upper: vector('upper'),
    },
  })
}

/** The options with their defaults, checked. */
function settings(options: GittinsOptions, name: string): Required<GittinsOptions> {
  const discount = options.discount ?? 0.9
  if (!(discount > 0 && discount < 1)) throw new OmaiError('value', `${name}: discount ${discount} is not in (0, 1)`)
  const horizon = options.horizon ?? Math.min(2000, Math.max(50, Math.ceil(Math.log(1e-3) / Math.log(discount))))
  if (!(Number.isInteger(horizon) && horizon >= 1)) {
    throw new OmaiError('value', `${name}: horizon ${horizon} must be a positive integer`)
  }
  const tolerance = options.tolerance ?? 1e-5
  if (!(tolerance > 0)) throw new OmaiError('value', `${name}: tolerance ${tolerance} must be positive`)
  return { discount, horizon, tolerance }
}

/**
 * The advantage of playing each arm once, and then doing best, over taking a sure reward of `lambda` for ever. `alpha`,
 * `beta` and `lambda` are `[K]`; the dynamic programme holds, `n` plays ahead, the values `[K, n + 1]` of the
 * posteriors with `s` successes among them.
 */
function advantageOf(alpha: Tensor, beta: Tensor, lambda: Value, discount: number, horizon: number): Value {
  const k = alpha.shape[0] ?? 0
  const a = reshape(alpha, [k, 1])
  const total = reshape(add(alpha, beta), [k, 1])
  const sure = reshape(lambda, [k, 1])
  const retire = div(sure, 1 - discount)
  const successes = reshape(arange(0, horizon + 1, 1, { dtype: 'float64' }), [1, horizon + 1])
  // At the horizon the arm is played for ever or left for ever, on the mean then believed.
  let values: Value = div(maximum(sure, div(add(a, successes), add(total, horizon))), 1 - discount)
  let play: Value = values
  for (let n = horizon - 1; n >= 0; n--) {
    const p = div(add(a, sliceAxis(successes, 1, 0, n + 1)), add(total, n))
    const won = add(1, mul(discount, sliceAxis(values, 1, 1, n + 2)))
    const lost = mul(discount, sliceAxis(values, 1, 0, n + 1))
    play = add(mul(p, won), mul(sub(1, p), lost))
    values = maximum(retire, play)
  }
  return sub(reshape(play, [k]), reshape(retire, [k]))
}

/** The parameters of the posteriors as two vectors of one length. */
function posteriors(alpha: TensorLike, beta: TensorLike, name: string): readonly [Tensor, Tensor] {
  const a = asTensor(alpha, 'float64') as Tensor
  const b = asTensor(beta, 'float64') as Tensor
  if (a.shape.length !== 1 || b.shape.length !== 1 || a.shape[0] !== b.shape[0] || a.shape[0] === 0) {
    throw new OmaiError('shape', `${name}: alpha and beta must be vectors of one length`)
  }
  if ([...toFlat(a), ...toFlat(b)].some((x) => !(x > 0 && x < Number.POSITIVE_INFINITY))) {
    throw new OmaiError('value', `${name}: the Beta parameters must be positive`)
  }
  return [a, b]
}

function observe(s: GittinsState): ObservationOf<GittinsChannels> {
  const k = s.lower.shape[0] ?? 0
  const vector = (value: Tensor<'float64'>) => ({ role: 'state' as const, value, shape: [k] })
  return {
    metrics: { width: toFlat(max(sub(s.upper, s.lower)))[0] ?? 0 },
    tensors: {
      lambda: vector(s.lambda),
      advantage: vector(s.advantage),
      lower: vector(s.lower),
      upper: vector(s.upper),
    },
  }
}

/**
 * The Gittins indices of Beta posteriors as a traced algorithm: each step halves every bracket, by one dynamic programme
 * over all of them. An index is at least the posterior mean and at most 1, where the brackets start.
 *
 * @param alpha - The first Beta parameter of each arm `[K]` (the prior's plus the successes).
 * @param beta - The second `[K]` (the prior's plus the failures).
 * @param options - The discount, horizon and tolerance.
 * @returns The algorithm; the index of each arm is the middle of its final bracket.
 * @throws OmaiError with code `value` for options or parameters out of range, `shape` for vectors of unlike length.
 * @concept bandit-algorithms
 * @index algorithm Gittins indices of Beta posteriors by bisection and dynamic programming.
 * @reference Gittins and Jones (1974), A dynamic allocation index for the sequential design of experiments.
 * @example
 * ```ts
 * import { gittinsAlgorithm } from 'omai-engine/agents'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const { state, status } = runAlgorithm(gittinsAlgorithm([1], [1]), { maxSteps: 40 })
 * ;[status, state.iteration] // => ['converged', 16]
 * ```
 */
export function gittinsAlgorithm(
  alpha: TensorLike,
  beta: TensorLike,
  options: GittinsOptions = {},
): Algorithm<GittinsState, keyof GittinsChannels> {
  const [a, b] = posteriors(alpha, beta, 'gittinsAlgorithm')
  const { discount, horizon, tolerance } = settings(options, 'gittinsAlgorithm')
  const k = a.shape[0] ?? 0
  const widest = (s: GittinsState): number => toFlat(max(sub(s.upper, s.lower)))[0] ?? 0
  const algorithm: Algorithm<GittinsState, keyof GittinsChannels> = {
    name: 'gittins',
    config: { states: k, discount, horizon, tolerance },
    schema: schemaOf(k),
    init: () => ({
      lower: div(a, add(a, b)) as Tensor<'float64'>,
      upper: add(zeros([k]), 1) as Tensor<'float64'>,
      lambda: zeros([k]) as Tensor<'float64'>,
      advantage: zeros([k]) as Tensor<'float64'>,
      iteration: 0,
    }),
    step: (s) => {
      const lambda = mul(0.5, add(s.lower, s.upper)) as Tensor<'float64'>
      const advantage = advantageOf(a, b, lambda, discount, horizon) as Tensor<'float64'>
      // A closed bracket stays as it is, so an index does not depend on which others are calibrated with it.
      const open = greater(sub(s.upper, s.lower), tolerance)
      const better = greater(advantage, 0)
      return {
        lower: where(logicalAnd(open, better), lambda, s.lower) as Tensor<'float64'>,
        upper: where(logicalAnd(open, logicalNot(better)), lambda, s.upper) as Tensor<'float64'>,
        lambda,
        advantage,
        iteration: s.iteration + 1,
      }
    },
    done: (s) => (widest(s) <= tolerance ? 'converged' : undefined),
    observe,
  }
  return algorithm
}

/**
 * The Gittins index of each of a number of Beta posteriors. For a Bernoulli arm with a uniform prior and discount 0.9
 * the index is 0.7029 before any play, 0.8001 after one success and 0.5001 after one failure (Gittins' tables).
 *
 * @param alpha - The first Beta parameter of each arm `[K]`.
 * @param beta - The second `[K]`.
 * @param options - The discount, horizon and tolerance, and where to trace the bisection.
 * @returns The indices `[K]`, each within half the tolerance of where the finite dynamic programme ties.
 * @throws OmaiError as {@link gittinsAlgorithm}.
 * @concept bandit-algorithms
 * @index function The Gittins index of Bernoulli arms with Beta posteriors.
 * @example
 * ```ts
 * import { gittinsIndex } from 'omai-engine/agents'
 * import { toArray } from 'omai-engine/tensor'
 * const index = gittinsIndex([1, 2, 1], [1, 1, 2])
 * ;(toArray(index) as number[]).map((x) => Number(x.toFixed(4))) // => [0.7029, 0.8001, 0.5001]
 * ```
 */
export function gittinsIndex(
  alpha: TensorLike,
  beta: TensorLike,
  options: GittinsOptions & TraceTarget = {},
): Tensor<'float64'> {
  const { tracer, policy, parent, ...chosen } = options
  // Every step halves a bracket of at most 1, so 1100 steps reach any tolerance a double can hold.
  const { state } = runAlgorithm(gittinsAlgorithm(alpha, beta, chosen), {
    maxSteps: 1100,
    ...(tracer === undefined ? {} : { tracer }),
    ...(policy === undefined ? {} : { policy }),
    ...(parent === undefined ? {} : { parent }),
  })
  return mul(0.5, add(state.lower, state.upper)) as Tensor<'float64'>
}
