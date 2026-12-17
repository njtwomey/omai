/**
 * Off-policy evaluation over whole trajectories: the sequential counterparts of the bandit estimators of `off-policy`.
 * Per-decision importance sampling weights each step's reward by the ratio of the target and behaviour probabilities
 * of the actions up to that step only, its self-normalised form divides by the sum of those weights, and the
 * sequential doubly robust estimator (Jiang and Li 2016) corrects an action-value model by the same cumulative
 * ratios. All three return the estimate and its decomposition by step, so a curve of the estimated value against the
 * horizon is the running sum of `perStep`.
 */

import { type Estimate, estimate, maxOf, OmaiError } from '../base/index.ts'
import {
  add,
  arange,
  concat,
  cumprod,
  div,
  mean,
  mul,
  ones,
  pad,
  pow,
  primalOf,
  slice,
  stack,
  std,
  sub,
  sum,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import type { TargetPolicy } from './off-policy.ts'

/**
 * One logged episode: the state, the action taken, the reward received and the behaviour policy's probability of the
 * action, at every step (all four of the same length).
 *
 * @concept off-policy-evaluation
 */
export interface LoggedTrajectory<S> {
  readonly states: readonly S[]
  readonly actions: readonly number[]
  readonly rewards: readonly number[]
  readonly propensities: readonly number[]
}

/** An action-value model: the predicted return from taking the action in the state at the given step (`step` counts from 0). */
export type StepActionValue<S> = (state: S, action: number, step: number) => number

/** Options of the sequential estimators. */
export interface SequentialOptions {
  /** The discount per step (default 1). */
  readonly gamma?: number
  /** Use only the first `horizon` steps of every trajectory (default all). */
  readonly horizon?: number
}

/** A sequential estimate: the value of the (discounted, possibly truncated) return and where in the episode it comes from. */
export interface SequentialEstimate extends Estimate {
  /**
   * The value contributed by each step, `gamma^t` times the estimated expected reward of step `t` (for the doubly robust
   * estimator, the step's share of the correction): `value` is their sum, and the running sum is the estimate of the
   * return truncated at each horizon.
   */
  readonly perStep: number[]
}

/** The logged trajectories as matrices over the steps, padded to the longest one. */
interface Prepared {
  readonly n: number
  readonly steps: number
  /** pi(a_t | s_t) / mu(a_t | s_t), 1 after a trajectory's end. */
  readonly ratio: Value
  /** The cumulative product of `ratio` over steps 0 ... t. */
  readonly cumulative: Value
  /** The rewards, 0 after a trajectory's end. */
  readonly rewards: Value
  /** `gamma^t`. */
  readonly discount: Value
}

const numbers = (v: Value): number[] => toFlat(primalOf(v))

/** A row of numbers made as long as `steps` by padding on the right. */
const row = (values: readonly number[], steps: number, fill: number): Value =>
  pad(tensor([...values]), [[0, steps - values.length]], fill)

function check<S>(trajectories: readonly LoggedTrajectory<S>[], options: SequentialOptions, who: string): number {
  if (trajectories.length === 0) throw new OmaiError('value', `${who}: no logged trajectories`)
  const horizon = options.horizon
  if (horizon !== undefined && !(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `${who}: horizon must be a positive integer, got ${horizon}`)
  for (const [i, t] of trajectories.entries()) {
    const n = t.actions.length
    if (n === 0) throw new OmaiError('value', `${who}: trajectory ${i} has no steps`)
    if (t.states.length !== n || t.rewards.length !== n || t.propensities.length !== n)
      throw new OmaiError(
        'shape',
        `${who}: trajectory ${i} has states, actions, rewards and propensities of different lengths`,
      )
    for (const p of t.propensities)
      if (!(p > 0 && p <= 1)) throw new OmaiError('value', `${who}: propensities must be in (0, 1], got ${p}`)
  }
  return Math.min(maxOf(trajectories.map((t) => t.actions.length)), horizon ?? Infinity)
}

function prepare<S>(
  trajectories: readonly LoggedTrajectory<S>[],
  target: TargetPolicy<S>,
  options: SequentialOptions,
  who: string,
): Prepared {
  const steps = check(trajectories, options, who)
  const cut = <T>(xs: readonly T[]): T[] => xs.slice(0, steps)
  const ratios = trajectories.map((t) =>
    cut(t.actions).map((a, k) => (target(t.states[k] as S)[a] ?? 0) / (t.propensities[k] as number)),
  )
  const ratio = stack(ratios.map((r) => row(r, steps, 1)))
  const rewards = stack(trajectories.map((t) => row(cut(t.rewards), steps, 0)))
  const gamma = options.gamma ?? 1
  return {
    n: trajectories.length,
    steps,
    ratio,
    cumulative: cumprod(ratio, 1),
    rewards,
    discount: pow(gamma, arange(steps)),
  }
}

/** The estimate from the per-trajectory, per-step terms: their mean over trajectories, its sum and the standard error. */
function fromTerms(terms: Value, n: number, method: string): SequentialEstimate {
  const perStep = numbers(mean(terms, 0))
  const value = perStep.reduce((a, b) => a + b, 0)
  const spread = n > 1 ? (numbers(std(sum(terms, 1), undefined, { ddof: 1 }))[0] ?? 0) / Math.sqrt(n) : 0
  return { ...estimate(value, spread), method, perStep }
}

/**
 * Per-decision importance sampling (Precup, Sutton and Singh 2000): the reward of step `t` is weighted by the ratio
 * `rho_{0:t}` of the target and behaviour probabilities of the actions up to step `t` and not beyond, which removes
 * the variance that later actions add to trajectory-wise importance sampling. Unbiased for the expected discounted
 * return of the target policy over the (truncated) horizon. A trajectory shorter than the longest one earns nothing
 * after its end.
 *
 * @param trajectories - The logged episodes.
 * @param target - The target policy: the probability of every action in a state.
 * @param options - The discount (default 1) and a horizon cut.
 * @returns The estimate with its standard error (the spread of the per-trajectory estimates over the square root of their number) and its `perStep` decomposition.
 * @throws OmaiError with code `value` for no trajectories, an empty trajectory, a propensity outside (0, 1] or a horizon that is not a positive integer, and with code `shape` when the arrays of a trajectory differ in length.
 * @concept off-policy-evaluation
 * @reference Precup, Sutton and Singh (2000), Eligibility traces for off-policy policy evaluation.
 * @index function Per-decision importance sampling estimate of a policy's return from logged trajectories.
 * @example
 * ```ts
 * import { perDecisionIs } from 'omai-engine/rl'
 * // Two episodes of two steps under a behaviour that picks either action with probability 0.5; the target always picks 1.
 * const data = [
 *   { states: [0, 1], actions: [1, 1], rewards: [1, 2], propensities: [0.5, 0.5] },
 *   { states: [0, 0], actions: [0, 1], rewards: [5, 3], propensities: [0.5, 0.5] },
 * ]
 * perDecisionIs(data, () => [0, 1]).perStep // => [1, 4]
 * ```
 */
export function perDecisionIs<S>(
  trajectories: readonly LoggedTrajectory<S>[],
  target: TargetPolicy<S>,
  options: SequentialOptions = {},
): SequentialEstimate {
  const p = prepare(trajectories, target, options, 'perDecisionIs')
  return fromTerms(mul(mul(p.cumulative, p.rewards), p.discount), p.n, 'per-decision importance sampling')
}

/**
 * Weighted (self-normalised) per-decision importance sampling: the reward of step `t` is averaged with the weights
 * `rho_{0:t}` divided by their sum over the trajectories, so each step's estimate is a weighted mean of observed rewards
 * (a little biased, far less variable when the weights are large). A trajectory that has ended keeps its last weight
 * and a reward of 0, as in the unweighted form.
 *
 * @param trajectories - The logged episodes.
 * @param target - The target policy.
 * @param options - The discount (default 1) and a horizon cut.
 * @returns The estimate and its `perStep` decomposition; it has no standard error.
 * @throws OmaiError with code `value` when at some step every trajectory has weight 0, and the errors of {@link perDecisionIs}.
 * @concept off-policy-evaluation
 * @index function Weighted per-decision importance sampling estimate from logged trajectories.
 * @example
 * ```ts
 * import { weightedPerDecisionIs } from 'omai-engine/rl'
 * const data = [
 *   { states: [0, 1], actions: [1, 1], rewards: [1, 2], propensities: [0.5, 0.5] },
 *   { states: [0, 0], actions: [0, 1], rewards: [5, 3], propensities: [0.5, 0.5] },
 * ]
 * weightedPerDecisionIs(data, () => [0, 1]).perStep // => [1, 2]
 * ```
 */
export function weightedPerDecisionIs<S>(
  trajectories: readonly LoggedTrajectory<S>[],
  target: TargetPolicy<S>,
  options: SequentialOptions = {},
): SequentialEstimate {
  const p = prepare(trajectories, target, options, 'weightedPerDecisionIs')
  const total = numbers(sum(p.cumulative, 0))
  const empty = total.findIndex((w) => !(w > 0))
  if (empty >= 0)
    throw new OmaiError(
      'value',
      `weightedPerDecisionIs: at step ${empty} the target gives every logged action probability 0`,
    )
  const perStep = numbers(mul(div(sum(mul(p.cumulative, p.rewards), 0), tensor(total)), p.discount))
  return {
    ...estimate(perStep.reduce((a, b) => a + b, 0)),
    method: 'weighted per-decision importance sampling',
    perStep,
  }
}

/**
 * The sequential doubly robust estimator (Jiang and Li 2016): an action-value model supplies a baseline at every
 * step and the importance-weighted residuals correct it, `sum_t gamma^t [rho_{0:t} (r_t - Q(s_t, a_t)) + rho_{0:t-1} V(s_t)]`
 * with `V(s) = sum_a pi(a | s) Q(s, a)`. Unbiased for any fixed model (the baseline cancels in expectation), and with
 * far lower variance than per-decision importance sampling when the model is close to the target policy's action values.
 *
 * @param trajectories - The logged episodes.
 * @param target - The target policy.
 * @param model - The action-value model `Q(state, action, step)` of the target policy; a fitted Q evaluation or a model of the dynamics.
 * @param options - The discount (default 1) and a horizon cut.
 * @returns The estimate with its standard error and its `perStep` decomposition.
 * @throws OmaiError with code `value` for the errors of {@link perDecisionIs}.
 * @concept off-policy-evaluation
 * @reference Jiang and Li (2016), Doubly robust off-policy value evaluation for reinforcement learning.
 * @index function Sequential doubly robust estimate of a policy's return from logged trajectories.
 * @example
 * ```ts
 * import { sequentialDoublyRobust } from 'omai-engine/rl'
 * const data = [
 *   { states: [0, 1], actions: [1, 1], rewards: [1, 2], propensities: [0.5, 0.5] },
 *   { states: [0, 0], actions: [0, 1], rewards: [5, 3], propensities: [0.5, 0.5] },
 * ]
 * // A model that always says 0 leaves only the importance-weighted rewards: the per-decision estimate.
 * sequentialDoublyRobust(data, () => [0, 1], () => 0).perStep // => [1, 4]
 * ```
 */
export function sequentialDoublyRobust<S>(
  trajectories: readonly LoggedTrajectory<S>[],
  target: TargetPolicy<S>,
  model: StepActionValue<S>,
  options: SequentialOptions = {},
): SequentialEstimate {
  const p = prepare(trajectories, target, options, 'sequentialDoublyRobust')
  const q = stack(
    trajectories.map((t) =>
      row(
        t.actions.slice(0, p.steps).map((a, k) => model(t.states[k] as S, a, k)),
        p.steps,
        0,
      ),
    ),
  )
  const v = stack(
    trajectories.map((t) =>
      row(
        t.states
          .slice(0, p.steps)
          .map((s, k) => target(s).reduce((acc, pr, a) => acc + (pr === 0 ? 0 : pr * model(s, a, k)), 0)),
        p.steps,
        0,
      ),
    ),
  )
  // rho_{0:t-1}: the cumulative ratios shifted one step, 1 before the first.
  const start = ones([p.n, 1])
  const previous = p.steps === 1 ? start : concat([start, slice(p.cumulative, [0, 0], [p.n, p.steps - 1])], 1)
  const terms = mul(add(mul(p.cumulative, sub(p.rewards, q)), mul(previous, v)), p.discount)
  return fromTerms(terms, p.n, 'sequential doubly robust')
}
