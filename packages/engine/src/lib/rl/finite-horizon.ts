/**
 * Finite-horizon planning on a tabular MDP: backward induction over a fixed number of steps, which gives a policy that
 * depends on the step (the optimal plan of an episodic task is not stationary), and the exact value of any such
 * step-dependent policy. Episodic exploration methods (R-max, UCB-VI, posterior sampling) plan this way in a model they
 * rebuild every episode.
 */

import { argmaxOf, OmaiError } from '../base/index.ts'
import { add, minimum, reshape, type TensorLike, tensor, toArray, toFlat, toMatrix, zeros } from '../tensor/index.ts'
import { qFromV, type TabularMdp } from './mdp.ts'

/** Options of {@link finiteHorizonValueIteration}. */
export interface FiniteHorizonOptions {
  /**
   * An upper bound on the reward of one step: the value with `H - h` steps left is cut to `cap (H - h)`. It only matters
   * for optimistic models, whose values would otherwise exceed what any policy can collect.
   */
  readonly cap?: number
  /** The discount per step (default 1: the undiscounted return of the episode). */
  readonly gamma?: number
  /**
   * An addition to every action value at step `h`, computed from the values `V_{h+1}` (a bonus that depends on the
   * values, as the Bernstein bonus of UCB-VI does): it returns one number per state-action pair, `[s * nActions + a]`.
   */
  readonly bonus?: (next: readonly number[], h: number) => TensorLike
}

/** The plan of {@link finiteHorizonValueIteration}. */
export interface FiniteHorizonPlan {
  /** `policy[h][s]`: the best action in state `s` when `h` steps have been taken (`h = 0 ... H - 1`). */
  readonly policy: number[][]
  /** `values[h][s]`: the optimal value with `H - h` steps to go (`h = 0 ... H`; `values[H]` is zero). */
  readonly values: number[][]
}

/**
 * Backward induction over a horizon: `V_H = 0` and, for `h = H - 1` down to 0, `Q_h = r + gamma P V_{h+1}` (plus a
 * bonus, when given), the step-dependent greedy policy `pi_h(s) = argmax_a Q_h(s, a)` (the first maximiser on ties) and
 * `V_h(s) = max_a Q_h(s, a)`, cut to `cap (H - h)` when a cap is given. Unlike {@link valueIteration}, which is
 * discounted and stationary, this is the exact optimum of an episode of `H` steps.
 *
 * @param mdp - The MDP (its discount is not used: see `options.gamma`).
 * @param horizon - The number of steps `H`.
 * @param options - A cap on the step reward, a discount (default 1) and a value-dependent bonus.
 * @returns The step-dependent policy and the values.
 * @throws OmaiError with code `value` when `horizon` is not a positive integer.
 * @concept value-iteration
 * @index function Backward induction over a finite horizon, step-dependent policy and values.
 * @example
 * ```ts
 * import { finiteHorizonValueIteration, tabularMdp } from 'omai-engine/rl'
 * // The two states swap under every action; action 1 pays 1 in state 0, and every action pays 3 in state 1.
 * const mdp = tabularMdp({
 *   transitions: [[[0, 1], [0, 1]], [[1, 0], [1, 0]]],
 *   rewards: [[0, 1], [3, 3]],
 *   gamma: 1,
 *   initial: [1, 0],
 * })
 * const plan = finiteHorizonValueIteration(mdp, 2)
 * plan.policy // => [[1, 0], [1, 0]]
 * plan.values // => [[4, 4], [1, 3], [0, 0]]
 * ```
 */
export function finiteHorizonValueIteration(
  mdp: TabularMdp,
  horizon: number,
  options: FiniteHorizonOptions = {},
): FiniteHorizonPlan {
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `finiteHorizonValueIteration: horizon must be a positive integer, got ${horizon}`)
  const { nStates: nS, nActions: nA } = mdp
  const gamma = options.gamma ?? 1
  const policy: number[][] = []
  const values: number[][] = []
  let V: number[] = toFlat(zeros([nS]))
  values[horizon] = V
  for (let h = horizon - 1; h >= 0; h--) {
    let Q: number[][] = qFromV(mdp, V, gamma)
    if (options.bonus !== undefined) Q = toArray(add(tensor(Q), reshape(options.bonus(V, h), [nS, nA]))) as number[][]
    policy[h] = Q.map((row) => argmaxOf(row))
    V = Q.map((row) => Math.max(...row))
    if (options.cap !== undefined) V = toArray(minimum(tensor(V), options.cap * (horizon - h))) as number[]
    values[h] = V
  }
  return { policy, values }
}

/**
 * The exact value of a step-dependent policy over its horizon: from each state, the expected return of taking `policy[h]`
 * at step `h` for `H = policy.length` steps. The companion of {@link finiteHorizonValueIteration}, for checking a plan
 * against the true model it was not made in.
 *
 * @param mdp - The MDP.
 * @param policy - `policy[h][s]`, the action in state `s` at step `h`.
 * @param options - The discount per step (default 1).
 * @returns The value of every state.
 * @throws OmaiError with code `value` for an empty policy and with code `shape` when a step's row is not one action per state.
 * @concept policy-evaluation
 * @index function Exact value of a step-dependent policy over its horizon.
 * @example
 * ```ts
 * import { evaluateNonStationaryPolicy, tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({
 *   transitions: [[[0, 1], [0, 1]], [[1, 0], [1, 0]]],
 *   rewards: [[0, 1], [3, 3]],
 *   gamma: 1,
 * })
 * evaluateNonStationaryPolicy(mdp, [[1, 0], [0, 0]]) // => [4, 3]
 * ```
 */
export function evaluateNonStationaryPolicy(
  mdp: TabularMdp,
  policy: TensorLike,
  options: { readonly gamma?: number } = {},
): number[] {
  const policyRows = toMatrix(policy, 'evaluateNonStationaryPolicy')
  if (policyRows.length === 0) throw new OmaiError('value', 'evaluateNonStationaryPolicy: the policy has no steps')
  const gamma = options.gamma ?? 1
  let V: number[] = toFlat(zeros([mdp.nStates]))
  for (let h = policyRows.length - 1; h >= 0; h--) {
    const row = policyRows[h] ?? []
    if (row.length !== mdp.nStates)
      throw new OmaiError(
        'shape',
        `evaluateNonStationaryPolicy: step ${h} has ${row.length} actions for ${mdp.nStates} states`,
      )
    const Q = qFromV(mdp, V, gamma)
    V = Q.map((q, s) => q[row[s] ?? 0] ?? 0)
  }
  return V
}
