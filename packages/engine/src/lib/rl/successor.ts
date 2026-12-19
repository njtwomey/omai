/**
 * The successor representation of a tabular policy and successor features: the matrix of expected discounted state
 * visits `M = (I - gamma P_pi)^{-1}` and its product with state features, the action-conditioned successor features and
 * generalised policy improvement over several of them, and temporal-difference learning of the same objects from a
 * stream of transitions. Episode ends are a choice, because a `TabularMdp` records that a pair ends the episode but not
 * where: they leave the flow (the default), hold the walker in place, or restart it from the initial distribution.
 */

import { OmaiError, toRows } from '../base/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import {
  add,
  argmax,
  div,
  einsum,
  eye,
  fromStorage,
  matmul,
  max,
  mul,
  oneHot,
  ones,
  reshape,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  toMatrix,
  toVector,
} from '../tensor/index.ts'
import type { TabularMdp, TabularPolicy } from './mdp.ts'

/**
 * What an episode end does to the flow of visits: `'ignore'` drops it (a visit count that stops where the episode
 * stops), `'absorb'` holds the walker in the state whose action ended the episode (a goal that keeps it), `'restart'`
 * returns it to the initial distribution (a continuing task with automatic resets).
 */
export type EpisodeEnd = 'ignore' | 'absorb' | 'restart'

/** Options of the exact successor functions. */
export interface SuccessorOptions {
  /** What an episode end does (default `'ignore'`). */
  readonly terminal?: EpisodeEnd
}

/** The transition probabilities `[s][a][s']` with the episode ends sent where the rule says. */
function flow(mdp: TabularMdp, terminal: EpisodeEnd): Tensor {
  const { nStates: nS, nActions: nA } = mdp
  const P = reshape(fromStorage(mdp.transitions, [nS * nA, nS], 'float64'), [nS, nA, nS]) as Tensor
  if (terminal === 'ignore') return P
  const ended = reshape(fromStorage(mdp.terminal, [nS * nA], 'float64'), [nS, nA, 1])
  const target =
    terminal === 'absorb'
      ? reshape(eye(nS), [nS, 1, nS])
      : reshape(fromStorage(mdp.initial, [nS], 'float64'), [1, 1, nS])
  return add(P, mul(ended, target)) as Tensor
}

/** Action probabilities `[s][a]` of a policy given as one action per state or as probabilities. */
function probabilities(mdp: TabularMdp, policy: TabularPolicy, who: string): Tensor {
  const { nStates: nS, nActions: nA } = mdp
  if (policy.length !== nS)
    throw new OmaiError('shape', `${who}: the policy has ${policy.length} rows for ${nS} states`)
  if (typeof policy[0] === 'number') return oneHot(policy as readonly number[], nA) as Tensor
  const pi = tensor(policy as readonly (readonly number[])[])
  if (pi.shape[1] !== nA) throw new OmaiError('shape', `${who}: the policy has ${pi.shape[1]} actions, not ${nA}`)
  return pi
}

/** `I - gamma P_pi` for the policy. */
function resolvent(mdp: TabularMdp, policy: TabularPolicy, gamma: number, terminal: EpisodeEnd, who: string): Tensor {
  const P = einsum('sa,sat->st', probabilities(mdp, policy, who), flow(mdp, terminal)) as Tensor
  return sub(eye(mdp.nStates), mul(gamma, P)) as Tensor
}

/**
 * The successor matrix of a policy: `M(s, s')` is the expected discounted number of visits to `s'` starting from `s`
 * (the start counts), `M = (I - gamma P_pi)^{-1}` with `P_pi` the policy's state-transition matrix. With no episode ends
 * every row sums to `1 / (1 - gamma)`. A state that ends the episode by every action (an absorbing goal of
 * `tabularMdp`) is visited once by a walk that starts there and never entered from elsewhere under `'ignore'`; under
 * `'absorb'` or `'restart'` the flow of the walks that ended continues, which is what a temporal-difference learner
 * sees when the end is not marked.
 *
 * @param mdp - The MDP.
 * @param policy - One action per state, or action probabilities per state.
 * @param gamma - The discount, below 1 (default the MDP's).
 * @param options - What an episode end does (default `'ignore'`).
 * @returns `M` as rows.
 * @throws OmaiError with code `shape` when the policy does not fit the MDP, and with code `value` when `I - gamma P_pi`
 *   is singular (`gamma = 1` with a policy that never ends).
 * @concept successor-representation
 * @reference Dayan (1993), Improving generalization for temporal difference learning: the successor representation.
 * @index function Exact successor matrix of a policy on a tabular MDP.
 * @example
 * ```ts
 * import { successorMatrix, tabularMdp } from 'omai-engine/rl'
 * // Two states that swap under the only action.
 * const mdp = tabularMdp({ transitions: [[[0, 1]], [[1, 0]]], rewards: [[0], [0]], gamma: 0.5 })
 * successorMatrix(mdp, [0, 0], 0.5).map((row) => row.map((x) => Number(x.toFixed(9)))) // => [[1.333333333, 0.666666667], [0.666666667, 1.333333333]]
 * ```
 */
export function successorMatrix(
  mdp: TabularMdp,
  policy: TabularPolicy,
  gamma: number = mdp.gamma,
  options: SuccessorOptions = {},
): number[][] {
  const A = resolvent(mdp, policy, gamma, options.terminal ?? 'ignore', 'successorMatrix')
  return toArray(solve(A, eye(mdp.nStates))) as number[][]
}

/**
 * The successor features of a policy: `psi(s) = sum_t gamma^t E[phi(s_t) | s_0 = s] = (M Phi)(s)`, the expected
 * discounted sum of state features. With a reward that is linear in the features, `r(s) = phi(s)^T w`, the value of the
 * policy is `psi(s)^T w` for every `w`.
 *
 * @param mdp - The MDP.
 * @param policy - One action per state, or action probabilities per state.
 * @param gamma - The discount (default the MDP's).
 * @param phi - The features of each state, `[s][d]`.
 * @param options - What an episode end does (default `'ignore'`).
 * @returns `psi` as `[s][d]` rows.
 * @throws OmaiError with code `shape` when `phi` has not one row per state.
 * @concept successor-representation
 * @index function Successor features of a policy, M times the state features.
 * @example
 * ```ts
 * import { successorFeatures, tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[0, 1]], [[1, 0]]], rewards: [[0], [0]], gamma: 0.5 })
 * successorFeatures(mdp, [0, 0], 0.5, [[1], [0]]).map(([x]) => Number((x ?? 0).toFixed(9))) // => [1.333333333, 0.666666667]
 * ```
 */
export function successorFeatures(
  mdp: TabularMdp,
  policy: TabularPolicy,
  gamma: number,
  phi: TensorLike,
  options: SuccessorOptions = {},
): number[][] {
  const phiRows = toMatrix(phi, 'successorFeatures')
  if (phiRows.length !== mdp.nStates)
    throw new OmaiError('shape', `successorFeatures: phi has ${phiRows.length} rows for ${mdp.nStates} states`)
  const A = resolvent(mdp, policy, gamma, options.terminal ?? 'ignore', 'successorFeatures')
  return toArray(solve(A, tensor(phiRows))) as number[][]
}

/**
 * The action-conditioned successor features of a policy: `psi(s, a) = phi(s) + gamma sum_s' P(s' | s, a) psi(s')`, the
 * expected discounted sum of state features after taking `a` in `s` and following the policy from then on. `psi(s, a)^T w`
 * is the action value of the reward `r(s) = phi(s)^T w`, so a family of policies gives one table each for
 * {@link gpi}.
 *
 * @param mdp - The MDP.
 * @param policy - The policy that is followed after the first action.
 * @param gamma - The discount (default the MDP's).
 * @param phi - The features of each state, `[s][d]`.
 * @param options - What an episode end does (default `'ignore'`).
 * @returns `psi` as `[s][a][d]`.
 * @throws OmaiError with code `shape` when `phi` has not one row per state.
 * @concept successor-representation
 * @reference Barreto et al. (2017), Successor features for transfer in reinforcement learning.
 * @index function Action-conditioned successor features of a policy.
 * @example
 * ```ts
 * import { actionSuccessorFeatures, tabularMdp } from 'omai-engine/rl'
 * // Action 0 stays, action 1 moves on; state 1 ends the episode.
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 0], [0, 0]], terminalStates: [1], gamma: 0.5 })
 * actionSuccessorFeatures(mdp, [0, 0], 0.5, [[1], [0]])[0]?.map(([x]) => x) // => [2, 1]
 * ```
 */
export function actionSuccessorFeatures(
  mdp: TabularMdp,
  policy: TabularPolicy,
  gamma: number,
  phi: TensorLike,
  options: SuccessorOptions = {},
): number[][][] {
  const phiRows = toMatrix(phi, 'actionSuccessorFeatures')
  const psi = successorFeatures(mdp, policy, gamma, phiRows, options)
  const next = einsum('sat,td->sad', flow(mdp, options.terminal ?? 'ignore'), tensor(psi))
  return toArray(
    add(reshape(tensor(phiRows), [mdp.nStates, 1, phiRows[0]?.length ?? 0]), mul(gamma, next)),
  ) as number[][][]
}

/**
 * Generalised policy improvement (Barreto et al. 2017) over a set of policies whose action-conditioned successor
 * features are known: in each state take the action that maximises `max_i psi_i(s, a)^T w`, the best value any of the
 * policies can promise for the reward `w` after one action. Ties go to the lowest action.
 *
 * @param psis - One table per policy, `psis[i][s][a][d]` (see {@link actionSuccessorFeatures}).
 * @param w - The reward weights, one per feature.
 * @returns The chosen action in every state.
 * @throws OmaiError with code `shape` when the tables disagree in shape or `w` has the wrong length.
 * @concept successor-representation
 * @reference Barreto et al. (2017), Successor features for transfer in reinforcement learning.
 * @index function Generalised policy improvement over successor features of several policies.
 * @example
 * ```ts
 * import { gpi } from 'omai-engine/rl'
 * // Two policies, one state, two actions, one feature: policy 0 values action 0 at 1, policy 1 values action 1 at 3.
 * gpi([[[[1], [0]]], [[[0], [3]]]], [1]) // => [1]
 * ```
 */
export function gpi(psis: readonly (readonly (readonly (readonly number[])[])[])[], w: TensorLike): number[] {
  const wFlat = toVector(w, 'gpi')
  if (psis.length === 0) throw new OmaiError('shape', 'gpi: give at least one policy')
  const tables = psis.map((p) => tensor(p))
  const first = tables[0] as Tensor
  if (first.shape.length !== 3 || first.shape[2] !== wFlat.length)
    throw new OmaiError(
      'shape',
      `gpi: tables must be [states][actions][${wFlat.length}], got [${first.shape.join('][')}]`,
    )
  const [nS, nA] = first.shape as [number, number, number]
  const values = tables.map((t) => {
    if (t.shape.join() !== first.shape.join()) throw new OmaiError('shape', 'gpi: the tables differ in shape')
    return reshape(matmul(reshape(t, [nS * nA, wFlat.length]), tensor(wFlat)), [nS, nA])
  })
  // The best value over the policies, then the first best action: the policy of generalised policy improvement.
  return toFlat(argmax(max(stack(values, 0), 0), 1))
}

// ----------------------------------------------------------------------------------------- temporal difference

/** A transition seen by a learner: the state, the next state and whether the episode ended with it. */
export type SuccessorStep =
  | readonly [state: number, next: number]
  | readonly [state: number, next: number, ended: boolean]

/** A transition with the action taken: the state, the action, the next state and whether the episode ended. */
export type ActionSuccessorStep =
  | readonly [state: number, action: number, next: number]
  | readonly [state: number, action: number, next: number, ended: boolean]

/** Options of {@link successorTd}. */
export interface SuccessorTdOptions {
  /** The discount. */
  readonly gamma: number
  /** The (constant) step size. */
  readonly alpha: number
  /** The features of each state, `[s][d]`: learn the successor features `psi` instead of the matrix (default one-hot). */
  readonly features?: readonly (readonly number[])[]
  /** The table to start from, `[s][d]` (default zeros). */
  readonly initial?: readonly (readonly number[])[]
  /** What a step marked as ended does (default `'ignore'`: it bootstraps from nothing). */
  readonly terminal?: EpisodeEnd
  /** The start distribution that `'restart'` bootstraps from (default uniform). */
  readonly start?: readonly number[]
}

/** The rows of a table as one flat buffer `[rows * d]` (the learner's working copy). */
const working = (rows: number, d: number, initial: readonly (readonly number[])[] | undefined): Float64Array =>
  initial === undefined ? new Float64Array(rows * d) : Float64Array.from(initial.flat())

/**
 * Temporal-difference learning of the successor representation (Dayan 1993) from transitions along a walk that follows
 * the policy: after each step `s -> s'` the row moves towards its target,
 * `M(s, .) <- M(s, .) + alpha (e_s + gamma M(s', .) - M(s, .))`, with `e_s` replaced by the features `phi(s)` to learn
 * successor features. A step marked as ended bootstraps by the `terminal` rule: from nothing (`'ignore'`, the default,
 * which converges to the `'ignore'` matrix of {@link successorMatrix}), from the same state (`'absorb'`) or from the start
 * distribution (`'restart'`).
 *
 * @param steps - The transitions in order, `[state, next]` or `[state, next, ended]`.
 * @param nStates - The number of states.
 * @param options - Discount, step size and the optional features, starting table, end rule and start distribution.
 * @returns The table, `[s][d]` (`d = nStates` without features).
 * @throws OmaiError with code `value` for a state outside `0 ... nStates - 1` and with code `shape` for features or a
 *   starting table of the wrong size.
 * @concept successor-representation
 * @reference Dayan (1993), Improving generalization for temporal difference learning: the successor representation.
 * @index function Temporal-difference learning of the successor representation from transitions.
 * @example
 * ```ts
 * import { successorTd } from 'omai-engine/rl'
 * import { arange, toFlat } from 'omai-engine/tensor'
 * // A walk around a cycle of three states, repeated: M converges to the cycle's exact matrix.
 * const walk = toFlat(arange(300)).map((t) => [t % 3, (t + 1) % 3] as const)
 * const M = successorTd(walk, 3, { gamma: 0.5, alpha: 0.5 })
 * M[0]?.map((x) => Number(x.toFixed(6))) // => [1.142857, 0.571429, 0.285714]
 * ```
 */
export function successorTd(steps: Iterable<SuccessorStep>, nStates: number, options: SuccessorTdOptions): number[][] {
  const { gamma, alpha, features } = options
  const d = features === undefined ? nStates : (features[0]?.length ?? 0)
  if (features !== undefined && features.length !== nStates)
    throw new OmaiError('shape', `successorTd: features has ${features.length} rows for ${nStates} states`)
  if (
    options.initial !== undefined &&
    (options.initial.length !== nStates || options.initial.some((r) => r.length !== d))
  )
    throw new OmaiError('shape', `successorTd: the starting table must be ${nStates} by ${d}`)
  const terminal = options.terminal ?? 'ignore'
  const start = options.start ?? toFlat(div(ones([nStates]), nStates))
  // The table is one flat buffer updated in place for every step: a hot loop over rows of a few dozen entries, where
  // tensor operations would cost far more than the arithmetic.
  const M = working(nStates, d, options.initial)
  const phi = features === undefined ? undefined : Float64Array.from(features.flat())
  const check = (s: number): number => {
    if (!(Number.isInteger(s) && s >= 0 && s < nStates))
      throw new OmaiError('value', `successorTd: state ${s} is not in 0 ... ${nStates - 1}`)
    return s
  }
  for (const step of steps) {
    const s = check(step[0])
    const next = check(step[1])
    const ended = step[2] === true
    for (let j = 0; j < d; j++) {
      const own = phi === undefined ? (j === s ? 1 : 0) : (phi[s * d + j] ?? 0)
      let ahead = M[next * d + j] ?? 0
      if (ended) {
        if (terminal === 'ignore') ahead = 0
        else if (terminal === 'absorb') ahead = M[s * d + j] ?? 0
        else {
          ahead = 0
          for (let t = 0; t < nStates; t++) ahead += (start[t] ?? 0) * (M[t * d + j] ?? 0)
        }
      }
      const at = s * d + j
      M[at] = (M[at] ?? 0) + alpha * (own + gamma * ahead - (M[at] ?? 0))
    }
  }
  return toRows(M, nStates, d)
}

/** Options of {@link actionSuccessorTd}. */
export interface ActionSuccessorTdOptions extends Omit<SuccessorTdOptions, 'initial'> {
  /** The number of actions. */
  readonly nActions: number
  /** The policy being evaluated, action probabilities `[s][a]` (default uniform): the next value is its expectation. */
  readonly policy?: readonly (readonly number[])[]
}

/**
 * Temporal-difference learning of the action-conditioned successor features (or matrix) of a policy: after each step
 * `(s, a) -> s'` the entry moves towards `phi(s) + gamma sum_a' pi(a' | s') psi(s', a')` (an expected-SARSA target, so
 * the walk need not follow the policy; the policy only weights the next actions), with an ended step bootstrapping by
 * the `terminal` rule of {@link successorTd}.
 *
 * @param steps - The transitions, `[state, action, next]` or `[state, action, next, ended]`.
 * @param nStates - The number of states.
 * @param options - As {@link successorTd}, plus the number of actions and the evaluated policy.
 * @returns The table `[s][a][d]` (`d = nStates` without features).
 * @throws OmaiError with code `value` for a state or action out of range and with code `shape` for mismatched features or policy.
 * @concept successor-representation
 * @index function TD learning of action-conditioned successor features.
 * @example
 * ```ts
 * import { actionSuccessorTd } from 'omai-engine/rl'
 * import { arange, toFlat } from 'omai-engine/tensor'
 * // One state with one action that returns to it: psi = 1 / (1 - gamma).
 * const steps = toFlat(arange(80)).map(() => [0, 0, 0] as const)
 * actionSuccessorTd(steps, 1, { nActions: 1, gamma: 0.5, alpha: 0.5 })[0]?.[0]?.map((x) => Number(x.toFixed(6))) // => [2]
 * ```
 */
export function actionSuccessorTd(
  steps: Iterable<ActionSuccessorStep>,
  nStates: number,
  options: ActionSuccessorTdOptions,
): number[][][] {
  const { gamma, alpha, features, nActions: nA } = options
  const d = features === undefined ? nStates : (features[0]?.length ?? 0)
  if (features !== undefined && features.length !== nStates)
    throw new OmaiError('shape', `actionSuccessorTd: features has ${features.length} rows for ${nStates} states`)
  const pi = options.policy ?? (toArray(div(ones([nStates, nA]), nA)) as number[][])
  if (pi.length !== nStates || pi.some((r) => r.length !== nA))
    throw new OmaiError('shape', `actionSuccessorTd: the policy must be ${nStates} by ${nA}`)
  const terminal = options.terminal ?? 'ignore'
  const start = options.start ?? toFlat(div(ones([nStates]), nStates))
  // As in successorTd: one flat buffer updated in place, [s][a][d].
  const Psi = new Float64Array(nStates * nA * d)
  const phi = features === undefined ? undefined : Float64Array.from(features.flat())
  const expectedNext = (s2: number, j: number): number => {
    let v = 0
    for (let a = 0; a < nA; a++) v += (pi[s2]?.[a] ?? 0) * (Psi[(s2 * nA + a) * d + j] ?? 0)
    return v
  }
  for (const step of steps) {
    const [s, a, next] = step
    for (const [x, n, what] of [
      [s, nStates, 'state'],
      [a, nA, 'action'],
      [next, nStates, 'state'],
    ] as const)
      if (!(Number.isInteger(x) && x >= 0 && x < n))
        throw new OmaiError('value', `actionSuccessorTd: ${what} ${x} is out of range`)
    const ended = step[3] === true
    for (let j = 0; j < d; j++) {
      const own = phi === undefined ? (j === s ? 1 : 0) : (phi[s * d + j] ?? 0)
      let ahead = expectedNext(next, j)
      if (ended) {
        if (terminal === 'ignore') ahead = 0
        else if (terminal === 'absorb') ahead = expectedNext(s, j)
        else {
          ahead = 0
          for (let t = 0; t < nStates; t++) ahead += (start[t] ?? 0) * expectedNext(t, j)
        }
      }
      const at = (s * nA + a) * d + j
      Psi[at] = (Psi[at] ?? 0) + alpha * (own + gamma * ahead - (Psi[at] ?? 0))
    }
  }
  return toArray(fromStorage(Psi, [nStates, nA, d], 'float64')) as number[][][]
}
