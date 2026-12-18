/**
 * The tables of a tabular agent: the state a tabular control learner keeps (action values, visit counts and counters),
 * and the readers that give its value, action-value and greedy-policy tables for figures and for exact evaluation. The
 * learners themselves are in the `agents` domain.
 */

import { argmaxOf, maxOf } from '../base/index.ts'
import { nested, row } from './_tables.ts'

/** The state of a tabular control agent: the action-value table `Q[s * nActions + a]`, visit counts and counters. */
export interface TabularState {
  readonly nStates: number
  readonly nActions: number
  readonly Q: Float64Array
  /** Updates of each state-action pair from real experience. */
  readonly visits: Float64Array
  /** Transitions learned from. */
  readonly steps: number
  /** Episodes finished. */
  readonly episodes: number
  /** The last TD error (or Monte Carlo error). */
  readonly tdError: number
}

/** The state values of a prediction agent: what {@link valueTable} reads from one. */
export interface StateValues {
  /** One value per state. */
  readonly V: Float64Array
}

/**
 * The action-value table of a tabular agent state as rows `Q[s][a]` (for heat maps and arrows in figures).
 *
 * @param state - A tabular control agent's state.
 * @returns `Q[s][a]`.
 * @concept q-learning
 * @example
 * ```ts
 * import { qTable } from 'omai-engine/rl'
 * const counts = { visits: new Float64Array(4), steps: 0, episodes: 0, tdError: 0 }
 * qTable({ nStates: 2, nActions: 2, Q: Float64Array.of(0, 1, 2, 0), ...counts }) // => [[0, 1], [2, 0]]
 * ```
 */
export function qTable(state: TabularState): number[][] {
  return nested(state.Q, state.nStates, state.nActions)
}

/**
 * The state values of a tabular agent state: `V` for prediction agents, `max_a Q(s, a)` for control agents.
 *
 * @param state - A tabular agent's state.
 * @returns One value per state.
 * @concept temporal-difference-learning
 * @example
 * ```ts
 * import { valueTable } from 'omai-engine/rl'
 * valueTable({ V: Float64Array.of(1, 2) }) // => [1, 2]
 * ```
 */
export function valueTable(state: TabularState | StateValues): number[] {
  if ('V' in state) return Array.from(state.V)
  return Array.from({ length: state.nStates }, (_, s) => maxOf(row(state.Q, s, state.nActions)))
}

/**
 * The greedy policy of a tabular control agent state: the first maximising action of every state (the policy
 * `greedy` follows, as a table for figures and for `policyEvaluation`).
 *
 * @param state - A tabular control agent's state.
 * @returns One action per state.
 * @concept q-learning
 * @example
 * ```ts
 * import { greedyTable } from 'omai-engine/rl'
 * const counts = { visits: new Float64Array(4), steps: 0, episodes: 0, tdError: 0 }
 * greedyTable({ nStates: 2, nActions: 2, Q: Float64Array.of(0, 1, 2, 0), ...counts }) // => [1, 0]
 * ```
 */
export function greedyTable(state: TabularState): number[] {
  return Array.from({ length: state.nStates }, (_, s) => argmaxOf(row(state.Q, s, state.nActions)))
}
