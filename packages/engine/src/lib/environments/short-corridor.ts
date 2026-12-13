/**
 * The short corridor of Sutton and Barto (Example 13.1): three cells and a goal, a reward of -1 for every step, a left
 * wall that keeps the agent in the first cell, and a second cell whose actions are swapped. The agent cannot tell the
 * cells apart, so a policy is one probability of going right shared by every cell, and the best such policy is
 * stochastic: it goes right with probability 2 - sqrt(2) when undiscounted. It is the standard case where a
 * policy-gradient method finds what an action-value method with the same information cannot.
 */

import type { Env, EnvDefinition, TabularMdp } from '../rl/index.ts'
import { tabularEnv, tabularMdp } from '../rl/index.ts'
import { circle, line, scene, text } from '../scene/index.ts'
import { discrete } from '../space/index.ts'

/** The best probability of going right when undiscounted: 2 - sqrt(2), about 0.586. */
export const SHORT_CORRIDOR_BEST_RIGHT: number = 2 - Math.SQRT2

/** The state a step from the cell (0, 1 or 2) leads to; 3 is the goal. Actions: 0 left, 1 right. */
const NEXT: readonly (readonly [number, number])[] = [
  [0, 1],
  [2, 0],
  [1, 3],
]

/** Options of {@link shortCorridor}. */
export interface ShortCorridorOptions {
  /** The discount (default 1: the task is episodic and every policy reaches the goal). */
  readonly gamma?: number
}

/**
 * The short corridor as a tabular MDP: states 0, 1, 2 and the goal 3 (absorbing), actions 0 (left) and 1 (right), a
 * reward of -1 for each step, starting in cell 0. Cell 0 keeps the agent on a left move, cell 1 swaps the actions.
 *
 * @param options - The discount.
 * @returns The MDP.
 * @concept markov-decision-processes
 * @index structure The short corridor MDP: the best policy is stochastic.
 * @example
 * ```ts
 * import { policyEvaluation } from 'omai-engine/rl'
 * import { shortCorridor } from 'omai-engine/environments'
 * const v = policyEvaluation(shortCorridor(), [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
 * Math.round(v[0] ?? 0) // => -12
 * ```
 */
export function shortCorridor(options: ShortCorridorOptions = {}): TabularMdp {
  return tabularMdp({
    transitions: [
      [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
      ],
      [
        [0, 0, 1, 0],
        [1, 0, 0, 0],
      ],
      [
        [0, 1, 0, 0],
        [0, 0, 0, 1],
      ],
      [
        [0, 0, 0, 1],
        [0, 0, 0, 1],
      ],
    ],
    rewards: [
      [-1, -1],
      [-1, -1],
      [-1, -1],
      [0, 0],
    ],
    terminalStates: [3],
    initial: [1, 0, 0, 0],
    gamma: options.gamma ?? 1,
  })
}

/**
 * The expected undiscounted return from cell 0 of the policy that goes right with probability p in every cell, in
 * closed form: -(4 - 2p) / (p (1 - p)), which is -6 - 4 sqrt(2) at the best p.
 *
 * @param p - The probability of going right, strictly between 0 and 1.
 * @returns The return (minus the expected number of steps to the goal).
 * @index function Expected return of a stochastic policy on the short corridor.
 * @example
 * ```ts
 * import { shortCorridorReturn } from 'omai-engine/environments'
 * shortCorridorReturn(0.5) // => -12
 * ```
 */
export function shortCorridorReturn(p: number): number {
  return -(4 - 2 * p) / (p * (1 - p))
}

/**
 * The short corridor as an environment whose observation is the constant 0: the agent cannot tell the cells apart. Its
 * model is the exact table, so {@link shortCorridor} and the environment's own MDP agree.
 *
 * @returns The environment; the true cell is the state, the observation is 0.
 * @example
 * ```ts
 * import { makeShortCorridor } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const env = makeShortCorridor()
 * const [a, b] = [env.step(0, 1, key(0)), env.step(1, 1, key(0))]
 * [a.state, a.observation, b.state, a.reward] // => [1, 0, 0, -1]
 * ```
 */
export function makeShortCorridor(): Env<number, number, number> {
  const env = tabularEnv({
    id: 'ShortCorridor-v0',
    description: 'Three cells that look the same, a wall on the left and a swap of the actions in the second cell.',
    nStates: 4,
    nActions: 2,
    transitions: (s, a) =>
      s === 3
        ? [{ probability: 1, state: 3, reward: 0, terminated: true }]
        : [{ probability: 1, state: NEXT[s]?.[a] ?? 3, reward: -1, terminated: (NEXT[s]?.[a] ?? 3) === 3 }],
    initial: [1, 0, 0, 0],
    observe: () => 0,
    render: (s) =>
      scene(
        240,
        60,
        [
          line(48, 30, 192, 30, { stroke: 'muted' }),
          circle(30, 30, 18, { fill: s === 0 ? 'tab1' : 'surface', stroke: 'fg' }),
          circle(90, 30, 18, { fill: s === 1 ? 'tab1' : 'surface', stroke: 'fg' }),
          circle(150, 30, 18, { fill: s === 2 ? 'tab1' : 'surface', stroke: 'fg' }),
          circle(210, 30, 18, { fill: s === 3 ? 'tab1' : 'surface', stroke: 'fg' }),
          text(210, 30, 'G', { anchor: 'middle', baseline: 'middle', size: 14 }),
        ],
        { title: 'ShortCorridor' },
      ),
    maxEpisodeSteps: 1000,
    stateLabel: 'the cell (hidden from the agent)',
    actionLabel: 'left (0) or right (1)',
  })
  return { ...env, observationSpace: discrete(1, { label: 'nothing: every cell looks the same' }) }
}

/**
 * ShortCorridor-v0 (Sutton and Barto, Example 13.1).
 *
 * @concept environments
 * @index structure Short corridor with switched actions.
 * @example
 * ```ts
 * import { shortCorridorEnv } from 'omai-engine/environments'
 * shortCorridorEnv.create().observationSpace.kind // => 'discrete'
 * ```
 */
export const shortCorridorEnv: EnvDefinition<number, number, number> = {
  id: 'ShortCorridor-v0',
  description: 'Three cells that look the same, a wall on the left and a swap of the actions in the second cell.',
  create: () => makeShortCorridor(),
}
