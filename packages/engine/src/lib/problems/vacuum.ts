/**
 * The two-square vacuum world of Russell and Norvig, chapter 4, with actions that may do more than one thing: the
 * erratic cleaner, whose suck sometimes cleans the other square too or drops dirt on a clean one, and the slippery
 * floor, where a move sometimes leaves the agent where it was. The states are numbered 1 to 8 as in figure 4.9.
 */

import type { AndOrProblem } from '../search/index.ts'

/** The actions of {@link vacuumWorld}. */
export type VacuumAction = 'Suck' | 'Right' | 'Left'

/** Options of {@link vacuumWorld}. */
export interface VacuumWorldOptions {
  /** Sucking a dirty square may clean both, and sucking a clean one may drop dirt (default true). */
  readonly erratic?: boolean
  /** A move may fail and leave the agent in place (default false): then only a plan with loops would work. */
  readonly slippery?: boolean
  /** The state to start in, 1 to 8 (default 1: the agent on the left, both squares dirty). */
  readonly start?: number
}

// State n is 1 + 2 d + a, with a the agent's square (0 left, 1 right) and d which squares are dirty.
const DIRT: readonly (readonly [boolean, boolean])[] = [
  [true, true],
  [true, false],
  [false, true],
  [false, false],
]

const stateOf = (agent: number, left: boolean, right: boolean): number =>
  1 + 2 * DIRT.findIndex(([l, r]) => l === left && r === right) + agent

/**
 * The vacuum world as a nondeterministic problem: clean both squares. With the erratic cleaner the textbook plan is
 * `[Suck; if 5: [Right; Suck] else: []]`; on a slippery floor no plan without loops exists.
 *
 * @param options - Which actions are unreliable and where to start.
 * @returns The problem, over the states 1 to 8.
 * @concept planning-under-uncertainty
 * @index function The erratic or slippery vacuum world for AND-OR search.
 * @example
 * ```ts
 * import { vacuumWorld } from 'omai-engine/problems'
 * vacuumWorld().results(1, 'Suck') // => [5, 7]
 * ```
 */
export function vacuumWorld(options: VacuumWorldOptions = {}): AndOrProblem<number, VacuumAction> {
  const erratic = options.erratic ?? true
  const slippery = options.slippery ?? false
  return {
    initial: options.start ?? 1,
    actions: () => ['Suck', 'Right', 'Left'],
    results: (state, action) => {
      const agent = (state - 1) % 2
      const [left, right] = DIRT[Math.floor((state - 1) / 2)] as readonly [boolean, boolean]
      if (action !== 'Suck') {
        const moved = stateOf(action === 'Right' ? 1 : 0, left, right)
        return slippery && moved !== state ? [moved, state] : [moved]
      }
      const dirty = agent === 0 ? left : right
      const here = stateOf(agent, agent === 0 ? false : left, agent === 1 ? false : right)
      if (!erratic) return [here]
      if (dirty) {
        const both = stateOf(agent, false, false)
        return both === here ? [here] : [here, both]
      }
      return [state, stateOf(agent, agent === 0 ? true : left, agent === 1 ? true : right)]
    },
    isGoal: (state) => state === 7 || state === 8,
    key: (state) => state,
  }
}
