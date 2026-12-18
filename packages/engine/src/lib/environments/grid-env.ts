/**
 * Environments played on a grid: what they add to the environment contract is the world under a state and the cell the
 * state stands in, so that values, a path or a learnt policy can be laid over the picture of the world with worlds'
 * `toScene`.
 *
 * @index structure Environments whose states stand in the cells of a world.
 */

import type { Env } from '../rl/index.ts'
import type { World } from '../worlds/index.ts'

/** An environment whose states stand in the cells of a world. */
export interface GridEnv<S, O, A = number> extends Env<S, O, A> {
  /** The world the state is played in (a maze that changes, or one of many levels, has more than one). */
  worldOf(state: S): World
  /** The cell of that world the agent is in. */
  cellOf(state: S): number
}

/**
 * Whether an environment exposes its world. A wrapper that changes the state (a time limit) does not; ask
 * `unwrapped(env)`.
 *
 * @param env - An environment.
 * @returns True when it has `worldOf` and `cellOf`.
 * @example
 * ```ts
 * import { cartPole, isGridEnv, makeFrozenLake } from 'omai-engine/environments'
 * import { toScene } from 'omai-engine/worlds'
 * const env = makeFrozenLake()
 * isGridEnv(env) // => true
 * isGridEnv(cartPole.create()) // => false
 * toScene(env.worldOf(0), { path: [0, 4, 8, 9].map((s) => env.cellOf(s)) }).width // => 128
 * ```
 */
export function isGridEnv<S, O, A>(env: Env<S, O, A>): env is GridEnv<S, O, A> {
  const e = env as { readonly worldOf?: unknown; readonly cellOf?: unknown }
  return typeof e.worldOf === 'function' && typeof e.cellOf === 'function'
}
