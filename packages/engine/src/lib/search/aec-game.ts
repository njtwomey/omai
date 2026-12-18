/**
 * A turn-based environment as a search game: the adapter from an agent-environment-cycle game (PettingZoo's AECEnv, the
 * library's `AecEnv`: tic-tac-toe, connect four, nim and the others) to the `Game` contract of the game-tree searches,
 * so minimax, alpha-beta, negamax and Monte Carlo tree search run on an environment without hand-written glue.
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { Key } from '../random/index.ts'
import type { AecEnv, PerAgent } from '../rl/index.ts'
import type { Game } from './adversarial.ts'
import type { StateKey } from './problem.ts'

/** Options of {@link aecGame}. */
export interface AecGameOptions<S> {
  /** The identity of a position for transposition tables and node labels (default: the searches' own, the state's JSON). */
  readonly key?: (state: S) => StateKey
  /** The key given to the environment's `reset` and to every `step` (default `key(0)`); only a game with chance needs another. */
  readonly stepKey?: Key
}

/**
 * Wrap a turn-based environment as a {@link Game} for the game-tree searches (`minimax`, `alphaBeta`, `negamax`, `mcts`
 * and their algorithms): the player to move is the environment's `currentAgent`, the moves are its `legalActions` (or
 * every action of the agent's discrete action space when it declares none), a result is a `step`, and a state is
 * terminal when no agent is to move.
 *
 * The utility of a terminal state for a player is the reward that player collected on the way from the position the
 * search started at (the rewards of the steps taken through `result` are added up along each line of play), which for
 * a board game is the terminal reward: +1, 0 or -1. The initial position starts at 0, so a position that did not come
 * from `result` (one built by hand) can be searched from but is not a terminal state with a known utility: asking for
 * its utility throws. Steps are taken with a fixed key, so the game must be deterministic.
 *
 * @param env - The turn-based environment, with discrete actions.
 * @param options - The position key and the step key.
 * @returns The game, whose `initial` is the environment's reset state.
 * @throws OmaiError with code `value` when an agent has neither legal actions nor a discrete action space (when asked for its moves).
 * @concept adversarial-search
 * @index function Adapter from a turn-based AecEnv to the Game contract of the game-tree searches.
 * @example
 * ```ts
 * import { ticTacToe } from 'omai-engine/environments'
 * import { aecGame, minimax } from 'omai-engine/search'
 * const game = aecGame(ticTacToe.create())
 * // Perfect play from the empty board is a draw.
 * minimax(game, game.initial).value // => 0
 * ```
 */
export function aecGame<S, A>(env: AecEnv<S, unknown, A>, options: AecGameOptions<S> = {}): Game<S, A> {
  const stepKey = resolveKey({ key: options.stepKey }, 'aecGame')
  // The rewards collected from the search root to a position, recorded when the position is produced by `result`.
  const byObject = new WeakMap<object, PerAgent<number>>()
  const byKey = new Map<StateKey, PerAgent<number>>()
  const recall = (s: S): PerAgent<number> | undefined =>
    typeof s === 'object' && s !== null ? byObject.get(s) : byKey.get(options.key?.(s) ?? JSON.stringify(s))
  const record = (s: S, rewards: PerAgent<number>): void => {
    if (typeof s === 'object' && s !== null) byObject.set(s, rewards)
    else byKey.set(options.key?.(s) ?? JSON.stringify(s), rewards)
  }
  const moves = (s: S): readonly A[] => {
    const agent = env.currentAgent(s)
    if (agent === undefined) return []
    const legal = env.legalActions?.(s, agent)
    if (legal !== undefined) return legal
    const space = env.actionSpaces[agent]
    if (space === undefined || space.kind !== 'discrete') {
      throw new OmaiError('value', `aecGame: ${agent} has no legal actions and no discrete action space`)
    }
    return Array.from({ length: space.n }, (_, i) => (space.start ?? 0) + i) as unknown as readonly A[]
  }
  const game: Game<S, A> = {
    initial: env.reset(stepKey),
    player: (s) => env.currentAgent(s) ?? '',
    actions: moves,
    result: (s, a) => {
      const step = env.step(s, a, stepKey)
      const before = recall(s) ?? {}
      const after: Record<string, number> = { ...before }
      for (const [agent, r] of Object.entries(step.rewards)) after[agent] = (after[agent] ?? 0) + r
      record(step.state, after)
      return step.state
    },
    isTerminal: (s) => env.currentAgent(s) === undefined,
    utility: (s, player) => {
      const rewards = recall(s)
      if (rewards === undefined) {
        if (s === game.initial) return 0
        throw new OmaiError('value', 'aecGame: the utility of a position is known only for positions reached by result')
      }
      return rewards[player] ?? 0
    },
    ...(options.key === undefined ? {} : { key: options.key }),
  }
  return game
}
