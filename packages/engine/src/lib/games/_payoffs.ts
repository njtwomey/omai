/**
 * Which payoffs cannot be played with. An infinite payoff (an action that is forbidden, or wins outright) compares and
 * ranks like any other; one that is not a number compares with nothing. Private to the domain.
 */

import type { NormalFormGame } from './normal-form/index.ts'

/**
 * The verdict on a game's payoffs: `'diverged'` when one of them is not a number.
 *
 * @param game - The game.
 * @returns The status a run on the game ends with, or `undefined` when its payoffs can be compared.
 */
export function undefinedPayoffs(game: NormalFormGame): 'diverged' | undefined {
  return game.payoffs.some((u) => u.some(Number.isNaN)) ? 'diverged' : undefined
}
