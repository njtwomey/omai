import { describe, expect, it } from 'vitest'
import { alphaBeta } from '../agents/index.ts'
import { connectFour, nim, ticTacToe } from '../environments/index.ts'
import { key } from '../random/index.ts'
import type { AecEnv } from '../rl/index.ts'
import { alphaBeta as alphaBetaSearch, mcts, minimax, negamax } from './adversarial.ts'
import { aecGame } from './aec-game.ts'

describe('aecGame on tic-tac-toe', () => {
  const env = ticTacToe.create()
  const game = aecGame(env)

  it('names the player to move, lists the legal moves and ends when no agent is to move', () => {
    expect(game.player(game.initial)).toBe('player_0')
    expect(game.actions(game.initial)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8])
    const s1 = game.result(game.initial, 4)
    expect(game.player(s1)).toBe('player_1')
    expect(game.actions(s1)).toEqual([0, 1, 2, 3, 5, 6, 7, 8])
    expect(game.isTerminal(s1)).toBe(false)
  })

  it('gives the winner +1 and the loser -1 at a terminal position, and 0 each for a draw', () => {
    // X takes the top row while O plays elsewhere: 0 3 1 4 2.
    let s = game.initial
    for (const move of [0, 3, 1, 4, 2]) s = game.result(s, move)
    expect(game.isTerminal(s)).toBe(true)
    expect(game.utility(s, 'player_0')).toBe(1)
    expect(game.utility(s, 'player_1')).toBe(-1)
    // A drawn game: X O X / X O O / O X X.
    let d = game.initial
    for (const move of [0, 1, 2, 4, 3, 5, 7, 6, 8]) d = game.result(d, move)
    expect(game.isTerminal(d)).toBe(true)
    expect([game.utility(d, 'player_0'), game.utility(d, 'player_1')]).toEqual([0, 0])
  })

  it('has no utility for a terminal position that was not reached through result', () => {
    const terminal = { ...game.initial, over: true }
    expect(() => game.utility(terminal, 'player_0')).toThrow(/reached by result/)
  })

  it('searches to the known value of the game: a draw under perfect play, by minimax, alpha-beta and negamax', () => {
    expect(minimax(game, game.initial).value).toBe(0)
    expect(alphaBetaSearch(game, game.initial).value).toBe(0)
    expect(negamax(game, game.initial).value).toBe(0)
  })

  it('agrees with the alpha-beta search written for AecEnv on positions along random games (two routes)', () => {
    for (let seed = 0; seed < 6; seed++) {
      let s = game.initial
      for (let t = 0; t < 3 + (seed % 3); t++) {
        const moves = game.actions(s)
        s = game.result(s, moves[(seed * 5 + t * 3) % moves.length] as number)
      }
      if (game.isTerminal(s)) continue
      expect(minimax(game, s).value).toBe(alphaBeta(env, s).value)
    }
  })

  it('takes a win in one when one is on offer, in MCTS and in minimax', () => {
    // X: 0 and 1, O: 3 and 4, X to move: cell 2 wins the row.
    let s = game.initial
    for (const move of [0, 3, 1, 4]) s = game.result(s, move)
    expect(minimax(game, s).action).toBe(2)
    expect(mcts(game, s, { simulations: 400, key: key(0) }).action).toBe(2)
  })

  it('blocks the opponent when there is no win of its own, in MCTS', () => {
    // X plays 4 and 8, O plays 0 and 3, X to move. O threatens the left column at 6, and X's diagonal is blocked by O at 0.
    let s = game.initial
    for (const move of [4, 0, 8, 3]) s = game.result(s, move)
    expect(minimax(game, s).action).toBe(6)
    expect(mcts(game, s, { simulations: 600, key: key(1) }).action).toBe(6)
  })
})

describe('aecGame on nim', () => {
  /** Bouton's theorem: with normal play the player to move wins exactly when the nim-sum of the heaps is not 0. */
  const nimSum = (heaps: readonly number[]): number => heaps.reduce((acc, h) => acc ^ h, 0)

  it('has the value +1 for the mover exactly when the nim-sum is not zero (normal play)', () => {
    for (const heaps of [[1], [2], [1, 1], [1, 2], [2, 3], [1, 2, 3], [3, 3], [1, 3, 5], [2, 2, 3]]) {
      const game = aecGame(nim.create({ heaps }))
      expect(minimax(game, game.initial).value).toBe(nimSum(heaps) === 0 ? -1 : 1)
    }
  })

  it('has the value of the misère game that the alpha-beta search for AecEnv finds (two routes)', () => {
    for (const heaps of [[1], [1, 1], [1, 2], [2, 2], [1, 2, 3]]) {
      const env = nim.create({ heaps, misere: true })
      const game = aecGame(env)
      expect(minimax(game, game.initial).value).toBe(alphaBeta(env, game.initial).value)
    }
  })

  it('falls back to the whole discrete action space when an environment declares no legal moves', () => {
    const base = nim.create({ heaps: [2] })
    const { legalActions: _legal, ...rest } = base
    const game = aecGame(
      rest as AecEnv<typeof base extends AecEnv<infer S, unknown, number> ? S : never, unknown, number>,
    )
    // Two actions: take one or take two from the heap.
    expect(game.actions(game.initial)).toEqual([0, 1])
  })
})

describe('aecGame on connect four', () => {
  it('has seven columns, alternates the players and leaves a full column out of the moves', () => {
    const game = aecGame(connectFour.create())
    expect(game.actions(game.initial)).toHaveLength(7)
    let s = game.initial
    for (let i = 0; i < 6; i++) s = game.result(s, 3)
    expect(game.player(s)).toBe('player_0')
    expect(game.actions(s)).toEqual([0, 1, 2, 4, 5, 6])
  })

  it('finds the immediate win with a depth-limited search', () => {
    const game = aecGame(connectFour.create())
    // Player 0 stacks columns 0..2 on the bottom row against player 1 on the row above; column 3 wins.
    let s = game.initial
    for (const col of [0, 0, 1, 1, 2, 2]) s = game.result(s, col)
    expect(minimax(game, s, { depth: 1 }).action).toBe(3)
    expect(minimax(game, s, { depth: 1 }).value).toBe(1)
  })
})
