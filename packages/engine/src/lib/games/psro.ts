/**
 * Policy-space response oracles (PSRO, Lanctot et al. 2017) on a two-player game with one population of strategies
 * shared by both seats: the game is restricted to the population, a meta-solver turns that small meta-game into a
 * mixture over it, and an oracle adds a response to the mixture to the population. With pure strategies as policies,
 * the exact best response as the oracle and a Nash meta-solver this is the double oracle algorithm of McMahan, Gordon
 * and Blum (2003), which reaches an equilibrium of a symmetric zero-sum game once the best response is already in the population.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  type TraceSchema,
} from '../trace/index.ts'
import { undefinedPayoffs } from './_payoffs.ts'
import type { GameRunOptions, NormalFormGame } from './normal-form/index.ts'
import { bestResponses, nashConv, solveZeroSum } from './normal-form/index.ts'

/** How the meta-game over the population becomes a mixture: its Nash equilibrium, uniform weights, the newest member, or your own rule. */
export type PsroMetaSolver = 'nash' | 'uniform' | 'latest' | ((payoffs: number[][]) => number[])

/** Options of {@link psroAlgorithm}. */
export interface PsroAlgorithmOptions extends GameRunOptions {
  /**
   * The meta-solver (default `'nash'`): `'nash'` is the maximin mixture of the restricted game, exact when the game is
   * symmetric and zero-sum, `'uniform'` weights the population equally, `'latest'` plays only the newest member
   * (iterated best response), and a function takes the row player's payoff matrix of the population against itself
   * and returns a mixture over it.
   */
  readonly metaSolver?: PsroMetaSolver
  /** The starting population, as actions (default `[0]`). */
  readonly initial?: readonly number[]
  /**
   * The oracle: the action to add, given the game and the opponent's mixture over actions (default the first best
   * response). A learned oracle, such as an RL agent trained against the mixture, goes here.
   */
  readonly oracle?: (game: NormalFormGame, opponentMixture: number[]) => number
}

/** Options of {@link psro}. */
export interface PsroOptions extends PsroAlgorithmOptions {
  /** Rounds, each adding one response (default 20; the run stops earlier once the response is already in the population). */
  readonly iterations?: number
}

/** The state of PSRO. */
export interface PsroState {
  /** Rounds taken. */
  readonly t: number
  /** The population: the actions added so far, in order. */
  readonly population: readonly number[]
  /** The meta-game: `meta[i][j]` is the row player's payoff for `population[i]` against `population[j]`. */
  readonly meta: readonly (readonly number[])[]
  /** The meta-solver's mixture over the population. */
  readonly mixture: readonly number[]
  /** The mixture as a mixed strategy over all the game's actions. */
  readonly strategy: readonly number[]
  /** Whether the last round added a new member (false at the start). */
  readonly added: boolean
}

/** The outcome of {@link psro}: the final state and the NashConv of the final strategy played by both seats. */
export interface PsroResult extends PsroState {
  readonly nashConv: number
}

const metaOf = (game: NormalFormGame, population: readonly number[]): number[][] => {
  const n1 = game.shape[1] ?? 1
  const payoff = game.payoffs[0] ?? new Float64Array(0)
  return population.map((i) => population.map((j) => payoff[i * n1 + j] ?? 0))
}

const lifted = (size: number, population: readonly number[], mixture: readonly number[]): number[] => {
  const strategy: number[] = []
  for (let a = 0; a < size; a++) strategy.push(0)
  for (const [k, a] of population.entries()) strategy[a] = (strategy[a] ?? 0) + (mixture[k] ?? 0)
  return strategy
}

function check(game: NormalFormGame, options: PsroAlgorithmOptions): readonly number[] {
  if (game.shape.length !== 2 || game.shape[0] !== game.shape[1])
    throw new OmaiError('shape', 'psro: needs a two-player game whose players have the same number of actions')
  const initial = options.initial ?? [0]
  const size = game.shape[0] ?? 0
  if (initial.length === 0 || initial.some((a) => !(Number.isInteger(a) && a >= 0 && a < size)))
    throw new OmaiError('value', `psro: the initial population must be actions in 0 ... ${size - 1}`)
  return [...new Set(initial)]
}

/** What {@link psroAlgorithm} writes. */
export interface PsroChannels {
  readonly nashConv: RealSteps
  readonly populationSize: CountSteps
  readonly strategy: TensorSteps<'float64'>
}

/**
 * The channels of {@link psroAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { psroChannels } from 'omai-engine/games'
 * Object.keys(psroChannels) // => ['nashConv', 'populationSize', 'strategy']
 * ```
 */
export const psroChannels: ChannelTable<PsroChannels> = {
  nashConv: stepChannels.real('NashConv of the mixture played by both seats', 'lower'),
  populationSize: stepChannels.integer('strategies in the population'),
  strategy: stepChannels.float64("the mixture over the game's actions", 'actions'),
}

/**
 * PSRO as a traced algorithm (see the module's description): every round solves the meta-game over the current
 * population for a mixture, asks the oracle for a response to it, and adds the response to the population; the run stops
 * when the response is already a member, which for the exact oracle and the Nash meta-solver means the mixture is an
 * equilibrium of a symmetric zero-sum game. The trace carries the NashConv of the mixture played by both seats and the
 * size of the population, and the strategy over actions.
 *
 * @param game - A two-player game with equally many actions for both players (symmetric zero-sum for the Nash meta-solver to be exact).
 * @param options - The meta-solver, the starting population and the oracle.
 * @returns The algorithm; each step is one round.
 * @throws OmaiError with code `shape` for a game that is not two-player with equal action counts, and with code `value` for a starting population outside the actions, a meta-solver that returns the wrong number of weights or an oracle that returns an invalid action.
 * @concept policy-space-response-oracles
 * @reference Lanctot et al. (2017), A unified game-theoretic approach to multiagent reinforcement learning.
 * @index algorithm Policy-space response oracles with a meta-solver and an oracle, on normal-form games.
 * @example
 * ```ts
 * import { psroAlgorithm, rockPaperScissors } from 'omai-engine/games'
 * import { runAlgorithm } from 'omai-engine/trace'
 * runAlgorithm(psroAlgorithm(rockPaperScissors()), { maxSteps: 2 }).state.population // => [0, 1, 2]
 * ```
 */
export function psroAlgorithm(
  game: NormalFormGame,
  options: PsroAlgorithmOptions = {},
): Algorithm<PsroState, keyof PsroChannels> {
  const start = check(game, options)
  const size = game.shape[0] ?? 0
  const solver = options.metaSolver ?? 'nash'
  const oracle =
    options.oracle ??
    ((g: NormalFormGame, mixture: number[]): number => bestResponses(g, 0, [mixture, mixture])[0] ?? 0)
  // The linear program behind the nash meta-solver takes finite payoffs only.
  const unsolvable = (meta: readonly (readonly number[])[]): boolean =>
    solver === 'nash' && !meta.every((row) => row.every(Number.isFinite))
  const weights = (meta: number[][], solved: readonly number[]): number[] => {
    const k = meta.length
    // A meta-game it cannot take keeps the last mixture, the newcomers at no weight; the run then ends `diverged`.
    if (unsolvable(meta)) return meta.map((_, i) => (solved.length === 0 ? 1 / k : (solved[i] ?? 0)))
    if (typeof solver === 'function') {
      const w = solver(meta)
      if (w.length !== k || w.some((x) => !(x >= 0)) || Math.abs(w.reduce((a, b) => a + b, 0) - 1) > 1e-8)
        throw new OmaiError('value', `psro: the meta-solver must return ${k} non-negative weights summing to 1`)
      return w
    }
    if (solver === 'uniform') return meta.map(() => 1 / k)
    if (solver === 'latest') return meta.map((_, i) => (i === k - 1 ? 1 : 0))
    return [...solveZeroSum(meta).row]
  }
  const state = (
    t: number,
    population: readonly number[],
    added: boolean,
    solved: readonly number[] = [],
  ): PsroState => {
    const meta = metaOf(game, population)
    const mixture = weights(meta, solved)
    return { t, population, meta, mixture, strategy: lifted(size, population, mixture), added }
  }
  const schema: TraceSchema = channels({
    metrics: {
      nashConv: { description: psroChannels.nashConv.description, direction: 'lower', quantity: 'gap' },
      populationSize: { description: psroChannels.populationSize.description },
    },
    tensors: { strategy: { role: 'state', description: psroChannels.strategy.description, shape: [size] } },
  })
  // A best response against a payoff that is not a number would read as "no new strategy", so it is looked for first.
  const broken = undefinedPayoffs(game)
  return {
    name: 'psro',
    config: { metaSolver: typeof solver === 'function' ? 'custom' : solver, initial: [...start] },
    schema,
    init: () => state(0, start, false),
    step: (s) => {
      const response = oracle(game, [...s.strategy])
      if (!(Number.isInteger(response) && response >= 0 && response < size))
        throw new OmaiError('value', `psro: the oracle returned ${response}, not an action in 0 ... ${size - 1}`)
      return s.population.includes(response)
        ? { ...s, t: s.t + 1, added: false }
        : state(s.t + 1, [...s.population, response], true, s.mixture)
    },
    done: (s) => broken ?? (unsolvable(s.meta) ? 'diverged' : s.t > 0 && !s.added ? 'converged' : undefined),
    reason: (s, _t, status) => {
      if (status === 'diverged')
        return broken === undefined
          ? 'the nash meta-solver cannot solve a meta-game with an infinite payoff'
          : 'a payoff is not a number'
      return status === 'converged'
        ? `the oracle finds no strategy outside the population of ${s.population.length}`
        : undefined
    },
    observe: (s): ObservationOf<PsroChannels> => ({
      metrics: { nashConv: nashConv(game, [s.strategy, s.strategy]), populationSize: s.population.length },
      tensors: { strategy: { role: 'state', value: [...s.strategy] } },
    }),
  }
}

/**
 * Run PSRO for a number of rounds (see {@link psroAlgorithm}).
 *
 * @param game - The game.
 * @param options - Rounds, meta-solver, starting population, oracle and tracing.
 * @returns The final state and the NashConv of its strategy against itself.
 * @concept policy-space-response-oracles
 * @index function Policy-space response oracles, run for a number of rounds.
 * @example
 * ```ts
 * import { psro, rockPaperScissors } from 'omai-engine/games'
 * const r = psro(rockPaperScissors())
 * [r.population, r.nashConv < 1e-8] // => [[0, 1, 2], true]
 * ```
 */
export function psro(game: NormalFormGame, options: PsroOptions = {}): PsroResult {
  const { iterations = 20, ...rest } = options
  const { state } = runAlgorithm(psroAlgorithm(game, rest), { ...rest, maxSteps: iterations })
  return { ...state, nashConv: nashConv(game, [state.strategy, state.strategy]) }
}
