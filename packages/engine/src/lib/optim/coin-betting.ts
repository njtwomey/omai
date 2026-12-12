/**
 * Parameter-free online learning by coin betting (Orabona and Pál 2016): the learner treats each round as a bet on a
 * coin whose outcome is the negative gradient, wagers a fraction of its wealth on it, and plays the wager. It has no
 * step size and no domain radius to tune, yet its regret against any point u grows like |u| sqrt(T log(|u| T)), which is
 * what a tuned online gradient descent would reach had it been told |u| in advance. The Krichevsky-Trofimov (KT) bettor
 * and its time-shifted variant are here, as `OnlineLearner`s that `runOnline` drives like the others, with the regret
 * bound of the KT bettor.
 */

import { OmaiError } from '../base/index.ts'
import { daxpy, ddot, dnrm2, dscal } from '../numerics/linalg/index.ts'
import type { OnlineLearner } from './online.ts'

/** Options of {@link coinBetting}. */
export interface CoinBettingOptions {
  /** The initial wealth epsilon (default 1): the regret against u = 0 is at most epsilon (for the KT bettor). */
  readonly initialWealth?: number
  /** The bettor: `'kt'` (default) or `'shiftedKt'`, the KT bettor shifted in time by `shift` rounds. */
  readonly bettor?: 'kt' | 'shiftedKt'
  /** The time shift delta >= 0 of the `'shiftedKt'` bettor (required for it): the betting fraction divides by t + delta. */
  readonly shift?: number
  /**
   * The bound L on the norm of a gradient (default 1). The bettor needs |g| <= L to keep its wealth positive, and the
   * regret bound is L times that for L = 1; a gradient above the bound is refused.
   */
  readonly gradientBound?: number
}

/** State of {@link coinBetting}: the wealth, the summed coins (negative scaled gradients) and the point to play next. */
export interface CoinBettingState {
  readonly wealth: number
  readonly coins: Float64Array
  readonly x: Float64Array
}

/**
 * The coin-betting online learner for unconstrained online convex optimisation in a Hilbert space (Orabona and Pál 2016,
 * Algorithm 1). With the coin of round s the negative gradient scaled to the unit ball, `c_s = -g_s / L`, the point
 * played in round t is `x_t = Wealth_(t-1) (sum_(s<t) c_s) / (t + delta)` and the wealth grows by the reward of the
 * bet, `Wealth_t = Wealth_(t-1) + <c_t, x_t>`. With `delta = 0` this is the KT bettor, whose wealth is the KT potential of
 * the coins and whose regret is at most {@link coinBettingRegretBound}; a positive `delta` is the shifted KT potential
 * (Theorem 13 of the paper). The first play is 0.
 *
 * @param options - Initial wealth, bettor and shift, and the gradient bound.
 * @returns The learner, to be run by {@link runOnline} or {@link onlineAlgorithm}.
 * @throws OmaiError with code `value` for a wealth or gradient bound that is not positive, a missing or negative shift of
 *   the shifted bettor; and, from `update`, for a gradient whose norm exceeds the bound.
 * @reference F. Orabona and D. Pál, Coin betting and parameter-free online learning, NeurIPS (2016).
 * @concept online-learning
 * @index algorithm Parameter-free online learner by coin betting (KT bettor, no step size).
 * @example
 * ```ts
 * import { coinBetting } from 'omai-engine/optim'
 * const learner = coinBetting()
 * // A gradient of -1 is a winning coin: the learner bets half its wealth on it, then more as the wins accumulate.
 * const first = learner.update(learner.init(1), new Float64Array([-1]), 1)
 * Array.from(learner.play(first)) // => [0.5]
 * Array.from(learner.play(learner.update(first, new Float64Array([-1]), 2))) // => [1]
 * ```
 */
export function coinBetting(options: CoinBettingOptions = {}): OnlineLearner<CoinBettingState> {
  const wealth0 = options.initialWealth ?? 1
  const bound = options.gradientBound ?? 1
  const shiftedKt = options.bettor === 'shiftedKt'
  if (!(wealth0 > 0)) throw new OmaiError('value', `coinBetting: initialWealth must be positive, got ${wealth0}`)
  if (!(bound > 0)) throw new OmaiError('value', `coinBetting: gradientBound must be positive, got ${bound}`)
  if (shiftedKt && !(options.shift !== undefined && options.shift >= 0))
    throw new OmaiError('value', `coinBetting: the shiftedKt bettor needs a shift of at least 0, got ${options.shift}`)
  const shift = shiftedKt ? (options.shift ?? 0) : 0
  return {
    name: shiftedKt ? 'coinBetting(shiftedKt)' : 'coinBetting',
    init: (dim) => ({ wealth: wealth0, coins: new Float64Array(dim), x: new Float64Array(dim) }),
    play: (s) => s.x,
    update: (s, g, t) => {
      const norm = dnrm2(g)
      if (norm > bound * (1 + 1e-9))
        throw new OmaiError('value', `coinBetting: gradient norm ${norm} exceeds the gradient bound ${bound}`)
      // The coin is -g / L; the bet of this round was the point played, so the wealth gains <c, x>.
      const wealth = s.wealth - ddot(g, s.x) / bound
      const coins = daxpy(-1 / bound, g, s.coins)
      // The next round is t + 1: its betting fraction divides the summed coins by t + 1 + shift.
      return { wealth, coins, x: dscal(wealth / (t + 1 + shift), coins) }
    },
  }
}

/**
 * The regret bound of the KT coin-betting learner (Orabona and Pál 2016, Corollary 5): after T rounds with gradients of
 * norm at most 1, the regret against every point u of norm `|u|` is at most
 * `|u| sqrt(T ln(1 + 24 T^2 |u|^2 / eps^2)) + eps (1 - 1 / (e sqrt(pi T)))`, with eps the initial wealth. For gradients
 * bounded by L the bound is L times this.
 *
 * @param rounds - T, the number of rounds (0 gives 0).
 * @param normU - |u|, the norm of the comparator.
 * @param initialWealth - epsilon (default 1).
 * @param gradientBound - L, the bound on the gradient norms (default 1).
 * @returns The bound on the regret.
 * @throws OmaiError with code `value` for negative rounds or norm, or a wealth or gradient bound that is not positive.
 * @reference F. Orabona and D. Pál, Coin betting and parameter-free online learning, NeurIPS (2016), Corollary 5.
 * @concept online-learning
 * @index function Regret bound of the KT coin-betting learner.
 * @example
 * ```ts
 * import { coinBettingRegretBound } from 'omai-engine/optim'
 * // Against u = 0 the regret stays below about the initial wealth, after 100 rounds as after a million.
 * coinBettingRegretBound(100, 0).toFixed(4) // => '0.9792'
 * coinBettingRegretBound(100, 2) > coinBettingRegretBound(100, 1) // => true
 * ```
 */
export function coinBettingRegretBound(rounds: number, normU: number, initialWealth = 1, gradientBound = 1): number {
  if (!(rounds >= 0)) throw new OmaiError('value', `coinBettingRegretBound: rounds must be at least 0, got ${rounds}`)
  if (!(normU >= 0)) throw new OmaiError('value', `coinBettingRegretBound: |u| must be at least 0, got ${normU}`)
  if (!(initialWealth > 0))
    throw new OmaiError('value', `coinBettingRegretBound: initialWealth must be positive, got ${initialWealth}`)
  if (!(gradientBound > 0))
    throw new OmaiError('value', `coinBettingRegretBound: gradientBound must be positive, got ${gradientBound}`)
  if (rounds === 0) return 0
  const t = rounds
  const spread = (24 * t * t * normU * normU) / (initialWealth * initialWealth)
  const bound =
    normU * Math.sqrt(t * Math.log(1 + spread)) + initialWealth * (1 - 1 / (Math.E * Math.sqrt(Math.PI * t)))
  return gradientBound * bound
}
