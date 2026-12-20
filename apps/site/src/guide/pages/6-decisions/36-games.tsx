import { replicatorDynamics, rockPaperScissors } from 'omai-engine/games'
import { linspace, reshape, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Games',
  lede: 'Several players, each choosing with the others in mind.',
  body: [
    '`omai-engine/games` covers normal-form games (Nash equilibria by support enumeration and Lemke-Howson, dominance), learning in games (fictitious play, best-response dynamics, regret matching, multiplicative weights), evolutionary dynamics, extensive-form games with counterfactual regret minimisation, cooperative games (Shapley values) and population methods (PSRO). Search for two-player board games (minimax, alpha-beta, MCTS) sits beside them.',
    'Below, the replicator dynamics of rock-paper-scissors: a population plays the game, and each strategy grows in proportion to how much better than average it does. The population starts at 60% rock, 30% paper and 10% scissors.',
  ],
  reading: [
    'Paper beats the abundant rock and grows; then scissors beat paper; then rock beats scissors. The shares cycle for ever around the mixed equilibrium (a third each) without reaching it.',
  ],
  api: ['games'],
  examples: ['games/rock-paper-scissors'],
  next: [
    'Run `fictitiousPlay(rockPaperScissors())`: do its average strategies reach a third each?',
    'Find all equilibria of `prisonersDilemma()` with `supportEnumeration`.',
    'Make winning pay 2 and losing cost 1, and see the cycles spiral in.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const game = rockPaperScissors()
  // The first player's payoffs as a 3 by 3 matrix.
  const payoff = reshape(game.payoffs[0] ?? [], [3, 3])
  const t = linspace(0, 30, 400)
  const x0 = [0.6, 0.3, 0.1]
  const shares = replicatorDynamics(payoff, { x0, timepoints: toFlat(t) })
  // One curve per strategy: its share at each time.
  const names = game.actionNames[0] ?? []
  const curves = names.map((name, i) => ({ x: t, y: shares.map((s) => s[i] ?? 0), name }))
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'time' },
    y: { label: 'share of the population', limits: [0, 1] },
  })
}
// endregion
