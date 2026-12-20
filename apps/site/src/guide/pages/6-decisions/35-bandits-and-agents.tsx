import { epsilonGreedyBandit, runBandit, thompsonBernoulli, ucb1 } from 'omai-engine/agents'
import { bernoulliBandit } from 'omai-engine/environments'
import { key } from 'omai-engine/random'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Bandits and agents',
  lede: 'The simplest decision problem: which of several arms to pull, learning as you go.',
  body: [
    'A bandit has arms with unknown rewards; each pull pays and tells you a little about that arm. The question is how to trade exploring arms you know little about against exploiting the best one so far. `omai-engine/agents` has the classical strategies (ε-greedy, UCB1, Thompson sampling, EXP3), contextual bandits (LinUCB), and the same agent interface as the reinforcement learners.',
    'Regret is the reward lost against always pulling the best arm. Below, three strategies play a five-armed Bernoulli bandit for 400 pulls; the arms pay 1 with probabilities 0.2 to 0.7.',
  ],
  reading: [
    "Thompson sampling has the lowest regret, and its curve flattens as it settles on the best arm. ε-greedy settles quickly too but keeps spending a tenth of its pulls at random, so its regret keeps growing in a straight line. UCB1 pulls every arm until its upper bound falls below the best arm's, which over only 400 pulls costs the most; its regret grows like the logarithm of the number of pulls only in the long run.",
  ],
  api: ['agents', 'environments'],
  examples: ['agents/bandit'],
  next: [
    'Bring two arms close (0.65 and 0.7) and see which strategy tells them apart.',
    'Average the regret over ten keys: one run can be lucky.',
    'Set ε to 0.01 and to 0.3 and compare.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const probs = [0.2, 0.35, 0.5, 0.6, 0.7]
  const bandit = bernoulliBandit.create({ probs, horizon: 400 })
  const players = {
    'ε-greedy (ε = 0.1)': epsilonGreedyBandit(bandit, { epsilon: 0.1 }),
    UCB1: ucb1(bandit),
    'Thompson sampling': thompsonBernoulli(bandit),
  }
  // Play 400 pulls with each and keep the regret after every pull.
  const curves = Object.entries(players).map(([name, player]) => {
    const played = runBandit(bandit, player, { pulls: 400, key: key(2) })
    return { y: played.regret, name }
  })
  return cartesian([lines(curves, { mode })], { mode, x: { label: 'pull' }, y: { label: 'regret' } })
}
// endregion
