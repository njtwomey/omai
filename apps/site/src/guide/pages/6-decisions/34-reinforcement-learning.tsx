import { qLearning, sarsa } from 'omai-engine/agents'
import { cliffWalking } from 'omai-engine/environments'
import { make, trainAgent } from 'omai-engine/rl'
import { movingAverage } from 'omai-engine/signal'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Reinforcement learning',
  lede: 'Learning to act from rewards, by trial and error.',
  body: [
    'An agent acts, the environment answers with a reward and a new state, and the agent learns which actions pay over time. `omai-engine/agents` has the learners: tabular methods (Q-learning, SARSA, expected SARSA, Dyna), policy gradients (REINFORCE, actor-critic, PPO), value methods with networks (DQN and its variants), and planners. `omai-engine/rl` runs them: `trainAgent` plays episodes and records returns, and MDP solvers give the exact answer when the model is known.',
    'Below, Q-learning and SARSA each learn the cliff walk for 300 episodes: walk from one end of a cliff edge to the other, -1 per step and -100 for a fall. Both explore with ε = 0.1.',
  ],
  reading: [
    'SARSA learns the safe path away from the edge and gets the better return while it explores. Q-learning learns the optimal path along the edge, but its exploratory steps sometimes fall off, so its returns during training are lower. Each curve is a moving average over 20 episodes.',
  ],
  api: ['agents', 'rl'],
  examples: ['rl/qlearning'],
  next: [
    'Set ε to 0 after training and compare the two greedy paths.',
    'Add `expectedSarsa` to the comparison.',
    'Train on `makeFrozenLake()`, where moves slip.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const settings = { alpha: 0.5, gamma: 1, epsilon: 0.1 }
  const learners = {
    'Q-learning': qLearning(cliffWalking.create(), settings),
    SARSA: sarsa(cliffWalking.create(), settings),
  }
  // Train each for 300 episodes and smooth its returns.
  const curves = Object.entries(learners).map(([name, agent]) => {
    const trained = trainAgent(make(cliffWalking), agent, { episodes: 300, seed: 0 })
    return { y: movingAverage(trained.returns, 20), name }
  })
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'episode' },
    y: { label: 'return (moving average of 20)', limits: [-120, 0] },
  })
}
// endregion
