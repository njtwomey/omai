import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { bernoulliBandit, cartPole, gaussianBandit, kuhnPoker, nim, pendulum } from '../environments/index.ts'
import * as rl from '../rl/index.ts'
import { take, tensor } from '../tensor/index.ts'
import { tabularAdversarialImitationChannels } from './adversarial-imitation.ts'
import { banditChannels } from './bandits.ts'
import {
  lucbChannels,
  medianEliminationChannels,
  successiveEliminationChannels,
  trackAndStopChannels,
} from './best-arm.ts'
import { gittinsChannels } from './gittins.ts'
import { grpoChannels } from './group-relative.ts'
import { daggerChannels, maxEntIrlChannels } from './imitation.ts'
import * as agents from './index.ts'
import { fictitiousSelfPlayChannels, selfPlayChannels } from './multi-agent.ts'
import { offlineChannels } from './offline.ts'
import { tabularIqlChannels } from './offline-tabular.ts'
import { alphaZeroChannels } from './planning.ts'

const { make, tabularMdp } = rl
const { ucb1 } = agents
const transitions: readonly (readonly (readonly number[])[])[] = [
  [
    [0.5, 0.5, 0],
    [0, 1, 0],
  ],
  [
    [1, 0, 0],
    [0, 0, 1],
  ],
  [
    [0, 0, 1],
    [0, 0, 1],
  ],
]
const shared = { transitions, terminalStates: [2], initial: [1, 0, 0], gamma: 0.9 }
const mdp = tabularMdp({
  ...shared,
  rewards: [
    [0, 0],
    [0, 1],
    [0, 0],
  ],
})
const demonstrations = [
  [0, 1, 2],
  [0, 0, 1, 2],
]
const expert = [0, 1, 0]
const logged = (reward: number) => [
  { observation: 0, action: 0, reward: 0, nextObservation: 1, terminated: false, truncated: false },
  { observation: 1, action: 1, reward, nextObservation: 2, terminated: true, truncated: false },
]
const iql = { nStates: 3, nActions: 2, gamma: 0.9, tau: 0.7, beta: 1 }
const coin = () => bernoulliBandit.create({ probs: [0.1, 0.9] })
const bells = () => gaussianBandit.create({ means: [1, 0] })
const cart = () => make(cartPole)
const piles = () => nim.create({ heaps: [2, 2] })
const poker = () => kuhnPoker.create()
const data = (first: number) => [
  {
    observation: [first, 0, 0, 0],
    action: 0,
    reward: 1,
    nextObservation: [0, 0.1, 0, 0],
    terminated: false,
    truncated: false,
  },
  {
    observation: [0, 0.1, 0, 0],
    action: 1,
    reward: 1,
    nextObservation: [0, 0, 0.1, 0],
    terminated: true,
    truncated: false,
  },
]
const swings = (first: number) => [
  {
    observation: [first, 0, 0],
    action: [0.5],
    reward: -1,
    nextObservation: [0.9, 0.1, 0],
    terminated: false,
    truncated: false,
  },
  {
    observation: [0.9, 0.1, 0],
    action: [-0.5],
    reward: -1,
    nextObservation: [0.8, 0.2, 0],
    terminated: false,
    truncated: true,
  },
]
const run = { steps: 3, batchSize: 4 }
const small = { hidden: [4] }
const offline = <G, O, A>(learner: agents.OfflineLearner<G, O, A>, rows: agents.TransitionDataset<O, A>) =>
  agents.offlineAlgorithm(learner, rows, run)
const moves = { hidden: [4], simulations: 4, gamesPerIteration: 2, trainSteps: 2, batchSize: 4 }
const fsp = { hidden: [4], averageHidden: [4], eta: 0.5, batchSize: 4, averageBatchSize: 4 }
const dagger = { hidden: [4], episodesPerIteration: 1, epochs: 2, batchSize: 8, maxEpisodeSteps: 15 }
const balance = (o: readonly number[]): number => ((o[2] ?? 0) > 0 ? 1 : 0)
const worth = (values: readonly number[]): agents.GrpoTask => {
  const table = tensor([...values])
  return { responses: 3, reward: (responses) => take(table, responses) }
}
const selfLearner = () => {
  const env = piles()
  return agents.dqn(
    {
      observationSpace: env.observationSpaces['player_0'] as never,
      actionSpace: env.actionSpaces['player_0'] as never,
    },
    small,
  )
}

describeAlgorithmChannels([
  algorithmRow(
    () => agents.tabularAdversarialImitation(mdp, expert, { rounds: 10 }),
    tabularAdversarialImitationChannels,
    30,
  ),
  algorithmRow(() => agents.banditAlgorithm(coin(), ucb1(coin()), { pulls: 20 }), banditChannels, 30),
  algorithmRow(() => agents.successiveEliminationAlgorithm(coin(), { sigma: 0.25 }), successiveEliminationChannels, 60),
  algorithmRow(() => agents.medianEliminationAlgorithm(coin(), { epsilon: 4 }), medianEliminationChannels, 60),
  algorithmRow(() => agents.lucbAlgorithm(coin(), { sigma: 0.25, epsilon: 0.5 }), lucbChannels, 60),
  algorithmRow(() => agents.trackAndStopAlgorithm(bells()), trackAndStopChannels, 60, [
    () => agents.trackAndStopAlgorithm(gaussianBandit.create({ means: [4, 0] }), { delta: 0.5 }),
  ]),
  algorithmRow(() => agents.grpoAlgorithm(worth([0, 1, 0]), { steps: 5 }), grpoChannels, 30),
  algorithmRow(() => agents.daggerAlgorithm(cart(), balance, dagger), daggerChannels, 2),
  algorithmRow(() => agents.maxEntIrlAlgorithm(mdp, demonstrations), maxEntIrlChannels, 30),
  algorithmRow(() => agents.selfPlayAlgorithm(piles(), selfLearner(), { stepsPerGeneration: 30 }), selfPlayChannels, 2),
  algorithmRow(() => agents.fictitiousSelfPlayAlgorithm(poker(), fsp), fictitiousSelfPlayChannels, 8),
  algorithmRow(() => agents.tabularIqlAlgorithm(logged(1), iql), tabularIqlChannels, 30),
  algorithmRow(() => offline(agents.behaviourCloningLearner(cart(), small), data(0)), offlineChannels, 30, [
    () => offline(agents.cqlLearner(cart(), small), data(0)),
    () => offline(agents.iqlLearner(cart(), small), data(0)),
    () => offline(agents.td3bcLearner(pendulum.create(), small), swings(1)),
  ]),
  algorithmRow(() => agents.alphaZeroAlgorithm(piles(), moves), alphaZeroChannels, 2),
  algorithmRow(() => agents.gittinsAlgorithm([1, 2], [1, 3], { horizon: 30 }), gittinsChannels, 8),
])
