/**
 * The table of the observability test of agents: one row per indexed algorithm and estimator, one per offline learner
 * under the offline runner, and one for each function that runs one of them in a single call. The environments are two
 * armed bandits, a three state MDP, a few logged transitions, cart-pole, nim and Kuhn poker, with networks of four units.
 * Not part of the public API: `lib/agents/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as agents from '../lib/agents/index.ts'
import {
  bernoulliBandit,
  cartPole,
  doubleIntegratorModel,
  gaussianBandit,
  kuhnPoker,
  nim,
  pendulum,
} from '../lib/environments/index.ts'
import { key, normal } from '../lib/random/index.ts'
import * as rl from '../lib/rl/index.ts'
import { take, tensor } from '../lib/tensor/index.ts'
import {
  estimatorCase,
  failureFixture,
  methodCase,
  type ObservableCase,
  onlineCase,
  pathCase,
  solverCase,
  trainerCase,
} from '../lib/trace/index.ts'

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
const huge = tabularMdp({
  ...shared,
  rewards: [
    [1e308, 1e308],
    [1e308, 1e308],
    [0, 0],
  ],
})
// The states in which the expert acted: the terminal state 2 is no part of them.
// One request with a preferred and another reply, and one with three, told apart by two properties.
const preferences = {
  x: [0, 1, 2],
  features: [
    [
      [1, 0],
      [0, 1],
      [0, 0],
    ],
    [
      [0, 1],
      [1, 1],
      [1, 0],
    ],
  ],
  reference: [
    [0, 0, 0],
    [0, 0, 0],
  ],
  reward: [
    [1, 0, 0.5],
    [0, 0.5, 1],
  ],
  winners: [0, 2, 5],
  losers: [1, 1, 3],
}
const demonstrations = [
  [0, 1],
  [0, 0, 1],
  [0, 1, 0, 1],
]
const expert = [0, 1, 0]

const logged = (reward: number) => [
  { observation: 0, action: 0, reward: 0, nextObservation: 1, terminated: false, truncated: false },
  { observation: 1, action: 1, reward, nextObservation: 2, terminated: true, truncated: false },
]
const iql = { nStates: 3, nActions: 2, gamma: 0.9, tau: 0.7, beta: 1 }
const endless = [{ observation: 0, action: 0, reward: 1e308, nextObservation: 0, terminated: false, truncated: false }]

// The same bandit or environment with a reward that is not a number.
function unrewarded<S, O, A>(env: rl.Env<S, O, A>): rl.Env<S, O, A> {
  return { ...env, step: (s, a, k) => ({ ...env.step(s, a, k), reward: Number.NaN }) }
}
function unpaid<S, O, A>(env: rl.AecEnv<S, O, A>): rl.AecEnv<S, O, A> {
  return {
    ...env,
    step: (s, a, k) => {
      const r = env.step(s, a, k)
      return { ...r, rewards: Object.fromEntries(Object.keys(r.rewards).map((p) => [p, Number.NaN])) }
    },
  }
}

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
// Three responses, each worth its entry of a table.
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

const fixedRounds = 'it runs the rounds it is given: it has no test of stationarity'

// Every agent of the tables through the agent base, on an environment it fits, with networks of four units, rollouts
// of eight steps and episodes of at most ten: the conformance of the agents' sessions (what they declare, write, and
// how they seek and fork). The planners that solve a model run on the cliff, where nothing is random.
const fits = (name: string): string => {
  const needs = agents.agentTable.properties({ agent: name })
  if (needs.model) return 'cliffWalking'
  if (needs.discreteObservations || needs.family === 'planner') return 'frozenLake'
  return needs.actions === 'continuous' ? 'pendulum' : 'cartPole'
}
const tableCases: readonly ObservableCase[] = agents.agentTable.names.map((name) => {
  const needs = agents.agentTable.properties({ agent: name })
  const deep = needs.family !== 'tabular' && needs.family !== 'planner'
  const knobs = deep ? { width: 4, depth: 1 } : {}
  const rollout = ['a2c', 'trpo', 'ppo'].includes(name) ? { nSteps: 8 } : {}
  const search = name === 'mcts' ? { simulations: 4 } : {}
  const agent = { agent: name, ...knobs, ...rollout, ...search }
  return methodCase(
    'online',
    `agentMethod:${name}`,
    () => agents.agentMethod({ environment: fits(name), agent, steps: 30, maxEpisodeSteps: 10 }).method(),
    // The environment draws at every step (a slip, a start, an initial angle), whatever the agent does; on the cliff
    // nothing draws.
    needs.model ? {} : { randomSteps: true },
  )
})

export const cases: readonly ObservableCase[] = [
  ...tableCases,
  onlineCase('banditAlgorithm', () => agents.banditAlgorithm(coin(), ucb1(coin()), { pulls: 20 }), {
    randomSteps: true,
    failure: failureFixture(() => agents.banditAlgorithm(unrewarded(coin()), ucb1(coin()), { pulls: 20 })),
  }),
  onlineCase('successiveEliminationAlgorithm', () => agents.successiveEliminationAlgorithm(coin(), { sigma: 0.25 }), {
    randomSteps: true,
    steps: 200,
    failure: failureFixture(() => agents.successiveEliminationAlgorithm(unrewarded(coin()))),
  }),
  onlineCase('medianEliminationAlgorithm', () => agents.medianEliminationAlgorithm(coin(), { epsilon: 4 }), {
    randomSteps: true,
    steps: 200,
    failure: failureFixture(() => agents.medianEliminationAlgorithm(unrewarded(coin()))),
  }),
  onlineCase('lucbAlgorithm', () => agents.lucbAlgorithm(coin(), { sigma: 0.25, epsilon: 0.5 }), {
    startOnly: true,
    steps: 200,
    failure: failureFixture(() => agents.lucbAlgorithm(unrewarded(coin()))),
  }),
  onlineCase('trackAndStopAlgorithm', () => agents.trackAndStopAlgorithm(bells()), {
    randomSteps: true,
    steps: 200,
    failure: failureFixture(() => agents.trackAndStopAlgorithm(unrewarded(bells()))),
  }),
  solverCase('tabularAdversarialImitation', () => agents.tabularAdversarialImitation(mdp, expert, { rounds: 10 }), {
    skip: { 'R3.stop': fixedRounds },
    failure: failureFixture(() => agents.tabularAdversarialImitation(huge, expert, { rounds: 10 })),
  }),
  solverCase('maxEntIrlAlgorithm', () => agents.maxEntIrlAlgorithm(mdp, demonstrations), {
    skip: { 'R3.objective': 'the likelihood of the demonstrations, which it ascends, is never computed' },
    failure: failureFixture(() => agents.maxEntIrlAlgorithm(mdp, demonstrations, { features: [[1e308], [0], [0]] })),
  }),
  solverCase('tabularIqlAlgorithm', () => agents.tabularIqlAlgorithm(logged(1), iql), {
    skip: { 'R3.objective': 'a fixed-point iteration of an expectile backup has no objective' },
    // A state that pays a huge reward and leads back to itself: the second backup overflows.
    failure: failureFixture(() => agents.tabularIqlAlgorithm(endless, { ...iql, gamma: 1 })),
  }),
  trainerCase('grpoAlgorithm', () => agents.grpoAlgorithm(worth([0, 1, 0]), { steps: 5 }), {
    randomSteps: true,
    failure: failureFixture(() => agents.grpoAlgorithm(worth([0, Number.NaN, 0]), { steps: 5 })),
  }),
  trainerCase('daggerAlgorithm', () => agents.daggerAlgorithm(cart(), balance, dagger), {
    randomSteps: true,
    steps: 2,
    failure: failureFixture(() => agents.daggerAlgorithm(unrewarded(cart()), balance, dagger)),
  }),
  trainerCase('alphaZeroAlgorithm', () => agents.alphaZeroAlgorithm(piles(), moves), {
    randomSteps: true,
    steps: 2,
    failure: failureFixture(() => agents.alphaZeroAlgorithm(unpaid(piles()), moves)),
  }),
  trainerCase('fictitiousSelfPlayAlgorithm', () => agents.fictitiousSelfPlayAlgorithm(poker(), fsp), {
    randomSteps: true,
    steps: 8,
    failure: failureFixture(() => agents.fictitiousSelfPlayAlgorithm(unpaid(poker()), fsp)),
  }),
  onlineCase('selfPlayAlgorithm', () => agents.selfPlayAlgorithm(piles(), selfLearner(), { stepsPerGeneration: 30 }), {
    randomSteps: true,
    steps: 2,
    failure: failureFixture(() => agents.selfPlayAlgorithm(unpaid(piles()), selfLearner(), { stepsPerGeneration: 30 })),
  }),
  trainerCase('offlineAlgorithm', () => offline(agents.behaviourCloningLearner(cart(), small), data(0)), {
    randomSteps: true,
    failure: failureFixture(() => offline(agents.behaviourCloningLearner(cart(), small), data(Number.NaN))),
  }),
  trainerCase('offlineAlgorithm:cql', () => offline(agents.cqlLearner(cart(), small), data(0)), {
    randomSteps: true,
    failure: failureFixture(() => offline(agents.cqlLearner(cart(), small), data(Number.NaN))),
  }),
  trainerCase('offlineAlgorithm:bcq', () => offline(agents.bcqLearner(cart(), small), data(0)), { randomSteps: true }),
  trainerCase('offlineAlgorithm:iql', () => offline(agents.iqlLearner(cart(), small), data(0)), { randomSteps: true }),
  trainerCase('offlineAlgorithm:td3bc', () => offline(agents.td3bcLearner(pendulum.create(), small), swings(1)), {
    randomSteps: true,
  }),
  trainerCase(
    'offlineAlgorithm:decisionTransformer',
    () => offline(agents.decisionTransformerLearner(cart(), { context: 2, embedding: 4, heads: 1 }), data(0)),
    { randomSteps: true },
  ),

  pathCase('fitDynamicsEnsemble', (tracer, policy) => {
    const states = normal(key(0), [8, 2])
    const actions = normal(key(1), [8, 1])
    const base = doubleIntegratorModel()
    const nextStates = base.dynamics(states, actions)
    const options = { base, members: 2, hidden: [4], steps: 3, tracer, policy }
    return agents.fitDynamicsEnsemble({ states, actions, nextStates }, options)
  }),
  estimatorCase(
    'dynamicsEnsemble',
    () => agents.dynamicsEnsemble({ base: doubleIntegratorModel(), members: 2, hidden: [4], steps: 3 }),
    {
      x: [
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, -1],
        [1, 1, 0.5],
      ],
      y: [
        [0, 0.1],
        [1, 0],
        [0.1, 0.9],
        [1.1, 1.05],
      ],
    },
    {
      skip: { 'R3.stop': 'each member runs a fixed number of steps' },
    },
  ),
  estimatorCase('preferenceRewardModel', () => agents.preferenceRewardModel({ alpha: 0.01 }), {
    x: [[2], [1], [-1], [-2]],
    y: [1, 1, 0, 0],
  }),
  estimatorCase('preferencePolicy', () => agents.preferencePolicy({ steps: 6 }), preferences, { steps: 6 }),
  estimatorCase(
    'preferencePolicy:grpo',
    () => agents.preferencePolicy({ objective: { kind: 'grpo' }, steps: 6 }),
    preferences,
    { randomSteps: true, steps: 6 },
  ),
  pathCase('runBandit', (tracer, policy) => agents.runBandit(coin(), ucb1(coin()), { pulls: 5, tracer, policy })),
  pathCase('runBestArm', (tracer, policy) =>
    agents.runBestArm(coin(), agents.lucbAlgorithm(coin(), { sigma: 0.25, epsilon: 0.5 }), { tracer, policy }),
  ),
  pathCase('tabularIql', (tracer, policy) => agents.tabularIql(logged(1), { ...iql, tracer, policy })),
  pathCase('maxEntIrl', (tracer, policy) =>
    agents.maxEntIrl(mdp, demonstrations, { maxIterations: 5, tracer, policy }),
  ),
  pathCase('dagger', (tracer, policy) => agents.dagger(cart(), balance, { ...dagger, iterations: 1, tracer, policy })),
  pathCase('alphaZero', (tracer, policy) => agents.alphaZero(piles(), { ...moves, iterations: 1, tracer, policy })),
  pathCase('selfPlay', (tracer, policy) =>
    agents.selfPlay(piles(), selfLearner(), { stepsPerGeneration: 30, generations: 1, tracer, policy }),
  ),
  pathCase('fictitiousSelfPlay', (tracer, policy) =>
    agents.fictitiousSelfPlay(poker(), { ...fsp, episodes: 6, tracer, policy }),
  ),
  pathCase('trainOffline', (tracer, policy) =>
    agents.trainOffline(agents.behaviourCloningLearner(cart(), small), data(0), { ...run, tracer, policy }),
  ),
]

export const notCovered: Readonly<Record<string, string>> = {}
