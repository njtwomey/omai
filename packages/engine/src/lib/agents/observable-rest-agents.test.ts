/**
 * The typed channels of the cooperative and competitive multi-agent learners, goal-conditioned Q-learning, GAIL, the
 * in-context decision transformer and agents of offline learners. Switching them on changes nothing an agent computes
 * or draws, and what is reported agrees with what was done.
 */

import { describe, expect, it } from 'vitest'
import { unchangedByChannels } from '../../testing/agent-channels-on-off.ts'
import { cartPole, cooperativeNavigation, matrixGame, pendulum, reachGoal } from '../environments/index.ts'
import { key, uniform } from '../random/index.ts'
import { jointEnv, make, parallelTimeLimit, policyAgent, trainAgent } from '../rl/index.ts'
import { matmul, sum, toFlat } from '../tensor/index.ts'
import { actionTileFeatures, tileCoder } from './approximation.ts'
import { maddpg, qmix, vdn } from './cooperative.ts'
import { decisionTransformerAgent, decisionTransformerLearner } from './decision-transformer.ts'
import { goalConditionedQ } from './goal-conditioned.ts'
import { gail } from './imitation.ts'
import { independentLearners, minimaxQ } from './multi-agent.ts'
import { behaviourCloningLearner, collectDataset, offlineAgent, trainOffline } from './offline.ts'
import { iqlLearner, td3bcLearner } from './offline-actor-critic.ts'
import { bcqLearner, cqlLearner } from './offline-q-learning.ts'

const cart = () => make(cartPole, {}, { maxEpisodeSteps: 12 })
const swing = () => make(pendulum, {}, { maxEpisodeSteps: 8 })
const off = { hidden: [8], batchSize: 8, learningStarts: 16, explorationSteps: 40 }

describe('the cooperative agents with their channels on', () => {
  const navigation = cooperativeNavigation.create({ agents: 2, maxCycles: 6 })
  const team = () => jointEnv(navigation)

  it('vdn and qmix: nothing changes, and the team value is their sum or their mix', () => {
    for (const create of [vdn, qmix]) {
      const agent = create(navigation, { ...off, embed: 4, targetUpdateInterval: 10 })
      unchangedByChannels(team, () => agent, 40)
      const watched = agent.withObservables({ learn: 'all', act: 'all' })
      const run = trainAgent(team(), watched, { maxSteps: 40, seed: 1 })
      expect(run.agent.updates).toBeGreaterThan(0)
      expect(toFlat(run.observed['learn/loss'].values).at(-1)).toBe(run.agent.loss)
      expect(toFlat(run.observed['learn/updates'].values).at(-1)).toBe(run.agent.updates)
      const asked = watched.query(run.agent, team().reset(key(2)).observation, key(3))
      const values = asked.observed['act/values']
      expect(values.shape).toEqual([2, 5])
      const taken = navigation.possibleAgents.map((a, i) => toFlat(values)[i * 5 + (asked.action[a] ?? 0)] ?? 0)
      if (create === vdn) expect(asked.observed['act/joint-value']).toBeCloseTo((taken[0] ?? 0) + (taken[1] ?? 0), 10)
      else expect(Number.isFinite(asked.observed['act/joint-value'])).toBe(true)
    }
  })

  it('maddpg: the action is the mean and the noise, clipped', () => {
    const continuous = cooperativeNavigation.create({ agents: 2, continuous: true, maxCycles: 6 })
    const env = () => jointEnv(continuous)
    const agent = maddpg(continuous, { hidden: [8], batchSize: 8, learningStarts: 12 })
    unchangedByChannels(env, () => agent, 24)
    const watched = agent.withObservables({ learn: 'all', act: 'all' })
    const run = trainAgent(env(), watched, { maxSteps: 24, seed: 1 })
    expect(toFlat(run.observed['learn/critic-loss'].values).at(-1)).toBe(run.agent.criticLoss)
    const observation = env().reset(key(2)).observation
    const asked = watched.query(run.agent, observation, key(3))
    const { 'act/mean': mean, 'act/noise': noise } = asked.observed
    const space = continuous.actionSpaces['agent_0']
    if (space?.kind !== 'box') throw new Error('a box action space was expected')
    const at = (b: number | readonly number[], i: number): number => (typeof b === 'number' ? b : (b[i] ?? 0))
    const taken = continuous.possibleAgents.flatMap((a) => [...(asked.action[a] ?? [])])
    const size = taken.length / 2
    const rebuilt = toFlat(mean).map((v, j) => {
      const low = at(space.low, j % size)
      const high = at(space.high, j % size)
      return Math.min(high, Math.max(low, v + (toFlat(noise)[j] ?? 0) * ((high - low) / 2)))
    })
    for (const [j, v] of taken.entries()) expect(v).toBeCloseTo(rebuilt[j] ?? Number.NaN, 12)
    expect(asked.observed['act/values'].shape).toEqual([2])
  })
})

describe('the game agents with their families of channels on', () => {
  const pennies = matrixGame.create({ game: 'matchingPennies' })
  const env = () => jointEnv(parallelTimeLimit(pennies, 15))

  it('minimaxQ: a path per agent, and the tables as reported', () => {
    const agent = minimaxQ(pennies)
    unchangedByChannels(env, () => agent, 40)
    const run = trainAgent(env(), agent.withObservables({ learn: 'all', act: 'all' }), { maxSteps: 40, seed: 1 })
    const strategies = run.observed['learn/strategy/*'].values
    const last = strategies.at(-1)
    expect(Object.keys(last ?? {})).toEqual(['player_0', 'player_1'])
    const tables = run.agent.tables['player_0']
    // The strategy last reported is the one now in the table, for the state the step left.
    expect(Object.values(tables?.pi ?? {})).toContainEqual(toFlat(last?.['player_0'] ?? sum([])))
    expect(run.observed['learn/q/*'].values.at(-1)?.['player_1']?.shape).toEqual([2, 2])
    expect(run.observed['learn/alpha/*'].values.at(-1)?.['player_1']).toBe(run.agent.tables['player_1']?.alpha)
    expect(run.observed['act/value/*'].values).toHaveLength(40)
  })

  it('independentLearners: a path per tabular learner; a learner of your own has none', () => {
    const agent = independentLearners(pennies)
    unchangedByChannels(env, () => agent, 40)
    const run = trainAgent(env(), agent.withObservables({ learn: 'all', act: 'all' }), { maxSteps: 40, seed: 1 })
    const values = run.observed['act/values/*'].values
    expect(values).toHaveLength(40)
    expect(values[0]?.['player_1']?.shape).toEqual([2])
    expect(Object.keys(run.observed['learn/td-error/*'].values.at(-1) ?? {})).toEqual(['player_0', 'player_1'])
    const own = independentLearners(pennies, { learner: () => policyAgent(() => 0) })
    expect('withObservables' in own).toBe(false)
    expect(own.act(own.init(key(0)), { player_0: 0, player_1: 0 }, key(1))).toEqual({ player_0: 0, player_1: 0 })
  })
})

describe('goal-conditioned Q-learning with its channels on', () => {
  const coder = tileCoder({ low: [-1, -1], high: [1, 1], tilings: 2, tiles: 6 })
  const relative = (o: readonly number[]): number[] => [(o[2] ?? 0) - (o[0] ?? 0), (o[3] ?? 0) - (o[1] ?? 0)]
  const features = actionTileFeatures(coder, 4, relative)
  const env = () => make(reachGoal, { horizon: 5 })

  it('changes nothing, and reports the policy it acts by', () => {
    const agent = goalConditionedQ(env(), { features, alpha: 0.1, her: { k: 2 } })
    unchangedByChannels(env, () => agent, 30)
    const run = trainAgent(env(), agent.withObservables({ learn: 'all', act: 'all' }), { maxSteps: 30, seed: 1 })
    expect(toFlat(run.observed['learn/relabelled'].values).at(-1)).toBe(run.agent.relabelled)
    expect(run.agent.relabelled).toBeGreaterThan(0)
    for (const p of run.observed['act/probabilities'].values) expect(toFlat(sum(p))[0]).toBeCloseTo(1, 12)
  })
})

describe('GAIL with its channels on', () => {
  const demonstrations = collectDataset(cart(), () => 1, { episodes: 3 })

  it('changes nothing, and has PPO’s channels and the discriminator’s at every step', () => {
    const agent = gail<number>(cart(), demonstrations, { hidden: [8], nSteps: 16, batchSize: 8, nEpochs: 2 })
    unchangedByChannels(cart, () => agent, 40)
    const watched = agent.withObservables({ learn: 'all', act: 'all' })
    const run = trainAgent(cart(), watched, { maxSteps: 40, seed: 1 })
    expect(run.agent.policy.updates).toBeGreaterThan(0)
    const losses = toFlat(run.observed['learn/discriminator-loss'].values)
    expect(losses[0]).toBe(0)
    expect(losses.at(-1)).toBe(run.agent.stats['discriminatorLoss'])
    expect(toFlat(run.observed['learn/policy-loss'].values).at(-1)).toBe(run.agent.stats['policyLoss'])
    expect(run.observed['act/value'].values.shape).toEqual([40])
  })
})

describe('agents of offline learners', () => {
  const discrete = collectDataset(cart(), (_o, k) => ((uniform(k, []).data[0] ?? 0) < 0.5 ? 0 : 1), { episodes: 6 })
  const box = collectDataset(swing(), () => [0.5], { episodes: 3 })
  const small = { hidden: [8] }
  const train = { steps: 5, batchSize: 8 }

  it('change nothing, and report what lies behind the action of each learner', () => {
    const bc = behaviourCloningLearner<readonly number[], number>(cart(), small)
    const cql = cqlLearner<readonly number[]>(cart(), small)
    const bcq = bcqLearner<readonly number[]>(cart(), small)
    const iql = iqlLearner<readonly number[], number>(cart(), small)
    const cloned = trainOffline(bc, discrete, train).agent
    expect(Object.keys(cloned.channels.learn)).toEqual([])
    unchangedByChannels(cart, () => cloned, 15)
    unchangedByChannels(cart, () => trainOffline(cql, discrete, train).agent, 15)
    unchangedByChannels(cart, () => trainOffline(bcq, discrete, train).agent, 15)
    unchangedByChannels(cart, () => trainOffline(iql, discrete, train).agent, 15)
    const observation = [0.01, 0, 0.02, 0]
    const values = trainOffline(cql, discrete, train)
    const asked = values.agent.withObservables({ act: 'all' }).query(values.state, observation, key(1))
    const q = toFlat(asked.observed['act/values'])
    expect(q[asked.action]).toBe(Math.max(...q))
    const constrained = trainOffline(bcq, discrete, train)
    const behind = constrained.agent.withObservables({ act: 'all' }).query(constrained.state, observation, key(1))
    expect(toFlat(behind.observed['act/allowed'])[behind.action]).toBe(1)
    expect(toFlat(sum(behind.observed['act/probabilities']))[0]).toBeCloseTo(1, 12)
    expect(toFlat(matmul(behind.observed['act/probabilities'], behind.observed['act/probabilities']))).toHaveLength(1)
  })

  it('report a mean and, for a Gaussian policy, a standard deviation over box actions', () => {
    const gaussian = behaviourCloningLearner<readonly number[], readonly number[]>(pendulum.create(), {
      ...small,
      loss: 'gaussian',
    })
    const td3 = td3bcLearner<readonly number[]>(pendulum.create(), small)
    const a = trainOffline(gaussian, box, train)
    const b = trainOffline(td3, box, train)
    const observation = [1, 0, 0]
    const first = a.agent.withObservables({ act: 'all' }).query(a.state, observation, key(1))
    expect(first.observed['act/probabilities'].shape).toEqual([0])
    expect(first.observed['act/mean'].shape).toEqual([1])
    expect(first.observed['act/std'].shape).toEqual([1])
    const second = b.agent.withObservables({ act: 'all' }).query(b.state, observation, key(1))
    expect(toFlat(second.observed['act/mean'])).toEqual([...second.action])
    expect(Number.isFinite(second.observed['act/value'])).toBe(true)
  })

  it('the decision transformer in context and as an offline policy', () => {
    const options = { context: 3, embedding: 8 }
    const learner = decisionTransformerLearner<readonly number[], number>(cart(), options)
    const trained = trainOffline(learner, discrete, train).state
    unchangedByChannels(cart, () => offlineAgent(learner, trained), 15)
    const agent = decisionTransformerAgent<readonly number[], number>(cart(), trained, { ...options, sample: true })
    unchangedByChannels(cart, () => agent, 30)
    const run = trainAgent(cart(), agent.withObservables({ learn: 'all', act: 'all' }), { maxSteps: 30, seed: 1 })
    expect(toFlat(run.observed['act/context-length'].values).slice(0, 4)).toEqual([0, 1, 2, 2])
    expect(toFlat(run.observed['learn/return-to-go'].values).at(-1)).toBe(run.agent.returnToGo)
    expect(run.observed['act/outputs'].values[0]?.shape).toEqual([2])
  })
})
