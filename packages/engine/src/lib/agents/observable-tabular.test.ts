/**
 * The typed channels of the tabular agents: switching them on changes no action and no state, and what they report is
 * what the agent did.
 */

import { describe, expect, it } from 'vitest'
import { unchangedByChannels } from '../../testing/agent-channels-on-off.ts'
import { maxOf } from '../base/index.ts'
import { blackjack, cliffWalking, randomWalk, riverSwim } from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import { make, trainAgent } from '../rl/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import {
  doubleQLearning,
  dynaQ,
  expectedSarsa,
  monteCarloControl,
  nStepSarsa,
  nStepTd,
  prioritizedSweeping,
  qLearning,
  sarsa,
  sarsaLambda,
  td0,
  tdLambda,
} from './tabular.ts'

const cliff = () => make(cliffWalking, { maxEpisodeSteps: 40 })
const river = () => riverSwim.create()
const walk = () => randomWalk.create({ n: 5 })
const cards = () => blackjack.create()
const opts = { epsilon: 0.3, alpha: 0.4, gamma: 0.9 }
const at = <T>(list: readonly T[], i: number): T => {
  const value = list.at(i)
  if (value === undefined) throw new Error(`no value at ${i}`)
  return value
}

describe('the tabular agents with their channels on', () => {
  it('compute what they compute without them', () => {
    unchangedByChannels(cliff, (e) => qLearning(e, opts))
    unchangedByChannels(cliff, (e) => sarsa(e, opts))
    unchangedByChannels(cliff, (e) => expectedSarsa(e, opts))
    unchangedByChannels(cliff, (e) => nStepSarsa(e, { ...opts, n: 3 }))
    unchangedByChannels(cards, (e) => monteCarloControl(e))
    unchangedByChannels(cards, (e) => monteCarloControl(e, { exploringStarts: true }))
    unchangedByChannels(cliff, (e) => sarsaLambda(e, opts))
    unchangedByChannels(cliff, (e) => doubleQLearning(e, opts))
    unchangedByChannels(cliff, (e) => dynaQ(e, { ...opts, planningSteps: 5 }))
    unchangedByChannels(cliff, (e) => prioritizedSweeping(e, opts))
    unchangedByChannels(walk, (e) => td0(e))
    unchangedByChannels(walk, (e) => tdLambda(e, { trace: 'dutch' }))
    unchangedByChannels(walk, (e) => nStepTd(e, { n: 3 }))
  })

  it('report the values the next action was chosen from, and the action among them', () => {
    const env = river()
    const agent = qLearning(env, { ...opts, legalActions: (s) => (s % 2 === 1 ? [1] : [0, 1]) })
    const on = agent.withObservables({ learn: 'all', act: 'all' })
    const trained = trainAgent(env, on, { maxSteps: 80, seed: 2 })
    const table = trained.observed['learn/q-values'].values.map((q) => toArray(q) as number[][])
    const states = toFlat(trained.observed['act/state'].values)
    const values = trained.observed['act/values'].values.map(toFlat)
    expect(values.slice(1)).toEqual(table.slice(0, -1).map((q, i) => q[states[i + 1] ?? 0]))
    expect(at(table, -1).flat()).toEqual(Array.from(trained.agent.Q))
    expect(toFlat(at(trained.observed['learn/visits'].values, -1))).toEqual(Array.from(trained.agent.visits))
    expect(toFlat(trained.observed['learn/td-error'].values).at(-1)).toBe(trained.agent.tdError)
    for (let i = 0; i < 40; i++) {
      const k = foldIn(key(9), i)
      const observation = i % 6
      const asked = on.query(trained.agent, observation, k)
      const probabilities = toFlat(asked.observed['act/probabilities'])
      expect(probabilities.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
      expect(probabilities[asked.action]).toBeGreaterThan(0)
      if (observation % 2 === 1) expect(probabilities[0]).toBe(0)
      if (asked.observed['act/explored'] === 0) {
        const q = toFlat(asked.observed['act/values'])
        expect(q[asked.action]).toBe(maxOf(observation % 2 === 1 ? q.slice(1) : q))
      }
    }
  })

  it('say they explored exactly when the action was drawn at random', () => {
    const always = qLearning(river(), { epsilon: 1 }).withObservables({ act: 'all' })
    const never = qLearning(river(), { epsilon: 0 }).withObservables({ act: 'all' })
    const state = never.init(key(0))
    for (let i = 0; i < 10; i++) {
      expect(always.query(state, 2, foldIn(key(1), i)).observed['act/explored']).toBe(1)
      const asked = never.query(state, 2, foldIn(key(1), i))
      expect(asked.observed['act/explored']).toBe(0)
      // Untried actions tie, and ties are broken at random.
      expect(toFlat(asked.observed['act/probabilities'])).toEqual([0.5, 0.5])
    }
  })

  it('draws from every action on the first step of an exploring start', () => {
    const env = cards()
    const agent = monteCarloControl(env, { exploringStarts: true }).withObservables({ act: 'all' })
    const fresh = agent.init(key(0))
    const first = agent.query(fresh, env.reset(key(1)).observation, key(2))
    expect(first.observed['act/explored']).toBe(1)
    expect(toFlat(first.observed['act/probabilities'])).toEqual([0.5, 0.5])
  })

  it('report the tables and models of the agents that keep more than one table', () => {
    const run = { maxSteps: 90, seed: 4 }
    const on = { learn: 'all' } as const
    const traced = trainAgent(cliff(), sarsaLambda(cliff(), opts).withObservables(on), run)
    expect(toFlat(at(traced.observed['learn/traces'].values, -1))).toEqual(Array.from(traced.agent.z))
    const double = trainAgent(cliff(), doubleQLearning(cliff(), opts).withObservables(on), run)
    expect(toFlat(at(double.observed['learn/q-a'].values, -1))).toEqual(Array.from(double.agent.QA))
    expect(toFlat(at(double.observed['learn/q-b'].values, -1))).toEqual(Array.from(double.agent.QB))
    const swept = trainAgent(cliff(), prioritizedSweeping(cliff(), opts).withObservables(on), run)
    expect(toFlat(swept.observed['learn/model-size'].values).at(-1)).toBe(swept.agent.model.observed.length)
    expect(toFlat(swept.observed['learn/queue-size'].values).at(-1)).toBe(
      swept.agent.queued.filter((p) => p > 0).length,
    )
  })

  it('report the value of the state a prediction agent acts in', () => {
    const env = walk()
    const agent = tdLambda(env, { alpha: 0.3 }).withObservables({ learn: 'all', act: 'all' })
    const trained = trainAgent(env, agent, { maxSteps: 80, seed: 3 })
    const table = trained.observed['learn/values'].values.map(toFlat)
    const states = toFlat(trained.observed['act/state'].values)
    const value = toFlat(trained.observed['act/value'].values)
    expect(value.slice(1)).toEqual(table.slice(0, -1).map((v, i) => v[states[i + 1] ?? 0]))
    expect(at(table, -1)).toEqual(Array.from(trained.agent.V))
    expect(toFlat(at(trained.observed['learn/traces'].values, -1))).toEqual(Array.from(trained.agent.lastTraces ?? []))
  })
})
