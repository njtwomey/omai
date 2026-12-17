/**
 * The typed channels of the tabular, linear, hierarchical and off-policy Monte Carlo agents: switching them on changes
 * no action and no state, and what they report is what the agent did.
 */

import { describe, expect, it } from 'vitest'
import { maxOf } from '../base/index.ts'
import { blackjack, cliffWalking, randomWalk, riverSwim } from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import { type Env, make, type ObservableAgent, trainAgent } from '../rl/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { policies, recorder } from '../trace/index.ts'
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

/**
 * Trains with every channel on and with every channel off, and holds the two to the same actions, state and tape; and
 * the channels to one value per step.
 */
function unchanged<G, S, O, A, L, Q>(
  env: () => Env<S, O, A>,
  agentOf: (env: Env<S, O, A>) => ObservableAgent<G, O, A, L, Q>,
  steps = 120,
): void {
  const run = (on: boolean) => {
    const actions: A[] = []
    const inner = env()
    const spy: Env<S, O, A> = {
      ...inner,
      step: (s, a, k) => {
        actions.push(a)
        return inner.step(s, a, k)
      },
    }
    const plain = agentOf(spy)
    const agent = on ? plain.withObservables({ learn: 'all', act: 'all' }) : plain
    const tape = recorder()
    const trained = trainAgent(spy, agent, {
      maxSteps: steps,
      seed: 1,
      checkpoints: false,
      tracer: tape,
      policy: policies.debug,
    })
    return { actions, trained, tape, agent }
  }
  const off = run(false)
  const on = run(true)
  expect(on.actions).toEqual(off.actions)
  expect(on.trained.agent).toEqual(off.trained.agent)
  expect([on.trained.returns, on.trained.lengths]).toEqual([off.trained.returns, off.trained.lengths])
  const names = [...Object.keys(on.agent.channels.learn), ...Object.keys(on.agent.channels.act)]
  const written = (tape: typeof on.tape, name: string) =>
    tape.events.filter((e) => (e.type === 'metric' || e.type === 'tensor') && e.name === name).length
  expect(names.map((name) => written(on.tape, name))).toEqual(names.map(() => steps))
  expect(names.map((name) => written(off.tape, name))).toEqual(names.map(() => 0))
  const others = (tape: typeof on.tape) => tape.events.filter((e) => e.type === 'metric' && !names.includes(e.name))
  expect(others(on.tape)).toEqual(others(off.tape))
  // Asked about a decision, the agent gives the action `act` gives.
  const observation = on.trained.state.observation
  for (let i = 0; i < 8; i++) {
    const k = foldIn(key(5), i)
    expect(on.agent.query(on.trained.agent, observation, k).action).toBe(
      off.agent.act(off.trained.agent, observation, k),
    )
  }
}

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
    unchanged(cliff, (e) => qLearning(e, opts))
    unchanged(cliff, (e) => sarsa(e, opts))
    unchanged(cliff, (e) => expectedSarsa(e, opts))
    unchanged(cliff, (e) => nStepSarsa(e, { ...opts, n: 3 }))
    unchanged(cards, (e) => monteCarloControl(e))
    unchanged(cards, (e) => monteCarloControl(e, { exploringStarts: true }))
    unchanged(cliff, (e) => sarsaLambda(e, opts))
    unchanged(cliff, (e) => doubleQLearning(e, opts))
    unchanged(cliff, (e) => dynaQ(e, { ...opts, planningSteps: 5 }))
    unchanged(cliff, (e) => prioritizedSweeping(e, opts))
    unchanged(walk, (e) => td0(e))
    unchanged(walk, (e) => tdLambda(e, { trace: 'dutch' }))
    unchanged(walk, (e) => nStepTd(e, { n: 3 }))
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
