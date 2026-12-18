/**
 * The two agents proven on the observable base: a bandit (`ucb1`) and a deep one (`dqn`). Switching channels on changes
 * nothing they compute, and what they report is what they did.
 */

import { describe, expect, it } from 'vitest'
import { argmaxOf } from '../base/index.ts'
import { bernoulliBandit, cartPole } from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import { make, trainAgent } from '../rl/index.ts'
import { sum, toFlat } from '../tensor/index.ts'
import { policies, recorder } from '../trace/index.ts'
import { runBandit, ucb1 } from './bandits.ts'
import { dqn } from './value-based.ts'

const coin = () => bernoulliBandit.create({ probs: [0.2, 0.5, 0.8] })
const cart = () => make(cartPole)
const small = { hidden: [8], learningStarts: 20, batchSize: 8, explorationSteps: 60 }

describe('ucb1 with its channels on', () => {
  const agent = ucb1(coin()).withObservables({ learn: 'all', act: 'all' })
  const pulls = 30
  const off = runBandit(coin(), ucb1(coin()), { pulls, seed: 3 })
  const on = runBandit(coin(), agent, { pulls, seed: 3 })

  it('pulls what it pulls without them', () => {
    expect([on.actions, on.rewards, on.regret, on.agent]).toEqual([off.actions, off.rewards, off.regret, off.agent])
    expect(off.observed).toEqual({})
  })

  it('pulled the arm of the largest bound it reports, at every step', () => {
    const bounds = on.observed['act/bounds'].values
    expect(bounds.map((b) => argmaxOf(toFlat(b)))).toEqual(on.actions)
    // Arms never pulled have no finite bound.
    expect(toFlat(bounds[0] ?? fail())).toEqual([Infinity, Infinity, Infinity])
  })

  it('reports the statistics each pull leaves, and the values the next one chose by', () => {
    const counts = on.observed['learn/counts'].values
    const means = on.observed['learn/means'].values
    expect(counts.map((c) => toFlat(c).reduce((a, b) => a + b, 0))).toEqual(on.actions.map((_, i) => i + 1))
    expect(toFlat(counts.at(-1) ?? fail())).toEqual(Array.from(on.agent.counts))
    expect(on.observed['act/values'].values.slice(1).map(toFlat)).toEqual(means.slice(0, -1).map(toFlat))
  })

  it('answers about the next pull without making it', () => {
    const before = Array.from(on.agent.counts)
    const asked = agent.query(on.agent, 0, key(1))
    expect(asked.action).toBe(agent.act(on.agent, 0, key(1)))
    expect(argmaxOf(toFlat(asked.observed['act/bounds']))).toBe(asked.action)
    expect(Array.from(on.agent.counts)).toEqual(before)
  })
})

describe('dqn with its channels on', () => {
  const agent = dqn(cart(), small).withObservables({ learn: 'all', act: 'all' })
  const steps = 60
  const off = trainAgent(cart(), dqn(cart(), small), { maxSteps: steps, seed: 1 })
  const on = trainAgent(cart(), agent, { maxSteps: steps, seed: 1 })

  it('trains as it does without them', () => {
    expect([on.returns, on.agent.params, on.agent.loss]).toEqual([off.returns, off.agent.params, off.agent.loss])
    expect(off.observed).toEqual({})
  })

  it('reports what each step learnt', () => {
    expect(toFlat(on.observed['learn/epsilon'].steps)).toEqual(Array.from({ length: steps }, (_, i) => i + 1))
    expect(toFlat(on.observed['learn/loss'].values).at(-1)).toBe(on.agent.loss)
    expect(toFlat(on.observed['learn/td-error'].values).at(-1)).toBe(on.agent.tdError)
    expect(toFlat(on.observed['learn/q-value'].values).at(-1)).toBe(on.agent.qValue)
  })

  it('takes the action of largest value where it says it did not explore', () => {
    const explored = toFlat(on.observed['act/explored'].values)
    expect(new Set(explored)).toEqual(new Set([0, 1]))
    for (const p of on.observed['act/probabilities'].values) expect(toFlat(sum(p))[0]).toBeCloseTo(1, 12)
    const obs = [0.01, 0, 0.02, 0]
    for (let i = 0; i < 12; i++) {
      const k = foldIn(key(7), i)
      const asked = agent.query(on.agent, obs, k)
      expect(asked.action).toBe(agent.act(on.agent, obs, k))
      if (asked.observed['act/explored'] === 0)
        expect(asked.action).toBe(argmaxOf(toFlat(asked.observed['act/values'])))
    }
  })

  it('never says it explored when its noise explores for it', () => {
    const noisy = dqn(cart(), { ...small, noisy: true }).withObservables({ act: 'all' })
    const asked = noisy.query(noisy.init(key(0)), [0, 0, 0, 0], key(1))
    expect(asked.observed['act/explored']).toBe(0)
    expect(toFlat(asked.observed['act/probabilities'])[asked.action]).toBe(1)
    expect(argmaxOf(toFlat(asked.observed['act/values']))).toBe(asked.action)
  })

  it('writes the tape of a run without them, and the channels beside it', () => {
    const tapes = [dqn(cart(), small), agent].map((of) => {
      const tape = recorder()
      trainAgent(cart(), of, { maxSteps: 30, seed: 1, tracer: tape, policy: policies.debug })
      return tape.events.filter(
        (e) => e.type === 'metric' && !e.name.startsWith('learn/') && !e.name.startsWith('act/'),
      )
    })
    expect(tapes[0]).toEqual(tapes[1])
  })
})

function fail(): never {
  throw new Error('no value')
}
