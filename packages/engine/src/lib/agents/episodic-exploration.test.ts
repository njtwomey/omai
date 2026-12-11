import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import {
  type Agent,
  type Env,
  finiteHorizonValueIteration,
  mdpFromEnv,
  tabularEnv,
  timeLimit,
  trainAgent,
} from '../rl/index.ts'
import { scene } from '../scene/index.ts'
import { oneHot, toFlat } from '../tensor/index.ts'
import { psrlAgent, rmaxAgent, ucbviAgent } from './episodic-exploration.ts'

// A chain of n cells from the left end. Action 1 moves right and pays 1 for every step taken at the right end; action 0
// moves left and pays 0.1 for every step taken at the left end. Deterministic, so the best 8-step return of a chain of
// 4 cells is 3 steps to the right end and 5 steps of 1: 5.
function chain(n: number): Env<number, number, number> {
  return tabularEnv({
    id: 'Chain-v0',
    description: 'a chain',
    nStates: n,
    nActions: 2,
    initial: toFlat(oneHot(0, n)),
    transitions: (s, a) => [
      a === 1
        ? { probability: 1, state: Math.min(n - 1, s + 1), reward: s === n - 1 ? 1 : 0, terminated: false }
        : { probability: 1, state: Math.max(0, s - 1), reward: s === 0 ? 0.1 : 0, terminated: false },
    ],
    render: () => scene(1, 1, []),
  })
}

const horizon = 8
const base = chain(4)
const limited = timeLimit(base, horizon)
const optimal = finiteHorizonValueIteration(mdpFromEnv(base, 1), horizon).values[0]?.[0]

const move = (
  observation: number,
  action: number,
  nextObservation: number,
  reward = 0,
  terminated = false,
  truncated = false,
) => ({
  observation,
  action,
  reward,
  nextObservation,
  terminated,
  truncated,
})

function run<G>(agent: Agent<G, number, number>, episodes: number) {
  return trainAgent(limited, agent, { episodes, seed: 1, checkpoints: false })
}

describe('the chain', () => {
  it('has an optimal 8-step return of 5 from the left end', () => {
    expect(optimal).toBeCloseTo(5, 12)
  })
})

describe('rmaxAgent', () => {
  it('plans its first episode in a model where every pair is unknown and worth rMax for every step', () => {
    const agent = rmaxAgent(base, { horizon, visitThreshold: 2, rMax: 1 })
    const s = agent.init(key(0))
    expect(s.model.nStates).toBe(5)
    expect(s.plan.values[0]?.slice(0, 4)).toEqual([8, 8, 8, 8])
    expect(s.plan.policy).toHaveLength(horizon)
  })

  it('knows a pair only after visitThreshold tries', () => {
    const agent = rmaxAgent(base, { horizon, visitThreshold: 2, rMax: 1 })
    let s = agent.init(key(0))
    // One try at the end of an episode of 8 steps is not enough for pair (0, 0); the model is rebuilt at the episode's end.
    s = agent.learn(s, move(0, 0, 0, 0.1, false, true), key(1))
    expect(s.model.rewards[0]).toBe(1)
    s = agent.learn(s, move(0, 0, 0, 0.1, false, true), key(2))
    expect(s.model.rewards[0]).toBeCloseTo(0.1, 12)
    expect(s.model.transitions[0]).toBe(1)
  })

  it('learns the chain: it finds the right end and then collects the best return of 5 every episode', () => {
    const agent = rmaxAgent(base, { horizon, visitThreshold: 1, rMax: 1 })
    const { returns } = run(agent, 24)
    // The unknown pairs first (nothing better than 0.8 in the first four episodes), then the optimum every time.
    expect(returns.slice(0, 4).every((r) => r < 5)).toBe(true)
    expect(returns.slice(4).every((r) => Math.abs(r - 5) < 1e-9)).toBe(true)
  })
})

describe('ucbviAgent', () => {
  it('has the Hoeffding bonus c H rMax / sqrt(N), cut by the cap, in the values', () => {
    // One cell, one action, no reward: after N tries the bonus is 2 / sqrt(N) at horizon 2.
    const one = tabularEnv({
      id: 'One-v0',
      description: 'one cell',
      nStates: 1,
      nActions: 1,
      initial: [1],
      transitions: () => [{ probability: 1, state: 0, reward: 0, terminated: false }],
      render: () => scene(1, 1, []),
    })
    const hoeffding = ucbviAgent(one, { horizon: 2, bonusScale: 1, rMax: 1 })
    let s = hoeffding.init(key(0))
    // Never tried: worth the cap, 1 per step.
    expect(s.plan.values[0]?.[0]).toBe(2)
    for (let i = 0; i < 16; i++) s = hoeffding.learn(s, move(0, 0, 0), key(i))
    // Sixteen tries: 2 / 4 = 0.5 per step, so 0.5 with one step left and 1 with two.
    expect(s.plan.values[1]?.[0]).toBeCloseTo(0.5, 12)
    expect(s.plan.values[0]?.[0]).toBeCloseTo(1, 12)

    const bernstein = ucbviAgent(one, { horizon: 2, bonusScale: 1, rMax: 1, bonus: 'bernstein' })
    let b = bernstein.init(key(0))
    for (let i = 0; i < 16; i++) b = bernstein.learn(b, move(0, 0, 0), key(i))
    // Nothing varies, so only H rMax / N = 2 / 16 remains per step.
    expect(b.plan.values[1]?.[0]).toBeCloseTo(0.125, 12)
    expect(b.plan.values[0]?.[0]).toBeCloseTo(0.25, 12)
  })

  it('has a Bernstein bonus that grows with the spread of the next values', () => {
    // From cell 0 action 0 goes to cell 1 or 2 with equal chances; cell 1 pays 1 and cell 2 pays 0 afterwards.
    const fork = tabularEnv({
      id: 'Fork-v0',
      description: 'a fork',
      nStates: 3,
      nActions: 1,
      initial: [1, 0, 0],
      transitions: (s) =>
        s === 0
          ? [
              { probability: 0.5, state: 1, reward: 0, terminated: false },
              { probability: 0.5, state: 2, reward: 0, terminated: false },
            ]
          : [{ probability: 1, state: s, reward: s === 1 ? 1 : 0, terminated: false }],
      render: () => scene(1, 1, []),
    })
    const agent = ucbviAgent(fork, { horizon: 2, bonusScale: 1, rMax: 1, bonus: 'bernstein' })
    let s = agent.init(key(0))
    // Ten tries of cell 0 (five to each side), two of the others, in episodes of two steps: 0 -> x, then x -> x.
    for (let i = 0; i < 10; i++) {
      const to = i % 2 === 0 ? 1 : 2
      s = agent.learn(s, move(0, 0, to), key(i))
      s = agent.learn(s, move(to, 0, to, to === 1 ? 1 : 0), key(i))
    }
    // One step left, cell 0: the next values are V_1 = [bonus 0.1 * 2 at cells 1 and 2 plus rewards 1 and 0], so the
    // spread is positive and the bonus larger than the constant H rMax / N = 0.2.
    const v1 = s.plan.values[1] ?? []
    const mean = ((v1[1] ?? 0) + (v1[2] ?? 0)) / 2
    const variance = (((v1[1] ?? 0) - mean) ** 2 + ((v1[2] ?? 0) - mean) ** 2) / 2
    expect(variance).toBeGreaterThan(0)
    const bonus = Math.sqrt(variance / 10) + 2 / 10
    const q = mean + bonus
    expect(s.plan.values[0]?.[0]).toBeCloseTo(Math.min(q, 2), 10)
  })

  it('tries every pair at least once and then collects the best return of the chain', () => {
    const agent = ucbviAgent(base, { horizon, bonusScale: 0.05, rMax: 1 })
    const { returns, agent: state } = run(agent, 40)
    expect(state.counts.n.every((n) => n >= 1)).toBe(true)
    expect(returns.slice(0, 4).every((r) => r < 5)).toBe(true)
    expect(returns.slice(4).every((r) => Math.abs(r - 5) < 1e-9)).toBe(true)
  })
})

describe('psrlAgent', () => {
  it('draws a new model each episode and plans exactly in it', () => {
    const agent = psrlAgent(base, { horizon })
    const s0 = agent.init(key(0))
    const s1 = agent.learn({ ...s0, step: horizon - 1 }, move(0, 1, 1), key(1))
    expect(s1.episodes).toBe(1)
    expect(Array.from(s1.model.rewards)).not.toEqual(Array.from(s0.model.rewards))
    expect(s1.plan).toEqual(finiteHorizonValueIteration(s1.model, horizon))
    // Within an episode the model and the plan stay.
    const s2 = agent.learn(s1, move(1, 1, 2), key(2))
    expect(s2.model).toBe(s1.model)
    expect(s2.plan).toBe(s1.plan)
    expect(s2.step).toBe(1)
  })

  it('is the same for the same key and follows the plan of its step', () => {
    const a = psrlAgent(base, { horizon }).init(key(5))
    const b = psrlAgent(base, { horizon }).init(key(5))
    expect(Array.from(a.model.rewards)).toEqual(Array.from(b.model.rewards))
    const agent = psrlAgent(base, { horizon })
    const s = { ...a, step: 3 }
    expect(agent.act(s, 2, key(0))).toBe(s.plan.policy[3]?.[2])
    expect(agent.greedy(s, 1)).toBe(s.plan.policy[3]?.[1])
  })

  it('learns the chain: the last returns are close to the best', () => {
    const agent = psrlAgent(base, { horizon, rewardPrior: { mean: 0, sd: 1 }, noiseSd: 0.5 })
    const { returns } = run(agent, 60)
    const tail = returns.slice(-10)
    expect(tail.reduce((a, r) => a + r, 0) / tail.length).toBeGreaterThan(4)
  })

  it('checks its priors', () => {
    expect(() => psrlAgent(base, { horizon, noiseSd: 0 })).toThrow(/must be positive/)
    expect(() => psrlAgent(base, { horizon: 0 })).toThrow(/positive integer/)
  })
})

describe('the episode bookkeeping', () => {
  it('counts steps and episodes, starts a new episode on termination, truncation and the horizon', () => {
    const agent = ucbviAgent(base, { horizon: 3, bonusScale: 0.1, rMax: 1 })
    let s = agent.init(key(0))
    s = agent.learn(s, move(0, 1, 1), key(1))
    s = agent.learn(s, move(1, 1, 2), key(2))
    expect([s.step, s.episodes, s.steps]).toEqual([2, 0, 2])
    s = agent.learn(s, move(2, 1, 3), key(3))
    expect([s.step, s.episodes, s.steps]).toEqual([0, 1, 3])
    s = agent.learn(s, move(3, 1, 3, 1, true), key(4))
    expect([s.step, s.episodes]).toEqual([0, 2])
    s = agent.learn(s, move(3, 1, 3, 1, false, true), key(5))
    expect([s.step, s.episodes]).toEqual([0, 3])
    expect(agent.stats?.(s)).toEqual({ episodes: 3, pairsTried: 4 })
    expect(Array.from(s.counts.ended)).toContain(1)
  })

  it('checks the horizon and the bonus scale', () => {
    expect(() => ucbviAgent(base, { horizon: 1.5, bonusScale: 1, rMax: 1 })).toThrow(/positive integer/)
    expect(() => ucbviAgent(base, { horizon, bonusScale: -1, rMax: 1 })).toThrow(/must not be negative/)
    expect(() => rmaxAgent(base, { horizon, visitThreshold: 0, rMax: 1 })).toThrow(/at least 1/)
  })
})
