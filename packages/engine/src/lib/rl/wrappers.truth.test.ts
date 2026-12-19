import { describe, expect, it } from 'vitest'
import { bernoulliBandit, cartPole, frozenLake, taxi } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { modelStateOf } from './env.ts'
import { make } from './gym.ts'
import { mdpFromEnv, suboptimality, valueIteration } from './mdp.ts'
import { episodeStatistics, timeLimit, transformAction, transformReward } from './wrappers.ts'

describe('the truth of an environment through its wrappers', () => {
  it('make and timeLimit keep the model, and value iteration on it is the bare one', () => {
    const made = make(frozenLake)
    expect(made.model).toBeDefined()
    const bare = valueIteration(mdpFromEnv(frozenLake.create(), 0.9), { tol: 1e-12 })
    const wrapped = valueIteration(mdpFromEnv(made, 0.9), { tol: 1e-12 })
    expect(wrapped.V).toEqual(bare.V)
    expect(wrapped.policy).toEqual(bare.policy)
    expect(mdpFromEnv(make(taxi), 0.9).nStates).toBe(500)
  })

  it('counts the step in the outcomes of a limited model and never truncates there', () => {
    const env = timeLimit(frozenLake.create(), 3)
    const start = env.model?.initial[0]?.state
    expect(start).toEqual({ inner: 0, t: 0 })
    const outcome = env.model?.transitions({ inner: 0, t: 2 }, 1)[0]
    expect(outcome?.state.t).toBe(3)
    expect(env.model?.stateIndex({ inner: 5, t: 7 })).toBe(5)
  })

  it('make keeps the oracle of a bandit, read on the limited state', () => {
    const made = make(bernoulliBandit, { probs: [0.2, 0.8] })
    const s = made.reset(key(0)).state
    expect(made.oracle?.optimalExpectedReward(s)).toBe(0.8)
    expect(made.oracle?.expectedReward(s, 0)).toBe(0.2)
  })

  it('a reward map rewrites the model and drops the oracle; an action map drops both; statistics keep both', () => {
    const doubled = transformReward(frozenLake.create(), (r) => 2 * r)
    const bare = frozenLake.create().model?.transitions(14, 2) ?? []
    expect(doubled.model?.transitions(14, 2).map((o) => o.reward)).toEqual(bare.map((o) => 2 * o.reward))
    const bandit = bernoulliBandit.create({ probs: [0.2, 0.8] })
    expect(transformReward(bandit, (r) => 2 * r).oracle).toBeUndefined()
    expect(transformAction(frozenLake.create(), (a: number) => a).model).toBeUndefined()
    expect(episodeStatistics(bandit).oracle?.optimalExpectedReward(episodeStatistics(bandit).reset(key(0)).state)).toBe(
      0.8,
    )
    expect(episodeStatistics(frozenLake.create()).model?.states).toHaveLength(16)
  })

  it('reads the model state an observation shows, through the wrappers', () => {
    expect(modelStateOf(make(frozenLake))(5)).toEqual({ inner: 5, t: 0 })
    expect(modelStateOf(frozenLake.create())(5)).toBe(5)
    expect(modelStateOf(make(cartPole))([1, 2, 3, 4])).toEqual([1, 2, 3, 4])
    expect(() => modelStateOf(make(frozenLake))(99)).toThrow(/no model state shows/)
  })

  it('measures how far a policy is from the optimum', () => {
    const env = make(frozenLake)
    const optimal = valueIteration(mdpFromEnv(env, 0.9), { tol: 1e-12 })
    const best = suboptimality(env, (o) => optimal.policy[o] ?? 0, { gamma: 0.9 })
    expect(best.gap).toBeCloseTo(0, 9)
    expect(best.optimal).toBeCloseTo(optimal.V[0] ?? 0, 9)
    expect(suboptimality(env, () => 0, { gamma: 0.9 }).gap).toBeGreaterThan(0.05)
  })
})
