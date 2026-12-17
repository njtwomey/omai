import { describe, expect, it } from 'vitest'
import { randomMdpEnv } from '../../testing/rl-tabular.ts'
import { key } from '../random/index.ts'
import { mdpFromEnv, policyEvaluation, type Transition, timeLimit, valueIteration } from '../rl/index.ts'
import { expectile } from '../stats/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { collectDataset } from './offline.ts'
import { empiricalMdp, tabularBehaviourCloning, tabularIql, tabularIqlAlgorithm } from './offline-tabular.ts'

const step = (
  observation: number,
  action: number,
  reward: number,
  nextObservation: number,
  terminated = false,
  truncated = false,
): Transition<number, number> => ({ observation, action, reward, nextObservation, terminated, truncated })

const rowSums = (m: {
  nStates: number
  nActions: number
  transitions: Float64Array
  terminal: Float64Array
}): number[] =>
  Array.from({ length: m.nStates * m.nActions }, (_, p) => {
    let total = m.terminal[p] ?? 0
    for (let s2 = 0; s2 < m.nStates; s2++) total += m.transitions[p * m.nStates + s2] ?? 0
    return total
  })

describe('empiricalMdp', () => {
  // state 0, action 0: reward 1 then 3, to state 1 twice, once to state 0; state 1, action 0: terminates with reward 5
  const data = [step(0, 0, 1, 1), step(1, 0, 5, 1, true), step(0, 0, 3, 0), step(0, 0, 2, 1, false, true)]

  it('has the shares and the mean reward of each pair, and the start distribution of the episodes', () => {
    const mdp = empiricalMdp(data, { nStates: 2, nActions: 2, gamma: 0.9 })
    // pair order: (0, 0), (0, 1), (1, 0), (1, 1)
    expect(Array.from(mdp.counts)).toEqual([3, 0, 1, 0])
    expect(Array.from(mdp.rewards)).toEqual([2, 0, 5, 0])
    expect(Array.from(mdp.transitions.subarray(0, 2))).toEqual([1 / 3, 2 / 3])
    expect(Array.from(mdp.terminal)).toEqual([0, 1, 1, 1])
    expect(mdp.gamma).toBe(0.9)
    // the episodes: [0->1, 1 terminates], [0 -> 0, 0 -> 1 truncated]: both start in state 0
    expect(Array.from(mdp.initial)).toEqual([1, 0])
  })

  it('has rows that are distributions, whatever the rule for the pairs not tried', () => {
    for (const unseen of ['terminate', 'selfLoop', { reward: -7 }] as const) {
      const mdp = empiricalMdp(data, { nStates: 2, nActions: 2, gamma: 1, unseen })
      for (const total of rowSums(mdp)) expect(total).toBeCloseTo(1, 14)
    }
  })

  it('applies the rule to the pairs the data never tried', () => {
    const terminate = empiricalMdp(data, { nStates: 2, nActions: 2, gamma: 1 })
    expect([terminate.terminal[1], terminate.rewards[1]]).toEqual([1, 0])
    const penalty = empiricalMdp(data, { nStates: 2, nActions: 2, gamma: 1, unseen: { reward: -7 } })
    expect([penalty.terminal[1], penalty.rewards[1], penalty.terminal[3], penalty.rewards[3]]).toEqual([1, -7, 1, -7])
    const loop = empiricalMdp(data, { nStates: 2, nActions: 2, gamma: 1, unseen: 'selfLoop' })
    expect(Array.from(loop.transitions.subarray(2, 4))).toEqual([1, 0])
    expect(Array.from(loop.transitions.subarray(6, 8))).toEqual([0, 1])
    expect([loop.terminal[1], loop.rewards[1]]).toEqual([0, 0])
  })

  it('is the true MDP when the data covers a deterministic one, so the solvers agree with its values', () => {
    // 0 -> 1 -> 2 -> end, action 0 moves on and action 1 stays, rewards -1, -1, then 10 into the end
    const full = [
      step(0, 0, -1, 1),
      step(0, 1, -1, 0),
      step(1, 0, -1, 2),
      step(1, 1, -1, 1),
      step(2, 0, 10, 2, true),
      step(2, 1, -1, 2),
    ]
    const mdp = empiricalMdp(full, { nStates: 3, nActions: 2, gamma: 0.9 })
    const solved = valueIteration(mdp)
    // 2: 10; 1: -1 + 0.9 * 10 = 8; 0: -1 + 0.9 * 8 = 6.2
    expect(solved.V[2]).toBeCloseTo(10, 9)
    expect(solved.V[1]).toBeCloseTo(8, 9)
    expect(solved.V[0]).toBeCloseTo(6.2, 9)
    expect(solved.policy).toEqual([0, 0, 0])
  })

  it('values an untried action by the rule: a penalty keeps the policy inside the data, and a free exit does not', () => {
    // state 0: the data only took action 0 (reward 1, ends); action 1 was never tried
    const narrow = [step(0, 0, 1, 0, true)]
    const free = valueIteration(empiricalMdp(narrow, { nStates: 1, nActions: 2, gamma: 0.9, unseen: { reward: 5 } }))
    expect(free.policy).toEqual([1])
    const careful = valueIteration(
      empiricalMdp(narrow, { nStates: 1, nActions: 2, gamma: 0.9, unseen: { reward: -5 } }),
    )
    expect(careful.policy).toEqual([0])
  })

  it('approaches the true model of a random MDP as the dataset grows', () => {
    const base = randomMdpEnv(11, 4, 2, 0.2)
    const truth = mdpFromEnv(base, 0.9)
    const data = collectDataset(timeLimit(base, 40), (_, k) => k.words[0] % 2, { episodes: 4000, seed: 3 })
    const mdp = empiricalMdp(data, { nStates: 4, nActions: 2, gamma: 0.9 })
    for (const [i, p] of truth.transitions.entries()) expect(Math.abs((mdp.transitions[i] ?? 0) - p)).toBeLessThan(0.06)
    for (const [i, r] of truth.rewards.entries()) expect(Math.abs((mdp.rewards[i] ?? 0) - r)).toBeLessThan(0.08)
    for (const [i, t] of truth.terminal.entries()) expect(Math.abs((mdp.terminal[i] ?? 0) - t)).toBeLessThan(0.06)
  })

  it('rejects an empty dataset, an index outside the sizes and a penalty that is not finite', () => {
    expect(() => empiricalMdp([], { nStates: 2, nActions: 2, gamma: 1 })).toThrow(/empty/)
    expect(() => empiricalMdp([step(2, 0, 0, 0)], { nStates: 2, nActions: 2, gamma: 1 })).toThrow(/state 2/)
    expect(() => empiricalMdp([step(0, 2, 0, 0)], { nStates: 2, nActions: 2, gamma: 1 })).toThrow(/action 2/)
    expect(() => empiricalMdp([step(0, 0, 0, 1.5)], { nStates: 2, nActions: 2, gamma: 1 })).toThrow(/next state/)
    expect(() =>
      empiricalMdp([step(0, 0, 0, 0)], { nStates: 1, nActions: 1, gamma: 1, unseen: { reward: Number.NaN } }),
    ).toThrow(/finite/)
  })
})

describe('tabularIql with a forbidden action (a reward of -Infinity)', () => {
  const data = [
    step(0, 0, Number.NEGATIVE_INFINITY, 1, true),
    step(0, 1, 1, 1),
    step(1, 0, 2, 2),
    step(2, 0, 3, 2, true),
  ]
  const options = { nStates: 3, nActions: 2, gamma: 0.9, tau: 0.7, beta: 1 }

  it('runs on to the other states and does not take the action', () => {
    const run = runAlgorithm(tabularIqlAlgorithm(data, options), { maxSteps: 100 })
    expect(run.status).toBe('converged')
    expect(run.state.V[0]).toBe(Number.NEGATIVE_INFINITY)
    expect(run.state.V[1]).toBeCloseTo(2 + 0.9 * 3, 12)
    expect(run.state.V[2]).toBeCloseTo(3, 12)
    expect(tabularIql(data, options).policy).toEqual([1, 0, 0])
    expect(tabularIql(data, { ...options, beta: 0 }).policy[0]).toBe(0)
  })

  it('takes an action of the data where every one is forbidden', () => {
    const forbidden = [step(0, 1, Number.NEGATIVE_INFINITY, 0, true)]
    expect(tabularIql(forbidden, { ...options, nStates: 1 }).policy).toEqual([1])
  })

  it('ends diverged when a pair has rewards of both infinities', () => {
    const both = [step(0, 0, Number.NEGATIVE_INFINITY, 0, true), step(0, 0, Number.POSITIVE_INFINITY, 0, true)]
    expect(runAlgorithm(tabularIqlAlgorithm(both, options), { maxSteps: 100 }).status).toBe('diverged')
  })
})

describe('tabularIql', () => {
  it('is the expectile of the action values weighted by their counts, in closed form for one state', () => {
    // action 0 paid 1 three times, action 1 paid 5 once; all end the episode, so Q = (1, 5)
    const data = [step(0, 0, 1, 0, true), step(0, 0, 1, 0, true), step(0, 0, 1, 0, true), step(0, 1, 5, 0, true)]
    const shape = { nStates: 1, nActions: 2, gamma: 0.9, beta: 1 }
    // tau (5 - m) 1 = (1 - tau) (m - 1) 3 at tau = 0.9: 4.5 - 0.9 m = 0.3 m - 0.3, m = 4
    const high = tabularIql(data, { ...shape, tau: 0.9 })
    expect(Array.from(high.Q)).toEqual([1, 5])
    expect(high.V[0]).toBeCloseTo(4, 12)
    // at tau = 1/2 it is the mean reward of the dataset
    expect(tabularIql(data, { ...shape, tau: 0.5 }).V[0]).toBeCloseTo(2, 12)
  })

  it('extracts the behaviour mode when beta is small and the advantage when it is large', () => {
    const data = [step(0, 0, 1, 0, true), step(0, 0, 1, 0, true), step(0, 0, 1, 0, true), step(0, 1, 5, 0, true)]
    const shape = { nStates: 1, nActions: 2, gamma: 0.9, tau: 0.9 }
    // scores log n + beta (Q - V) with V = 4: log 3 - 3 beta for action 0 and beta for action 1
    expect(tabularIql(data, { ...shape, beta: 0 }).policy).toEqual([0])
    expect(tabularIql(data, { ...shape, beta: 1 }).policy).toEqual([1])
    expect(tabularIql(data, { ...shape, beta: 0.2 }).policy).toEqual([0])
  })

  it('bootstraps from the next state value, and not after a termination', () => {
    // 0 -> 1 with reward 2, then 1 ends with reward 4
    const data = [step(0, 0, 2, 1), step(1, 0, 4, 1, true)]
    const r = tabularIql(data, { nStates: 2, nActions: 1, gamma: 0.5, tau: 0.7, beta: 1 })
    expect(r.V[1]).toBeCloseTo(4, 12)
    expect(r.V[0]).toBeCloseTo(2 + 0.5 * 4, 12)
    expect(Array.from(r.Q)).toEqual([4, 4])
  })

  it('at tau = 1/2 is policy evaluation of the behaviour policy on the count model, by two routes', () => {
    const env = timeLimit(randomMdpEnv(5, 4, 3, 0.15), 30)
    const data = collectDataset(env, (_, k) => (k.words[0] % 5 < 3 ? 0 : 1 + (k.words[1] % 2)), {
      episodes: 400,
      seed: 8,
    })
    const shape = { nStates: 4, nActions: 3, gamma: 0.85 }
    const iql = tabularIql(data, { ...shape, tau: 0.5, beta: 1, iterations: 2000, tol: 1e-13 })
    const mdp = empiricalMdp(data, shape)
    const behaviour = Array.from({ length: 4 }, (_, s) => {
      const counts = [0, 1, 2].map((a) => mdp.counts[s * 3 + a] ?? 0)
      const total = counts.reduce((a, b) => a + b, 0)
      return total === 0 ? [1 / 3, 1 / 3, 1 / 3] : counts.map((c) => c / total)
    })
    const exact = policyEvaluation(mdp, behaviour)
    for (const [s, v] of exact.entries()) expect(iql.V[s]).toBeCloseTo(v, 8)
  })

  it('keeps the value of an expectile level above the one below it, state by state', () => {
    const env = timeLimit(randomMdpEnv(2, 4, 3, 0.15), 30)
    const data = collectDataset(env, (_, k) => k.words[0] % 3, { episodes: 300, seed: 1 })
    const shape = { nStates: 4, nActions: 3, gamma: 0.8, beta: 1, iterations: 500 }
    const low = tabularIql(data, { ...shape, tau: 0.3 })
    const high = tabularIql(data, { ...shape, tau: 0.9 })
    for (const [s, v] of high.V.entries()) expect(v).toBeGreaterThanOrEqual((low.V[s] ?? 0) - 1e-9)
  })

  it('never reads a pair outside the data: a state with no transitions has value 0 and action 0', () => {
    const r = tabularIql([step(0, 1, 3, 1, true)], { nStates: 3, nActions: 2, gamma: 0.9, tau: 0.8, beta: 2 })
    expect(r.V[0]).toBeCloseTo(3, 12)
    expect([r.V[1], r.V[2]]).toEqual([0, 0])
    expect(r.policy).toEqual([1, 0, 0])
    expect(r.Q[0]).toBe(0)
  })

  it('runs as an algorithm that converges and reports its change', () => {
    const data = [step(0, 0, 2, 1), step(1, 0, 4, 1, true)]
    const alg = tabularIqlAlgorithm(data, { nStates: 2, nActions: 1, gamma: 0.5, tau: 0.7, beta: 1 })
    const run = runAlgorithm(alg, { maxSteps: 100, key: key(0) })
    expect(alg.name).toBe('tabularIql')
    expect(run.status).toBe('converged')
    expect(run.state.delta).toBeLessThan(1e-12)
  })

  it('rejects a level outside (0, 1)', () => {
    for (const tau of [0, 1, 1.2]) {
      expect(() => tabularIql([step(0, 0, 0, 0)], { nStates: 1, nActions: 1, gamma: 1, tau, beta: 1 })).toThrow(/tau/)
    }
  })

  it('is stable against the weight of repeated entries: a pair counted twice weighs twice', () => {
    const once = [step(0, 0, 1, 0, true), step(0, 1, 4, 0, true)]
    const twice = [step(0, 0, 1, 0, true), step(0, 0, 1, 0, true), step(0, 1, 4, 0, true)]
    const shape = { nStates: 1, nActions: 2, gamma: 1, tau: 0.8, beta: 1 }
    expect(tabularIql(twice, shape).V[0]).toBeCloseTo(expectile([1, 1, 4], 0.8), 12)
    expect(tabularIql(once, shape).V[0]).toBeCloseTo(expectile([1, 4], 0.8), 12)
  })
})

describe('tabularBehaviourCloning', () => {
  it('takes the most frequent action of each state, the first of equals, and 0 where there is no data', () => {
    const data = [step(0, 2, 0, 0), step(0, 2, 0, 0), step(0, 1, 0, 0), step(1, 1, 0, 1), step(1, 0, 0, 1)]
    expect(tabularBehaviourCloning(data, { nStates: 3, nActions: 3 })).toEqual([2, 0, 0])
  })
})
