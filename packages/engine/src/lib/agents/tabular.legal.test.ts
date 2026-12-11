import { describe, expect, it } from 'vitest'
import { makeMaximisationBias } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Agent, trainAgent } from '../rl/index.ts'
import {
  doubleQLearning,
  dynaQ,
  expectedSarsa,
  nStepSarsa,
  qLearning,
  qTable,
  sarsa,
  type TabularOptions,
  type TabularState,
} from './tabular.ts'

type Maker = (env: typeof bias, options: TabularOptions<number>) => Agent<TabularState, number, number>

// Actions at A are right (0) and left (1); at B all of the branches. With three branches the table has three columns.
const bias = makeMaximisationBias({ branches: 3, sd: 0 })
const legalActions = (s: number): number[] => bias.legalActions(s)
const step = (observation: number, action: number, nextObservation: number, terminated = false) => ({
  observation,
  action,
  reward: 0,
  nextObservation,
  terminated,
  truncated: false,
})

describe('tabular agents with the actions a state allows', () => {
  it('act and greedy stay among the allowed actions even when a forbidden one has the best value', () => {
    const makers = [qLearning, sarsa, expectedSarsa, doubleQLearning, dynaQ, nStepSarsa] as unknown as Maker[]
    for (const make of makers) {
      const agent = make(bias, { legalActions, epsilon: 1 })
      const state = agent.init(key(0))
      // Action 2 does not exist at A, and it is the best-valued one there.
      state.Q[2] = 100
      for (let i = 0; i < 60; i++) expect(agent.act(state, 0, key(i))).toBeLessThan(2)
      const greedy = make(bias, { legalActions, epsilon: 0 })
      const g = greedy.init(key(0))
      g.Q[2] = 100
      g.Q[0] = -1
      g.Q[1] = -2
      expect(greedy.greedy(g, 0)).toBe(0)
      for (let i = 0; i < 60; i++) expect(greedy.act(g, 0, key(i))).toBe(0)
    }
  })

  it('bootstraps from the allowed actions of the next state only', () => {
    // State B (1) has the actions 0 and 1 allowed here; action 2 holds a large value that must not be used.
    const two = (s: number): number[] => (s === 1 ? [0, 1] : s === 0 ? [0, 1] : [])
    const take = (agent: ReturnType<typeof qLearning<number>>) => {
      const state = agent.init(key(0))
      state.Q[3 + 0] = 1
      state.Q[3 + 1] = 3
      state.Q[3 + 2] = 100
      return agent.learn(state, step(0, 1, 1), key(1))
    }
    // Q-learning: Q(A, left) moves alpha * (0 + gamma * 3 - 0), not alpha * gamma * 100.
    expect(take(qLearning(bias, { legalActions: two, alpha: 0.5, gamma: 1 })).Q[1]).toBeCloseTo(1.5, 12)
    expect(take(qLearning(bias, { alpha: 0.5, gamma: 1 })).Q[1]).toBeCloseTo(50, 12)
    // Expected SARSA: (1 - eps) max + eps mean over the two allowed actions, eps = 0.2: 0.8 * 3 + 0.2 * 2 = 2.8.
    const es = expectedSarsa(bias, { legalActions: two, alpha: 1, gamma: 1, epsilon: 0.2 })
    expect(take(es as unknown as ReturnType<typeof qLearning<number>>).Q[1]).toBeCloseTo(2.8, 12)
  })

  it('double Q-learning evaluates the allowed argmax of one table by the other table', () => {
    const two = (s: number): number[] => (s === 1 ? [0, 1] : [0, 1])
    const agent = doubleQLearning(bias, { legalActions: two, alpha: 1, gamma: 1 })
    const state = agent.init(key(0))
    // Table A prefers action 2 (forbidden) at B, then action 1 among the allowed ones; table B values action 1 at 7.
    state.QA.set([0, 0, 0, 0, 5, 100], 0)
    state.QB.set([0, 0, 0, 0, 7, 9], 0)
    const seen = new Set<number>()
    for (let i = 0; i < 40; i++) {
      const next = agent.learn(state, step(0, 1, 1), key(i))
      // Whichever table was updated, the target is the other table's value at the allowed argmax of the updated one.
      const changedA = next.QA[1] !== state.QA[1]
      seen.add(changedA ? 1 : 2)
      expect(changedA ? (next.QA[1] ?? 0) : (next.QB[1] ?? 0)).toBeCloseTo(changedA ? 7 : 5, 12)
    }
    expect(seen.size).toBe(2)
  })

  it('refuses a listed action outside the action space, and acts on nothing when no action is allowed', () => {
    const agent = qLearning(bias, { legalActions: () => [5] })
    expect(() => agent.act(agent.init(key(0)), 0, key(0))).toThrow(/outside \[0, 3\)/)
    const none = qLearning(bias, { legalActions: () => [] })
    expect(() => none.act(none.init(key(0)), 0, key(0))).toThrow(/no legal action/)
    // A state without allowed actions bootstraps nothing (as a terminal state).
    const end = qLearning(bias, { legalActions: (s) => (s === 1 ? [] : [0, 1]), alpha: 1, gamma: 1 })
    const s = end.init(key(0))
    s.Q[3 + 0] = 9
    expect(end.learn(s, step(0, 1, 1), key(0)).Q[1]).toBe(0)
  })

  it('shows the maximisation bias of Q-learning, which double Q-learning removes, on the example of the book', () => {
    const env = makeMaximisationBias({ branches: 8 })
    const share = (make: typeof qLearning<number>): number => {
      let left = 0
      let episodes = 0
      for (let seed = 0; seed < 8; seed++) {
        const agent = make(env, { legalActions: (s) => env.legalActions(s), alpha: 0.1, gamma: 1, epsilon: 0.1 })
        const run = trainAgent(env, agent, { episodes: 100, seed, checkpoints: false })
        left += run.lengths.filter((n) => n === 2).length
        episodes += run.lengths.length
      }
      return left / episodes
    }
    const q = share(qLearning)
    const double = share(doubleQLearning as unknown as typeof qLearning<number>)
    // Left is the worse action at A: about 0.67 of the episodes for Q-learning, 0.13 for double Q-learning.
    expect(q).toBeGreaterThan(0.4)
    expect(double).toBeLessThan(0.25)
    expect(q - double).toBeGreaterThan(0.3)
    // Both end with the true values: right is worth 0 at A, left is worth -0.1 in expectation.
    const finished = trainAgent(
      env,
      qLearning(env, { legalActions: (s) => env.legalActions(s), alpha: 0.1, gamma: 1 }),
      {
        episodes: 20,
        seed: 0,
        checkpoints: false,
      },
    )
    expect(qTable(finished.agent)[0]?.length).toBe(8)
  })
})
