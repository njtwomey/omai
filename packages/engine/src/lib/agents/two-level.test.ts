import { describe, expect, it } from 'vitest'
import { makeFourRooms } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Env, type EnvModel, tabularEnv, timeLimit, trainAgent } from '../rl/index.ts'
import { scene } from '../scene/index.ts'
import { oneHot, toFlat } from '../tensor/index.ts'
import { subgoalValues, twoLevelAgent } from './two-level.ts'

// A corridor of n cells: action 1 steps right, action 0 steps left; the last cell pays 1 and ends the episode.
function corridor(n: number): Env<number, number, number> {
  return tabularEnv({
    id: 'Corridor-v0',
    description: 'a corridor',
    nStates: n,
    nActions: 2,
    initial: toFlat(oneHot(0, n)),
    transitions: (s, a) => {
      const next = Math.min(n - 1, Math.max(0, s + (a === 1 ? 1 : -1)))
      return [{ probability: 1, state: next, reward: next === n - 1 ? 1 : 0, terminated: next === n - 1 }]
    },
    render: () => scene(1, 1, []),
  })
}

const step = (observation: number, action: number, nextObservation: number, reward = 0, terminated = false) => ({
  observation,
  action,
  reward,
  nextObservation,
  terminated,
  truncated: false,
})

describe('twoLevelAgent', () => {
  const env = corridor(12)

  it('drives to the subgoal with the pre-solved skill of the model', () => {
    const agent = twoLevelAgent(env, { subgoals: [3, 7, 11], horizon: 6, low: 'model', epsilon: 0 })
    const s0 = agent.init(key(0))
    // Before any learning the first subgoal is chosen (all values tie at zero, so the choice is the agent's own).
    const first = agent.greedy(s0, 0)
    expect(first).toBe(1)
    const down = twoLevelAgent(env, { subgoals: [2], horizon: 6, low: 'model', epsilon: 0 })
    expect(down.greedy(down.init(key(0)), 9)).toBe(0)
  })

  it('learns, with pre-solved skills, to walk the corridor through subgoals in the fewest steps', () => {
    const limited = timeLimit(env, 60)
    const agent = twoLevelAgent(limited, {
      subgoals: [3, 7, 11],
      horizon: 6,
      low: 'model',
      model: env.model as EnvModel<number, number>,
      epsilon: 0.2,
      alpha: 0.5,
    })
    const run = trainAgent(limited, agent, { episodes: 60, seed: 1, checkpoints: false })
    const walk = agent.rollout(run.agent, env, { start: 0 })
    expect(walk.path).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    expect(walk.chosen.every((g) => [3, 7, 11].includes(g))).toBe(true)
    expect(run.lengths.slice(-10).every((l) => l <= 30)).toBe(true)
    expect(subgoalValues(run.agent)).toHaveLength(12)
  })

  it('learns its own low level by all-goals updates, which point at each subgoal from every cell', () => {
    const limited = timeLimit(env, 80)
    const agent = twoLevelAgent(limited, {
      subgoals: [3, 11],
      horizon: 8,
      low: 'learnt',
      epsilon: 0.3,
      relabel: 'all-goals',
    })
    const run = trainAgent(limited, agent, { episodes: 120, seed: 2, checkpoints: false })
    // Each row holds the values of every subgoal's moves: toward subgoal 11 is right from every cell below it.
    const toward = (s: number, g: number): number => {
      const row = run.agent.low[s] ?? new Float64Array(0)
      return (row[g * 2 + 1] ?? 0) > (row[g * 2] ?? 0) ? 1 : 0
    }
    for (let s = 0; s < 3; s++) expect(toward(s, 0)).toBe(1)
    for (let s = 0; s < 11; s++) expect(toward(s, 1)).toBe(1)
    expect(agent.rollout(run.agent, env, { start: 0 }).path.at(-1)).toBe(11)
  })

  it('updates the bottom table for every subgoal, or only the pursued one without relabelling', () => {
    const t = step(4, 1, 5)
    for (const relabel of ['all-goals', 'none'] as const) {
      const agent = twoLevelAgent(env, {
        subgoals: [3, 5, 11],
        horizon: 6,
        low: 'learnt',
        lowAlpha: 0.5,
        relabel,
        epsilon: 0,
      })
      const after = agent.learn(agent.init(key(0)), t, key(1))
      const row = after.low[4] ?? new Float64Array(0)
      const pursued = after.running?.goal ?? -1
      // The move to cell 5 costs 1 for the subgoals 3 and 11 (-0.5 after a step of 0.5) and pays 0 for the subgoal 5.
      const expected = [-0.5, 0, -0.5]
      for (let h = 0; h < 3; h++)
        expect(row[h * 2 + 1]).toBeCloseTo(relabel === 'all-goals' || h === pursued ? (expected[h] ?? 0) : 0, 12)
      expect(row[0]).toBe(0)
    }
  })

  it('backs up a whole pursuit with the SMDP rule, and not past the end of an episode', () => {
    const agent = twoLevelAgent(env, { subgoals: [3], horizon: 5, low: 'model', gamma: 0.5, alpha: 0.5, epsilon: 0 })
    let s = agent.init(key(0))
    s = agent.learn(s, step(0, 1, 1, 1), key(1))
    s = agent.learn(s, step(1, 1, 2, 2), key(2))
    expect(s.decisions).toBe(0)
    s = agent.learn(s, step(2, 1, 3, 4), key(3))
    // The pursuit reached cell 3 after 3 steps: return 1 + 0.5 * 2 + 0.25 * 4 = 3, nothing to bootstrap from.
    expect(s.decisions).toBe(1)
    expect(s.lastLength).toBe(3)
    expect(s.tdError).toBeCloseTo(3, 12)
    expect(s.high[0]).toBeCloseTo(1.5, 12)
    // A second pursuit from cell 3 that the horizon cuts after 5 steps bootstraps from the value of cell 8 (0 here).
    let u = s
    for (let i = 0; i < 5; i++) u = agent.learn(u, step(3 + i, 1, 4 + i, i === 4 ? 2 : 0), key(10 + i))
    expect(u.decisions).toBe(2)
    expect(u.lastLength).toBe(5)
    expect(u.high[3]).toBeCloseTo(0.5 * (2 * 0.5 ** 4), 12)
    // An episode that terminates ends the pursuit at once, with no bootstrap.
    const e = agent.learn(agent.init(key(0)), step(10, 1, 11, 1, true), key(1))
    expect(e.high[10]).toBeCloseTo(0.5, 12)
  })

  it('keeps pursuing the running subgoal when evaluated, and a rollout from a reset reaches the goal', () => {
    const agent = twoLevelAgent(env, { subgoals: [3, 11], horizon: 4, low: 'model', epsilon: 0 })
    const s = agent.learn(agent.init(key(0)), step(0, 1, 1), key(1))
    expect(s.running?.goal).toBeDefined()
    expect(agent.greedy(s, 1)).toBe(1)
    const trained = trainAgent(timeLimit(env, 40), agent, { episodes: 40, seed: 3, checkpoints: false }).agent
    expect(agent.rollout(trained, env).path.at(-1)).toBe(11)
  })

  it('checks its options', () => {
    expect(() => twoLevelAgent(env, { subgoals: [], horizon: 3, low: 'learnt' })).toThrow(/at least one/)
    expect(() => twoLevelAgent(env, { subgoals: [12], horizon: 3, low: 'learnt' })).toThrow(/every subgoal/)
    expect(() => twoLevelAgent(env, { subgoals: [3], horizon: 0, low: 'learnt' })).toThrow(/horizon/)
    const noModel = { observationSpace: env.observationSpace, actionSpace: env.actionSpace }
    expect(() => twoLevelAgent(noModel, { subgoals: [3], horizon: 3, low: 'model' })).toThrow(
      /needs the environment's model/,
    )
    expect(makeFourRooms().model).toBeDefined()
  })
})
