import { describe, expect, it } from 'vitest'
import { takeAway } from '../../testing/rl.ts'
import { makeCliffWalking } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { mctsAlgorithm as gameTreeAlgorithm } from '../search/index.ts'
import { policies, recorder, runAlgorithm, tensorSeries } from '../trace/index.ts'
import { type Simulator, treeSearch, treeSearchSummary } from './mcts.ts'
import { gameMcts, gameMctsAlgorithm, mctsAlgorithm } from './planning.ts'

// A walk along 0..4 paying 1 on reaching 4: two moves (+1, +2), one agent.
const walk: Simulator<number, number> = {
  mover: (s) => (s >= 4 ? undefined : 'agent'),
  actions: () => [1, 2],
  step: (s, a) => ({ state: Math.min(4, s + a), reward: () => (s + a >= 4 ? 1 : 0), terminal: s + a >= 4 }),
  label: String,
}

describe('one Monte Carlo tree search', () => {
  it('is the algorithm of the environment, game and turn-based searches, with one schema', () => {
    const env = takeAway(5)
    const game = {
      initial: 0,
      player: () => 'A',
      actions: () => [1, 2],
      result: (s: number, a: number) => s + a,
      isTerminal: (s: number) => s >= 3,
      utility: (s: number) => (s === 3 ? 1 : 0),
    }
    const algorithms = [
      mctsAlgorithm(makeCliffWalking(), 36),
      gameMctsAlgorithm(env, env.reset(key(0))),
      gameTreeAlgorithm(game, 0),
      treeSearch(walk, 0),
    ]
    const schemas = algorithms.map((a) => JSON.stringify(a.schema))
    expect(new Set(schemas).size).toBe(1)
  })

  it('puts the turn-based search on the tape, simulation by simulation', () => {
    const env = takeAway(7)
    const rec = recorder()
    runAlgorithm(gameMctsAlgorithm(env, env.reset(key(0))), {
      maxSteps: 60,
      key: key(3),
      tracer: rec,
      policy: policies.teaching,
    })
    const plan = gameMcts(env, env.reset(key(0)), { simulations: 60, key: key(3) })
    expect(tensorSeries(rec.run(), 'visits').at(-1)?.values).toEqual(plan.visits)
    // The initial root, then one record per simulation.
    expect(tensorSeries(rec.run(), 'visits')).toHaveLength(61)
    expect(plan.action).toBe(0)
  })

  it('discounts each step of a simulation, and stops at the depth inside the tree', () => {
    const run = runAlgorithm(treeSearch(walk, 0, { gamma: 0.5 }), { maxSteps: 200 })
    const summary = treeSearchSummary(run.state)
    // Two moves of 2 reach 4 in two steps (worth 0.5); a first move of 1 needs at least two more (worth at most 0.25),
    // and the means hold the exploring simulations too.
    expect(summary.action).toBe(2)
    expect(summary.values[0]).toBeLessThanOrEqual(0.25)
    expect(summary.values[1]).toBeGreaterThan(0.4)
    expect(summary.values[1]).toBeLessThanOrEqual(0.5)
    const shallow = runAlgorithm(treeSearch(walk, 0, { depth: 1 }), { maxSteps: 50 })
    expect(shallow.state.root.visits).toBe(50)
    expect(treeSearchSummary(shallow.state).values).toEqual([0, 0])
  })

  it('refuses a root where play is over', () => {
    const env = takeAway(3)
    expect(() => gameMctsAlgorithm(env, { tokens: 0, mover: 0 })).toThrow(/over/)
    expect(() => treeSearch(walk, 4)).toThrow(/terminal/)
  })
})
