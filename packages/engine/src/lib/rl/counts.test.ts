import { describe, expect, it } from 'vitest'
import { key, split } from '../random/index.ts'
import { addTransition, mdpFromCounts, rmaxMdp, samplePosteriorMdp, transitionCounts } from './counts.ts'
import { finiteHorizonValueIteration } from './finite-horizon.ts'

// Two states, two actions. Pair (0, 0): 3 tries, two to state 1 and one to state 0, rewards 1, 2 and 6.
// Pair (0, 1): one try that ended the episode with reward 4. Pair (1, 0): one try to state 1. Pair (1, 1): never tried.
const table = () => {
  let c = transitionCounts(2, 2)
  c = addTransition(c, 0, 0, 1, 1)
  c = addTransition(c, 0, 0, 2, 1)
  c = addTransition(c, 0, 0, 6, 0)
  c = addTransition(c, 0, 1, 4, 1, true)
  c = addTransition(c, 1, 0, 0, 1)
  return c
}

describe('transitionCounts and addTransition', () => {
  it('count tries, next states, endings and reward sums by pair', () => {
    const c = table()
    expect(Array.from(c.n)).toEqual([3, 1, 1, 0])
    expect(Array.from(c.rewardSum)).toEqual([9, 4, 0, 0])
    expect(Array.from(c.ended)).toEqual([0, 1, 0, 0])
    expect(Array.from(c.next[0] ?? [])).toEqual([1, 2])
    // The ending is no visit of a next state.
    expect(Array.from(c.next[1] ?? [])).toEqual([0, 0])
    expect(Array.from(c.next[2] ?? [])).toEqual([0, 1])
  })

  it('return a new table and leave the old one and the rows it did not change alone', () => {
    const before = addTransition(transitionCounts(2, 1), 0, 0, 1, 1)
    const after = addTransition(before, 1, 0, 2, 0)
    expect(Array.from(before.n)).toEqual([1, 0])
    expect(Array.from(before.next[1] ?? [])).toEqual([0, 0])
    expect(Array.from(after.n)).toEqual([1, 1])
    expect(after.next[0]).toBe(before.next[0])
  })

  it('refuse sizes and indices out of range', () => {
    expect(() => transitionCounts(0, 2)).toThrow(/positive integers/)
    const c = transitionCounts(2, 2)
    expect(() => addTransition(c, 2, 0, 0, 0)).toThrow(/states must be in 0 ... 1/)
    expect(() => addTransition(c, 0, 0, 0, -1)).toThrow(/states must be in 0 ... 1/)
    expect(() => addTransition(c, 0, 2, 0, 0)).toThrow(/action 2/)
  })
})

describe('mdpFromCounts', () => {
  it('has the shares of the tries as probabilities and the mean as reward', () => {
    const mdp = mdpFromCounts(table(), { unvisited: 'selfLoop' })
    // (0, 0): to state 0 with 1/3 and to state 1 with 2/3, mean reward 9 / 3.
    expect(mdp.transitions[0]).toBeCloseTo(1 / 3, 12)
    expect(mdp.transitions[1]).toBeCloseTo(2 / 3, 12)
    expect(mdp.rewards[0]).toBeCloseTo(3, 12)
    // (0, 1): always ends, reward 4.
    expect(mdp.terminal[1]).toBe(1)
    expect(mdp.rewards[1]).toBe(4)
    expect(mdp.transitions[2]).toBe(0)
    expect(mdp.transitions[3]).toBe(0)
    // Every row of probabilities and its ending mass sums to one.
    for (let p = 0; p < 4; p++) {
      const row = (mdp.transitions[p * 2] ?? 0) + (mdp.transitions[p * 2 + 1] ?? 0) + (mdp.terminal[p] ?? 0)
      expect(row).toBeCloseTo(1, 12)
    }
  })

  it('treats a pair never tried by the stated rule', () => {
    const rowOf = (mdp: ReturnType<typeof mdpFromCounts>) => ({
      to: [mdp.transitions[6], mdp.transitions[7]],
      end: mdp.terminal[3],
      reward: mdp.rewards[3],
    })
    expect(rowOf(mdpFromCounts(table()))).toEqual({ to: [0, 0], end: 1, reward: 0 })
    expect(rowOf(mdpFromCounts(table(), { unvisited: 'selfLoop' }))).toEqual({ to: [0, 1], end: 0, reward: 0 })
    expect(rowOf(mdpFromCounts(table(), { unvisited: 'uniform' }))).toEqual({ to: [0.5, 0.5], end: 0, reward: 0 })
    expect(rowOf(mdpFromCounts(table(), { unvisited: { reward: -10 } }))).toEqual({ to: [0, 0], end: 1, reward: -10 })
  })

  it('takes the discount and the start distribution, and checks them', () => {
    const mdp = mdpFromCounts(table(), { gamma: 0.9, initial: [1, 0] })
    expect([mdp.gamma, Array.from(mdp.initial)]).toEqual([0.9, [1, 0]])
    expect(Array.from(mdpFromCounts(table()).initial)).toEqual([0.5, 0.5])
    expect(() => mdpFromCounts(table(), { initial: [1] })).toThrow(/initial has 1 entries/)
    expect(() => mdpFromCounts(table(), { unvisited: { reward: Number.NaN } })).toThrow(/must be finite/)
  })

  it('has the optimal value of a deterministic chain when every pair has been tried once', () => {
    // 0 -> 1 -> 2 with action 0 (reward 1 each step), action 1 stays with reward 0; state 2 ends.
    let c = transitionCounts(3, 2)
    c = addTransition(c, 0, 0, 1, 1)
    c = addTransition(c, 0, 1, 0, 0)
    c = addTransition(c, 1, 0, 1, 2)
    c = addTransition(c, 1, 1, 0, 1)
    c = addTransition(c, 2, 0, 0, 2, true)
    c = addTransition(c, 2, 1, 0, 2, true)
    const plan = finiteHorizonValueIteration(mdpFromCounts(c), 4)
    expect(plan.values[0]).toEqual([2, 1, 0])
    expect(plan.policy[0]).toEqual([0, 0, 0])
  })
})

describe('rmaxMdp', () => {
  it('keeps the known pairs as estimated and sends the others to an absorbing state that pays rMax', () => {
    const mdp = rmaxMdp(table(), { visitThreshold: 2, rMax: 10 })
    expect([mdp.nStates, mdp.nActions]).toEqual([3, 2])
    // Pair (0, 0) has 3 tries (known): estimated.
    expect(mdp.transitions[0]).toBeCloseTo(1 / 3, 12)
    expect(mdp.transitions[1]).toBeCloseTo(2 / 3, 12)
    expect(mdp.transitions[2]).toBe(0)
    expect(mdp.rewards[0]).toBeCloseTo(3, 12)
    // The other three pairs (1 or no tries) and both actions of the extra state lead to the extra state and pay 10.
    for (const p of [1, 2, 3, 4, 5]) {
      expect(Array.from(mdp.transitions.slice(p * 3, p * 3 + 3))).toEqual([0, 0, 1])
      expect(mdp.rewards[p]).toBe(10)
      expect(mdp.terminal[p]).toBe(0)
    }
    expect(Array.from(mdp.initial)).toEqual([0.5, 0.5, 0])
  })

  it('makes the planner value an unknown pair at rMax for every step left', () => {
    const horizon = 5
    const plan = finiteHorizonValueIteration(rmaxMdp(table(), { visitThreshold: 2, rMax: 10 }), horizon)
    // Action 1 in state 0 is unknown: 10 on every step.
    expect(plan.values[0]?.[0]).toBe(10 * horizon)
    expect(plan.policy[0]?.[0]).toBe(1)
    // With every pair known the extra state is out of reach and values are those of the estimated model.
    let c = transitionCounts(1, 1)
    c = addTransition(c, 0, 0, 1, 0)
    const known = finiteHorizonValueIteration(rmaxMdp(c, { visitThreshold: 1, rMax: 10 }), horizon)
    expect(known.values[0]?.[0]).toBe(horizon)
  })

  it('needs a threshold of at least one', () => {
    expect(() => rmaxMdp(table(), { visitThreshold: 0, rMax: 1 })).toThrow(/at least 1/)
  })
})

describe('samplePosteriorMdp', () => {
  it('is a valid MDP, the same for the same key and different for another', () => {
    const a = samplePosteriorMdp(table(), key(3))
    const b = samplePosteriorMdp(table(), key(3))
    const c = samplePosteriorMdp(table(), key(4))
    expect(Array.from(a.rewards)).toEqual(Array.from(b.rewards))
    expect(Array.from(a.transitions)).toEqual(Array.from(b.transitions))
    expect(Array.from(a.rewards)).not.toEqual(Array.from(c.rewards))
    // The table has an ending, so the endings are a third category of every row.
    for (let p = 0; p < 4; p++) {
      const total = (a.transitions[p * 2] ?? 0) + (a.transitions[p * 2 + 1] ?? 0) + (a.terminal[p] ?? 0)
      expect(total).toBeCloseTo(1, 12)
    }
  })

  it('has the posterior means and spread of a pair over many draws', () => {
    const draws = 300
    const keys = split(key(11), draws)
    const samples = keys.map((k) =>
      samplePosteriorMdp(table(), k, { transitionPrior: 1, noiseSd: 2, rewardPrior: { mean: 0, sd: 1 } }),
    )
    const mean = (f: (m: ReturnType<typeof samplePosteriorMdp>) => number) =>
      samples.reduce((acc, m) => acc + f(m), 0) / draws
    // Pair (0, 0), with the ending as a third category: Dirichlet(1 + [1, 2, 0]), so the means are [2, 3, 1] / 6.
    expect(mean((m) => m.transitions[0] ?? 0)).toBeCloseTo(2 / 6, 1)
    expect(mean((m) => m.transitions[1] ?? 0)).toBeCloseTo(3 / 6, 1)
    expect(mean((m) => m.terminal[0] ?? 0)).toBeCloseTo(1 / 6, 1)
    // Reward posterior: precision 1 + 3 / 4 = 1.75, mean (9 / 4) / 1.75.
    const posteriorMean = 9 / 4 / 1.75
    expect(mean((m) => m.rewards[0] ?? 0)).toBeCloseTo(posteriorMean, 1)
    const variance = mean((m) => ((m.rewards[0] ?? 0) - posteriorMean) ** 2)
    expect(variance).toBeCloseTo(1 / 1.75, 1)
  })

  it('has no ending category without an ending and defaults to the standard prior', () => {
    let c = transitionCounts(2, 1)
    c = addTransition(c, 0, 0, 1, 1)
    const sample = samplePosteriorMdp(c, key(0))
    expect(Array.from(sample.terminal)).toEqual([0, 0])
    expect((sample.transitions[0] ?? 0) + (sample.transitions[1] ?? 0)).toBeCloseTo(1, 12)
    expect(() => samplePosteriorMdp(c, key(0), { noiseSd: 0 })).toThrow(/must be positive/)
  })
})
