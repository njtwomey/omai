import { describe, expect, it } from 'vitest'
import { evaluateNonStationaryPolicy, finiteHorizonValueIteration } from './finite-horizon.ts'
import { tabularMdp, valueIteration } from './mdp.ts'

// Three states, two actions, noisy and with rewards that make the best first move depend on the steps left.
const mdp = tabularMdp({
  transitions: [
    [
      [0.5, 0.5, 0],
      [0, 0.2, 0.8],
    ],
    [
      [0, 1, 0],
      [0.7, 0, 0.3],
    ],
    [
      [0.1, 0, 0.9],
      [1, 0, 0],
    ],
  ],
  rewards: [
    [0, 0.2],
    [1, -0.5],
    [0.3, 2],
  ],
  gamma: 1,
})

describe('finiteHorizonValueIteration', () => {
  it('is the best of all step-dependent deterministic policies, found by enumeration', () => {
    const horizon = 3
    const plan = finiteHorizonValueIteration(mdp, horizon)
    // 2^(3 states x 3 steps) policies, each evaluated exactly.
    let best = [-Infinity, -Infinity, -Infinity]
    for (let code = 0; code < 2 ** 9; code++) {
      const policy = [0, 1, 2].map((h) => [0, 1, 2].map((s) => (code >> (h * 3 + s)) & 1))
      const v = evaluateNonStationaryPolicy(mdp, policy)
      best = best.map((b, s) => Math.max(b, v[s] ?? 0))
    }
    for (const [s, b] of best.entries()) expect(plan.values[0]?.[s] ?? 0).toBeCloseTo(b, 12)
    // The plan attains its own values.
    const own = evaluateNonStationaryPolicy(mdp, plan.policy)
    for (const [s, v] of own.entries()) expect(v).toBeCloseTo(plan.values[0]?.[s] ?? 0, 12)
    expect(plan.values).toHaveLength(horizon + 1)
    expect(plan.values[horizon]).toEqual([0, 0, 0])
    expect(plan.policy).toHaveLength(horizon)
  })

  it('has a policy that depends on the steps left', () => {
    // State 0: action 0 pays 1 and stays, action 1 pays 0 and moves to state 1, which pays 3 for ever. With one step
    // left the 1 is best; with two or more, going to state 1 is (3 (H - 1) > H).
    const fork = tabularMdp({
      transitions: [
        [
          [1, 0],
          [0, 1],
        ],
        [
          [0, 1],
          [0, 1],
        ],
      ],
      rewards: [
        [1, 0],
        [3, 3],
      ],
      gamma: 1,
    })
    const plan = finiteHorizonValueIteration(fork, 4)
    expect(plan.policy.map((row) => row[0])).toEqual([1, 1, 1, 0])
    expect(plan.values[0]?.[0]).toBe(9)
    expect(plan.values[3]?.[0]).toBe(1)
  })

  it('approaches discounted value iteration as the horizon grows', () => {
    const discounted = tabularMdp({
      transitions: [
        [
          [0.5, 0.5, 0],
          [0, 0.2, 0.8],
        ],
        [
          [0, 1, 0],
          [0.7, 0, 0.3],
        ],
        [
          [0.1, 0, 0.9],
          [1, 0, 0],
        ],
      ],
      rewards: [
        [0, 0.2],
        [1, -0.5],
        [0.3, 2],
      ],
      gamma: 0.8,
    })
    const plan = finiteHorizonValueIteration(discounted, 120, { gamma: 0.8 })
    const v = valueIteration(discounted).V
    for (const [s, x] of v.entries()) expect(plan.values[0]?.[s] ?? 0).toBeCloseTo(x, 8)
    expect(plan.policy[0]).toEqual(valueIteration(discounted).policy)
  })

  it('cuts values to cap times the steps left, and adds a bonus at every step', () => {
    const capped = finiteHorizonValueIteration(mdp, 5, { cap: 1 })
    for (const [h, row] of capped.values.entries()) for (const v of row) expect(v).toBeLessThanOrEqual(5 - h + 1e-12)
    // One state, one action, no reward: a constant bonus b gives b (H - h).
    const one = tabularMdp({ transitions: [[[1]]], rewards: [[0]], gamma: 1 })
    const seen: number[] = []
    const plan = finiteHorizonValueIteration(one, 4, {
      bonus: (next, h) => {
        seen.push(h)
        return [0.5 + 0 * (next[0] ?? 0)]
      },
    })
    expect(plan.values.map((v) => v[0])).toEqual([2, 1.5, 1, 0.5, 0])
    expect(seen).toEqual([3, 2, 1, 0])
  })

  it('takes a bonus that depends on the next values', () => {
    const one = tabularMdp({ transitions: [[[1]]], rewards: [[1]], gamma: 1 })
    const plan = finiteHorizonValueIteration(one, 3, { bonus: (next) => [0.1 * (next[0] ?? 0)] })
    // V_3 = 0, V_2 = 1, V_1 = 1 + 1 + 0.1, V_0 = 1 + 2.1 + 0.21.
    expect(plan.values.map((v) => v[0])).toEqual([3.31, 2.1, 1, 0].map((x) => expect.closeTo(x, 12)))
  })

  it('checks its arguments', () => {
    expect(() => finiteHorizonValueIteration(mdp, 0)).toThrow(/positive integer/)
    expect(() => evaluateNonStationaryPolicy(mdp, [])).toThrow(/no steps/)
    expect(() => evaluateNonStationaryPolicy(mdp, [[0, 0]])).toThrow(/actions for 3 states/)
  })
})
