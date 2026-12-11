import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { mdpFromEnv, type Outcome, policyEvaluation, tabularEnv, trainAgent } from '../rl/index.ts'
import { scene } from '../scene/index.ts'
import {
  categoricalTd,
  exactReturnDistribution,
  quantileTd,
  returnDistribution,
  returnDistributionDistance,
  returnDistributionFrom,
} from './distributional-td.ts'

// A ledge walk: from the start (0) the ledge (action 0, three steps, each slipping with probability p to -10) or the
// detour (action 1, five safe steps) leads to the goal (7); the step into the goal pays 9, every other step -1.
const SLIP = 0.1
const FALLEN = 8
const walk = (p: number = SLIP) =>
  tabularEnv({
    id: 'LedgeWalk-v0',
    description: 'ledge or detour',
    nStates: 9,
    nActions: 2,
    initial: [1, 0, 0, 0, 0, 0, 0, 0, 0],
    render: () => scene(1, 1, []),
    transitions: (s, a): Outcome<number>[] => {
      if (s >= 7) return [{ probability: 1, state: s, reward: 0, terminated: true }]
      const onLedge = s === 0 ? a === 0 : s < 3
      const next = s === 0 ? (a === 0 ? 1 : 3) : s === 2 || s === 6 ? 7 : s + 1
      const move = { probability: 1, state: next, reward: next === 7 ? 9 : -1, terminated: next === 7 }
      if (!onLedge) return [move]
      return [
        { ...move, probability: 1 - p },
        { probability: p, state: FALLEN, reward: -10, terminated: true },
      ]
    },
  })

// Both actions at the start, then the ledge walk or the detour goes on.
const policy = (s: number): number[] => (s === 0 ? [0.5, 0.5] : [1, 0])

describe('returnDistributionFrom', () => {
  it('sorts, merges equal values, and reads the mean, CDF and quantiles', () => {
    const d = returnDistributionFrom([3, 1, 1, 7], [0.5, 0.125, 0.125, 0.25])
    expect(d.values).toEqual([1, 3, 7])
    expect(d.probabilities).toEqual([0.25, 0.5, 0.25])
    expect(d.mean()).toBeCloseTo(0.25 + 1.5 + 1.75, 12)
    expect([d.cdf(0.5), d.cdf(1), d.cdf(2.9), d.cdf(3), d.cdf(100)]).toEqual([0, 0.25, 0.25, 0.75, 1])
    expect([d.quantile(0), d.quantile(0.25), d.quantile(0.26), d.quantile(0.75), d.quantile(1)]).toEqual([
      1, 1, 3, 3, 7,
    ])
    expect(() => returnDistributionFrom([1, 2], [1])).toThrow(/as many masses/)
    expect(() => returnDistributionFrom([1], [-1])).toThrow(/non-negative/)
  })

  it('has the 1-Wasserstein distance of the area between the CDFs', () => {
    const point = (x: number) => returnDistributionFrom([x], [1])
    expect(returnDistributionDistance(point(0), point(2))).toBeCloseTo(2, 12)
    expect(returnDistributionDistance(returnDistributionFrom([0, 2], [0.5, 0.5]), point(1))).toBeCloseTo(1, 12)
    expect(
      returnDistributionDistance(
        returnDistributionFrom([0, 2], [0.5, 0.5]),
        returnDistributionFrom([0, 2], [0.25, 0.75]),
      ),
    ).toBeCloseTo(0.5, 12)
  })
})

describe('exactReturnDistribution', () => {
  it('enumerates the returns of the ledge: falls at -10, -11 and -12, or the goal at 7, and the detour at 5', () => {
    const z = exactReturnDistribution(walk(), policy)
    const ledge = z[0]?.[0]
    expect(ledge?.values).toEqual([-12, -11, -10, 7])
    const q = 1 - SLIP
    for (const [i, p] of [q * q * SLIP, q * SLIP, SLIP, q ** 3].entries())
      expect(ledge?.probabilities[i]).toBeCloseTo(p, 12)
    expect(z[0]?.[1]?.values).toEqual([5])
    expect(z[0]?.[1]?.probabilities).toEqual([1])
    // The terminal states hold the point mass at zero.
    expect(z[7]?.[0]?.values).toEqual([0])
  })

  it('has the mean of the value function: the policy evaluation of the same process, every state and action', () => {
    const env = walk(0.25)
    const z = exactReturnDistribution(env, policy)
    const mdp = mdpFromEnv(env, 1)
    const v = policyEvaluation(
      mdp,
      Array.from({ length: 9 }, (_, s) => policy(s)),
    )
    for (let s = 0; s < 9; s++) {
      const mixed = policy(s).reduce((acc, w, a) => acc + w * (z[s]?.[a]?.mean() ?? 0), 0)
      expect(mixed).toBeCloseTo(v[s] ?? Number.NaN, 9)
    }
    // Total mass is one everywhere.
    for (const row of z) for (const d of row) expect(d.probabilities.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
  })

  it('discounts and refuses what has no finite distribution: no model, cycles, a policy that is not one', () => {
    const z = exactReturnDistribution(walk(0), policy, { gamma: 0.5 })
    expect(z[0]?.[1]?.values).toEqual([-1 - 0.5 - 0.25 - 0.125 + 9 * 0.0625])
    expect(() => exactReturnDistribution({}, policy)).toThrow(/no model/)
    const loop = tabularEnv({
      id: 'Loop-v0',
      description: 'a self loop',
      nStates: 1,
      nActions: 1,
      initial: [1],
      render: () => scene(1, 1, []),
      transitions: () => [
        { probability: 0.5, state: 0, reward: 1, terminated: false },
        { probability: 0.5, state: 0, reward: 0, terminated: true },
      ],
    })
    expect(() => exactReturnDistribution(loop, () => [1])).toThrow(/cycle/)
    expect(() => exactReturnDistribution(walk(), () => [0.5, 0.2])).toThrow(/sum to 1/)
  })
})

describe('quantileTd', () => {
  it('moves each quantile by alpha (tau - share of targets below it): the hand-computed steps of two terminal rewards', () => {
    const env = walk()
    const agent = quantileTd(env, { levels: [0.25, 0.75], alpha: 0.5 })
    let s = agent.init(key(0))
    const step = (reward: number) => ({
      observation: 0,
      action: 0,
      reward,
      nextObservation: 7,
      terminated: true,
      truncated: false,
    })
    s = agent.learn(s, step(1), key(1))
    expect(Array.from(s.theta.subarray(0, 2))).toEqual([0.125, 0.375])
    s = agent.learn(s, step(-1), key(2))
    expect(Array.from(s.theta.subarray(0, 2))).toEqual([-0.25, 0.25])
    expect(s.Q[0]).toBeCloseTo(0, 12)
    // Learning does not mutate the state it started from, and other pairs are untouched.
    const before = agent.init(key(0))
    agent.learn(before, step(5), key(3))
    expect(Array.from(before.theta.subarray(0, 2))).toEqual([0, 0])
    expect(Array.from(s.theta.subarray(2, 4))).toEqual([0, 0])
    expect(() => quantileTd(env, { levels: [0.5, 0.5] })).toThrow(/increase within/)
    expect(() => quantileTd(env, { levels: [0, 0.5] })).toThrow(/increase within/)
  })

  it('learns the return distribution of the ledge walk: close to the exact one, and closer than its mean alone', () => {
    const env = walk()
    const exact = exactReturnDistribution(env, policy)
    const agent = quantileTd(env, { levels: 16, alpha: 0.3, gamma: 1, policy })
    const run = trainAgent(env, agent, { episodes: 3000, seed: 3, checkpoints: false })
    const learned = returnDistribution(run.agent, 0, 0)
    const truth = exact[0]?.[0] as NonNullable<(typeof exact)[0]>[0]
    const meanOnly = returnDistributionFrom([truth.mean()], [1])
    expect(Math.abs(learned.mean() - truth.mean())).toBeLessThan(1)
    expect(returnDistributionDistance(learned, truth)).toBeLessThan(0.25 * returnDistributionDistance(meanOnly, truth))
    // The distribution is spread: a fall is far below the goal.
    expect(learned.quantile(0.02)).toBeLessThan(-8)
    expect(learned.quantile(0.5)).toBeGreaterThan(5)
    expect(Math.abs(returnDistribution(run.agent, 0, 1).mean() - 5)).toBeLessThan(0.5)
    expect(() => returnDistribution(run.agent, 99, 0)).toThrow(/outside the table/)
  })
})

describe('categoricalTd', () => {
  it('mixes towards the projection of the target: a terminal reward lands on the atoms around it', () => {
    const env = walk()
    const agent = categoricalTd(env, { atoms: 5, vMin: 0, vMax: 4, alpha: 0.5 })
    let s = agent.init(key(0))
    expect(Array.from(s.theta.subarray(0, 5))).toEqual([1, 0, 0, 0, 0])
    s = agent.learn(
      s,
      { observation: 0, action: 0, reward: 2.5, nextObservation: 7, terminated: true, truncated: false },
      key(1),
    )
    // Half the mass stays at 0, half moves to the point mass at 2.5, split between the atoms 2 and 3.
    expect(Array.from(s.theta.subarray(0, 5))).toEqual([0.5, 0, 0.25, 0.25, 0])
    expect(s.Q[0]).toBeCloseTo(1.25, 12)
    expect(s.tdError).toBeCloseTo(2.5, 12)
  })

  it('learns the return distribution of the ledge walk: close to the exact one, and closer than its mean alone', () => {
    const env = walk()
    const exact = exactReturnDistribution(env, policy)
    const agent = categoricalTd(env, { atoms: 41, vMin: -15, vMax: 10, alpha: 0.1, gamma: 1, policy })
    const run = trainAgent(env, agent, { episodes: 3000, seed: 3, checkpoints: false })
    const learned = returnDistribution(run.agent, 0, 0)
    const truth = exact[0]?.[0] as NonNullable<(typeof exact)[0]>[0]
    const meanOnly = returnDistributionFrom([truth.mean()], [1])
    expect(Math.abs(learned.mean() - truth.mean())).toBeLessThan(1)
    expect(returnDistributionDistance(learned, truth)).toBeLessThan(0.25 * returnDistributionDistance(meanOnly, truth))
    expect(learned.probabilities.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9)
  })

  it('learns the same values off-policy: any behaviour gives the distribution of the evaluated policy', () => {
    const env = walk()
    const exact = exactReturnDistribution(env, policy)
    const agent = categoricalTd(env, {
      atoms: 41,
      vMin: -15,
      vMax: 10,
      alpha: 0.02,
      policy,
      behaviour: (s) => (s === 0 ? [0.9, 0.1] : [1, 0]),
    })
    const run = trainAgent(env, agent, { episodes: 3000, seed: 5, checkpoints: false })
    expect(Math.abs(returnDistribution(run.agent, 0, 0).mean() - (exact[0]?.[0]?.mean() ?? Number.NaN))).toBeLessThan(1)
  })
})
