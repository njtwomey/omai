import { describe, expect, it } from 'vitest'
import { doublyRobust, ips, snips } from './off-policy.ts'
import {
  type LoggedTrajectory,
  perDecisionIs,
  sequentialDoublyRobust,
  weightedPerDecisionIs,
} from './off-policy-sequential.ts'

// A two-state, two-action task. P[s][a] is the distribution of the next state, r[s][a] the reward. Every step of the
// behaviour policy picks either action with probability 1/2; the target picks action 1 with probability 0.8 in state 0
// and 0.3 in state 1.
const P = [
  [
    [0.75, 0.25],
    [0.25, 0.75],
  ],
  [
    [0.75, 0.25],
    [0.25, 0.75],
  ],
]
const r = [
  [1, 0],
  [0.5, 3],
]
const target = (s: number): number[] => (s === 0 ? [0.2, 0.8] : [0.7, 0.3])
const gamma = 0.9

// The target's value from state 0 over h steps, by the backward recursion written out.
function trueValue(h: number, discount: number): number {
  let V = [0, 0]
  for (let k = 0; k < h; k++) {
    V = [0, 1].map((s) =>
      [0, 1].reduce(
        (acc, a) =>
          acc +
          (target(s)[a] ?? 0) *
            ((r[s]?.[a] ?? 0) + discount * [0, 1].reduce((x, s2) => x + (P[s]?.[a]?.[s2] ?? 0) * (V[s2] ?? 0), 0)),
        0,
      ),
    )
  }
  return V[0] ?? 0
}

// Every 3-step episode from state 0, each repeated 128 times its probability under the behaviour policy: the 128
// episodes are the behaviour distribution exactly, so an unbiased estimator must return the true value, to rounding.
function enumerate(): LoggedTrajectory<number>[] {
  const out: LoggedTrajectory<number>[] = []
  for (let code = 0; code < 32; code++) {
    const a = [code & 1, (code >> 1) & 1, (code >> 2) & 1]
    const s1 = (code >> 3) & 1
    const s2 = (code >> 4) & 1
    const probability = 0.5 * (P[0]?.[a[0] ?? 0]?.[s1] ?? 0) * 0.5 * (P[s1]?.[a[1] ?? 0]?.[s2] ?? 0) * 0.5
    const copies = Math.round(probability * 128)
    const states = [0, s1, s2]
    const episode: LoggedTrajectory<number> = {
      states,
      actions: a,
      rewards: states.map((s, t) => r[s]?.[a[t] ?? 0] ?? 0),
      propensities: [0.5, 0.5, 0.5],
    }
    for (let c = 0; c < copies; c++) out.push(episode)
  }
  return out
}

const data = enumerate()

describe('the logged episodes', () => {
  it('are the behaviour distribution exactly (128 episodes)', () => {
    expect(data).toHaveLength(128)
  })
})

describe('perDecisionIs', () => {
  it('is exact on the whole behaviour distribution, at every horizon and discount', () => {
    for (const discount of [1, gamma]) {
      const est = perDecisionIs(data, target, { gamma: discount })
      expect(est.value).toBeCloseTo(trueValue(3, discount), 12)
      // The running sum of the steps is the estimate of the return truncated at each horizon.
      let running = 0
      for (const [t, v] of est.perStep.entries()) {
        running += v
        expect(running).toBeCloseTo(trueValue(t + 1, discount), 12)
      }
      expect(perDecisionIs(data, target, { gamma: discount, horizon: 2 }).value).toBeCloseTo(trueValue(2, discount), 12)
    }
  })

  it('is the bandit IPS for one-step episodes, with the same standard error', () => {
    const rounds = {
      contexts: [0, 0, 1, 1, 0],
      actions: [1, 0, 1, 0, 1],
      rewards: [1, 0.5, 2, 0, 3],
      propensities: [0.5, 0.25, 0.5, 0.75, 0.5],
    }
    const episodes = rounds.contexts.map((c, i) => ({
      states: [c],
      actions: [rounds.actions[i] ?? 0],
      rewards: [rounds.rewards[i] ?? 0],
      propensities: [rounds.propensities[i] ?? 1],
    }))
    const a = perDecisionIs(episodes, target)
    const b = ips(rounds, target)
    expect(a.value).toBeCloseTo(b.value, 12)
    expect(a.standardError).toBeCloseTo(b.standardError ?? Number.NaN, 12)
    expect(weightedPerDecisionIs(episodes, target).value).toBeCloseTo(snips(rounds, target).value, 12)
  })

  it('gives the mean discounted return when the target is the behaviour policy', () => {
    const same = perDecisionIs(data, () => [0.5, 0.5], { gamma })
    const returns = data.map((d) => d.rewards.reduce((acc, x, t) => acc + gamma ** t * x, 0))
    expect(same.value).toBeCloseTo(returns.reduce((a, b) => a + b, 0) / returns.length, 12)
    expect(weightedPerDecisionIs(data, () => [0.5, 0.5], { gamma }).value).toBeCloseTo(same.value, 12)
  })

  it('has the standard error of the per-episode estimates', () => {
    const small = [
      { states: [0, 1], actions: [1, 1], rewards: [1, 2], propensities: [0.5, 0.5] },
      { states: [0, 0], actions: [0, 1], rewards: [5, 3], propensities: [0.5, 0.5] },
    ]
    const est = perDecisionIs(small, () => [0, 1])
    // Ratios [2, 4] and [0, 0]: per-episode estimates 2 * 1 + 4 * 2 = 10 and 0; sd 10 / sqrt(2), over sqrt(2).
    expect(est.perStep).toEqual([1, 4])
    expect(est.value).toBe(5)
    expect(est.standardError).toBeCloseTo(5, 12)
  })

  it('lets a shorter episode earn nothing after its end and, weighted, keep its last weight', () => {
    const mixed = [
      { states: [0, 0], actions: [1, 1], rewards: [1, 2], propensities: [0.5, 0.5] },
      { states: [0], actions: [1], rewards: [4], propensities: [0.5] },
    ]
    const always = () => [0, 1]
    expect(perDecisionIs(mixed, always).perStep).toEqual([5, 4])
    expect(perDecisionIs(mixed, always, { gamma: 0.5 }).perStep).toEqual([5, 2])
    // Weights at step 1: 4 and (the ended episode's last weight) 2; only the first has a reward.
    const weighted = weightedPerDecisionIs(mixed, always)
    expect(weighted.perStep[0]).toBeCloseTo(2.5, 12)
    expect(weighted.perStep[1]).toBeCloseTo(8 / 6, 12)
    expect(perDecisionIs(mixed, always, { horizon: 1 }).perStep).toEqual([5])
  })

  it('refuses malformed logs', () => {
    const ok = { states: [0], actions: [1], rewards: [1], propensities: [0.5] }
    expect(() => perDecisionIs([], target)).toThrow(/no logged trajectories/)
    expect(() => perDecisionIs([{ ...ok, states: [] }], target)).toThrow(/different lengths/)
    expect(() => perDecisionIs([{ states: [], actions: [], rewards: [], propensities: [] }], target)).toThrow(
      /no steps/,
    )
    expect(() => perDecisionIs([{ ...ok, propensities: [0] }], target)).toThrow(/propensities must be in \(0, 1\]/)
    expect(() => perDecisionIs([ok], target, { horizon: 0 })).toThrow(/positive integer/)
    expect(() => weightedPerDecisionIs([ok], () => [1, 0])).toThrow(/at step 0/)
  })
})

describe('sequentialDoublyRobust', () => {
  it('is exact on the whole behaviour distribution for any model, a poor one included', () => {
    const models = [
      () => 0,
      (s: number, a: number, t: number) => 7 * s - 3 * a + 2 * t,
      (s: number, a: number) => (r[s]?.[a] ?? 0) + 1,
    ]
    for (const model of models) {
      const est = sequentialDoublyRobust(data, target, model, { gamma })
      expect(est.value).toBeCloseTo(trueValue(3, gamma), 10)
      expect(sequentialDoublyRobust(data, target, model, { gamma, horizon: 2 }).value).toBeCloseTo(
        trueValue(2, gamma),
        10,
      )
    }
  })

  it('has less spread than per-decision importance sampling when the model is the exact action values', () => {
    // The exact action values over the steps left, by the recursion; with them the only noise left is the next state.
    const exact = (s: number, a: number, t: number): number => {
      const left = 3 - t
      let V = [0, 0]
      for (let k = 0; k < left - 1; k++) {
        V = [0, 1].map((x) =>
          [0, 1].reduce(
            (acc, b) =>
              acc +
              (target(x)[b] ?? 0) *
                ((r[x]?.[b] ?? 0) + gamma * [0, 1].reduce((y, z) => y + (P[x]?.[b]?.[z] ?? 0) * (V[z] ?? 0), 0)),
            0,
          ),
        )
      }
      return (
        (r[s]?.[a] ?? 0) + gamma * (left > 1 ? [0, 1].reduce((y, z) => y + (P[s]?.[a]?.[z] ?? 0) * (V[z] ?? 0), 0) : 0)
      )
    }
    const dr = sequentialDoublyRobust(data, target, exact, { gamma })
    const pdis = perDecisionIs(data, target, { gamma })
    expect(dr.value).toBeCloseTo(pdis.value, 10)
    expect(dr.standardError ?? Number.POSITIVE_INFINITY).toBeLessThan((pdis.standardError ?? 0) * 0.6)
  })

  it('has no spread at all when the task is deterministic and the model exact', () => {
    // Action a moves to state a and pays (1 if a else 0.2) plus the state it left; every episode starts in state 0.
    const reward = (s: number, a: number): number => (a === 1 ? 1 : 0.2) + s
    const pi = [0.3, 0.7]
    const stepValue = (s: number): number => pi.reduce((acc, p, a) => acc + p * reward(s, a), 0)
    const exact = (s: number, a: number, t: number): number => reward(s, a) + (t === 0 ? 0.9 * stepValue(a) : 0)
    const episodes = [0, 1].flatMap((a0) =>
      [0, 1].map((a1) => ({
        states: [0, a0],
        actions: [a0, a1],
        rewards: [reward(0, a0), reward(a0, a1)],
        propensities: [0.5, 0.5],
      })),
    )
    const dr = sequentialDoublyRobust(episodes, () => pi, exact, { gamma: 0.9 })
    const truth = stepValue(0) + 0.9 * pi.reduce((acc, p, a) => acc + p * stepValue(a), 0)
    expect(dr.value).toBeCloseTo(truth, 12)
    expect(dr.standardError ?? 1).toBeLessThan(1e-12)
    expect(perDecisionIs(episodes, () => pi, { gamma: 0.9 }).standardError ?? 0).toBeGreaterThan(0.01)
  })

  it('is the bandit doubly robust estimate for one-step episodes, and the mean return for a constant model on-policy', () => {
    const rounds = {
      contexts: [0, 0, 1, 1, 0],
      actions: [1, 0, 1, 0, 1],
      rewards: [1, 0.5, 2, 0, 3],
      propensities: [0.5, 0.25, 0.5, 0.75, 0.5],
    }
    const episodes = rounds.contexts.map((c, i) => ({
      states: [c],
      actions: [rounds.actions[i] ?? 0],
      rewards: [rounds.rewards[i] ?? 0],
      propensities: [rounds.propensities[i] ?? 1],
    }))
    const q = (s: number, a: number): number => 0.3 * s + 0.7 * a
    expect(sequentialDoublyRobust(episodes, target, q).value).toBeCloseTo(doublyRobust(rounds, target, q).value, 12)
    const onPolicy = sequentialDoublyRobust(
      data,
      () => [0.5, 0.5],
      () => 4.5,
      { gamma },
    )
    const returns = data.map((d) => d.rewards.reduce((acc, x, t) => acc + gamma ** t * x, 0))
    expect(onPolicy.value).toBeCloseTo(returns.reduce((a, b) => a + b, 0) / returns.length, 12)
  })
})
