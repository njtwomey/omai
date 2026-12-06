import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { randomWalkEnv } from '../../testing/rl-tabular.ts'
import { key } from '../random/index.ts'
import { mdpFromEnv, policyEvaluation, trainAgent } from '../rl/index.ts'
import { discrete } from '../space/index.ts'
import { nStepTd, type TdState, td0, tdLambda } from './tabular.ts'

// A three-state episode 0 -> 1 -> 2 -> end with rewards 1, 2, 3.
const env = { observationSpace: discrete(3), actionSpace: discrete(1) }
const chain = [
  { observation: 0, action: 0, reward: 1, nextObservation: 1, terminated: false, truncated: false },
  { observation: 1, action: 0, reward: 2, nextObservation: 2, terminated: false, truncated: false },
  { observation: 2, action: 0, reward: 3, nextObservation: 2, terminated: true, truncated: false },
]

const run = (agent: ReturnType<typeof nStepTd>, steps: readonly (typeof chain)[number][]): TdState => {
  let s = agent.init(key(0))
  for (const t of steps) s = agent.learn(s, t, key(1))
  return s
}

describe('nStepTd on a short episode, against the returns written out', () => {
  it('n = 2 updates a step two steps later and the rest with truncated returns at the end', () => {
    const s = run(nStepTd(env, { n: 2, alpha: 0.5, gamma: 0.5 }), chain)
    // V(0) = 0.5 (1 + 0.5 * 2) = 1, V(1) = 0.5 (2 + 0.5 * 3) = 1.75 (the termination bootstraps from nothing), V(2) = 0.5 * 3
    expect(Array.from(s.V)).toEqual([1, 1.75, 1.5])
    expect(s.window).toEqual([])
  })

  it('n = Infinity applies every-visit Monte Carlo when the episode ends and not before', () => {
    const agent = nStepTd(env, { n: Number.POSITIVE_INFINITY, alpha: 0.5, gamma: 0.5 })
    const midway = run(agent, chain.slice(0, 2))
    expect(Array.from(midway.V)).toEqual([0, 0, 0])
    expect(midway.window).toHaveLength(2)
    const s = run(agent, chain)
    // G = 1 + 0.5 * 2 + 0.25 * 3 = 2.75, 2 + 0.5 * 3 = 3.5 and 3
    expect(Array.from(s.V)).toEqual([1.375, 1.75, 1.5])
  })

  it('bootstraps from the value of the last state when the episode is truncated, and only then', () => {
    const cut = { ...chain[2], terminated: false, truncated: true } as (typeof chain)[number]
    const agent = nStepTd(env, { n: Number.POSITIVE_INFINITY, alpha: 1, gamma: 0.5, initialValue: 10 })
    const s = run(agent, [...chain.slice(0, 2), cut])
    // the bootstrap is gamma^k V(2) = 10 before any update of the flush: V(0) = 1 + 1 + 0.75 + 0.125 * 10
    expect(s.V[0]).toBeCloseTo(1 + 1 + 0.75 + 1.25, 12)
    const stopped = run(agent, chain)
    expect(stopped.V[0]).toBeCloseTo(2.75, 12)
  })

  it('moves each state with the step size it had when it was visited', () => {
    const agent = nStepTd(env, { n: 2, alpha: 'sample-average', gamma: 1 })
    const step = (observation: number, reward: number, nextObservation: number): (typeof chain)[number] => ({
      observation,
      action: 0,
      reward,
      nextObservation,
      terminated: false,
      truncated: false,
    })
    const s = run(agent, [step(0, 1, 1), step(1, 2, 0), step(0, 1, 1)])
    // state 0 is visited twice, so its steps carry the sizes 1 / 1 and 1 / 2; the first was applied with the first
    // (V(0) = 1 + 2 = 3, then V(1) = 2 + 1 = 3) and the second waits for its return
    expect(Array.from(s.V)).toEqual([3, 3, 0])
    expect(s.window).toEqual([{ s: 0, r: 1, s2: 1, alpha: 0.5 }])
  })

  it('rejects an n that is not a positive integer', () => {
    for (const n of [0, 1.5, -2, Number.NaN]) expect(() => nStepTd(env, { n })).toThrow(/positive integer/)
  })
})

describe('nStepTd agrees with the agents it generalises', () => {
  const transition = fc.record({
    observation: fc.integer({ min: 0, max: 2 }),
    action: fc.constant(0),
    reward: fc.integer({ min: -3, max: 3 }),
    nextObservation: fc.integer({ min: 0, max: 2 }),
    terminated: fc.boolean(),
    truncated: fc.boolean(),
  })

  it('n = 1 is td0 on any stream of transitions that continue one another', () => {
    fc.assert(
      fc.property(
        fc.array(transition, { maxLength: 12 }),
        fc.double({ min: 0.05, max: 1, noNaN: true }),
        (xs, alpha) => {
          // make the stream continue: each step starts where the previous one ended (or at 0 after an end)
          let at = 0
          const steps = xs.map((x) => {
            const t = { ...x, observation: at }
            at = t.terminated || t.truncated ? 0 : t.nextObservation
            return t
          })
          const a = run(nStepTd(env, { n: 1, alpha, gamma: 0.9 }), steps)
          const b = steps.reduce((s, t) => td0(env, { alpha, gamma: 0.9 }).learn(s, t, key(1)), td0(env).init(key(0)))
          return Array.from(a.V).every((v, i) => Math.abs(v - (b.V[i] ?? 0)) < 1e-12)
        },
      ),
    )
  })

  it('n larger than the episode is n = Infinity', () => {
    fc.assert(
      fc.property(fc.array(fc.integer({ min: -3, max: 3 }), { minLength: 1, maxLength: 8 }), (rewards) => {
        const steps = rewards.map((reward, i) => ({
          observation: i % 3,
          action: 0,
          reward,
          nextObservation: (i + 1) % 3,
          terminated: i === rewards.length - 1,
          truncated: false,
        }))
        const a = run(nStepTd(env, { n: 20, alpha: 0.3, gamma: 0.8 }), steps)
        const b = run(nStepTd(env, { n: Number.POSITIVE_INFINITY, alpha: 0.3, gamma: 0.8 }), steps)
        return Array.from(a.V).every((v, i) => v === b.V[i])
      }),
    )
  })
})

describe('nStepTd on the random walk (Sutton and Barto, Example 7.1)', () => {
  const walk = randomWalkEnv()
  const truth = policyEvaluation(mdpFromEnv(walk, 1), new Array<number>(7).fill(0))

  it('converges to the true values for several n, with a step size that decays', () => {
    for (const n of [1, 3, 8, Number.POSITIVE_INFINITY]) {
      const agent = nStepTd(walk, { n, alpha: (k) => 1 / k ** 0.6, gamma: 1 })
      const r = trainAgent(walk, agent, { episodes: 2000, seed: 2, checkpoints: false })
      const error = Math.max(...Array.from(r.agent.V).map((v, i) => Math.abs(v - (truth[i] ?? 0))))
      // the variance of the return grows with n: 0.04 for n = 1, about 0.1 for Monte Carlo
      expect(error).toBeLessThan(0.12)
    }
  })
})

describe('the traces of the last step of an episode', () => {
  it('stay in lastTraces when the episode ends, and z is cleared', () => {
    const agent = tdLambda(env, { alpha: 0.1, gamma: 1, lambda: 0.5 })
    let s = agent.init(key(0))
    for (const t of chain.slice(0, 2)) s = agent.learn(s, t, key(1))
    expect(Array.from(s.lastTraces ?? [])).toEqual(Array.from(s.z ?? []))
    s = agent.learn(s, chain[2] as never, key(1))
    // z(0) = 0.25, z(1) = 0.5 and z(2) = 1 weighted the final TD error, as accumulating traces decay by gamma lambda
    expect(Array.from(s.lastTraces ?? [])).toEqual([0.25, 0.5, 1])
    expect(Array.from(s.z ?? [])).toEqual([0, 0, 0])
  })
})
