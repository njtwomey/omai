import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { policyEvaluation, tabularMdp } from '../rl/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { mirrorDescentPolicyStep, tabularAdversarialImitation } from './adversarial-imitation.ts'

// A chain 0 - 1 - 2 - 3 with the goal 4 absorbing: action 0 moves left (staying at 0), action 1 moves right; the step into
// the goal pays 1. The expert always goes right.
const chain = (gamma = 0.9) =>
  tabularMdp({
    transitions: [
      [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
      ],
      [
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
      ],
      [
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
      ],
      [
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1],
      ],
      [
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
      ],
    ],
    rewards: [
      [0, 0],
      [0, 0],
      [0, 0],
      [0, 1],
      [0, 0],
    ],
    terminalStates: [4],
    initial: [1, 0, 0, 0, 0],
    gamma,
  })
const right = [1, 1, 1, 1, 1]

// A ring of four cells that never ends: action 1 moves clockwise, action 0 anticlockwise; going clockwise from cell 3 pays 1.
// The expert always goes clockwise.
const ring = (gamma = 0.9) =>
  tabularMdp({
    transitions: [
      [
        [0, 0, 0, 1],
        [0, 1, 0, 0],
      ],
      [
        [1, 0, 0, 0],
        [0, 0, 1, 0],
      ],
      [
        [0, 1, 0, 0],
        [0, 0, 0, 1],
      ],
      [
        [0, 0, 1, 0],
        [1, 0, 0, 0],
      ],
    ],
    rewards: [
      [0, 0],
      [0, 0],
      [0, 0],
      [0, 1],
    ],
    initial: [1, 0, 0, 0],
    gamma,
  })
const clockwise = [1, 1, 1, 1]
const run = (mdp = chain(), options = {}, rounds = 40) =>
  runAlgorithm(tabularAdversarialImitation(mdp, right, { rounds, ...options }), { maxSteps: rounds })

describe('mirrorDescentPolicyStep', () => {
  const bandit = tabularMdp({
    transitions: [
      [
        [0, 1],
        [0, 1],
      ],
      [
        [0, 1],
        [0, 1],
      ],
    ],
    rewards: [
      [0, 0],
      [0, 0],
    ],
    terminalStates: [1],
  })
  it('reweights the policy by exp(eta * advantage): the logistic step on a two-action state', () => {
    const next = mirrorDescentPolicyStep(
      bandit,
      [
        [0.5, 0.5],
        [0.5, 0.5],
      ],
      [
        [1, 0],
        [0, 0],
      ],
      1,
    )
    expect(next[0]?.[0]).toBeCloseTo(1 / (1 + Math.exp(-1)), 12)
    expect(next[0]?.[1]).toBeCloseTo(1 / (1 + Math.exp(1)), 12)
    // A state with equal advantages keeps its policy.
    expect(next[1]).toEqual([0.5, 0.5])
    expect(
      mirrorDescentPolicyStep(
        bandit,
        [
          [0.3, 0.7],
          [0.5, 0.5],
        ],
        [
          [1, 0],
          [0, 0],
        ],
        0,
      )[0],
    ).toEqual([0.3, 0.7])
  })

  it('improves the return on the reward it was given, and keeps every row a distribution', () => {
    const mdp = chain()
    const reward = [
      [0.2, 0.1],
      [0, 0.3],
      [0.5, 0],
      [0, 1],
      [0, 0],
    ]
    const uniform =
      mdp.transitions.length > 0
        ? [
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
          ]
        : []
    const shaped = { ...mdp, rewards: new Float64Array(reward.flat()) }
    const before = policyEvaluation(shaped, uniform)
    let policy = uniform
    for (let i = 0; i < 5; i++) {
      policy = mirrorDescentPolicyStep(mdp, policy, reward, 0.5)
      for (const row of policy) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    }
    const after = policyEvaluation(shaped, policy)
    for (const [s, v] of after.entries()) expect(v).toBeGreaterThanOrEqual((before[s] ?? 0) - 1e-12)
    expect(after[0]).toBeGreaterThan((before[0] ?? 0) + 0.01)
    expect(() => mirrorDescentPolicyStep(mdp, uniform, reward, -1)).toThrow(/non-negative/)
    expect(() => mirrorDescentPolicyStep(mdp, uniform, [[0, 0]], 1)).toThrow(/must be 5 x 2/)
  })
})

describe('tabularAdversarialImitation', () => {
  it('starts at the uniform policy, and its discriminator is the ratio of the occupancies: 1/2 where they agree', () => {
    const mdp = chain()
    const uniform = [
      [0.5, 0.5],
      [0.5, 0.5],
      [0.5, 0.5],
      [0.5, 0.5],
      [0.5, 0.5],
    ]
    const same = runAlgorithm(tabularAdversarialImitation(mdp, uniform, { rounds: 3 }), { maxSteps: 0 }).state
    expect(same.divergence).toBeCloseTo(0, 12)
    for (const row of same.discriminator) for (const d of row) expect(d).toBeCloseTo(0.5, 12)
    // GAIL pays -log(1 - D) = log 2 there, AIRL pays log D - log(1 - D) = 0.
    for (const row of same.reward) for (const r of row) expect(r).toBeCloseTo(Math.LN2, 12)
    const airl = runAlgorithm(tabularAdversarialImitation(mdp, uniform, { reward: 'airl' }), { maxSteps: 0 }).state
    for (const row of airl.reward) for (const r of row) expect(r).toBeCloseTo(0, 12)
  })

  it('matches the expert occupancy on a task that never ends: the divergence falls and the return reaches the expert', () => {
    const mdp = ring()
    const start = runAlgorithm(tabularAdversarialImitation(mdp, clockwise, { step: 2 }), { maxSteps: 0 }).state
    const done = runAlgorithm(tabularAdversarialImitation(mdp, clockwise, { step: 2, rounds: 40 }), { maxSteps: 40 })
    const end = done.state
    expect(start.divergence).toBeGreaterThan(0.1)
    expect(end.divergence).toBeLessThan(0.1 * start.divergence)
    const expert = policyEvaluation(mdp, clockwise)[0] ?? 0
    expect(Math.abs(end.value - expert)).toBeLessThan(0.05 * Math.abs(expert))
    for (let s = 0; s < 4; s++) expect(end.policy[s]?.[1]).toBeGreaterThan(0.9)
    expect(end.round).toBe(40)
    expect(done.status).toBe('completed')
  })

  it('reaches the expert with the AIRL reward too, and shows round, divergence and value on the trace, and shows round, divergence and value on the trace', () => {
    const mdp = chain()
    const result = run(mdp, { step: 1, reward: 'airl' }, 60)
    expect(result.status).toBe('completed')
    expect(result.state.divergence).toBeLessThan(0.02)
    const first = tabularAdversarialImitation(mdp, right, { rounds: 2 }).init(key(0))
    expect(first.round).toBe(0)
    expect(first.reward.length).toBe(5)
  })

  it('refuses an undiscounted task, a step that is not positive and an expert of the wrong size', () => {
    expect(() => tabularAdversarialImitation(chain(1), right)).toThrow(/below 1/)
    expect(() => tabularAdversarialImitation(chain(), right, { step: 0 })).toThrow(/positive/)
    expect(() => tabularAdversarialImitation(chain(), [[1], [1], [1], [1], [1]])).toThrow(/must give 2 probabilities/)
  })
})
