import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { arange, tensor, toFlat } from '../tensor/index.ts'
import { policyEvaluation, qFromV, type TabularMdp, tabularMdp } from './mdp.ts'
import {
  actionSuccessorFeatures,
  actionSuccessorTd,
  gpi,
  type SuccessorStep,
  successorFeatures,
  successorMatrix,
  successorTd,
} from './successor.ts'

// A ring of four states: action 0 steps clockwise, action 1 counter-clockwise, action 2 stays; no ends.
const ring = (gamma: number): TabularMdp => {
  const to = (s: number, a: number): number => (a === 0 ? (s + 1) % 4 : a === 1 ? (s + 3) % 4 : s)
  const row = (s: number, a: number): number[] => toFlat(tensor([0, 1, 2, 3].map((t) => (t === to(s, a) ? 1 : 0))))
  return tabularMdp({
    transitions: [0, 1, 2, 3].map((s) => [0, 1, 2].map((a) => row(s, a))),
    rewards: [0, 1, 2, 3].map(() => [0, 0, 0]),
    gamma,
  })
}

// Two states, one action: 0 goes on to 1, and every step from 1 ends the episode (a table tabularMdp cannot write, since
// its absorbing states end the step into them).
const ending = (): TabularMdp => ({
  nStates: 2,
  nActions: 1,
  transitions: Float64Array.of(0, 1, 0, 0),
  terminal: Float64Array.of(0, 1),
  rewards: new Float64Array(2),
  initial: Float64Array.of(1, 0),
  gamma: 0.5,
})

const close = (got: readonly (readonly number[])[], want: readonly (readonly number[])[], digits = 9): void => {
  expect(got.length).toBe(want.length)
  for (const [i, row] of want.entries())
    for (const [j, v] of row.entries()) expect(got[i]?.[j] ?? Number.NaN).toBeCloseTo(v, digits)
}

describe('successorMatrix', () => {
  it('equals the discounted sum of powers of the transition matrix written out', () => {
    const mdp = ring(0.8)
    const policy = [
      [0.5, 0.25, 0.25],
      [1, 0, 0],
      [0, 0.5, 0.5],
      [0.2, 0.2, 0.6],
    ]
    // P_pi by definition, then the Neumann series sum_t gamma^t P^t to 400 terms.
    const P = [0, 1, 2, 3].map((s) =>
      [0, 1, 2, 3].map(
        (t) => policy[s]?.reduce((acc, p, a) => acc + p * (mdp.transitions[(s * 3 + a) * 4 + t] ?? 0), 0) ?? 0,
      ),
    )
    let power: number[][] = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1 : 0)))
    const total = power.map((r) => [...r])
    for (let k = 1; k < 400; k++) {
      power = power.map((r) => [0, 1, 2, 3].map((j) => r.reduce((acc, x, m) => acc + x * (P[m]?.[j] ?? 0), 0)))
      for (const [i, r] of power.entries())
        for (const [j, x] of r.entries()) (total[i] as number[])[j] = (total[i]?.[j] ?? 0) + 0.8 ** k * x
    }
    close(successorMatrix(mdp, policy, 0.8), total, 10)
  })

  it('has rows that sum to 1 / (1 - gamma) when nothing ends, and takes a deterministic policy', () => {
    const M = successorMatrix(ring(0.9), [0, 0, 1, 2], 0.9)
    for (const row of M) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(10, 9)
  })

  it('treats episode ends by the chosen rule', () => {
    const mdp = ending()
    const g = 0.5
    close(successorMatrix(mdp, [0, 0], g), [
      [1, g],
      [0, 1],
    ])
    close(successorMatrix(mdp, [0, 0], g, { terminal: 'ignore' }), [
      [1, g],
      [0, 1],
    ])
    // The ending of state 1 holds the walker there: it is visited for ever.
    close(successorMatrix(mdp, [0, 0], g, { terminal: 'absorb' }), [
      [1, g / (1 - g)],
      [0, 1 / (1 - g)],
    ])
    // The ending restarts the walk from state 0: a cycle 0 -> 1 -> 0.
    close(successorMatrix(mdp, [0, 0], g, { terminal: 'restart' }), [
      [1 / (1 - g * g), g / (1 - g * g)],
      [g / (1 - g * g), 1 / (1 - g * g)],
    ])
  })

  it('validates the policy', () => {
    expect(() => successorMatrix(ring(0.5), [0, 0], 0.5)).toThrow(/rows/)
    expect(() =>
      successorMatrix(
        ring(0.5),
        [
          [1, 0],
          [1, 0],
          [1, 0],
          [1, 0],
        ],
        0.5,
      ),
    ).toThrow(/actions/)
  })
})

describe('successor features and generalised policy improvement', () => {
  const mdp = ring(0.9)
  const phi = [
    [1, 0],
    [0, 1],
    [1, 1],
    [0, 0],
  ]
  const w = [2, -1]
  const dotW = (v: readonly number[]): number => (v[0] ?? 0) * (w[0] ?? 0) + (v[1] ?? 0) * (w[1] ?? 0)
  // The reward is r(s) = phi(s) . w for whatever action is taken.
  const reward = (m: TabularMdp): TabularMdp => ({
    ...m,
    rewards: Float64Array.from(
      [0, 1, 2, 3].flatMap((s) => [0, 1, 2].map(() => (phi[s]?.[0] ?? 0) * 2 - (phi[s]?.[1] ?? 0))),
    ),
  })
  const policies = [
    [0, 0, 0, 0],
    [1, 1, 1, 1],
    [2, 2, 2, 2],
  ]

  it('give the value of every linear reward as psi . w', () => {
    for (const policy of policies) {
      const psi = successorFeatures(mdp, policy, 0.9, phi)
      const v = policyEvaluation(reward(mdp), policy)
      for (const [s, row] of psi.entries()) expect(dotW(row)).toBeCloseTo(v[s] ?? 0, 9)
    }
  })

  it('give the action values as psi(s, a) . w', () => {
    const policy = [0, 1, 2, 0]
    const psi = actionSuccessorFeatures(mdp, policy, 0.9, phi)
    const q = qFromV(reward(mdp), policyEvaluation(reward(mdp), policy), 0.9)
    // Q(s, a) = r(s) + gamma sum P V, which is exactly psi(s, a) . w.
    for (const [s, rows] of psi.entries())
      for (const [a, vec] of rows.entries()) expect(dotW(vec)).toBeCloseTo(q[s]?.[a] ?? 0, 9)
  })

  it('gpi picks the action with the best value over the policies, and improves on each of them', () => {
    const tables = policies.map((p) => actionSuccessorFeatures(mdp, p, 0.9, phi))
    const choice = gpi(tables, w)
    const target = reward(mdp)
    const q = policies.map((p) => qFromV(target, policyEvaluation(target, p), 0.9))
    for (let s = 0; s < 4; s++) {
      const best = Math.max(...q.flatMap((m) => m[s] ?? []))
      expect(q.map((m) => m[s]?.[choice[s] ?? 0] ?? 0).reduce((a, b) => Math.max(a, b), -Infinity)).toBeCloseTo(best, 9)
    }
    const v = policyEvaluation(target, choice)
    for (const p of policies)
      for (const [s, x] of policyEvaluation(target, p).entries()) expect(v[s] ?? 0).toBeGreaterThanOrEqual(x - 1e-9)
  })

  it('checks the shapes it is given', () => {
    expect(() => gpi([], [1])).toThrow(/at least one/)
    expect(() => gpi([[[[1]]]], [1, 2])).toThrow(/tables must be/)
    expect(() => successorFeatures(mdp, [0, 0, 0, 0], 0.9, [[1]])).toThrow(/rows/)
  })
})

describe('temporal-difference learning of the successor representation', () => {
  const cycle = (n: number): SuccessorStep[] => toFlat(arange(n)).map((t) => [t % 3, (t + 1) % 3] as const)
  const triangle = tabularMdp({
    transitions: [[[0, 1, 0]], [[0, 0, 1]], [[1, 0, 0]]],
    rewards: [[0], [0], [0]],
    gamma: 0.5,
  })

  it('reaches the exact matrix along a deterministic cycle', () => {
    close(successorTd(cycle(300), 3, { gamma: 0.5, alpha: 0.5 }), successorMatrix(triangle, [0, 0, 0], 0.5), 6)
  })

  it('learns successor features, and starts from a given table', () => {
    const phi = [
      [1, 0],
      [0, 2],
      [1, 1],
    ]
    close(
      successorTd(cycle(300), 3, { gamma: 0.5, alpha: 0.5, features: phi }),
      successorFeatures(triangle, [0, 0, 0], 0.5, phi),
      6,
    )
    const exact = successorMatrix(triangle, [0, 0, 0], 0.5)
    close(successorTd(cycle(3), 3, { gamma: 0.5, alpha: 0.5, initial: exact }), exact, 12)
  })

  it('approaches the exact matrix on sampled steps of a random walk', () => {
    const mdp = ring(0.7)
    const policy = [
      [0.4, 0.4, 0.2],
      [0.4, 0.4, 0.2],
      [0.4, 0.4, 0.2],
      [0.4, 0.4, 0.2],
    ]
    const n = 6000
    const u = uniform(key(5), [2 * n]).data
    let s = 0
    const steps: SuccessorStep[] = []
    for (let t = 0; t < n; t++) {
      const a = (u[2 * t] ?? 0) < 0.4 ? 0 : (u[2 * t] ?? 0) < 0.8 ? 1 : 2
      const next = a === 0 ? (s + 1) % 4 : a === 1 ? (s + 3) % 4 : s
      steps.push([s, next])
      s = next
    }
    const M = successorTd(steps, 4, { gamma: 0.7, alpha: 0.02 })
    const exact = successorMatrix(mdp, policy, 0.7)
    for (const [i, row] of exact.entries())
      for (const [j, x] of row.entries()) expect(Math.abs((M[i]?.[j] ?? 0) - x)).toBeLessThan(0.2)
  })

  it('follows the end rule, matching the exact matrix of the same rule', () => {
    const mdp = ending()
    // Episodes: 0 -> 1, then the end from state 1, over and over.
    const steps: SuccessorStep[] = toFlat(arange(600)).flatMap(
      () =>
        [
          [0, 1],
          [1, 1, true],
        ] as SuccessorStep[],
    )
    for (const terminal of ['ignore', 'absorb', 'restart'] as const)
      close(
        successorTd(steps, 2, { gamma: 0.5, alpha: 0.5, terminal, start: [1, 0] }),
        successorMatrix(mdp, [0, 0], 0.5, { terminal }),
        6,
      )
  })

  it('learns action-conditioned features of a policy from steps that do not follow it', () => {
    const mdp = tabularMdp({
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
        [0, 0],
        [0, 0],
      ],
      terminalStates: [1],
      gamma: 0.5,
    })
    const phi = [[1], [0]]
    const steps = toFlat(arange(400)).flatMap(
      () =>
        [
          [0, 0, 0],
          [0, 1, 1, true],
        ] as const,
    )
    const policy = [
      [1, 0],
      [1, 0],
    ]
    const got = actionSuccessorTd(steps, 2, { gamma: 0.5, alpha: 0.5, nActions: 2, policy, features: phi })
    const want = actionSuccessorFeatures(mdp, [0, 0], 0.5, phi)
    expect(got[0]?.[0]?.[0]).toBeCloseTo(want[0]?.[0]?.[0] ?? 0, 6)
    expect(got[0]?.[1]?.[0]).toBeCloseTo(want[0]?.[1]?.[0] ?? 0, 6)
  })

  it('rejects a state out of range and mismatched tables', () => {
    expect(() => successorTd([[0, 5]], 3, { gamma: 0.5, alpha: 0.5 })).toThrow(/not in 0/)
    expect(() => successorTd([], 3, { gamma: 0.5, alpha: 0.5, features: [[1]] })).toThrow(/rows/)
    expect(() => successorTd([], 3, { gamma: 0.5, alpha: 0.5, initial: [[0]] })).toThrow(/by/)
    expect(() => actionSuccessorTd([[0, 3, 0]], 2, { gamma: 0.5, alpha: 0.5, nActions: 2 })).toThrow(/out of range/)
  })
})
