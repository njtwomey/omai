import { describe, expect, it } from 'vitest'
import { add, mul, oneHot, sub, type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { lagrangeStep, primalDualPolicyGradientAlgorithm, solveConstrainedMdp } from './constrained.ts'
import { occupancyMeasure, policyEvaluation, type TabularMdp, tabularMdp, valueIteration } from './mdp.ts'

// A small hazard grid, 4 x 3: start in the bottom-left, goal in the bottom-right (it pays 1 and ends the episode), a
// hazard wall of two cells in the middle (cost 1 for landing there) with the top row open. Moves slip sideways.
const COLS = 4
const ROWS = 3
const N = COLS * ROWS
const GOAL = COLS - 1
const HAZARDS = [1, 5]
const MOVES: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]

function moveFrom(s: number, m: number): number {
  const c = (s % COLS) + (MOVES[m]?.[0] ?? 0)
  const r = Math.floor(s / COLS) + (MOVES[m]?.[1] ?? 0)
  return c < 0 || c >= COLS || r < 0 || r >= ROWS ? s : r * COLS + c
}

function grid(slip: number, gamma: number): { reward: TabularMdp; cost: TabularMdp } {
  const cell = (s: number): Tensor => oneHot(s, N) as Tensor
  const transitions: number[][][] = []
  const r: number[][] = []
  const c: number[][] = []
  for (let s = 0; s < N; s++) {
    const rows: number[][] = []
    const rs: number[] = []
    const cs: number[] = []
    for (let a = 0; a < 4; a++) {
      const intended = mul(1 - slip, cell(moveFrom(s, a)))
      const sideways = mul(slip / 2, add(cell(moveFrom(s, (a + 1) % 4)), cell(moveFrom(s, (a + 3) % 4))))
      const p = toFlat(s === GOAL ? cell(s) : add(intended, sideways))
      rows.push(p)
      rs.push(s === GOAL ? 0 : (p[GOAL] ?? 0))
      cs.push(s === GOAL ? 0 : HAZARDS.reduce((acc, h) => acc + (p[h] ?? 0), 0))
    }
    transitions.push(rows)
    r.push(rs)
    c.push(cs)
  }
  const spec = { transitions, terminalStates: [GOAL], initial: toFlat(cell(0)), gamma }
  return { reward: tabularMdp({ ...spec, rewards: r }), cost: tabularMdp({ ...spec, rewards: c }) }
}

const start = (mdp: TabularMdp, policy: number[][]): number => policyEvaluation(mdp, policy)[0] ?? 0

describe('solveConstrainedMdp', () => {
  const { reward, cost } = grid(0.1, 0.9)
  const free = valueIteration(reward)
  const freeCost = start(
    cost,
    free.policy.map((a) => [0, 1, 2, 3].map((b) => (b === a ? 1 : 0))),
  )

  it('with a slack limit gives the unconstrained optimum and a zero multiplier', () => {
    const r = solveConstrainedMdp(reward, [cost], [freeCost + 1])
    expect(r.feasible).toBe(true)
    expect(r.reward).toBeCloseTo(free.V[0] ?? 0, 9)
    expect(r.multipliers[0]).toBe(0)
    expect(r.costs[0]).toBeLessThanOrEqual(freeCost + 1)
  })

  it('agrees with exact evaluation of its own policy and meets a binding limit', () => {
    const limit = 0.5 * freeCost
    const r = solveConstrainedMdp(reward, [cost], [limit])
    expect(r.feasible).toBe(true)
    expect(r.costs[0]).toBeCloseTo(limit, 9)
    expect(start(reward, r.policy)).toBeCloseTo(r.reward, 9)
    expect(start(cost, r.policy)).toBeCloseTo(r.costs[0] ?? 0, 9)
    expect(r.reward).toBeLessThan(free.V[0] ?? 0)
    expect((r.multipliers[0] ?? 0) > 0).toBe(true)
    // The occupancy is the policy's own discounted occupancy.
    const own = occupancyMeasure(reward, r.policy).stateAction
    for (let s = 0; s < N; s++)
      for (let a = 0; a < 4; a++) expect(r.occupancy[s]?.[a] ?? 0).toBeCloseTo(own[s]?.[a] ?? 0, 9)
  })

  it('has a multiplier equal to the slope of the reward in the limit, and strong duality', () => {
    const limit = 0.5 * freeCost
    const h = 1e-4
    const up = solveConstrainedMdp(reward, [cost], [limit + h])
    const down = solveConstrainedMdp(reward, [cost], [limit - h])
    const r = solveConstrainedMdp(reward, [cost], [limit])
    const lambda = r.multipliers[0] ?? 0
    expect((up.reward - down.reward) / (2 * h)).toBeCloseTo(lambda, 5)
    // The best unconstrained policy for r - lambda c, plus lambda d, is the constrained optimum.
    const penalised = { ...reward, rewards: Float64Array.from(toFlat(sub(reward.rewards, mul(lambda, cost.rewards)))) }
    expect((valueIteration(penalised).V[0] ?? 0) + lambda * limit).toBeCloseTo(r.reward, 7)
  })

  it('is infeasible below the smallest achievable cost, and respects two limits at once', () => {
    expect(solveConstrainedMdp(reward, [cost], [-0.01]).feasible).toBe(false)
    const second = Array.from({ length: N }, (_, s) =>
      Array.from({ length: 4 }, (_, a) => (s === 0 && a === 0 ? 1 : 0)),
    )
    const r = solveConstrainedMdp(reward, [cost, second], [0.5 * freeCost, 0.2])
    expect(r.feasible).toBe(true)
    expect(r.costs[0]).toBeLessThanOrEqual(0.5 * freeCost + 1e-9)
    expect(r.costs[1]).toBeLessThanOrEqual(0.2 + 1e-9)
    // Complementary slackness: a limit with a positive multiplier is met with equality.
    for (const [i, m] of r.multipliers.entries())
      if (m > 1e-9) expect(r.costs[i]).toBeCloseTo([0.5 * freeCost, 0.2][i] ?? 0, 9)
  })

  it('returns a randomised policy when the limit binds between two routes', () => {
    const r = solveConstrainedMdp(reward, [cost], [0.5 * freeCost])
    expect(r.policy.some((row) => row.filter((p) => p > 1e-6).length > 1)).toBe(true)
  })

  it('checks its inputs', () => {
    expect(() => solveConstrainedMdp(reward, [cost], [])).toThrow(/limits/)
    expect(() => solveConstrainedMdp(reward, [[[0]]], [1])).toThrow(/must be/)
  })
})

describe('primalDualPolicyGradientAlgorithm', () => {
  const { reward, cost } = grid(0.1, 0.9)
  const freeCost = start(
    cost,
    valueIteration(reward).policy.map((a) => [0, 1, 2, 3].map((b) => (b === a ? 1 : 0))),
  )
  const limit = 0.5 * freeCost
  const optimum = solveConstrainedMdp(reward, [cost], [limit])

  it('follows the exact natural policy-gradient recursion', () => {
    // A literal restatement: multiply each probability by exp(eta A_L / (1 - gamma)), renormalise, then step lambda.
    const policyRate = 0.3
    const dualRate = 0.4
    let policy: number[][] = Array.from({ length: N }, () => [0.25, 0.25, 0.25, 0.25])
    let lambda = 0
    const alg = primalDualPolicyGradientAlgorithm(reward, cost, { limit, policyRate, dualRate })
    for (let k = 0; k < 5; k++) {
      const s = runAlgorithm(alg, { maxSteps: k }).state
      expect(s.lambda).toBeCloseTo(lambda, 12)
      for (let i = 0; i < N; i++)
        for (let a = 0; a < 4; a++) expect(s.policy[i]?.[a] ?? 0).toBeCloseTo(policy[i]?.[a] ?? 0, 10)
      const vr = policyEvaluation(reward, policy)
      const vc = policyEvaluation(cost, policy)
      const q = (m: TabularMdp, v: number[], i: number, a: number): number => {
        let future = 0
        for (let t = 0; t < N; t++) future += (m.transitions[(i * 4 + a) * N + t] ?? 0) * (v[t] ?? 0)
        return (m.rewards[i * 4 + a] ?? 0) + 0.9 * future
      }
      const jc = vc[0] ?? 0
      policy = policy.map((row, i) => {
        const w = row.map(
          (p, a) =>
            p *
            Math.exp(
              (policyRate / 0.1) *
                (q(reward, vr, i, a) - lambda * q(cost, vc, i, a) - (vr[i] ?? 0) + lambda * (vc[i] ?? 0)),
            ),
        )
        const total = w.reduce((x, y) => x + y, 0)
        return w.map((x) => x / total)
      })
      lambda = Math.max(0, lambda + dualRate * (jc - limit))
    }
  })

  it('has running averages that approach the constrained optimum', () => {
    const alg = primalDualPolicyGradientAlgorithm(reward, cost, { limit, policyRate: 0.05, dualRate: 0.2 })
    const s = runAlgorithm(alg, { maxSteps: 400 }).state
    expect(s.iteration).toBe(400)
    expect(Math.abs(s.averageCost - limit)).toBeLessThan(0.05 * Math.max(limit, 0.1))
    expect(s.averageReward).toBeGreaterThan(optimum.reward - 0.05)
    expect(s.averageReward).toBeLessThan(optimum.reward + 0.05)
    expect(s.lambda).toBeGreaterThan(0)
  })

  it('keeps the multiplier at zero and finds the unconstrained optimum when the limit is slack', () => {
    const alg = primalDualPolicyGradientAlgorithm(reward, cost, { limit: freeCost + 5, policyRate: 0.5, dualRate: 0.5 })
    const s = runAlgorithm(alg, { maxSteps: 150 }).state
    expect(s.lambda).toBe(0)
    expect(s.reward).toBeCloseTo(valueIteration(reward).V[0] ?? 0, 3)
  })

  it('takes a projected step that stays on the simplex and improves the Lagrangian without a dual step', () => {
    const alg = primalDualPolicyGradientAlgorithm(reward, cost, {
      limit,
      policyRate: 0.02,
      dualRate: 0,
      lambda0: 0.5,
      update: 'projected',
    })
    let previous = Number.NEGATIVE_INFINITY
    let s = runAlgorithm(alg, { maxSteps: 0 }).state
    for (let k = 1; k <= 20; k++) {
      s = runAlgorithm(alg, { maxSteps: k }).state
      for (const row of s.policy) {
        expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
        expect(Math.min(...row)).toBeGreaterThanOrEqual(0)
      }
      const now = s.reward - 0.5 * s.cost
      expect(now).toBeGreaterThanOrEqual(previous - 1e-12)
      previous = now
    }
    expect(s.lambda).toBe(0.5)
  })

  it('runs with PID control of the multiplier and rejects mismatched inputs', () => {
    const alg = primalDualPolicyGradientAlgorithm(reward, cost, {
      limit,
      policyRate: 0.1,
      dualRate: 0,
      pid: { kp: 0.5, ki: 0.05 },
    })
    const s = runAlgorithm(alg, { maxSteps: 60 }).state
    expect(s.lambda).toBeGreaterThanOrEqual(0)
    expect(Number.isFinite(s.integral)).toBe(true)
    expect(() =>
      primalDualPolicyGradientAlgorithm(reward, grid(0.1, 0.9).cost, {
        limit,
        policyRate: 1,
        dualRate: 1,
        policy: [[1]],
      }),
    ).toThrow(/by/)
  })
})

describe('lagrangeStep', () => {
  it('ascends on the violation and projects at zero', () => {
    const s = { lagrange: 0.5, integral: 0, previousCost: 0 }
    expect(lagrangeStep(s, 3, 2, { rate: 0.25 }).lagrange).toBeCloseTo(0.75, 12)
    expect(lagrangeStep(s, 1, 2, { rate: 1 }).lagrange).toBe(0)
  })

  it('follows PID: proportional, integral and derivative terms', () => {
    const s = { lagrange: 0, integral: 1, previousCost: 1 }
    const r = lagrangeStep(s, 3, 2, { rate: 0, pid: { kp: 0.5, ki: 0.25, kd: 0.125 } })
    // error 1, integral 2, rise of the cost 2.
    expect(r.integral).toBe(2)
    expect(r.lagrange).toBeCloseTo(0.5 + 0.5 + 0.25, 12)
  })
})
