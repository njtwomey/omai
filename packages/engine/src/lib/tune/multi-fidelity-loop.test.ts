import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { iterate, runAlgorithm } from '../trace/index.ts'
import {
  bayesianOptimisationAlgorithm,
  type Fidelity,
  type MultiFidelityBayesianOptimisationState,
  multiFidelityBayesianOptimisationAlgorithm,
} from './index.ts'

// Forrester's function and its cheap version (Forrester, Sobester and Keane 2008): minimum -6.020740 at 0.757249, a
// local one near 0.14, and the cheap function has its minimum at the other end.
const fine = (v: number): number => (6 * v - 2) ** 2 * Math.sin(12 * v - 4)
const coarse = (v: number): number => 0.5 * fine(v) + 10 * (v - 0.5) - 5
const objective = (x: readonly number[], fidelity: Fidelity): number =>
  fidelity === 'high' ? fine(x[0] ?? 0) : coarse(x[0] ?? 0)
const unit = { lo: [0], hi: [1] }
const MINIMUM = -6.0207400557670825

const make = (options: Parameters<typeof multiFidelityBayesianOptimisationAlgorithm>[2] = {}) =>
  multiFidelityBayesianOptimisationAlgorithm(objective, unit, { grid: 101, ...options })

function final(alg: ReturnType<typeof make>, seed: number): MultiFidelityBayesianOptimisationState {
  return runAlgorithm(alg, { maxSteps: 100, seed }).state
}

describe('multiFidelityBayesianOptimisationAlgorithm', () => {
  it('starts from a nested design, and charges each evaluation what its fidelity costs', () => {
    const alg = make({ costs: [1, 8], init: { low: 5, high: 3 } })
    const s0 = alg.init(key(0))
    expect(s0.lowX).toHaveLength(5)
    expect(s0.highX).toEqual(s0.lowX.slice(0, 3))
    expect(s0.cost).toBe(5 * 1 + 3 * 8)
    expect(s0.evaluations).toBe(8)
    const s1 = alg.step(s0, { key: key(1), t: 0 } as never)
    expect(s1.cost).toBe(s0.cost + (s0.fidelity === 'low' ? 1 : 8))
    expect(s1.lowX.length + s1.highX.length).toBe(s0.lowX.length + s0.highX.length + 1)
    expect((s0.fidelity === 'low' ? s1.lowX : s1.highX).at(-1)).toEqual(s0.next)
  })

  it('looks with the fidelity that removes more of the expensive function variance for its cost', () => {
    for (const costs of [
      [1, 10],
      [1, 1.2],
      [5, 5],
    ] as const) {
      const alg = make({ costs, maxIterations: 30 })
      const s = runAlgorithm(alg, { maxSteps: 3, seed: 0 }).state
      // The rule at the last proposal, from the quantities the state holds.
      const low = (s.rho * (s.lowSd[s.nextIndex] ?? 0)) ** 2 / costs[0]
      const high = (s.sd[s.nextIndex] ?? 0) ** 2 / costs[1]
      expect(s.gain[0]).toBeCloseTo(low, 12)
      expect(s.gain[1]).toBeCloseTo(high, 12)
      expect(s.fidelity).toBe(low > high ? 'low' : 'high')
    }
  })

  it('ends completed when the next evaluation would pass the budget, and never spends more', () => {
    const run = runAlgorithm(make({ budget: 70 }), { maxSteps: 100, seed: 0 })
    expect(run.status).toBe('completed')
    expect(run.state.cost).toBeLessThanOrEqual(70)
    const next = run.state.fidelity === 'low' ? 1 : 10
    expect(run.state.cost + next).toBeGreaterThan(70)
  })

  it('finds the minimum of Forrester at a cost where the expensive function alone does not', () => {
    const budget = 100
    let both = 0
    let alone = 0
    for (const seed of [0, 1]) {
      const states = [...iterate(make({ budget }), { maxSteps: 100, seed })].map((s) => s.state)
      const s = states.at(-1) as MultiFidelityBayesianOptimisationState
      both += (s.best - MINIMUM) / 2
      // The same cost spent on the expensive function only: 10 evaluations.
      const one = runAlgorithm(
        bayesianOptimisationAlgorithm((x) => fine(x[0] ?? 0), unit, { init: 3, grid: 101 }),
        {
          maxSteps: 7,
          seed,
        },
      ).state
      alone += (one.best - MINIMUM) / 2
      expect(s.best - MINIMUM, `seed ${seed}`).toBeLessThan(0.1)
      expect(s.cost).toBeLessThanOrEqual(budget)
      // The cheap function explains the expensive one (fine = 2 coarse + a straight line): the fit finds the 2.
      expect(Math.min(...states.map((state) => Math.abs(state.rho - 2)))).toBeLessThan(0.15)
    }
    expect(alone).toBeGreaterThan(10 * both)
  })

  it('is deterministic, and stepping by hand gives the same state as running', () => {
    const a = final(make({ budget: 50, maxIterations: 30 }), 4)
    const stepped = [...iterate(make({ budget: 50, maxIterations: 30 }), { maxSteps: 100, seed: 4 })].at(-1)
    expect(stepped?.state).toEqual(a)
  })

  it('passes over a value that is not a number, counts it, and does not try its grid point again', () => {
    const holes = (x: readonly number[], f: Fidelity): number =>
      (x[0] ?? 0) < 0.15 && f === 'low' ? Number.NaN : objective(x, f)
    const alg = multiFidelityBayesianOptimisationAlgorithm(holes, unit, { grid: 101, budget: 50, maxIterations: 30 })
    const s = runAlgorithm(alg, { maxSteps: 100, seed: 3 }).state
    expect(s.tally.nan).toBe(s.lowY.filter(Number.isNaN).length)
    expect(s.tally.nan).toBeGreaterThan(0)
    expect(Number.isFinite(s.best)).toBe(true)
    const lost = s.lowX.filter((_, i) => Number.isNaN(s.lowY[i]))
    expect(new Set(lost.map((p) => p[0])).size).toBe(lost.length)
  })

  it('refuses a design, costs, budget or objective that cannot work', () => {
    const bad = (options: Parameters<typeof make>[0]) => () => make(options)
    expect(bad({ costs: [0, 10] })).toThrow(/costs are positive/)
    expect(bad({ init: { low: 3, high: 4 } })).toThrow(/at least 2 expensive/)
    expect(bad({ init: { low: 4, high: 1 } })).toThrow(/at least 2 expensive/)
    expect(bad({ budget: 0 })).toThrow(/budget is positive/)
    expect(() => multiFidelityBayesianOptimisationAlgorithm(objective, { lo: [1], hi: [0] })).toThrow(/lo < hi/)
    const infinite = multiFidelityBayesianOptimisationAlgorithm(() => Number.POSITIVE_INFINITY, unit)
    expect(() => infinite.init(key(0))).toThrow(/returned Infinity/)
  })
})
