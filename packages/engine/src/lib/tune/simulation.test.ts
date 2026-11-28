import { describe, expect, it } from 'vitest'
import { type Key, uniform } from '../random/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  ashaSchedule,
  hyperbandSchedule,
  type SimulationState,
  simulateSchedule,
  successiveHalvingSchedule,
} from './index.ts'

// Losses that fall with the budget towards a floor that depends on the configuration.
const curve = (config: number, budget: number): number => 0.1 + ((config * 7) % 11) / 11 + 1 / (1 + budget)

function run(alg: ReturnType<typeof simulateSchedule>): SimulationState {
  return runAlgorithm(alg, { maxSteps: 1000, seed: 0 }).state
}

describe('simulateSchedule', () => {
  it('runs synchronous successive halving rung by rung, promoting the best 1 / eta', () => {
    const schedule = successiveHalvingSchedule({ nConfigs: 9, maxResource: 9, reductionFactor: 3 })
    const s = run(simulateSchedule(curve, schedule))
    expect(s.evaluations.map((e) => e.rung)).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2])
    expect(s.evaluations.map((e) => e.budget)).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 9])
    const rung0 = s.evaluations.filter((e) => e.rung === 0).sort((a, b) => a.loss - b.loss)
    const rung1 = s.evaluations.filter((e) => e.rung === 1)
    expect(rung1.map((e) => e.config).sort()).toEqual(
      rung0
        .slice(0, 3)
        .map((e) => e.config)
        .sort(),
    )
    const best1 = [...rung1].sort((a, b) => a.loss - b.loss)[0]
    expect(s.evaluations.at(-1)?.config).toBe(best1?.config)
    expect(s.promotions).toHaveLength(4)
    // One worker, cost = budget: the time is the total budget spent.
    expect(s.time).toBe(9 + 9 + 9)
    expect(s.incumbent?.budget).toBe(9)
  })

  it("runs Hyperband's brackets: (9, 1), (5, 3) and (3, 9) for R = 9 and eta = 3", () => {
    const s = run(simulateSchedule(curve, hyperbandSchedule({ maxResource: 9 }), { workers: 3 }))
    const count = (b: number, r: number): number => s.evaluations.filter((e) => e.bracket === b && e.rung === r).length
    expect([count(0, 0), count(0, 1), count(0, 2)]).toEqual([9, 3, 1])
    expect([count(1, 0), count(1, 1)]).toEqual([5, 1])
    expect(count(2, 0)).toBe(3)
    expect(s.configs).toBe(17)
    expect(s.finished).toBe(true)
  })

  it('keeps the synchronous barrier with several workers: a promotion starts after its rung has finished', () => {
    const schedule = successiveHalvingSchedule({ nConfigs: 9, maxResource: 9, reductionFactor: 3 })
    const s = run(simulateSchedule(curve, schedule, { workers: 4, cost: (b, c) => b * (1 + (c % 3) / 2) }))
    for (const e of s.evaluations.filter((x) => x.rung > 0)) {
      const below = s.evaluations.filter((x) => x.bracket === e.bracket && x.rung === e.rung - 1)
      expect(e.start).toBeGreaterThanOrEqual(Math.max(...below.map((x) => x.end)))
    }
    // No worker runs two evaluations at once.
    for (let w = 0; w < 4; w++) {
      const mine = s.evaluations.filter((e) => e.worker === w).sort((a, b) => a.start - b.start)
      for (let i = 1; i < mine.length; i++) expect(mine[i]?.start).toBeGreaterThanOrEqual(mine[i - 1]?.end ?? 0)
    }
  })

  it('keeps every ASHA worker busy and promotes from the top 1 / eta of what has finished', () => {
    const schedule = ashaSchedule({ minResource: 1, maxResource: 9, reductionFactor: 3 })
    const s = run(simulateSchedule(curve, schedule, { workers: 4, maxConfigs: 30 }))
    expect(s.configs).toBe(30)
    for (const p of s.promotions) {
      const parent = s.evaluations.find((e) => e.trial === p.from)
      const done = s.evaluations.filter((e) => e.rung === p.rung - 1 && e.end <= p.time)
      const rank = done.filter((e) => e.loss < (parent?.loss ?? 0)).length
      expect(rank).toBeLessThan(Math.floor(done.length / 3))
    }
    // While configurations are left to start, no worker waits: every start is at the end of the worker's last run.
    const firstIdle = s.evaluations.filter((e) => e.rung === 0).reduce((m, e) => Math.max(m, e.start), 0)
    for (let w = 0; w < 4; w++) {
      const mine = s.evaluations.filter((e) => e.worker === w && e.start <= firstIdle).sort((a, b) => a.start - b.start)
      for (let i = 1; i < mine.length; i++) expect(mine[i]?.start).toBe(mine[i - 1]?.end)
    }
  })

  it('reads a table, interpolating between its budgets, and stops when its rows run out', () => {
    const curves = {
      budgets: [1, 4],
      values: [
        [1, 0.4],
        [0.8, 0.6],
      ],
    }
    const schedule = successiveHalvingSchedule({ nConfigs: 2, maxResource: 2, reductionFactor: 2 })
    const s = run(simulateSchedule(curves, schedule))
    expect(s.evaluations.map((e) => [e.config, e.budget, e.loss])).toEqual([
      [0, 1, 1],
      [1, 1, 0.8],
      [1, 2, 0.8 - 0.2 / 3],
    ])
    const asha = run(simulateSchedule(curves, ashaSchedule({ maxResource: 4, reductionFactor: 2 }), { workers: 2 }))
    expect(asha.configs).toBe(2)
    expect(asha.finished).toBe(true)
  })

  it('calls a function of curves with keys, the same for the same seed', () => {
    const noisy = (c: number, b: number, k: Key): number => curve(c, b) + 0.01 * (uniform(k, [1]).data[0] ?? 0)
    const schedule = successiveHalvingSchedule({ nConfigs: 3, maxResource: 3, reductionFactor: 3 })
    const a = runAlgorithm(simulateSchedule(noisy, schedule), { maxSteps: 100, seed: 1 }).state
    const b = runAlgorithm(simulateSchedule(noisy, schedule), { maxSteps: 100, seed: 1 }).state
    const c = runAlgorithm(simulateSchedule(noisy, schedule), { maxSteps: 100, seed: 2 }).state
    expect(a.evaluations).toEqual(b.evaluations)
    expect(a.evaluations.map((e) => e.loss)).not.toEqual(c.evaluations.map((e) => e.loss))
    expect(() => simulateSchedule(curve, schedule, { workers: 0 })).toThrow()
    expect(() => simulateSchedule({ budgets: [1], values: [[1, 2]] }, schedule)).toThrow()
  })
})
