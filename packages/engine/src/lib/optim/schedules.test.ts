import { describe, expect, it } from 'vitest'
import * as O from './index.ts'

describe('schedules without a library reference', () => {
  it('inverse-time decay follows init / (1 + rate t / steps)', () => {
    const s = O.inverseTimeDecay(2, 0.5, 4)
    for (const t of [0, 1, 7, 100]) expect(s(t)).toBeCloseTo(2 / (1 + (0.5 * t) / 4), 15)
    const stair = O.inverseTimeDecay(2, 0.5, 4, true)
    expect([stair(3), stair(4), stair(9)]).toEqual([2, 2 / 1.5, 1])
  })

  it('inverse-square-root decay follows init / sqrt(1 + rate t / steps) and equals the root of inverse-time decay', () => {
    const s = O.inverseSqrtDecay(2, 0.5, 4)
    for (const t of [0, 1, 7, 100]) expect(s(t)).toBeCloseTo(2 / Math.sqrt(1 + (0.5 * t) / 4), 15)
    for (const t of [0, 3, 50]) expect(O.inverseSqrtDecay(1)(t)).toBeCloseTo(Math.sqrt(O.inverseTimeDecay(1, 1)(t)), 15)
  })

  it('constant and joined schedules', () => {
    expect(O.constantSchedule(3)(1e9)).toBe(3)
    expect(() => O.joinSchedules([O.constantSchedule(1)], [5])).toThrow(/one more/)
    const s = O.joinSchedules([O.constantSchedule(1), O.linearSchedule(0, 1, 10), O.constantSchedule(7)], [3, 13])
    expect([s(2), s(3), s(8), s(13)]).toEqual([1, 0, 0.5, 7])
  })

  it('reduces on a plateau of a maximised metric with absolute thresholds', () => {
    const p = O.reduceOnPlateau({ mode: 'max', thresholdMode: 'abs', threshold: 0.1, patience: 0, factor: 0.5 })
    let s = p.init(1)
    const rates: number[] = []
    for (const acc of [0.5, 0.65, 0.7, 0.9, 0.95]) {
      s = p.step(s, acc)
      rates.push(s.lr)
    }
    expect(rates).toEqual([1, 1, 0.5, 0.5, 0.25])
  })
})

describe('warmupStableDecay', () => {
  const base = { peak: 2, warmupSteps: 10, totalSteps: 100, decaySteps: 20 }

  it('warms up linearly from 0, holds the peak and falls linearly to the end, then stays there', () => {
    const s = O.warmupStableDecay(base)
    expect([s(0), s(5), s(10), s(50), s(80), s(90), s(100), s(250)]).toEqual([0, 1, 2, 2, 2, 1, 0, 0])
    const lifted = O.warmupStableDecay({ ...base, end: 0.5 })
    expect([lifted(80), lifted(90), lifted(100), lifted(250)]).toEqual([2, 1.25, 0.5, 0.5])
  })

  it("falls as end + (peak - end)(1 - sqrt(u)) with the 'sqrt' cooldown, u the fraction of the cooldown done", () => {
    const s = O.warmupStableDecay({ ...base, cooldown: 'sqrt' })
    expect(s(80)).toBe(2)
    expect(s(85)).toBeCloseTo(2 * (1 - Math.sqrt(0.25)), 14)
    expect(s(95)).toBeCloseTo(2 * (1 - Math.sqrt(0.75)), 14)
    expect(s(100)).toBeCloseTo(0, 14)
    // sqrt(u) >= u, so it gives up the rate sooner than the linear fall and has the smaller area.
    const [sqrt, linear] = [s, O.warmupStableDecay(base)]
    const area = (f: (t: number) => number): number => {
      let total = 0
      for (let t = 0; t < 100; t++) total += f(t)
      return total
    }
    expect(area(sqrt)).toBeLessThan(area(linear))
    expect(sqrt(85)).toBeLessThan(linear(85))
  })

  it("follows a half cosine with the 'cosine' cooldown: the middle is the mean of peak and end", () => {
    const s = O.warmupStableDecay({ ...base, end: 0.4, cooldown: 'cosine' })
    expect(s(80)).toBeCloseTo(2, 14)
    expect(s(90)).toBeCloseTo(1.2, 14)
    expect(s(85)).toBeCloseTo(0.4 + 1.6 * ((1 + Math.cos(Math.PI * 0.25)) / 2), 14)
    expect(s(100)).toBeCloseTo(0.4, 14)
  })

  it('is continuous where the phases meet, for every cooldown', () => {
    for (const cooldown of ['linear', 'sqrt', 'cosine'] as const) {
      const s = O.warmupStableDecay({ ...base, cooldown })
      expect(s(10)).toBe(2)
      expect(s(80)).toBeCloseTo(2, 14)
      expect(Math.abs(s(81) - s(80))).toBeLessThan(0.6)
    }
  })

  it('cuts a cooldown longer than the rest of the run to what is left after the warm-up', () => {
    const s = O.warmupStableDecay({ ...base, decaySteps: 500 })
    expect([s(10), s(55), s(100)]).toEqual([2, 1, 0])
  })

  it('starts at the peak with no warm-up', () => {
    expect(O.warmupStableDecay({ ...base, warmupSteps: 0 })(0)).toBe(2)
  })

  it('is the join of a warm-up, a constant and a linear fall', () => {
    const joined = O.joinSchedules(
      [O.linearSchedule(0, 2, 10), O.constantSchedule(2), O.linearSchedule(2, 0, 20)],
      [10, 80],
    )
    const s = O.warmupStableDecay(base)
    for (const t of [0, 3, 10, 40, 79, 80, 83, 99, 100]) expect(s(t)).toBe(joined(t))
  })

  it('refuses a run without room for the warm-up, a negative warm-up and no cooldown', () => {
    expect(() => O.warmupStableDecay({ ...base, warmupSteps: 100 })).toThrow(/warmupSteps/)
    expect(() => O.warmupStableDecay({ ...base, warmupSteps: -1 })).toThrow(/warmupSteps/)
    expect(() => O.warmupStableDecay({ ...base, decaySteps: 0 })).toThrow(/decaySteps/)
    expect(() => O.warmupStableDecay({ ...base, totalSteps: 0 })).toThrow(/totalSteps/)
  })
})
