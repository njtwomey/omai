import { describe, expect, it } from 'vitest'
import { cumulativeIncidence } from './cumulative-incidence.ts'
import { kaplanMeier } from './kaplan-meier.ts'

describe('cumulativeIncidence', () => {
  it('is the Aalen-Johansen estimate, by hand', () => {
    // At risk 5, 4, (a censoring at 3), 2, 1: S = 0.8, 0.6, 0.3, 0.
    const ci = cumulativeIncidence([1, 2, 3, 4, 5], [1, 2, 0, 1, 2])
    expect(ci.time).toEqual([1, 2, 4, 5])
    expect(ci.atRisk).toEqual([5, 4, 2, 1])
    expect(ci.events).toEqual([
      [1, 0, 1, 0],
      [0, 1, 0, 1],
    ])
    for (const [k, v] of [0.2, 0.2, 0.5, 0.5].entries()) expect(ci.incidence[0]?.[k]).toBeCloseTo(v, 14)
    for (const [k, v] of [0, 0.2, 0.2, 0.5].entries()) expect(ci.incidence[1]?.[k]).toBeCloseTo(v, 14)
    for (const [k, v] of [0.8, 0.6, 0.3, 0].entries()) expect(ci.survival[k]).toBeCloseTo(v, 14)
  })

  it('adds up with the survival to one at every time, with ties across causes and censorings', () => {
    const time = [1, 2, 2, 2, 3, 3, 4, 5, 5, 6, 7, 7]
    const cause = [1, 1, 2, 0, 3, 1, 2, 0, 3, 1, 0, 2]
    const ci = cumulativeIncidence(time, cause)
    expect(ci.incidence.length).toBe(3)
    for (const [k, s] of ci.survival.entries())
      expect(ci.incidence.reduce((a, row) => a + (row[k] ?? 0), s)).toBeCloseTo(1, 13)
    // Every incidence curve is non-decreasing.
    for (const row of ci.incidence)
      for (let k = 1; k < row.length; k++) expect(row[k]).toBeGreaterThanOrEqual(row[k - 1] ?? 0)
  })

  it('has the all-cause survival of the Kaplan-Meier estimate of any failure', () => {
    const time = [1, 2, 2, 2, 3, 3, 4, 5, 5, 6, 7, 7]
    const cause = [1, 1, 2, 0, 3, 1, 2, 0, 3, 1, 0, 2]
    const ci = cumulativeIncidence(time, cause)
    const km = kaplanMeier(
      time,
      cause.map((v) => (v > 0 ? 1 : 0)),
    )
    expect(ci.time).toEqual([...km.time])
    for (const [k, s] of km.survival.entries()) expect(ci.survival[k]).toBeCloseTo(s, 14)
  })

  it('is one minus the Kaplan-Meier curve with a single cause', () => {
    const time = [2, 3, 3, 5, 6, 8]
    const event = [1, 0, 1, 1, 0, 1]
    const ci = cumulativeIncidence(time, event)
    const km = kaplanMeier(time, event)
    for (const [k, s] of km.survival.entries()) expect(ci.incidence[0]?.[k]).toBeCloseTo(1 - s, 14)
  })

  it('keeps a cause that never occurs as a flat zero curve and rejects bad causes', () => {
    const ci = cumulativeIncidence([1, 2, 3], [1, 1, 1], { causes: 2 })
    expect(ci.incidence[1]).toEqual([0, 0, 0])
    expect(() => cumulativeIncidence([1, 2], [1, 3], { causes: 2 })).toThrow(/cause 1/)
    expect(() => cumulativeIncidence([1, 2], [1, 0.5])).toThrow(/integer/)
    expect(() => cumulativeIncidence([1, 2], [1])).toThrow(/1 causes for 2/)
  })
})
