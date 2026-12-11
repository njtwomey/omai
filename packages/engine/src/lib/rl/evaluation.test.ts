import { describe, expect, it } from 'vitest'
import { aggregateCurves, episodeCurve } from './evaluation.ts'

// The definition written out: sums and counts per bin in a loop, then a running "last seen" value.
function brute(endSteps: number[], returns: number[], steps: number, bins: number, fill: 'previous' | 'nan'): number[] {
  const sums = new Map<number, number>()
  const counts = new Map<number, number>()
  for (const [i, end] of endSteps.entries()) {
    if (end < 0 || end > steps) continue
    const j = Math.min(bins - 1, Math.floor((end / steps) * bins))
    sums.set(j, (sums.get(j) ?? 0) + (returns[i] ?? 0))
    counts.set(j, (counts.get(j) ?? 0) + 1)
  }
  const out: number[] = []
  let last = Number.NaN
  for (let j = 0; j < bins; j++) {
    const n = counts.get(j) ?? 0
    if (n > 0) last = (sums.get(j) ?? 0) / n
    out.push(n > 0 ? last : fill === 'previous' ? last : Number.NaN)
  }
  return out
}

describe('episodeCurve', () => {
  it('bins the episodes by the step they ended at and repeats the previous value in an empty bin', () => {
    const c = episodeCurve([5, 15, 25], [1, 3, 5], { steps: 40, bins: 4 })
    expect(c.x).toEqual([5, 15, 25, 35])
    expect(c.values).toEqual([1, 3, 5, 5])
  })

  it('is NaN before the first episode, and fill nan leaves every empty bin NaN', () => {
    const c = episodeCurve([25, 26, 35], [2, 4, 8], { steps: 40, bins: 4 })
    expect(c.values.slice(0, 2).every(Number.isNaN)).toBe(true)
    expect(c.values.slice(2)).toEqual([3, 8])
    const n = episodeCurve([5, 35], [1, 9], { steps: 40, bins: 4, fill: 'nan' })
    expect(n.values[0]).toBe(1)
    expect(n.values[1]).toBeNaN()
    expect(n.values[2]).toBeNaN()
    expect(n.values[3]).toBe(9)
  })

  it('puts an episode that ended at the last step in the last bin and ignores ones outside the range', () => {
    const c = episodeCurve([0, 40, 41, -1], [1, 2, 100, 100], { steps: 40, bins: 4 })
    expect(c.values).toEqual([1, 1, 1, 2])
  })

  it('agrees with the definition written out on irregular episode lengths', () => {
    const ends = [3, 7, 8, 21, 22, 23, 51, 52, 90, 99, 100]
    const rets = [-1, 4, 2.5, 0, 7, -3, 1, 1, 6, 2, 9]
    for (const bins of [1, 3, 10, 25]) {
      for (const fill of ['previous', 'nan'] as const) {
        const got = episodeCurve(ends, rets, { steps: 100, bins, fill }).values
        const want = brute(ends, rets, 100, bins, fill)
        expect(got.length).toBe(bins)
        for (const [j, v] of want.entries()) {
          if (Number.isNaN(v)) expect(got[j]).toBeNaN()
          else expect(got[j]).toBeCloseTo(v, 12)
        }
      }
    }
  })

  it('gives runs with different episode ends one grid, so aggregateCurves can average them', () => {
    const a = episodeCurve([5, 15, 25, 35], [1, 2, 3, 4], { steps: 40, bins: 4 })
    const b = episodeCurve([12, 38], [10, 20], { steps: 40, bins: 4 })
    expect(a.x).toEqual(b.x)
    // Run b has its first episode in the second bin; the aggregate starts there.
    const agg = aggregateCurves(
      [
        { steps: a.x.slice(1), values: a.values.slice(1) },
        { steps: b.x.slice(1), values: b.values.slice(1) },
      ],
      { aggregate: 'mean', reps: 0 },
    )
    expect(agg.value).toEqual([6, 6.5, 12])
  })

  it('returns all-NaN values with no episode in range and checks its arguments', () => {
    expect(episodeCurve([], [], { steps: 10, bins: 2 }).values.every(Number.isNaN)).toBe(true)
    expect(() => episodeCurve([1], [], { steps: 10, bins: 2 })).toThrow(/returns/)
    expect(() => episodeCurve([1], [1], { steps: 0, bins: 2 })).toThrow(/steps/)
    expect(() => episodeCurve([1], [1], { steps: 10, bins: 1.5 })).toThrow(/bins/)
  })
})
