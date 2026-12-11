import { describe, expect, it } from 'vitest'
import { concordanceIndex } from './concordance.ts'
import { survivalSample } from './data.ts'
import { censoringSurvival } from './prediction.ts'
import { unoConcordance } from './uno-concordance.ts'

// Twenty-four subjects with tied times, tied scores and about a third censored (fixed numbers, no random draw).
const time = [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 14, 15, 16, 18, 20, 22]
const event = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1]
const risk = [3, 5, 1, 4, 2, 2, 6, 1, 3, 5, 4, 2, 6, 7, 3, 1, 4, 5, 2, 6, 3, 1, 4, 2]

/** The definition written out over all pairs. */
function brute(t: number[], e: number[], r: number[], tau: number, g: (t: number) => number): number {
  let numerator = 0
  let denominator = 0
  for (let i = 0; i < t.length; i++) {
    if (e[i] !== 1 || !((t[i] as number) < tau)) continue
    const gi = g(t[i] as number)
    if (!(gi > 0)) continue
    for (let j = 0; j < t.length; j++) {
      if (!((t[j] as number) > (t[i] as number))) continue
      const w = 1 / (gi * gi)
      denominator += w
      numerator += w * ((r[i] as number) > (r[j] as number) ? 1 : r[i] === r[j] ? 0.5 : 0)
    }
  }
  return numerator / denominator
}

describe('unoConcordance', () => {
  it('equals the weighted pair count of the definition, with ties, censoring and a truncation time', () => {
    const g = censoringSurvival(survivalSample(time, event))
    for (const tau of [Number.POSITIVE_INFINITY, 15, 6]) {
      const uno = unoConcordance(time, event, risk, { tau })
      expect(uno.concordance).toBeCloseTo(brute(time, event, risk, tau, g), 12)
    }
  })

  it("equals Harrell's C on distinct times without censoring", () => {
    const t = [1, 2, 3, 4, 5, 6, 7, 8]
    const r = [2, 5, 1, 4, 3, 8, 6, 7]
    const uno = unoConcordance(t, undefined, r)
    const harrell = concordanceIndex(t, undefined, r)
    expect(uno.concordance).toBeCloseTo(harrell.concordance, 14)
    expect(uno.comparable).toBe(harrell.comparable)
    expect(uno.dropped).toBe(0)
  })

  it('weights a pair by the inverse square of the censoring survival at its earlier time', () => {
    // The censoring at 1 is one of four at risk, so G = 3/4 from then on, and the events at 2, 3 and 4 all see that.
    const uno = unoConcordance([1, 2, 3, 4], [0, 1, 1, 1], [0, 1, 2, 3])
    const g = 3 / 4
    // Pairs: (2,3) and (2,4) are discordant (the later has the higher score), (3,4) too; every weight is 1 / g^2.
    expect(uno.comparable).toBe(3)
    expect(uno.weight).toBeCloseTo(3 / (g * g), 12)
    expect(uno.concordance).toBe(0)
  })

  it('takes the censoring distribution from a training sample and ignores the test one', () => {
    const train = unoConcordance(time, event, risk, { tau: 15, trainTime: time, trainEvent: event })
    expect(train.concordance).toBeCloseTo(unoConcordance(time, event, risk, { tau: 15 }).concordance, 14)
    const g = censoringSurvival(survivalSample([1, 3, 5, 7, 9, 11], [0, 1, 0, 1, 0, 1]))
    const other = unoConcordance(time, event, risk, { trainTime: [1, 3, 5, 7, 9, 11], trainEvent: [0, 1, 0, 1, 0, 1] })
    expect(other.concordance).toBeCloseTo(brute(time, event, risk, Number.POSITIVE_INFINITY, g), 12)
  })

  it('is 1 for a perfect ranking and 0 for a reversed one, and 0.5 for a constant score', () => {
    const perfect = time.map((t) => -t)
    expect(unoConcordance(time, event, perfect).concordance).toBe(1)
    expect(unoConcordance(time, event, time).concordance).toBe(0)
    expect(
      unoConcordance(
        time,
        event,
        time.map(() => 1),
      ).concordance,
    ).toBe(0.5)
  })

  it('refuses mismatched lengths and a sample with nothing to compare', () => {
    expect(() => unoConcordance([1, 2], [1, 1], [1])).toThrow(/1 scores for 2/)
    expect(() => unoConcordance([1, 2], [0, 0], [1, 2])).toThrow(/no comparable pairs/)
  })
})
