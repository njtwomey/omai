import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { item, mean, toArray, toFlat } from '../tensor/index.ts'
import { histogramDistribution } from './histogram-distribution.ts'

describe('a histogram as a distribution', () => {
  it('has the density, cdf and quantiles of its bins', () => {
    const d = histogramDistribution([0, 0.5, 1.5], { bins: [0, 1, 2] })
    expect(item(d.prob(0.2))).toBeCloseTo(2 / 3, 12)
    expect(item(d.cdf(1))).toBeCloseTo(2 / 3, 12)
    expect(item(d.prob(2.1))).toBe(0)
    expect(item(d.ppf(2 / 3))).toBeCloseTo(1, 12)
    // With an empty bin in the middle the cdf is flat there; the quantile at that level is where mass starts again.
    expect(item(histogramDistribution([0.5, 2.5], { bins: [0, 1, 2, 3] }).ppf(0.5))).toBeCloseTo(2, 12)
    expect(toArray(d.cdf([-1, 2, 3]))).toEqual([0, 1, 1])
  })

  it('spreads a pseudocount over the bins the data missed', () => {
    const d = histogramDistribution([0.1, 0.2], { bins: [0, 1, 2], pseudocount: 1 })
    expect(toArray(d.mass)).toEqual([0.75, 0.25])
  })

  it('draws from its own density', () => {
    const d = histogramDistribution([0, 0, 0, 1, 4], { bins: 4 })
    const draws = d.sample(key(1), [20000])
    expect(item(mean(draws))).toBeCloseTo(item(d.mean()), 1)
  })

  it('works in two variables, with the marginal moments', () => {
    const d = histogramDistribution(
      [
        [0, 0],
        [0.2, 0.1],
        [1, 1],
        [0.9, 2],
      ],
      { bins: [2, 4] },
    )
    expect(d.eventShape).toEqual([2])
    const mass = toFlat(d.mass) as ArrayLike<number>
    expect(Array.from(mass).reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12)
    // The first bin is [0, 0.5) by [0, 0.5): two of the four rows on an area of a quarter.
    expect(item(d.prob([0.1, 0.1]))).toBeCloseTo(0.5 / 0.25, 12)
    const draws = d.sample(key(2), [20000])
    const means = toArray(mean(draws, 0)) as number[]
    const expected = toArray(d.mean()) as number[]
    expect(means[0]).toBeCloseTo(expected[0] as number, 1)
    expect(means[1]).toBeCloseTo(expected[1] as number, 1)
    expect(() => d.cdf([0, 0])).toThrow(/one variable/)
  })
})
