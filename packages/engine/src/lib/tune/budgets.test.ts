import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { expectedMaxOfDraws, fitPowerLaw, fitPowerLaws } from './budgets.ts'

const t = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
const law = (a: number, b: number, c: number): number[] => t.map((s) => a + b * s ** -c)

describe('expectedMaxOfDraws', () => {
  it('is the mean for one draw, tends to the maximum and rises with the budget', () => {
    const scores = [0.2, 0.9, 0.4, 0.4, 0.7]
    expect(expectedMaxOfDraws(scores, 1)).toBeCloseTo(0.52, 14)
    const curve = toFlat(expectedMaxOfDraws(scores, [1, 2, 5, 20, 200]))
    curve.slice(1).forEach((v, i) => {
      expect(v).toBeGreaterThan(curve[i] ?? Number.NaN)
    })
    expect(curve.at(-1)).toBeCloseTo(0.9, 10)
  })

  it('is worked by hand for three scores and two draws, as a maximum and as a minimum', () => {
    // Nine ordered pairs from {1, 2, 3}: the maxima sum to 22 and the minima to 14.
    expect(expectedMaxOfDraws([1, 2, 3], 2)).toBeCloseTo(22 / 9, 14)
    expect(expectedMaxOfDraws([1, 2, 3], 2, { best: 'min' })).toBeCloseTo(14 / 9, 14)
  })

  it('gives a number for a number, a tensor of the same shape for a tensor, and is blind to the order of the scores', () => {
    const budgets = [
      [1, 2],
      [3, 4],
    ]
    const grid = expectedMaxOfDraws([3, 1, 2], budgets)
    expect(toArray(grid)).toHaveLength(2)
    expect(grid.shape).toEqual([2, 2])
    expect(toFlat(expectedMaxOfDraws([1, 2, 3], [1, 2, 3, 4]))).toEqual(
      toFlat(expectedMaxOfDraws([3, 1, 2], [1, 2, 3, 4])),
    )
    expect(typeof expectedMaxOfDraws([1, 2], 1)).toBe('number')
  })

  it('takes a fractional budget between the whole ones and refuses a budget that is not positive and bad scores', () => {
    const [one, half, two] = [1, 1.5, 2].map((b) => expectedMaxOfDraws([1, 2, 3, 4], b))
    expect(half).toBeGreaterThan(one as number)
    expect(half).toBeLessThan(two as number)
    expect(() => expectedMaxOfDraws([1, 2], 0)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => expectedMaxOfDraws([1, 2], [1, -1])).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => expectedMaxOfDraws([], 1)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => expectedMaxOfDraws([1, Number.NaN], 1)).toThrow(expect.objectContaining({ code: 'value' }))
  })
})

describe('fitPowerLaw', () => {
  it('recovers the parameters of a noiseless power law and extrapolates it', () => {
    for (const [a, b, c] of [
      [0.2, 1.5, 0.7],
      [0.05, 0.9, 0.3],
      [1, 3, 1.2],
    ] as const) {
      const fit = fitPowerLaw(t, law(a, b, c))
      expect(fit.a).toBeCloseTo(a, 6)
      expect(fit.b).toBeCloseTo(b, 6)
      expect(fit.c).toBeCloseTo(c, 6)
      expect(fit.rss).toBeLessThan(1e-14)
      expect(fit.at(1000)).toBeCloseTo(a + b * 1000 ** -c, 6)
    }
  })

  it('has a profile over the rates and a residual no worse than any rate on it', () => {
    const noise = toFlat(normal(key(3), [10]))
    const y = law(0.3, 1.2, 0.6).map((v, i) => v + 0.01 * (noise[i] ?? 0))
    const fit = fitPowerLaw(t, y)
    expect(fit.search.c.shape).toEqual([61])
    expect(fit.search.rss.shape).toEqual([61])
    expect(fit.rss).toBeLessThanOrEqual(Math.min(...toFlat(fit.search.rss)) + 1e-15)
    expect(fit.c).toBeGreaterThan(0.3)
    expect(fit.c).toBeLessThan(1)
  })

  it('fits the curves of a matrix one by one, and takes a range of rates', () => {
    const fits = fitPowerLaws(t, [law(0.5, 1, 0.5), law(0.1, 2, 1)])
    expect(fits.map((f) => Math.round(f.c * 1e6) / 1e6)).toEqual([0.5, 1])
    const bounded = fitPowerLaw(t, law(0.5, 1, 0.5), { cRange: [0.1, 2], grid: 21 })
    expect(bounded.c).toBeCloseTo(0.5, 6)
    expect(bounded.search.c.shape).toEqual([21])
  })

  it('refuses mismatched or too few points, budgets that are not positive, values that are not finite and bad options', () => {
    expect(() => fitPowerLaw([1, 2, 3, 4], [1, 2, 3])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => fitPowerLaw([1, 2, 3], [1, 2, 3])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => fitPowerLaw([0, 1, 2, 3], [1, 2, 3, 4])).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => fitPowerLaw([1, 2, 3, 4], [1, 2, Number.NaN, 4])).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => fitPowerLaw([1, 1, 2, 2], [1, 1, 2, 2])).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => fitPowerLaw(t, law(0, 1, 1), { cRange: [1, 0.5] })).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => fitPowerLaws(t, law(0, 1, 1))).toThrow(expect.objectContaining({ code: 'shape' }))
  })
})
