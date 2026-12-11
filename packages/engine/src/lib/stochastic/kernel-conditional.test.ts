import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { linearSchedule } from './diffusion-models.ts'
import { kernelConditionalMixture } from './kernel-conditional.ts'

const sum = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0)

describe('kernelConditionalMixture', () => {
  it('weights the components by the Gaussian kernel of the distance of their x: the Nadaraya-Watson weights, by hand', () => {
    const pairs = [
      { x: [0, 0], y: [1, 0] },
      { x: [1, 0], y: [0, 2] },
      { x: [0, 3], y: [-1, 1] },
      { x: [2, 2], y: [4, 4] },
    ]
    const q = [0.5, 0.25]
    const h = 1.3
    const dist2 = (p: { x: number[] }): number =>
      ((p.x[0] ?? 0) - (q[0] ?? 0)) ** 2 + ((p.x[1] ?? 0) - (q[1] ?? 0)) ** 2
    const raw = pairs.map((p) => Math.exp(-dist2(p) / (2 * h * h)))
    const m = kernelConditionalMixture(pairs, q, { bandwidth: h, std: 0.2 })
    // Sorted by weight, largest first: compare as a set of (y, weight).
    const total = sum(raw)
    const expected = new Map(pairs.map((p, i) => [p.y.join(','), (raw[i] ?? 0) / total]))
    expect(m.means.length).toBe(4)
    for (const [k, mean] of m.means.entries())
      expect(m.weights[k]).toBeCloseTo(expected.get(mean.join(',')) ?? Number.NaN, 12)
    expect(sum(m.weights)).toBeCloseTo(1, 12)
    // The mean is the regression estimate sum w y.
    const regression = [0, 1].map((d) => sum(pairs.map((p, i) => ((raw[i] ?? 0) / total) * (p.y[d] ?? 0))))
    for (const [d, v] of m.mean().entries()) expect(v).toBeCloseTo(regression[d] ?? Number.NaN, 12)
  })

  it('keeps the nearest few components when asked, and renormalises; far queries still have a distribution', () => {
    const pairs = [0, 1, 2, 3, 4].map((i) => ({ x: [i], y: [10 * i] }))
    const m = kernelConditionalMixture(pairs, [1.2], { bandwidth: 1, neighbours: 2, std: 0.5 })
    expect(m.means).toEqual([[10], [20]])
    expect(sum(m.weights)).toBeCloseTo(1, 12)
    expect(m.weights[0]).toBeCloseTo(1 / (1 + Math.exp((0.2 ** 2 - 0.8 ** 2) / 2)), 12)
    // Hundreds of bandwidths from every sample the kernel underflows, but the nearest one still takes all the weight.
    const far = kernelConditionalMixture(pairs, [1000], { bandwidth: 0.5, std: 0.5 })
    expect(far.means).toEqual([[40]])
    expect(far.weights).toEqual([1])
  })

  it('is the exact noised score of its mixture: one component is a Gaussian, a symmetric pair has the mean in the middle', () => {
    const one = kernelConditionalMixture([{ x: [0], y: [2] }], [5], { bandwidth: 1, std: 0.5 })
    const schedule = linearSchedule()
    // Under x_t = alpha x0 + sigma eps the component is N(alpha 2, alpha^2 0.25 + sigma^2): the score at x is -(x - 2 alpha) / v.
    const t = 0.4
    const alpha = schedule.alpha(t)
    const sigma = schedule.sigma(t)
    const v = alpha * alpha * 0.25 + sigma * sigma
    expect(toFlat(one.score([[1.5]], schedule, t))[0]).toBeCloseTo(-(1.5 - 2 * alpha) / v, 10)
    const two = kernelConditionalMixture(
      [
        { x: [0], y: [-1, 0] },
        { x: [0], y: [1, 0] },
      ],
      [0],
      { bandwidth: 1, std: 0.1 },
    )
    expect(two.mean()[0]).toBeCloseTo(0, 12)
    expect(two.dim).toBe(2)
    expect(two.components).toBe(2)
    // The mean is between the modes, which no sample is near: the regression policy and the diffusion policy differ.
    const draws = two.sample(key(0), 400)
    const xs = toFlat(draws.x).filter((_, i) => i % 2 === 0)
    expect(xs.filter((x) => Math.abs(x) < 0.5).length).toBe(0)
    expect(xs.filter((x) => x < 0).length).toBeGreaterThan(150)
    expect(xs.filter((x) => x > 0).length).toBeGreaterThan(150)
  })

  it('refuses no pairs, bad spreads, mismatched dimensions and a neighbour count below one', () => {
    const p = [{ x: [0], y: [1] }]
    expect(() => kernelConditionalMixture([], [0], { bandwidth: 1, std: 1 })).toThrow(/at least one pair/)
    expect(() => kernelConditionalMixture(p, [0], { bandwidth: 0, std: 1 })).toThrow(/positive/)
    expect(() => kernelConditionalMixture(p, [0], { bandwidth: 1, std: -1 })).toThrow(/positive/)
    expect(() => kernelConditionalMixture(p, [0, 1], { bandwidth: 1, std: 1 })).toThrow(/dimensions/)
    expect(() => kernelConditionalMixture(p, [0], { bandwidth: 1, std: 1, neighbours: 0 })).toThrow(/neighbours/)
  })
})
