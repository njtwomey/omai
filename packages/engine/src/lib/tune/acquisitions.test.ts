import { describe, expect, it } from 'vitest'
import { hypervolume } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { sliceAxis, toFlat } from '../tensor/index.ts'
import {
  batchExpectedImprovement,
  expectedHypervolumeImprovement,
  expectedImprovement,
  maxValueEntropySearch,
  maxValueSamples,
  multiPointExpectedImprovement,
  ucbBeta,
} from './index.ts'

describe('ucbBeta', () => {
  it('is the finite-set schedule of Srinivas et al.: 2 log(|D| t^2 pi^2 / (6 delta))', () => {
    expect(ucbBeta(3, { candidates: 50, delta: 0.05 })).toBeCloseTo(
      2 * Math.log((50 * 9 * Math.PI ** 2) / (6 * 0.05)),
      12,
    )
    expect(ucbBeta(4, { candidates: 50 })).toBeGreaterThan(ucbBeta(3, { candidates: 50 }))
    expect(() => ucbBeta(0, { candidates: 5 })).toThrow()
    expect(() => ucbBeta(1, { candidates: 5, delta: 1 })).toThrow()
  })
})

describe('max-value entropy search', () => {
  it('draws minima below the predictions, capped by the best value, the same for the same key', () => {
    const m = [0, 0.5, 1, 1.5]
    const s = [0.3, 0.3, 0.3, 0.3]
    const a = maxValueSamples(m, s, { count: 200, key: key(1) })
    expect(a).toEqual(maxValueSamples(m, s, { count: 200, key: key(1) }))
    // P(min < 0) = 1 - Phi(0) Phi(0.5 / 0.3) Phi(1 / 0.3) Phi(1.5 / 0.3), about 0.52.
    const below = a.filter((v) => v < 0).length / a.length
    expect(below).toBeGreaterThan(0.42)
    expect(below).toBeLessThan(0.62)
    expect(maxValueSamples(m, s, { count: 50, key: key(1), best: -0.1 }).every((v) => v <= -0.1)).toBe(true)
  })
  it('is positive and draws its own samples from a count and a key', () => {
    const v = toFlat(maxValueEntropySearch([0, 1, 2], [0.5, 0.5, 0.5], { samples: 16, key: key(2) }))
    expect(v.every((x) => x > 0)).toBe(true)
    expect(() => maxValueEntropySearch([0], [1], { samples: 4 })).toThrow()
  })
})

describe('multi-point expected improvement', () => {
  it('estimates the closed-form expected improvement for one point', () => {
    const ei = toFlat(expectedImprovement([0.3], [0.8], 0))[0] ?? 0
    const { value, se } = multiPointExpectedImprovement([0.3], [[0.64]], 0, { samples: 40000, key: key(5) })
    expect(Math.abs(value - ei)).toBeLessThan(4 * se)
  })
  it('gives two batches the same draws under one key (common random numbers)', () => {
    const cov = [
      [1, 0.5],
      [0.5, 1],
    ]
    const a = multiPointExpectedImprovement([0, 0.1], cov, 0, { samples: 500, key: key(6) })
    const b = multiPointExpectedImprovement([0, 0.1], cov, 0, { samples: 500, key: key(6) })
    expect(a).toEqual(b)
    // A batch of two points is worth more than either alone.
    const one = multiPointExpectedImprovement([0], [[1]], 0, { samples: 500, key: key(6) })
    expect(a.value).toBeGreaterThan(one.value)
    expect(() => multiPointExpectedImprovement([0, 0], cov, 0, { samples: [[1, 2, 3]] })).toThrow()
  })
})

describe('expected hypervolume improvement', () => {
  const front = [
    [0.5, 2],
    [1, 1],
    [2, 0.5],
  ]
  const reference = [3, 3]
  it('is the hypervolume improvement of a known point', () => {
    for (const p of [
      [0.8, 0.9],
      [0.2, 2.5],
      [2.5, 0.1],
      [1.5, 1.5],
      [-1, -1],
    ]) {
      const want = hypervolume([...front, p], reference) - hypervolume(front, reference)
      const got = toFlat(expectedHypervolumeImprovement([p], [[0, 0]], front, reference))[0] ?? 0
      expect(got).toBeCloseTo(want, 10)
    }
  })
  it('ignores dominated points and points outside the reference box', () => {
    const noisy = [...front, [1.5, 1.5], [4, 0.1]]
    const m = [[0.9, 0.8]]
    const s = [[0.2, 0.3]]
    expect(toFlat(expectedHypervolumeImprovement(m, s, noisy, reference))).toEqual(
      toFlat(expectedHypervolumeImprovement(m, s, front, reference)),
    )
  })
  it('grows with uncertainty for a candidate behind the front', () => {
    const narrow = toFlat(expectedHypervolumeImprovement([[1.5, 1.5]], [[0.1, 0.1]], front, reference))[0] ?? 0
    const wide = toFlat(expectedHypervolumeImprovement([[1.5, 1.5]], [[0.8, 0.8]], front, reference))[0] ?? 0
    expect(wide).toBeGreaterThan(narrow)
  })
})

describe('batchExpectedImprovement', () => {
  // Four candidates with a squared-exponential covariance over 0, 0.1, 0.5 and 1.
  const at = [0, 0.1, 0.5, 1]
  const mean = [0.2, 0.1, -0.1, 0.4]
  const cov = at.map((a, i) => at.map((b, j) => Math.exp(-((a - b) ** 2) / 0.1) + (i === j ? 1e-9 : 0)))

  it('is multiPointExpectedImprovement of the chosen points with each candidate, over the same draws', () => {
    const draws = normal(key(5), [2000, 3])
    const all = toFlat(batchExpectedImprovement(mean, cov, [2, 0], 0, draws))
    for (const c of [1, 3]) {
      const batch = [2, 0, c]
      const want = multiPointExpectedImprovement(
        batch.map((i) => mean[i] ?? 0),
        batch.map((i) => batch.map((j) => cov[i]?.[j] ?? 0)),
        0,
        { samples: draws },
      )
      expect(all[c]).toBeCloseTo(want.value, 8)
    }
  })

  it('with nothing chosen is the expected improvement of each candidate', () => {
    const draws = sliceAxis(normal(key(6), [20000, 1]), 1, 0, 1)
    const all = toFlat(batchExpectedImprovement(mean, cov, [], 0, draws))
    const closed = toFlat(expectedImprovement(mean, [1, 1, 1, 1], 0))
    for (const [i, v] of all.entries()) expect(v).toBeCloseTo(closed[i] ?? 0, 1)
  })

  it('refuses draws that do not have a column for each point of the batch', () => {
    expect(() => batchExpectedImprovement(mean, cov, [1], 0, normal(key(0), [4, 1]))).toThrow(/\[S, 2\]/)
  })
})
