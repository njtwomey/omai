import { describe, expect, it } from 'vitest'
import { jacobian } from '../autodiff/index.ts'
import { eigvalsh } from '../numerics/linalg/index.ts'
import { reshape, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { defineSchedule, gaussianMixtureTruth, linearSchedule } from './diffusion-models.ts'

/** A schedule that corrupts as x_t = alpha x_0 + sigma noise at every time. */
const fixed = (alpha: number, sigma: number) =>
  defineSchedule({ name: 'fixed', kind: 'vp', tMin: 0.5, tMax: 0.5, alpha: () => alpha, sigma: () => sigma })

const normalDensity = (x: number, m: number, v: number): number =>
  Math.exp((-0.5 * (x - m) ** 2) / v) / Math.sqrt(2 * Math.PI * v)

describe('GaussianMixtureTruth posteriorMean and posteriorCovariance', () => {
  it('for one standard normal are alpha x / (alpha^2 + sigma^2) and sigma^2 / (alpha^2 + sigma^2)', () => {
    const truth = gaussianMixtureTruth({ means: [[0, 0]], stds: 1 })
    const schedule = fixed(0.6, 0.8)
    const x = [[2, -1]]
    expect(Array.from(toFlat(truth.posteriorMean(x, schedule, 0.5)))).toEqual([
      expect.closeTo(1.2, 12),
      expect.closeTo(-0.6, 12),
    ])
    const cov = toArray(truth.posteriorCovariance(x, schedule, 0.5)) as number[][][]
    expect(cov[0]?.[0]?.[0]).toBeCloseTo(0.64, 12)
    expect(cov[0]?.[1]?.[1]).toBeCloseTo(0.64, 12)
    expect(cov[0]?.[0]?.[1]).toBeCloseTo(0, 14)
  })

  it('matches a numerical integral of the posterior of a two-component mixture in one dimension', () => {
    const [means, stds, weights] = [
      [-1.5, 1],
      [0.4, 0.7],
      [0.3, 0.7],
    ] as const
    const [alpha, sigma, x] = [0.8, 0.5, 0.3]
    const truth = gaussianMixtureTruth({ means: [[means[0]], [means[1]]], stds: [...stds], weights: [...weights] })
    let [z, m1, m2] = [0, 0, 0]
    const steps = 6000
    for (let i = 0; i <= steps; i++) {
      const x0 = -8 + (16 * i) / steps
      const w = i === 0 || i === steps ? 0.5 : 1
      const prior =
        weights[0] * normalDensity(x0, means[0], stds[0] ** 2) + weights[1] * normalDensity(x0, means[1], stds[1] ** 2)
      const p = w * prior * normalDensity(x, alpha * x0, sigma ** 2)
      z += p
      m1 += p * x0
      m2 += p * x0 * x0
    }
    const [mean, variance] = [m1 / z, m2 / z - (m1 / z) ** 2]
    const schedule = fixed(alpha, sigma)
    expect(item1(truth.posteriorMean([[x]], schedule, 0.5))).toBeCloseTo(mean, 6)
    expect(item1(truth.posteriorCovariance([[x]], schedule, 0.5))).toBeCloseTo(variance, 6)
  })

  const truth = gaussianMixtureTruth({
    means: [
      [-1, 0],
      [1, 0.5],
      [0, -1],
    ],
    stds: [0.5, 0.3, 0.4],
    weights: [1, 2, 1],
  })
  const points = [
    [0.2, -0.3],
    [1.1, 0.4],
    [-0.7, 0.9],
  ]

  it("is Tweedie's formula: (x + sigma^2 score) / alpha, with the engine's score", () => {
    const schedule = linearSchedule()
    const t = 0.4
    const [alpha, sigma] = [schedule.alpha(t), schedule.sigma(t)]
    const mean = toArray(truth.posteriorMean(points, schedule, t)) as number[][]
    const score = toArray(truth.score(points, schedule, t)) as number[][]
    for (const [i, row] of points.entries())
      for (const [j, v] of row.entries())
        expect(mean[i]?.[j]).toBeCloseTo((v + sigma ** 2 * ((score[i] as number[])[j] as number)) / alpha, 11)
  })

  it('has the denoiser Jacobian alpha Cov / sigma^2: the derivative of the mean in x', () => {
    for (const [schedule, t] of [
      [fixed(0.7, 0.6), 0.5],
      [linearSchedule(), 0.4],
    ] as const) {
      const [alpha, sigma] = [schedule.alpha(t), schedule.sigma(t)]
      for (const point of points) {
        const f = (x: Value): Value => reshape(truth.posteriorMean(reshape(x, [1, 2]), schedule, t), [2])
        const jac = toArray(jacobian(f)(tensor(point))) as number[][]
        const cov = (toArray(truth.posteriorCovariance([point], schedule, t)) as number[][][])[0] as number[][]
        for (let i = 0; i < 2; i++)
          for (let j = 0; j < 2; j++)
            expect(jac[i]?.[j]).toBeCloseTo((alpha * ((cov[i] as number[])[j] as number)) / sigma ** 2, 9)
      }
    }
  })

  it('has a symmetric positive semi-definite covariance', () => {
    const cov = toArray(truth.posteriorCovariance(points, fixed(0.9, 0.4), 0.5)) as number[][][]
    for (const c of cov) {
      expect(c[0]?.[1]).toBeCloseTo(c[1]?.[0] as number, 14)
      const values = Array.from(toFlat(eigvalsh(c)))
      expect(Math.min(...values)).toBeGreaterThan(-1e-12)
    }
  })

  it('takes a time per row and agrees with the single-time calls', () => {
    const schedule = linearSchedule()
    const times = [0.2, 0.5, 0.9]
    const rows = toArray(truth.posteriorMean(points, schedule, times)) as number[][]
    const covs = toArray(truth.posteriorCovariance(points, schedule, times)) as number[][][]
    for (const [i, point] of points.entries()) {
      const one = toArray(truth.posteriorMean([point], schedule, times[i] as number)) as number[][]
      const oneCov = toArray(truth.posteriorCovariance([point], schedule, times[i] as number)) as number[][][]
      expect(rows[i]).toEqual(one[0])
      expect(covs[i]).toEqual(oneCov[0])
    }
  })

  it('leaves the data alone at tiny noise and returns the prior mean and covariance at huge noise', () => {
    const tiny = fixed(1, 1e-3)
    const near = toArray(truth.posteriorMean(points, tiny, 0.5)) as number[][]
    for (const [i, row] of points.entries()) for (const [j, v] of row.entries()) expect(near[i]?.[j]).toBeCloseTo(v, 3)
    const cov = toArray(truth.posteriorCovariance([points[0] as number[]], tiny, 0.5)) as number[][][]
    expect(cov[0]?.[0]?.[0]).toBeCloseTo(1e-6, 7)
    // Noise so large that x_t says nothing: the posterior is the mixture itself, mean sum w mu.
    const far = toArray(truth.posteriorMean([[0, 0]], fixed(1e-3, 1e3), 0.5)) as number[][]
    expect(far[0]?.[0]).toBeCloseTo((-1 * 1 + 1 * 2 + 0 * 1) / 4, 3)
    expect(far[0]?.[1]).toBeCloseTo((0 * 1 + 0.5 * 2 - 1 * 1) / 4, 3)
  })
})

/** The one number of a one-element tensor. */
function item1(v: Value): number {
  return (toFlat(v) as ArrayLike<number>)[0] as number
}
