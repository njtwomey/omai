import { describe, expect, it } from 'vitest'
import { toArray, toFlat } from '../tensor/index.ts'
import * as D from './index.ts'

const gauss = D.gaussianMixtureTruth({ means: [[1.5]], stds: 0.4 })
const mixture = D.gaussianMixtureTruth({ means: [[-1.5], [1.2]], stds: [0.25, 0.45], weights: [0.4, 0.6] })
const paths: readonly D.FlowPath[] = ['linear', 'trigonometric', D.linearSchedule()]

/** The marginal law of x_t = a x_0 + b x_1 for x_0 ~ N(0, 1) and x_1 ~ N(mu, s^2): N(b mu, a^2 + b^2 s^2). */
const gaussianFlow = (path: D.FlowPath, mu: number, s: number) => {
  const c = D.flowPathCoefficients(path)
  const sd = (t: number): number => Math.sqrt(c.noise(t) ** 2 + (c.data(t) * s) ** 2)
  /** The deterministic flow keeps the standardised coordinate: x_t = b mu + sd_t (x_r - b_r mu) / sd_r. */
  return (x: number, r: number, t: number): number => c.data(t) * mu + (sd(t) * (x - c.data(r) * mu)) / sd(r)
}

describe('the exact velocity of a Gaussian mixture', () => {
  it('integrates to the closed-form flow of a single Gaussian, for every path', () => {
    for (const path of paths) {
      const flow = gaussianFlow(path, 1.5, 0.4)
      for (const [r, t] of [
        [0, 1],
        [0.2, 0.7],
        [0.9, 0.3],
      ] as const) {
        const start = [[-1], [0], [0.6], [2.2]]
        const got = toArray(gauss.flowMap(start, r, t, { path, steps: 120 })) as number[][]
        for (const [i, x] of start.entries())
          expect((got[i]?.[0] ?? 0) + (x[0] ?? 0)).toBeCloseTo(flow(x[0] ?? 0, r, t), 6)
      }
    }
  })

  it('satisfies the continuity equation dp/dt + d(p v)/dx = 0 for a two-component mixture, for every path', () => {
    const h = 1e-4
    for (const path of paths) {
      const c = D.flowPathCoefficients(path)
      const density = (x: number, t: number): number => {
        const schedule = D.defineSchedule({ name: 'p', kind: 'vp', tMin: 0, tMax: 1, alpha: c.data, sigma: c.noise })
        return Math.exp(toFlat(mixture.logDensity([[x]], schedule, t))[0] ?? 0)
      }
      const flux = (x: number, t: number): number => density(x, t) * (toFlat(mixture.velocity([[x]], t, path))[0] ?? 0)
      for (const t of [0.15, 0.5, 0.85])
        for (const x of [-1.6, -0.4, 0.3, 1.2]) {
          const dpdt = (density(x, t + h) - density(x, t - h)) / (2 * h)
          const dfdx = (flux(x + h, t) - flux(x - h, t)) / (2 * h)
          expect(Math.abs(dpdt + dfdx)).toBeLessThan(1e-5 * (1 + Math.abs(dpdt)))
        }
    }
  })

  it('has the closed forms at the ends: the mean minus x at t = 0, and x itself at t = 1', () => {
    const mean = 0.4 * -1.5 + 0.6 * 1.2
    for (const x of [-1, 0.2, 1.7]) {
      expect(toFlat(mixture.velocity([[x]], 0))[0]).toBeCloseTo(mean - x, 12)
      expect(toFlat(mixture.velocity([[x]], 1))[0]).toBeCloseTo(x, 12)
    }
  })

  it('takes a time per row, as many single-time calls', () => {
    const rows = [[-0.5], [0.3], [1.1]]
    const times = [0.2, 0.55, 0.9]
    const together = toArray(mixture.velocity(rows, times)) as number[][]
    times.forEach((t, i) => {
      const alone = toArray(mixture.velocity([rows[i] ?? []], t)) as number[][]
      expect(together[i]?.[0]).toBeCloseTo(alone[0]?.[0] ?? Number.NaN, 14)
    })
  })

  it('works in two dimensions: the velocity is a vector per point', () => {
    const plane = D.gaussianMixtureTruth({
      means: [
        [-2, 1],
        [2, 1],
      ],
      stds: 0.35,
    })
    const v = plane.velocity(
      [
        [0.5, -0.5],
        [1, 1],
        [-1, 0],
      ],
      0.4,
    )
    expect(v.shape).toEqual([3, 2])
    // By symmetry in the first coordinate the velocity at (0, y) points along y only.
    expect(Math.abs(toFlat(plane.velocity([[0, 0.3]], 0.6))[0] ?? 1)).toBeLessThan(1e-12)
  })
})

describe('the exact flow map and average velocity', () => {
  const x = [[-1.2], [0.1], [1.0]]

  it('composes: the flow over [0, 1/2] then [1/2, 1] is the flow over [0, 1]', () => {
    const whole = toArray(mixture.flowMap(x, 0, 1, { steps: 64 })) as number[][]
    const first = toArray(mixture.flowMap(x, 0, 0.5, { steps: 64 })) as number[][]
    const moved = x.map((p, i) => [(p[0] ?? 0) + (first[i]?.[0] ?? 0)])
    const second = toArray(mixture.flowMap(moved, 0.5, 1, { steps: 64 })) as number[][]
    for (const [i, w] of whole.entries())
      expect((first[i]?.[0] ?? 0) + (second[i]?.[0] ?? 0)).toBeCloseTo(w[0] ?? Number.NaN, 7)
  })

  it('is reversible: running the flow backwards from its end point returns the start', () => {
    const forward = toArray(mixture.flowMap(x, 0.1, 0.9, { steps: 64 })) as number[][]
    const end = x.map((p, i) => [(p[0] ?? 0) + (forward[i]?.[0] ?? 0)])
    const back = toArray(mixture.flowMap(end, 0.9, 0.1, { steps: 64 })) as number[][]
    for (const [i, b] of back.entries()) expect(b[0]).toBeCloseTo(-(forward[i]?.[0] ?? Number.NaN), 8)
  })

  it('has an average velocity that is the displacement over the interval, and the velocity when the interval is empty', () => {
    const d = toArray(mixture.flowMap(x, 0.2, 0.8, { steps: 48 })) as number[][]
    const u = toArray(mixture.averageVelocity(x, 0.2, 0.8, { steps: 48 })) as number[][]
    for (const [i, row] of u.entries()) expect(row[0]).toBeCloseTo((d[i]?.[0] ?? Number.NaN) / 0.6, 12)
    const v = toArray(mixture.velocity(x, 0.4)) as number[][]
    const same = toArray(mixture.averageVelocity(x, 0.4, 0.4)) as number[][]
    for (const [i, row] of same.entries()) expect(row[0]).toBeCloseTo(v[i]?.[0] ?? Number.NaN, 14)
    // One step of the average velocity lands on the trajectory: x + (t - r) u(x, r, t) is the flow's value.
    const landed = toArray(mixture.flowMap(x, 0.2, 0.8, { steps: 48 })) as number[][]
    for (const [i, row] of landed.entries())
      expect((x[i]?.[0] ?? 0) + 0.6 * (u[i]?.[0] ?? 0)).toBeCloseTo((x[i]?.[0] ?? 0) + (row[0] ?? 0), 12)
  })

  it('moves nothing over an empty interval', () => {
    expect(toFlat(mixture.flowMap(x, 0.3, 0.3))).toEqual(toFlat(mixture.flowMap(x, 0.3, 0.3)).map(() => 0))
  })

  it('carries the noise distribution to the data: the mean of the flowed samples is the mixture mean', () => {
    // 0.4 (-1.5) + 0.6 (1.2) = 0.12; a grid of noise quantiles stands for the standard normal.
    const noise = [-1.6449, -1.0364, -0.6745, -0.3853, -0.1257, 0.1257, 0.3853, 0.6745, 1.0364, 1.6449].map((z) => [z])
    const moved = toArray(mixture.flowMap(noise, 0, 1, { steps: 64 })) as number[][]
    const ends = noise.map((p, i) => (p[0] ?? 0) + (moved[i]?.[0] ?? 0))
    expect(ends.reduce((a, b) => a + b, 0) / ends.length).toBeCloseTo(0.12, 1)
    // The flow is monotone in one dimension: ordered noise stays ordered.
    expect(ends.every((e, i) => i === 0 || e > (ends[i - 1] ?? Number.POSITIVE_INFINITY))).toBe(true)
  })
})
