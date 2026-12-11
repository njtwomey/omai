import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { key } from '../random/index.ts'
import { add, item, mul, sum, tensor, toFlat, type Value, zeros } from '../tensor/index.ts'
import { geometricBrownianMotion, ornsteinUhlenbeck, simulateDiffusion } from './diffusions.ts'
import { timeGrid } from './paths.ts'
import { convertCalculus, type Sde } from './sde.ts'
import { eulerMaruyamaLogLikelihood } from './sde-likelihood.ts'

const constant = (y: Value, c: number): Value => add(zeros(y.shape), c)

/** Brownian motion with drift mu and volatility sigma: its Euler-Maruyama step is its exact step. */
const brownian = (mu: number, sigma: number): Sde => ({
  drift: (_t, y) => constant(y, mu),
  diffusion: (_t, y) => constant(y, sigma),
})

describe('eulerMaruyamaLogLikelihood', () => {
  it('is the sum of the normal log densities of the increments for Brownian motion with drift (exact there)', () => {
    const times = [0, 0.5, 1.25, 2]
    const paths = [
      [0.1, 0.4, 1.3, 1.9],
      [-0.2, 0.3, 0.1, 0.8],
    ]
    const mu = 0.7
    const sigma = 1.3
    let expected = 0
    for (const path of paths) {
      for (let k = 0; k < 3; k++) {
        const dt = (times[k + 1] ?? 0) - (times[k] ?? 0)
        const z = ((path[k + 1] ?? 0) - (path[k] ?? 0) - mu * dt) / (sigma * Math.sqrt(dt))
        expected += -0.5 * z * z - Math.log(sigma * Math.sqrt(dt)) - 0.5 * Math.log(2 * Math.PI)
      }
    }
    expect(item(eulerMaruyamaLogLikelihood(brownian(mu, sigma), paths, times))).toBeCloseTo(expected, 12)
  })

  it('reads one standard Brownian step of length 1 as the standard normal density at 1', () => {
    const value = item(eulerMaruyamaLogLikelihood(brownian(0, 1), [[0, 1]], [0, 1]))
    expect(value).toBeCloseTo(-0.5 - 0.5 * Math.log(2 * Math.PI), 14)
  })

  it('approaches the exact Ornstein-Uhlenbeck transition density as the step shrinks, with an error of the order of the step', () => {
    const theta = 1.5
    const mu = 0.5
    const sigma = 0.8
    const ou = ornsteinUhlenbeck({ theta, mu, sigma })
    // Transitions at a fixed number of exact standard deviations from the exact mean, so only the step changes.
    const gap = (dt: number, z: number): number => {
      const mean = mu + (1 - mu) * Math.exp(-theta * dt)
      const sd = Math.sqrt((sigma ** 2 * (1 - Math.exp(-2 * theta * dt))) / (2 * theta))
      const paths = [[1, mean + z * sd]]
      const approx = item(eulerMaruyamaLogLikelihood(ou, paths, [0, dt]))
      const exact = item(eulerMaruyamaLogLikelihood(ou, paths, [0, dt], { exact: true }))
      return Math.abs(approx - exact)
    }
    for (const z of [0, 2, -1.5]) {
      const coarse = gap(0.04, z)
      const fine = gap(0.02, z)
      const finer = gap(0.01, z)
      expect(finer).toBeLessThan(fine)
      expect(fine).toBeLessThan(coarse)
      // Halving the step halves the error: first order.
      expect(fine / coarse).toBeGreaterThan(0.3)
      expect(fine / coarse).toBeLessThan(0.7)
      expect(finer / fine).toBeGreaterThan(0.3)
      expect(finer / fine).toBeLessThan(0.7)
    }
  })

  it('approaches the exact geometric Brownian motion (log-normal) transition likelihood at small steps', () => {
    const gbm = geometricBrownianMotion({ mu: 0.3, sigma: 0.4 })
    const steps = 400
    const times = timeGrid(1, steps)
    const paths = simulateDiffusion(key(5), gbm, 1, times, { paths: 10 })
    const approx = item(eulerMaruyamaLogLikelihood(gbm, paths.values, times))
    const exact = item(eulerMaruyamaLogLikelihood(gbm, paths.values, times, { exact: true }))
    expect(Math.abs(approx - exact) / (10 * steps)).toBeLessThan(0.01)
  })

  it('has the volatility that maximises it equal to the closed form sqrt(mean (dy - f dt)^2 / dt)', () => {
    const times = timeGrid(2, 200)
    const theta = 1
    const ou = ornsteinUhlenbeck({ theta, sigma: 0.6 })
    const paths = simulateDiffusion(key(7), ou, 1, times, { paths: 20 }).values
    const dt = 2 / 200
    const flat = toFlat(paths)
    let total = 0
    let count = 0
    for (let p = 0; p < 20; p++) {
      for (let k = 0; k < 200; k++) {
        const y = flat[p * 201 + k] ?? 0
        const dy = (flat[p * 201 + k + 1] ?? 0) - y
        total += (dy + theta * y * dt) ** 2 / dt
        count += 1
      }
    }
    const closedForm = Math.sqrt(total / count)
    const at = (sigma: number): number =>
      item(eulerMaruyamaLogLikelihood({ ...ou, diffusion: (_t, y) => constant(y, sigma) }, paths, times))
    const grid = Array.from({ length: 81 }, (_, i) => closedForm * (0.8 + 0.005 * i))
    const best = grid.reduce((a, b) => (at(b) > at(a) ? b : a))
    expect(Math.abs(best - closedForm)).toBeLessThan(0.0051 * closedForm)
    // And the closed form is close to the truth that generated the paths.
    expect(closedForm).toBeGreaterThan(0.5)
    expect(closedForm).toBeLessThan(0.7)
  })

  it('differentiates in the parameters the coefficients close over (against central differences)', () => {
    const times = timeGrid(1, 60)
    const paths = simulateDiffusion(key(9), ornsteinUhlenbeck({ theta: 2, sigma: 0.5 }), 1, times, { paths: 8 }).values
    const loglik = (p: Value): Value => {
      const theta = sum(mul(p, tensor([1, 0])))
      const sigma = sum(mul(p, tensor([0, 1])))
      return eulerMaruyamaLogLikelihood(
        { drift: (_t, y) => mul(y, mul(theta, -1)), diffusion: (_t, y) => add(zeros(y.shape), sigma) },
        paths,
        times,
      )
    }
    const p0 = [1.7, 0.55]
    const g = toFlat(grad(loglik)(tensor(p0)))
    const h = 1e-6
    for (const i of [0, 1]) {
      const up = p0.map((x, k) => (k === i ? x + h : x))
      const down = p0.map((x, k) => (k === i ? x - h : x))
      const numeric = (item(loglik(tensor(up))) - item(loglik(tensor(down)))) / (2 * h)
      expect(g[i]).toBeCloseTo(numeric, 4)
    }
  })

  it('is largest near the parameters that generated the paths (the maximum-likelihood idea)', () => {
    const times = timeGrid(2, 400)
    const truth = { theta: 2, sigma: 0.7 }
    const paths = simulateDiffusion(key(1), ornsteinUhlenbeck(truth), 0.5, times, { paths: 30 }).values
    const at = (theta: number, sigma: number): number =>
      item(eulerMaruyamaLogLikelihood(ornsteinUhlenbeck({ theta, sigma }), paths, times))
    const best = at(truth.theta, truth.sigma)
    for (const [theta, sigma] of [
      [1, 0.7],
      [3.5, 0.7],
      [2, 0.5],
      [2, 0.95],
      [0.5, 1.5],
    ] as const) {
      expect(at(theta, sigma)).toBeLessThan(best)
    }
  })

  it('treats general noise as a multivariate normal step, and agrees with diagonal noise when g is diagonal', () => {
    const times = [0, 0.4]
    const paths = [
      [
        [0.2, -0.1],
        [0.5, 0.3],
      ],
    ]
    const g = [
      [0.8, 0.3],
      [0, 0.6],
    ]
    const general: Sde = {
      noise: 'general',
      noiseDim: 2,
      drift: (_t, y) => zeros(y.shape),
      diffusion: (_t, y) => add(zeros([y.shape[0] ?? 1, 2, 2]), tensor(g)),
    }
    // Covariance g g' dt, evaluated by hand for the 2 x 2 case.
    const dt = 0.4
    const [a, b, e] = [0.8, 0.3, 0.6]
    const c = [
      [a * a + b * b, b * e],
      [b * e, e * e],
    ].map((r) => r.map((x) => x * dt))
    const det = (c[0]?.[0] ?? 0) * (c[1]?.[1] ?? 0) - (c[0]?.[1] ?? 0) ** 2
    const [d0, d1] = [0.3, 0.4]
    const maha = ((c[1]?.[1] ?? 0) * d0 ** 2 - 2 * (c[0]?.[1] ?? 0) * d0 * d1 + (c[0]?.[0] ?? 0) * d1 ** 2) / det
    expect(item(eulerMaruyamaLogLikelihood(general, paths, times))).toBeCloseTo(
      -0.5 * maha - 0.5 * Math.log(det) - Math.log(2 * Math.PI),
      12,
    )
    const diag = [0.8, 0.6]
    const asGeneral: Sde = {
      ...general,
      diffusion: (_t, y) =>
        add(
          zeros([y.shape[0] ?? 1, 2, 2]),
          tensor([
            [0.8, 0],
            [0, 0.6],
          ]),
        ),
    }
    const asDiagonal: Sde = {
      drift: (_t, y) => zeros(y.shape),
      diffusion: (_t, y) => add(zeros(y.shape), tensor(diag)),
    }
    expect(item(eulerMaruyamaLogLikelihood(asGeneral, paths, times))).toBeCloseTo(
      item(eulerMaruyamaLogLikelihood(asDiagonal, paths, times)),
      12,
    )
  })

  it('reads a Stratonovich equation as the Ito equation with the corrected drift', () => {
    const gbm = geometricBrownianMotion({ mu: 0.2, sigma: 0.5 })
    const times = timeGrid(1, 50)
    const paths = simulateDiffusion(key(2), gbm, 1, times, { paths: 4 }).values
    const stratonovich = convertCalculus(gbm)
    expect(stratonovich.calculus).toBe('stratonovich')
    expect(item(eulerMaruyamaLogLikelihood(stratonovich, paths, times))).toBeCloseTo(
      item(eulerMaruyamaLogLikelihood(gbm, paths, times)),
      9,
    )
  })

  it('rejects paths that do not match the times, a missing exact law and a singular scalar noise', () => {
    expect(() => eulerMaruyamaLogLikelihood(brownian(0, 1), [[0, 1, 2]], [0, 1])).toThrow(/paths must be/)
    expect(() => eulerMaruyamaLogLikelihood(brownian(0, 1), [[0, 1]], [0, 1], { exact: true })).toThrow(
      /transition law/,
    )
    expect(() => eulerMaruyamaLogLikelihood(brownian(0, 1), [[0]], [0])).toThrow(/at least two/)
    const scalar: Sde = { ...brownian(0, 1), noise: 'scalar' }
    expect(() =>
      eulerMaruyamaLogLikelihood(
        scalar,
        [
          [
            [0, 0],
            [1, 1],
          ],
        ],
        [0, 1],
      ),
    ).toThrow(/singular/)
    // One coordinate is fine.
    expect(item(eulerMaruyamaLogLikelihood(scalar, [[0, 1]], [0, 1]))).toBeCloseTo(
      -0.5 - 0.5 * Math.log(2 * Math.PI),
      12,
    )
  })

  it('sums normal log densities: one more path adds its own likelihood', () => {
    const sde = brownian(0.1, 0.9)
    const times = [0, 1, 2]
    const a = [0, 0.5, 0.2]
    const b = [1, 0.7, 1.9]
    const both = item(eulerMaruyamaLogLikelihood(sde, [a, b], times))
    const separately =
      item(eulerMaruyamaLogLikelihood(sde, [a], times)) + item(eulerMaruyamaLogLikelihood(sde, [b], times))
    expect(both).toBeCloseTo(separately, 12)
  })
})

describe('eulerMaruyamaLogLikelihood with autonomous coefficients', () => {
  // Uneven steps, so the step size is a column of its own in the batch.
  const times = [0, 0.1, 0.25, 0.3, 0.55, 0.7, 1]
  const ou = (theta: Value, sigma: Value): Sde => ({
    drift: (_t, y) => mul(y, mul(theta, -1)),
    diffusion: (_t, y) => add(zeros(y.shape), sigma),
  })
  const paths = simulateDiffusion(key(3), ornsteinUhlenbeck({ theta: 1.5, sigma: 0.4 }), 1, times, { paths: 5 }).values

  it('is the same likelihood as one evaluation per observation time, in one evaluation of the coefficients', () => {
    let calls = 0
    const counted: Sde = {
      drift: (t, y) => {
        calls++
        return mul(y, -1.5 + 0 * t)
      },
      diffusion: (_t, y) => add(zeros(y.shape), 0.4),
    }
    const stepwise = item(eulerMaruyamaLogLikelihood(counted, paths, times))
    expect(calls).toBe(times.length - 1)
    calls = 0
    // The batched call passes t = NaN, which this drift reads, so it needs a drift that does not.
    const free: Sde = {
      drift: (_t, y) => {
        calls++
        return mul(y, -1.5)
      },
      diffusion: counted.diffusion,
    }
    const batched = item(eulerMaruyamaLogLikelihood(free, paths, times, { autonomous: true }))
    expect(calls).toBe(1)
    expect(batched).toBeCloseTo(stepwise, 10)
  })

  it('has the same gradient in the parameters the coefficients close over', () => {
    const loglik =
      (autonomous: boolean) =>
      (p: Value): Value =>
        eulerMaruyamaLogLikelihood(ou(sum(mul(p, tensor([1, 0]))), sum(mul(p, tensor([0, 1])))), paths, times, {
          autonomous,
        })
    const p0 = tensor([1.7, 0.55])
    const a = toFlat(grad(loglik(false))(p0))
    const b = toFlat(grad(loglik(true))(p0))
    for (const i of [0, 1]) expect(b[i]).toBeCloseTo(a[i] ?? Number.NaN, 8)
  })

  it('agrees for a vector state with a state-dependent drift and diffusion', () => {
    const two = [
      [
        [0.2, -0.1],
        [0.5, 0.3],
        [0.4, 0.1],
        [0.9, -0.2],
      ],
      [
        [-0.3, 0.6],
        [-0.1, 0.5],
        [0.2, 0.8],
        [0.1, 0.4],
      ],
    ]
    const grid = [0, 0.2, 0.3, 0.9]
    const sde: Sde = {
      drift: (_t, y) => mul(y, -0.7),
      diffusion: (_t, y) => add(mul(y, y), 0.3),
    }
    expect(item(eulerMaruyamaLogLikelihood(sde, two, grid, { autonomous: true }))).toBeCloseTo(
      item(eulerMaruyamaLogLikelihood(sde, two, grid)),
      10,
    )
  })

  it('agrees for general noise and for a Stratonovich equation', () => {
    const two = [
      [
        [0.2, -0.1],
        [0.5, 0.3],
        [0.4, 0.1],
      ],
      [
        [-0.3, 0.6],
        [-0.1, 0.5],
        [0.2, 0.8],
      ],
    ]
    const grid = [0, 0.2, 0.7]
    const general: Sde = {
      noise: 'general',
      noiseDim: 2,
      drift: (_t, y) => mul(y, -0.5),
      diffusion: (_t, y) =>
        add(
          zeros([y.shape[0] ?? 1, 2, 2]),
          tensor([
            [0.8, 0.3],
            [0, 0.6],
          ]),
        ),
    }
    expect(item(eulerMaruyamaLogLikelihood(general, two, grid, { autonomous: true }))).toBeCloseTo(
      item(eulerMaruyamaLogLikelihood(general, two, grid)),
      10,
    )
    const stratonovich: Sde = { ...ou(tensor(1.2), tensor(0.5)), calculus: 'stratonovich' }
    expect(item(eulerMaruyamaLogLikelihood(stratonovich, paths, times, { autonomous: true }))).toBeCloseTo(
      item(eulerMaruyamaLogLikelihood(stratonovich, paths, times)),
      10,
    )
  })

  it('fails, and does not give a wrong number, for a drift that reads the time', () => {
    const timed: Sde = { drift: (t, y) => mul(y, t), diffusion: (_t, y) => add(zeros(y.shape), 0.4) }
    expect(() => eulerMaruyamaLogLikelihood(timed, paths, times, { autonomous: true })).toThrow(/NaN/)
    expect(Number.isFinite(item(eulerMaruyamaLogLikelihood(timed, paths, times)))).toBe(true)
  })

  it('is ignored with the exact transition law', () => {
    const law = ornsteinUhlenbeck({ theta: 1.5, sigma: 0.4 })
    expect(item(eulerMaruyamaLogLikelihood(law, paths, times, { exact: true, autonomous: true }))).toBeCloseTo(
      item(eulerMaruyamaLogLikelihood(law, paths, times, { exact: true })),
      12,
    )
  })
})
