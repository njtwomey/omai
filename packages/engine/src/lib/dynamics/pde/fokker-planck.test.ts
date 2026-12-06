import { describe, expect, it } from 'vitest'
import { fokkerPlanck, scharfetterGummel, stationaryDensity, stationaryDensityDiscrete } from './fokker-planck.ts'

describe('Fokker-Planck', () => {
  const ou = { drift: (x: number) => -2 * x, sigma: () => 1 }

  it('conserves mass, stays positive and matches the OU moments', () => {
    const ev = fokkerPlanck(ou, (x) => Math.exp(-((x - 1) ** 2) / 0.02), [-4, 4], 400, { dt: 0.005, tEnd: 0.5 })
    const p = Array.from(ev.p.data).slice(-400)
    expect(Math.abs(p.reduce((a, v) => a + v * 0.02, 0) - 1)).toBeLessThan(1e-12)
    expect(p.every((v) => v >= 0)).toBe(true)
    const t = 0.5
    expect(Math.abs((ev.mean.at(-1) ?? 0) - Math.exp(-2 * t))).toBeLessThan(5e-3)
    const v = 0.25 * (1 - Math.exp(-4 * t)) + 0.01 * Math.exp(-4 * t)
    expect(Math.abs((ev.variance.at(-1) ?? 0) - v)).toBeLessThan(5e-3)
  })

  it('the discrete and continuous stationary densities agree, and the generator conserves mass', () => {
    const disc = stationaryDensityDiscrete(ou, [-3, 3], 120)
    const cont = stationaryDensity(ou, [-3, 3], 2001)
    const at = (x: number): number => cont.p[Math.round(((x + 3) / 6) * 2000)] ?? 0
    disc.x.forEach((x, i) => {
      expect(Math.abs((disc.p[i] ?? 0) - at(x))).toBeLessThan(5e-3)
    })
    const g = scharfetterGummel({ drift: (x) => Math.sin(x), sigma: (x) => 1 + 0.5 * Math.cos(x) }, [-2, 2], 30)
    const colSums = new Float64Array(30)
    g.rows.forEach((row) => {
      for (const [j, w] of row) colSums[j] = (colSums[j] ?? 0) + w
    })
    for (const s of colSums) expect(Math.abs(s)).toBeLessThan(1e-10)
  })

  it('a diffusion that varies with x: a driftless geometric Brownian motion keeps its mean, and the stationary densities agree', () => {
    // dX = X dW has D = x^2 / 2 and the mean E[X] = 1 for all time; with the flux mu p - D p_x (the drift D' missing) the
    // mean rose to 1.52 at t = 0.5 on [0.01, 4]. The domain here is wide enough that the density does not reach the wall
    // (a reflecting wall at 4 holds back 1% of the lognormal mass at t = 0.5 and the mean reads 0.977).
    const gbm = { drift: () => 0, sigma: (x: number) => x }
    const start = (x: number): number => Math.exp(-((x - 1) ** 2) / (2 * 0.05 ** 2))
    const ev = fokkerPlanck(gbm, start, [0.01, 5], 500, { dt: 0.001, tEnd: 0.25, theta: 0.5, every: 500 })
    expect(Math.abs((ev.mean.at(-1) ?? 0) - 1)).toBeLessThan(1e-3)
    // The variance of X is exp(sigma^2 t) (1 + s0^2) - 1 for a start of variance s0^2 = 0.0025: 0.2872 at t = 0.25.
    expect(Math.abs((ev.variance.at(-1) ?? 0) - (Math.exp(0.25) * 1.0025 - 1))).toBeLessThan(0.01)
    // Drift and diffusion both varying: the discrete generator's null vector is the closed-form stationary density.
    const process = { drift: (x: number) => 1 - x, sigma: (x: number) => 0.5 + 0.4 * x }
    const disc = stationaryDensityDiscrete(process, [0, 4], 400)
    const cont = stationaryDensity(process, [0, 4], 4001)
    disc.x.forEach((x, i) => {
      const exact = cont.p[Math.round((x / 4) * 4000)] ?? 0
      expect(Math.abs((disc.p[i] ?? 0) - exact)).toBeLessThan(2e-3 * Math.max(1, exact))
    })
  })

  it('validates inputs', () => {
    expect(() => scharfetterGummel(ou, [0, 1], 1)).toThrow()
    expect(() => scharfetterGummel({ drift: () => 0, sigma: () => 0 }, [0, 1], 4)).toThrow()
    expect(() => fokkerPlanck(ou, () => 0, [0, 1], 4, { dt: 0.1, tEnd: 1 })).toThrow()
  })
})
