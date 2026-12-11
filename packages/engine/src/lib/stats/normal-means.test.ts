import { describe, expect, it } from 'vitest'
import { integrate } from './_util.ts'
import { normalMeansPosterior } from './normal-means.ts'

const phi = (z: number): number => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)

/** Posterior mean and variance by integrating theta times (and theta squared times) likelihood x prior directly. */
function byIntegration(y: number, sigma: number, logPrior: (t: number) => number): { mean: number; variance: number } {
  const f = (k: number) => (t: number) => t ** k * phi((y - t) / sigma) * Math.exp(logPrior(t))
  const over = (k: number): number => integrate(f(k), -40, 0, 1e-12) + integrate(f(k), 0, 40, 1e-12)
  const z = over(0)
  const mean = over(1) / z
  return { mean, variance: over(2) / z - mean * mean }
}

describe('normalMeansPosterior', () => {
  it('Gaussian: the shrinkage factor tau^2 / (tau^2 + sigma^2) and the conjugate variance', () => {
    const p = normalMeansPosterior([-3, 0, 5], { kind: 'gaussian', tau: 2 }, 1.5)
    expect(Array.from(p.mean.data)).toEqual([-3 * (4 / (4 + 2.25)), 0, 5 * (4 / (4 + 2.25))])
    expect(p.variance.data[1]).toBeCloseTo((4 * 2.25) / (4 + 2.25), 12)
  })
  it('Laplace: the closed form agrees with integrating theta against the posterior density', () => {
    for (const [y, scale, sigma] of [
      [0.5, 1, 1],
      [-2.5, 0.7, 1],
      [4, 2, 0.5],
      [0, 1, 1],
    ] as const) {
      const p = normalMeansPosterior([y], { kind: 'laplace', scale }, sigma)
      const ref = byIntegration(y, sigma, (t) => -Math.abs(t) / scale)
      expect(p.mean.data[0]).toBeCloseTo(ref.mean, 8)
      expect(p.variance.data[0]).toBeCloseTo(ref.variance, 7)
    }
  })
  it('Laplace: odd in y, zero at 0, and close to the soft threshold y - sigma^2 / scale for a large y', () => {
    const p = normalMeansPosterior([-5, 0, 5, 30], { kind: 'laplace', scale: 1 }, 1)
    expect(p.mean.data[0]).toBeCloseTo(-(p.mean.data[2] ?? 0), 12)
    expect(p.mean.data[1]).toBeCloseTo(0, 12)
    expect(p.mean.data[3]).toBeCloseTo(29, 8)
  })
  it('horseshoe: the quadrature over log lambda agrees with an adaptive integral, and large observations are left alone', () => {
    for (const [y, tau] of [
      [0.3, 0.5],
      [2, 0.5],
      [8, 0.1],
    ] as const) {
      const p = normalMeansPosterior([y], { kind: 'horseshoe', tau }, 1)
      const weight = (u: number): number => {
        const l2 = Math.exp(2 * u)
        const v = 1 + tau * tau * l2
        return ((((2 / Math.PI) * Math.exp(u)) / (1 + l2)) * Math.exp(-(y * y) / (2 * v))) / Math.sqrt(v)
      }
      const keep = (u: number): number => (tau * tau * Math.exp(2 * u)) / (1 + tau * tau * Math.exp(2 * u))
      const mean = integrate((u) => y * keep(u) * weight(u), -20, 20, 1e-12) / integrate(weight, -20, 20, 1e-12)
      expect(p.mean.data[0]).toBeCloseTo(mean, 7)
    }
    const big = normalMeansPosterior([0.2, 15], { kind: 'horseshoe', tau: 0.1 })
    expect(Math.abs(big.mean.data[0] ?? 1)).toBeLessThan(0.02)
    expect(big.mean.data[1]).toBeGreaterThan(14.5)
  })
  it('spike and slab: Bayes rule between the spike and the slab, with the inclusion probability', () => {
    const p = normalMeansPosterior([0.2, 4], { kind: 'spikeSlab', inclusion: 0.3, slab: 3 }, 1)
    const incl = (y: number): number => {
      const slab = (0.3 * phi(y / Math.sqrt(10))) / Math.sqrt(10)
      const spike = 0.7 * phi(y)
      return slab / (slab + spike)
    }
    expect(p.inclusion?.data[0]).toBeCloseTo(incl(0.2), 12)
    expect(p.inclusion?.data[1]).toBeCloseTo(incl(4), 12)
    expect(p.mean.data[1]).toBeCloseTo(incl(4) * 4 * (9 / 10), 12)
    // The variance is that of the mixture: the within-slab variance plus the spread of the two means.
    const pi = incl(4)
    const slabMean = 4 * 0.9
    expect(p.variance.data[1]).toBeCloseTo(pi * (0.9 + slabMean ** 2) - (pi * slabMean) ** 2, 12)
    expect(normalMeansPosterior([1], { kind: 'gaussian', tau: 1 }).inclusion).toBeUndefined()
  })
  it('refuses a non-positive scale or noise and an inclusion outside (0, 1)', () => {
    expect(() => normalMeansPosterior([1], { kind: 'gaussian', tau: 0 })).toThrow(/tau/)
    expect(() => normalMeansPosterior([1], { kind: 'laplace', scale: -1 })).toThrow(/scale/)
    expect(() => normalMeansPosterior([1], { kind: 'gaussian', tau: 1 }, 0)).toThrow(/noise/)
    expect(() => normalMeansPosterior([1], { kind: 'spikeSlab', inclusion: 1, slab: 1 })).toThrow(/inclusion/)
    expect(() => normalMeansPosterior([1], { kind: 'horseshoe', tau: 1, grid: 2 })).toThrow(/grid/)
  })
})
