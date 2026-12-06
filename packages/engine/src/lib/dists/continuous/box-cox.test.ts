/**
 * The Box-Cox Cole-Green distribution: the log-normal and the truncated normal as its special cases (two routes to the
 * same density), the closed form written out in plain numbers, the quantile function against the CDF, a density that
 * integrates to one, the moments that exist and those that do not, and the mode.
 */

import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { grad, hessian } from '../../autodiff/index.ts'
import { ndtr } from '../../numerics/special/index.ts'
import { item, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { boxCoxColeGreen } from './box-cox.ts'
import { logNormal, truncatedNormal } from './normal.ts'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))
const phi = (z: number): number => item(ndtr(z))

/** Each entry of `actual` against `expected` to `digits` decimals (relative to the reference when `relative`). */
const closeTo = (actual: number[], expected: number[], digits: number, relative = false): void => {
  expect(actual.length).toBe(expected.length)
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i] ?? Number.NaN
    const e = expected[i] ?? Number.NaN
    expect(relative ? a / e : a - e).toBeCloseTo(relative ? 1 : 0, digits)
  }
}

/** The log density of BCCG(mu, sigma, nu) written out with plain numbers. */
const logDensity = (y: number, mu: number, sigma: number, nu: number): number => {
  const z = nu === 0 ? Math.log(y / mu) / sigma : ((y / mu) ** nu - 1) / (nu * sigma)
  const kept = nu === 0 ? 1 : phi(1 / (sigma * Math.abs(nu)))
  return nu * Math.log(y / mu) - 0.5 * z * z - Math.log(y * sigma * Math.sqrt(2 * Math.PI) * kept)
}

/** The CDF of BCCG(mu, sigma, nu) written out with plain numbers. */
const cdfOf = (y: number, mu: number, sigma: number, nu: number): number => {
  const z = nu === 0 ? Math.log(y / mu) / sigma : ((y / mu) ** nu - 1) / (nu * sigma)
  if (nu === 0) return phi(z)
  const cut = phi(-1 / (sigma * Math.abs(nu)))
  const kept = 1 - cut
  return nu > 0 ? (phi(z) - cut) / kept : phi(z) / kept
}

const cases: [number, number, number][] = [
  [10, 0.1, 0],
  [10, 0.15, 0.5],
  [30, 0.12, 1],
  [3, 0.4, 2.5],
  [50, 0.1, -0.5],
  [8, 0.2, -2.5],
  [20, 0.9, 1.5],
]

describe('boxCoxColeGreen', () => {
  it('is the log-normal at nu = 0, as a density, a CDF and a quantile function', () => {
    const own = boxCoxColeGreen(10, 0.3, 0)
    const reference = logNormal(Math.log(10), 0.3)
    const ys = tensor([1, 4, 9, 10, 17, 40])
    const qs = tensor([0.001, 0.2, 0.5, 0.9, 0.999])
    closeTo(flat(own.logProb(ys)), flat(reference.logProb(ys)), 10)
    closeTo(flat(own.cdf(ys)), flat(reference.cdf(ys)), 12)
    closeTo(flat(own.ppf(qs)), flat(reference.ppf(qs)), 10, true)
  })

  it('is the normal truncated at zero at nu = 1', () => {
    const own = boxCoxColeGreen(12, 0.5, 1)
    const reference = truncatedNormal(12, 6, 0, Number.POSITIVE_INFINITY)
    const ys = tensor([0.5, 3, 12, 20, 30])
    const qs = tensor([0.001, 0.2, 0.5, 0.9, 0.999])
    closeTo(flat(own.logProb(ys)), flat(reference.logProb(ys)), 10)
    closeTo(flat(own.cdf(ys)), flat(reference.cdf(ys)), 12)
    closeTo(flat(own.ppf(qs)), flat(reference.ppf(qs)), 8)
  })

  it.each(cases)('matches the closed form for mu %f, sigma %f, nu %f', (mu, sigma, nu) => {
    const d = boxCoxColeGreen(mu, sigma, nu)
    const ys = [0.3, 0.7, 1, 1.4, 2.5].map((r) => r * mu)
    closeTo(
      flat(d.logProb(tensor(ys))),
      ys.map((y) => logDensity(y, mu, sigma, nu)),
      9,
    )
    closeTo(
      flat(d.cdf(tensor(ys))),
      ys.map((y) => cdfOf(y, mu, sigma, nu)),
      12,
    )
  })

  it.each(cases)('has a quantile function that inverts the CDF for mu %f, sigma %f, nu %f', (mu, sigma, nu) => {
    const d = boxCoxColeGreen(mu, sigma, nu)
    const qs = [1e-6, 0.03, 0.25, 0.5, 0.75, 0.97, 1 - 1e-6]
    const ys = flat(d.ppf(tensor(qs)))
    closeTo(flat(d.cdf(tensor(ys))), qs, 9)
    // the upper tail is accurate where 1 - q would round away
    const tail = [1e-10, 1e-5, 0.02]
    closeTo(flat(d.sf(d.isf(tensor(tail)))), tail, 6, true)
    const total = flat(d.cdf(tensor(ys))).map((v, i) => v + (flat(d.sf(tensor(ys)))[i] ?? 0))
    closeTo(
      total,
      total.map(() => 1),
      12,
    )
  })

  it.each(cases)('integrates to one for mu %f, sigma %f, nu %f', (mu, sigma, nu) => {
    // the trapezoid rule on a fine grid over the central range, plus the CDF at the ends for the rest
    const d = boxCoxColeGreen(mu, sigma, nu)
    const lo = item(d.ppf(1e-4))
    const hi = item(d.ppf(1 - 1e-4))
    const m = 4000
    const ys = Array.from({ length: m + 1 }, (_, i) => lo + ((hi - lo) * i) / m)
    const f = flat(d.logProb(tensor(ys))).map(Math.exp)
    let area = 0
    for (let i = 0; i < m; i++) area += 0.5 * ((f[i] ?? 0) + (f[i + 1] ?? 0)) * ((ys[i + 1] ?? 0) - (ys[i] ?? 0))
    expect(area).toBeCloseTo(1 - 2e-4, 4)
  })

  it('has the log-normal moments at nu = 0', () => {
    const d = boxCoxColeGreen(10, 0.3, 0)
    const mean = 10 * Math.exp(0.045)
    expect(item(d.mean())).toBeCloseTo(mean, 6)
    expect(item(d.variance())).toBeCloseTo(mean * mean * Math.expm1(0.09), 5)
    expect(item(d.mode())).toBeCloseTo(10 * Math.exp(-0.09), 12)
  })

  it('has moments only where they exist for a negative power', () => {
    expect(Number.isNaN(item(boxCoxColeGreen(10, 0.05, -0.5).mean()))).toBe(true)
    expect(Number.isNaN(item(boxCoxColeGreen(10, 0.05, -0.5).variance()))).toBe(true)
    expect(item(boxCoxColeGreen(10, 0.05, -1.5).variance())).toBe(Number.POSITIVE_INFINITY)
    expect(Number.isFinite(item(boxCoxColeGreen(10, 0.05, -1.5).mean()))).toBe(true)
    expect(Number.isFinite(item(boxCoxColeGreen(10, 0.05, -3).variance()))).toBe(true)
  })

  it.each(cases)('has a mode that no neighbouring point beats for mu %f, sigma %f, nu %f', (mu, sigma, nu) => {
    const d = boxCoxColeGreen(mu, sigma, nu)
    const mode = item(d.mode())
    const at = (y: number): number => item(d.logProb(y))
    expect(at(mode)).toBeGreaterThanOrEqual(at(mode * 1.01) - 1e-9)
    expect(at(mode)).toBeGreaterThanOrEqual(at(mode * 0.99) - 1e-9)
  })

  it('has a mean from quadrature that matches the sample mean of its own draws', () => {
    const d = boxCoxColeGreen(20, 0.12, 0.8)
    const u = flat(d.ppf(tensor(Array.from({ length: 4000 }, (_, i) => (i + 0.5) / 4000))))
    const sampleMean = u.reduce((a, b) => a + b, 0) / u.length
    expect(sampleMean).toBeCloseTo(item(d.mean()), 2)
  })

  it('has zero density and CDF for non-positive values, and rejects invalid parameters', () => {
    const d = boxCoxColeGreen(10, 0.1, 0.5)
    expect(flat(d.logProb(tensor([-1, 0])))).toEqual([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY])
    expect(flat(d.cdf(tensor([-1, 0])))).toEqual([0, 0])
    expect(() => boxCoxColeGreen(-1, 0.1, 0)).toThrow()
    expect(() => boxCoxColeGreen(1, 0, 0)).toThrow()
  })

  it('has a quantile function that is increasing and inverts the CDF for any parameters (property)', () => {
    fc.assert(
      fc.property(
        fc.double({ min: 0.5, max: 50, noNaN: true }),
        fc.double({ min: 0.02, max: 0.8, noNaN: true }),
        fc.double({ min: -3, max: 3, noNaN: true }),
        fc.double({ min: 0.01, max: 0.99, noNaN: true }),
        (mu, sigma, nu, q) => {
          const d = boxCoxColeGreen(mu, sigma, nu)
          const y = item(d.ppf(q))
          return y > 0 && Math.abs(item(d.cdf(y)) - q) < 1e-7 && item(d.ppf(Math.min(q + 0.005, 0.999))) >= y
        },
      ),
    )
  })
})

describe('the derivatives in nu, through nu = 0', () => {
  // With r = log(y / mu): the score in nu at nu = 0 is r - r^3 / (2 sigma^2) and the curvature is -7 r^4 / (12 sigma^2) (from the
  // series z = (r + nu r^2 / 2 + nu^2 r^3 / 6 + ...) / sigma; the truncation term is zero to every order there).
  const mu = 10
  const sigma = 0.2
  const ys = [6, 8, 10, 12.5, 15]
  const logLik = (nu: Value): Value => sum(boxCoxColeGreen(mu, sigma, nu).logProb(tensor(ys)))
  const score = (nu: number): number => item(grad(logLik)(tensor(nu)))
  const curvature = (nu: number): number => item(hessian(logLik)(tensor(nu)))
  const r = ys.map((y) => Math.log(y / mu))
  const scoreAtZero = r.reduce((a, v) => a + v - v ** 3 / (2 * sigma ** 2), 0)
  const curvatureAtZero = r.reduce((a, v) => a - (7 * v ** 4) / (12 * sigma ** 2), 0)

  it('has the score and the curvature of the series exactly at nu = 0', () => {
    expect(score(0)).toBeCloseTo(scoreAtZero, 9)
    expect(curvature(0)).toBeCloseTo(curvatureAtZero, 8)
  })

  it('has a score and a curvature continuous through zero, with no loss of digits at 1e-8 to 1e-4', () => {
    for (const nu of [1e-8, -1e-8, 1e-7, -1e-6, 1e-5, -1e-4]) {
      expect(score(nu)).toBeCloseTo(scoreAtZero, 3)
      // the curvature moves by about nu times the third derivative, which is of the size of the curvature
      expect(Math.abs(curvature(nu) - curvatureAtZero)).toBeLessThan(
        Math.max(1e-3, 50 * Math.abs(nu)) * Math.abs(curvatureAtZero),
      )
    }
  })

  it('agrees with a central difference of the density at moderate nu, on both sides of the series', () => {
    for (const nu of [-0.3, -0.05, 0.004, 0.05, 0.4]) {
      const h = 1e-5
      const numeric = (item(logLik(tensor(nu + h))) - item(logLik(tensor(nu - h)))) / (2 * h)
      expect(score(nu)).toBeCloseTo(numeric, 5)
    }
  })
})
