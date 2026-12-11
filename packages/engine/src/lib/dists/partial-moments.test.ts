import { describe, expect, it } from 'vitest'
import { quad } from '../numerics/quadrature/index.ts'
import { item, mul, toFlat } from '../tensor/index.ts'
import type { Distribution } from './distribution.ts'
import { exponential, gamma, logNormal, normal, uniform, weibull } from './index.ts'
import { limitedMean, partialMean } from './partial-moments.ts'

/** The same distribution under a name no closed form knows, so the quadrature of the survival function runs. */
const anonymous = (d: Distribution): Distribution => ({ ...d, name: 'unknown' })

const families: [string, Distribution, number[]][] = [
  ['logNormal', logNormal(Math.log(3000), 1), [100, 500, 3000, 20000]],
  ['gamma', gamma(2.5, 0.5), [0.5, 3, 5, 20]],
  ['exponential', exponential(0.25), [0.1, 2, 4, 30]],
  ['weibull', weibull(1.7, 4), [0.5, 3, 4, 12]],
]

describe('partialMean and limitedMean', () => {
  it('match the integral of x f(x) up to b for the normal, whose closed form has no survival-function route', () => {
    const d = normal(1.5, 2)
    for (const b of [-3, 0, 1.5, 4]) {
      const direct = quad((x) => mul(d.prob(x), x), -40, b).value
      expect(item(partialMean(d, b))).toBeCloseTo(item(direct), 9)
    }
    // At the mean the half below it is mu / 2 - sigma phi(0).
    expect(item(partialMean(d, 1.5))).toBeCloseTo(1.5 / 2 - 2 / Math.sqrt(2 * Math.PI), 12)
  })

  it('agree with the survival-function quadrature for each closed-form family', () => {
    for (const [, d, caps] of families) {
      const slow = anonymous(d)
      for (const b of caps) {
        // Relative to the size of the value: the caps run to tens of thousands.
        for (const f of [limitedMean, partialMean]) {
          const exact = item(f(d, b))
          expect(Math.abs(item(f(slow, b)) - exact)).toBeLessThan(1e-9 * Math.max(1, Math.abs(exact)))
        }
      }
    }
  })

  it('are the partial mean plus b times the survival function, tend to the mean and are bounded by min(mean, b)', () => {
    for (const [, d, caps] of families) {
      const mean = item(d.mean())
      for (const b of caps) {
        const lim = item(limitedMean(d, b))
        expect(lim).toBeCloseTo(item(partialMean(d, b)) + b * item(d.sf(b)), 12)
        expect(lim).toBeLessThanOrEqual(Math.min(mean, b) + 1e-12)
        expect(item(partialMean(d, b))).toBeLessThanOrEqual(mean + 1e-12)
      }
      expect(item(limitedMean(d, 1e9))).toBeCloseTo(mean, 8)
      expect(item(limitedMean(d, Number.POSITIVE_INFINITY))).toBeCloseTo(mean, 10)
      expect(item(partialMean(d, 0))).toBe(0)
      expect(item(partialMean(d, -1))).toBe(0)
    }
  })

  it('have the survival function as the derivative of the limited mean', () => {
    for (const [, d, caps] of families) {
      for (const b of caps) {
        const h = 1e-5 * Math.max(1, b)
        const slope = (item(limitedMean(d, b + h)) - item(limitedMean(d, b - h))) / (2 * h)
        expect(slope).toBeCloseTo(item(d.sf(b)), 6)
      }
    }
  })

  it('give the mean thinking tokens under a cap for a log-normal length, against a brute-force sum', () => {
    // Y = 1.5 R with ln R ~ N(ln 2000, 1): E[min(Y, B)] on a fine grid of quantiles of Y.
    const natural = logNormal(Math.log(1.5 * 2000), 1)
    for (const B of [500, 2000, 8000]) {
      const n = 20000
      let total = 0
      for (let i = 0; i < n; i++) total += Math.min(item(natural.ppf((i + 0.5) / n)), B)
      expect(item(limitedMean(natural, B))).toBeCloseTo(total / n, 0)
    }
  })

  it('works on a vector of caps and on a batch of distributions', () => {
    const d = exponential(0.5)
    const v = toFlat(limitedMean(d, [1, 2, 3]))
    expect(v.length).toBe(3)
    expect(v[1]).toBeCloseTo(2 * (1 - Math.exp(-1)), 12)
    const batch = limitedMean(exponential([0.5, 2]), 1.5)
    expect(toFlat(batch)[0]).toBeCloseTo((1 - Math.exp(-0.75)) / 0.5, 12)
    expect(toFlat(batch)[1]).toBeCloseTo((1 - Math.exp(-3)) / 2, 12)
  })

  it('uses the survival function for a bounded distribution and refuses one with no finite lower end', () => {
    const u = uniform(0, 1)
    expect(item(partialMean(u, 0.5))).toBeCloseTo(0.125, 12)
    expect(item(limitedMean(u, 0.5))).toBeCloseTo(0.5 - 0.125, 12)
    expect(item(limitedMean(u, 5))).toBeCloseTo(0.5, 12)
    expect(item(limitedMean(u, -1))).toBe(-1)
    expect(() => partialMean(anonymous(normal(0, 1)), 0)).toThrow(/closed form/)
  })
})
