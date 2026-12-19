// The continuous laws at extreme shapes and at the bounds of their parameters: numeric entropies against mpmath (the
// review's probe, probes/pass5/mp_ref.py at 40 digits), Tukey's lambda near 0 against its logistic limit, and the
// parameters at a closed bound refused.
import { describe, expect, it } from 'vitest'
import { item, toFlat } from '../../tensor/index.ts'
import * as D from '../index.ts'

describe('numeric entropies at extreme shapes', () => {
  it('match mpmath to six figures', () => {
    expect(item(D.rice(30).entropy())).toBeCloseTo(1.41866, 5)
    expect(item(D.burr(0.5, 0.3).entropy())).toBeCloseTo(-2.54547, 5)
    expect(item(D.burr12(0.5, 0.3).entropy())).toBeCloseTo(9.15576, 5)
    expect(item(D.exponentiallyModifiedNormal(50).entropy())).toBeCloseTo(4.93001, 5)
  })

  it('a far Rice law is a unit Gaussian, whose entropy is 0.5 log(2 pi e)', () => {
    expect(item(D.rice(300).entropy())).toBeCloseTo(0.5 * Math.log(2 * Math.PI * Math.E), 3)
  })
})

describe("Tukey's lambda near 0", () => {
  const logistic = D.logistic(0, 1)
  const xs = [-3, 0.3, 2]
  for (const lambda of [1e-15, 1e-12, 1e-8]) {
    it(`is the logistic at lambda = ${lambda}`, () => {
      const law = D.tukeyLambda(lambda)
      const lp = toFlat(law.logProb(xs))
      const cdf = toFlat(law.cdf(xs))
      for (const [i, v] of toFlat(logistic.logProb(xs)).entries()) expect(lp[i]).toBeCloseTo(v, 6)
      for (const [i, v] of toFlat(logistic.cdf(xs)).entries()) expect(cdf[i]).toBeCloseTo(v, 6)
      expect(item(law.variance())).toBeCloseTo(Math.PI ** 2 / 3, 6)
    })
  }
})

describe('parameters at a closed bound', () => {
  it('are refused where the law has no density there', () => {
    expect(() => D.logSeries(1)).toThrow('p')
    expect(() => D.wrappedCauchy(1)).toThrow('c')
    expect(() => D.continuousBernoulli(1)).toThrow('probs')
    expect(() => D.continuousBernoulli(0)).toThrow('probs')
    expect(() => D.generalisedGamma(2, 0)).toThrow('c')
  })

  it('are kept where the law is still a law', () => {
    expect(item(D.wrappedCauchy(0).logProb(1))).toBeCloseTo(-Math.log(2 * Math.PI), 12)
    expect(item(D.generalisedGamma(2, -1).logProb(1))).toBeLessThan(0)
  })
})
