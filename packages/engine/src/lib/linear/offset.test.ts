import { describe, expect, it } from 'vitest'
import { takeData } from '../estimator/index.ts'
import type { CoefficientTable } from '../exposition/index.ts'
import { toFlat, toVector } from '../tensor/index.ts'
import { lassoPath, linearModel } from './index.ts'

/** The standard errors of a fit's coefficient table. */
const tableOf = (f: { readonly exposition: readonly { readonly kind: string }[] }): { standardErrors: number[] } => {
  const t = f.exposition.find((e) => e.kind === 'coefficientTable') as CoefficientTable | undefined
  return { standardErrors: [...(t?.standardErrors ?? [])] }
}

// Ten rows with an exposure t each; statsmodels GLM(..., offset=...) is the reference.
const x = [[0.1], [0.5], [1], [1.5], [2], [2.5], [3], [0.3], [1.2], [2.2]]
const t = [1, 2, 1.5, 0.5, 3, 1, 2.5, 1, 2, 0.7]
const logT = t.map(Math.log)
const counts = [0, 1, 2, 1, 9, 5, 12, 0, 4, 3]
const gammaY = [0.5, 1.2, 2.4, 1.1, 5.2, 3.3, 6.1, 0.4, 2.2, 1.9]
const offset = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0, 0.6, -0.1, 0.25]

describe('the offset of a generalised linear model', () => {
  it('Poisson with log exposure matches statsmodels (coefficients and Wald errors)', () => {
    const f = linearModel({ family: 'poisson', tol: 1e-12 }).fit({ x, y: counts, offset: logT })
    expect(f.params.coef[0]).toBeCloseTo(0.7958339309711564, 6)
    expect(f.params.intercept).toBeCloseTo(-0.6202419097778338, 6)
    const table = tableOf(f)
    expect(table.standardErrors[0]).toBeCloseTo(0.1980392014776978, 5)
    expect(table.standardErrors[1]).toBeCloseTo(0.46817588908726004, 5)
  })
  it('gamma with a log link and Gaussian with an identity link match statsmodels', () => {
    const g = linearModel({ family: 'gamma', tol: 1e-12 }).fit({ x, y: gammaY, offset: logT })
    expect(g.params.coef[0]).toBeCloseTo(0.6993905691132443, 6)
    expect(g.params.intercept).toBeCloseTo(-0.6658094576038065, 6)
    expect(g.params.scale).toBeCloseTo(0.1205753618310268, 6)
    const o = linearModel({ family: 'gaussian' }).fit({ x, y: counts, offset })
    expect(o.params.coef[0]).toBeCloseTo(3.4428637253772614, 9)
    expect(o.params.intercept).toBeCloseTo(-1.3482951272894848, 9)
    const table = tableOf(o)
    expect(table.standardErrors[0]).toBeCloseTo(0.8819379149183141, 8)
  })
  it('the log-link offset is the rate regression of y / t with weights t, and every solver agrees', () => {
    const rate = linearModel({ family: 'poisson', tol: 1e-12 }).fit({
      x,
      y: counts.map((v, i) => v / (t[i] ?? 1)),
      weights: t,
    })
    for (const solver of ['irls', 'lbfgs'] as const) {
      const f = linearModel({ family: 'poisson', solver, tol: 1e-12 }).fit({ x, y: counts, offset: logT })
      expect(f.params.coef[0]).toBeCloseTo(rate.params.coef[0] ?? Number.NaN, 5)
      expect(f.params.intercept).toBeCloseTo(rate.params.intercept, 5)
    }
    const newton = linearModel({ family: 'poisson', solver: { kind: 'newton' } }).fit({ x, y: counts, offset: logT })
    expect(newton.params.coef[0]).toBeCloseTo(rate.params.coef[0] ?? Number.NaN, 5)
  })
  it('an L1 penalty fits with the offset: the weighted score at the solution meets the subgradient condition', () => {
    const alpha = 0.05
    const f = linearModel({ family: 'poisson', alpha, l1Ratio: 1, tol: 1e-12 }).fit({ x, y: counts, offset: logT })
    const b = f.params.coef[0] ?? 0
    const mu = x.map((r, i) => Math.exp((logT[i] ?? 0) + f.params.intercept + (r[0] ?? 0) * b))
    const score = x.reduce((a, r, i) => a + (r[0] ?? 0) * ((counts[i] ?? 0) - (mu[i] ?? 0)), 0) / x.length
    expect(Math.abs(b)).toBeGreaterThan(0)
    expect(score).toBeCloseTo(alpha * Math.sign(b), 5)
    const intercept = mu.reduce((a, m, i) => a + (counts[i] ?? 0) - m, 0)
    expect(intercept).toBeCloseTo(0, 6)
  })
  it('predict, decisionFunction and predictDistribution take the offset of the new rows', () => {
    const f = linearModel({ family: 'poisson' }).fit({ x, y: counts, offset: logT })
    const eta = toFlat(f.decisionFunction([[1], [2]], { offset: [0, Math.log(4)] }))
    const bare = toFlat(f.decisionFunction([[1], [2]]))
    expect(eta[0]).toBeCloseTo(bare[0] ?? Number.NaN, 12)
    expect(eta[1]).toBeCloseTo((bare[1] ?? 0) + Math.log(4), 12)
    const mu = toFlat(f.predict([[1], [2]], { offset: [0, Math.log(4)] }))
    expect(mu[1]).toBeCloseTo(4 * Math.exp(bare[1] ?? 0), 10)
    expect(toFlat(f.predictDistribution([[1], [2]], { offset: [0, Math.log(4)] }).mean())[1]).toBeCloseTo(
      mu[1] ?? 0,
      10,
    )
    expect(() => f.predict([[1], [2]], { offset: [0] })).toThrow(/offsets for 2 rows/)
  })
  it('the data layer carries it: resampling takes the rows, a model without a linear predictor refuses it', () => {
    const taken = takeData({ x, y: counts, offset: logT }, [2, 0])
    expect(Array.from(toVector(taken.offset ?? logT, 'test'))).toEqual([logT[2], logT[0]])
    expect(() => lassoPath({ x, y: counts, offset: logT }, {})).toThrow(/takes no offset/)
    expect(() => linearModel({ family: 'poisson' }).fit({ x, y: counts, offset: [1, 2] })).toThrow(
      /2 offsets for 10 rows/,
    )
    expect(() =>
      linearModel({ family: 'poisson' }).fit({ x, y: counts, offset: logT.map((_, i) => (i === 0 ? Number.NaN : 0)) }),
    ).toThrow(/finite/)
  })
})

describe('standard errors of a weighted fit', () => {
  it('integer weights give the coefficients and errors of the repeated rows (Poisson and gamma)', () => {
    const w = [1, 2, 1, 3, 1, 1, 2, 1, 2, 1]
    const rep = (v: readonly number[]): number[] => v.flatMap((a, i) => Array.from({ length: w[i] ?? 1 }, () => a))
    const xr = x.flatMap((r, i) => Array.from({ length: w[i] ?? 1 }, () => r))
    for (const [family, y] of [
      ['poisson', counts],
      ['gamma', gammaY],
    ] as const) {
      const weighted = linearModel({ family, tol: 1e-12 }).fit({ x, y, weights: w })
      const repeated = linearModel({ family, tol: 1e-12 }).fit({ x: xr, y: rep(y) })
      const a = tableOf(weighted)
      const b = tableOf(repeated)
      expect(a.standardErrors).toHaveLength(2)
      expect(weighted.params.coef[0]).toBeCloseTo(repeated.params.coef[0] ?? Number.NaN, 7)
      if (family === 'poisson') {
        expect(a.standardErrors[0]).toBeCloseTo(b.standardErrors[0] ?? Number.NaN, 6)
        expect(a.standardErrors[1]).toBeCloseTo(b.standardErrors[1] ?? Number.NaN, 6)
      }
    }
  })
})
