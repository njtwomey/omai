import { describe, expect, it } from 'vitest'
import { chi2 } from '../dists/index.ts'
import { item, toFlat } from '../tensor/index.ts'
import { linearModel, negativeBinomialRegression, overdispersionTest } from './index.ts'

// 50 rows simulated from NB2 with exposures (numpy, seed 7: mu = t exp(0.4 + 0.6 x), alpha 0.6); the reference
// numbers are statsmodels' NegativeBinomial(offset=log t) and OLS on the Cameron-Trivedi auxiliary variable.
const xs = [
  0.38, 1.19, 0.83, -0.82, -0.6, 1.12, -1.48, 0.96, 0.89, -0.1, -0.59, -0.66, -0.74, -0.16, 0.01, 0.16, 1.49, 0.88,
  0.37, 1.47, -0.85, -1.02, 0.34, -1.37, -1.39, 0.04, -0.1, 1.25, 0.39, 0.04, -0.01, -0.76, -1.46, -0.92, 0.58, -0.9,
  -0.39, -1.49, 0.99, -1.04, -0.7, 1.14, 0.03, 1.04, 0.42, 0.73, -1.23, 0.12, 0.02, 1.11,
]
const exposure = [
  1.4, 2.0, 0.65, 1.47, 1.31, 0.88, 2.54, 1.45, 2.95, 1.97, 2.01, 2.09, 2.19, 0.88, 1.6, 1.1, 1.51, 0.74, 2.92, 1.04,
  2.18, 1.25, 2.69, 2.16, 0.83, 2.61, 2.86, 2.76, 1.92, 0.86, 0.98, 2.82, 1.88, 0.95, 2.71, 2.1, 1.92, 1.44, 1.53, 1.1,
  0.6, 2.69, 1.67, 1.87, 1.31, 2.38, 0.56, 1.43, 0.58, 0.81,
]
const y = [
  0, 7, 1, 1, 2, 1, 1, 1, 6, 9, 2, 1, 1, 0, 2, 3, 2, 1, 12, 0, 3, 0, 1, 3, 0, 4, 0, 7, 2, 1, 1, 1, 0, 0, 2, 0, 2, 6, 6,
  3, 0, 6, 6, 1, 1, 3, 0, 3, 1, 3,
]
const x = xs.map((v) => [v])
const offset = exposure.map(Math.log)

describe('negativeBinomialRegression', () => {
  it('estimates the dispersion with an offset as statsmodels does: coefficients, alpha, its error, the log-likelihood', () => {
    const f = negativeBinomialRegression().fit({ x, y, offset })
    expect(f.params.alpha).toBeCloseTo(0.3735746452667689, 4)
    expect(f.params.coef[0]).toBeCloseTo(0.31682173542571157, 4)
    expect(f.params.intercept).toBeCloseTo(0.29812271694304593, 4)
    expect(f.params.logLik).toBeCloseTo(-93.86006260918705, 5)
    expect(f.params.alphaSe).toBeCloseTo(0.17404550890848133, 4)
    expect(f.params.aic).toBeCloseTo(2 * 3 + 2 * 93.86006260918705, 4)
  })
  it('without an offset it is a different (and worse) model, with its own statsmodels fit', () => {
    const f = negativeBinomialRegression().fit({ x, y })
    expect(f.params.alpha).toBeCloseTo(0.6270042505956054, 4)
    expect(f.params.coef[0]).toBeCloseTo(0.3682765828218187, 4)
    expect(f.params.intercept).toBeCloseTo(0.8232497674473335, 4)
    expect(f.params.logLik).toBeCloseTo(-100.00013727331975, 5)
  })
  it('tests Poisson against it by the likelihood ratio with the boundary correction', () => {
    const f = negativeBinomialRegression().fit({ x, y, offset })
    const statistic = 2 * (-93.86006260918705 - -100.0335862457493)
    expect(f.params.lrPoisson.statistic).toBeCloseTo(statistic, 3)
    expect(f.params.lrPoisson.p).toBeCloseTo(0.5 * item(chi2(1).sf(statistic)), 5)
    expect(f.params.lrPoisson.p).toBeLessThan(0.001)
  })
  it('a fixed dispersion is the GLM core at that nbAlpha, with no error for alpha, and the likelihood peaks at the estimate', () => {
    const fixed = negativeBinomialRegression({ alpha: 0.5 }).fit({ x, y, offset })
    const core = linearModel({ family: 'negative-binomial', nbAlpha: 0.5, tol: 1e-12 }).fit({ x, y, offset })
    expect(fixed.params.alpha).toBe(0.5)
    expect(fixed.params.alphaSe).toBeUndefined()
    expect(fixed.params.coef[0]).toBeCloseTo(core.params.coef[0] ?? Number.NaN, 7)
    const mle = negativeBinomialRegression().fit({ x, y, offset })
    for (const a of [0.2, 0.6]) {
      expect(negativeBinomialRegression({ alpha: a }).fit({ x, y, offset }).params.logLik).toBeLessThan(
        mle.params.logLik,
      )
    }
  })
  it('predicts the mean, takes an offset for new rows, and its law has variance mu + alpha mu^2', () => {
    const f = negativeBinomialRegression().fit({ x, y, offset })
    const mu = toFlat(f.predict([[0.5]], { offset: [Math.log(2)] }))[0] ?? Number.NaN
    expect(mu).toBeCloseTo(2 * Math.exp(f.params.intercept + 0.5 * (f.params.coef[0] ?? 0)), 10)
    const law = f.predictDistribution([[0.5]], { offset: [Math.log(2)] })
    expect(toFlat(law.mean())[0]).toBeCloseTo(mu, 8)
    expect(toFlat(law.variance())[0]).toBeCloseTo(mu + f.params.alpha * mu * mu, 8)
  })
  it('data without overdispersion puts alpha at the lower bound and the likelihood-ratio test does not reject', () => {
    const exact = xs.map((v, i) => Math.round((exposure[i] ?? 1) * Math.exp(0.3 + 0.5 * v)))
    const f = negativeBinomialRegression().fit({ x, y: exact, offset })
    expect(f.params.alpha).toBeLessThan(1e-3)
    expect(f.params.alphaSe).toBeUndefined()
    expect(f.params.lrPoisson.p).toBeGreaterThan(0.4)
  })
  it('refuses a non-positive dispersion', () => {
    expect(() => negativeBinomialRegression({ alpha: 0 }).fit({ x, y })).toThrow(/alpha must be positive/)
  })
})

describe('overdispersionTest', () => {
  const poisson = linearModel({ family: 'poisson', tol: 1e-12 }).fit({ x, y, offset })
  const mu = toFlat(poisson.predict(x, { offset }))
  it('is the Cameron-Trivedi auxiliary regression: nb2 on mu and nb1 on a constant, one-sided p', () => {
    const nb2 = overdispersionTest(y, mu)
    expect(nb2.alpha).toBeCloseTo(0.33628372655103655, 5)
    expect(nb2.se).toBeCloseTo(0.1676388353437982, 5)
    expect(nb2.statistic).toBeCloseTo(2.0060013293541257, 4)
    expect(nb2.p).toBeCloseTo(0.025196540126095363, 4)
    const nb1 = overdispersionTest(y, mu, { alternative: 'nb1' })
    expect(nb1.alpha).toBeCloseTo(0.9819754596498342, 5)
    expect(nb1.statistic).toBeCloseTo(2.1759451626623387, 4)
    expect(nb1.p).toBeCloseTo(0.017205137843707242, 4)
    expect(nb1.alternative).toBe('nb1')
  })
  it('does not reject for counts less dispersed than Poisson (p above a half) and refuses bad inputs', () => {
    const exact = xs.map((v, i) => Math.round((exposure[i] ?? 1) * Math.exp(0.3 + 0.5 * v)))
    const fit = linearModel({ family: 'poisson' }).fit({ x, y: exact, offset })
    const r = overdispersionTest(exact, toFlat(fit.predict(x, { offset })))
    expect(r.alpha).toBeLessThan(0)
    expect(r.p).toBeGreaterThan(0.5)
    expect(() => overdispersionTest([1, 2], [1])).toThrow(/2 counts for 1 means/)
    expect(() => overdispersionTest([1, 2], [1, 0])).toThrow(/positive/)
  })
})
