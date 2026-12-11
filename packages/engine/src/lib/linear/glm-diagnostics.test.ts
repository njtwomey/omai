import { describe, expect, it } from 'vitest'
import { poisson } from '../dists/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { glmInfluence, glmResiduals, linearModel, negativeBinomialRegression } from './index.ts'

// statsmodels GLM residuals and GLMInfluence on ten rows (Poisson with offset log t; gamma with a log link).
const x = [[0.1], [0.5], [1], [1.5], [2], [2.5], [3], [0.3], [1.2], [2.2]]
const logT = [1, 2, 1.5, 0.5, 3, 1, 2.5, 1, 2, 0.7].map(Math.log)
const counts = [0, 1, 2, 1, 9, 5, 12, 0, 4, 3]
const gammaY = [0.5, 1.2, 2.4, 1.1, 5.2, 3.3, 6.1, 0.4, 2.2, 1.9]
const near = (got: readonly number[], want: readonly number[], digits = 6): void => {
  expect(got).toHaveLength(want.length)
  want.forEach((v, i) => {
    expect(got[i]).toBeCloseTo(v, digits)
  })
}
/** The normal score of a probability, finite at 0 and 1 as the residual clips it. */
const ndtriOf = (p: number): number => Number(toFlat(ndtri(Math.min(1 - 1e-12, Math.max(1e-12, p))))[0])

describe('glmResiduals', () => {
  const data = { x, y: counts, offset: logT }
  const fit = linearModel({ family: 'poisson', tol: 1e-12 }).fit(data)
  it('response, Pearson and deviance residuals of a Poisson fit with an offset match statsmodels', () => {
    near(
      toFlat(glmResiduals(fit, data, { kind: 'response' })),
      [
        -0.5823646293, -0.6013103075, 0.2120724974, 0.112758612, 1.0748738245, 1.0672343046, -2.6369713921,
        -0.6828420328, 1.204793494, 0.8317556291,
      ],
      5,
    )
    near(
      toFlat(glmResiduals(fit, data, { kind: 'pearson' })),
      [
        -0.7631281866, -0.4751830042, 0.1586022698, 0.1197095574, 0.3818162381, 0.538159164, -0.6892548111,
        -0.8263425638, 0.7206189266, 0.5648610578,
      ],
      5,
    )
    near(
      toFlat(glmResiduals(fit, data)),
      [
        -1.0792262314, -0.510858241, 0.1556123719, 0.117299462, 0.3736394091, 0.5162183051, -0.7116794355,
        -1.1686248609, 0.6764022452, 0.5335313554,
      ],
      5,
    )
  })
  it('the gamma residuals are scaled by the fitted dispersion; scaled: false gives the unscaled ones', () => {
    const gdata = { x, y: gammaY }
    const g = linearModel({ family: 'gamma', tol: 1e-12 }).fit(gdata)
    const scaled = toFlat(glmResiduals(g, gdata, { kind: 'pearson' }))
    const raw = toFlat(glmResiduals(g, gdata, { kind: 'pearson', scaled: false }))
    near(
      raw,
      [
        -0.2890602666, 0.2558646766, 0.7123650761, -0.4649414282, 0.7243900381, -0.253947101, -0.0598242652,
        -0.512053528, 0.3466576706, -0.4594508723,
      ],
      5,
    )
    near(
      scaled,
      raw.map((r) => r / Math.sqrt(0.2573664455000709)),
      5,
    )
    near(
      toFlat(glmResiduals(g, gdata, { kind: 'deviance', scaled: false })),
      [
        -0.3228230145, 0.2368136648, 0.5907445738, -0.5664585243, 0.5991938772, -0.2793265835, -0.0610606924,
        -0.6410866395, 0.313151553, -0.5580660904,
      ],
      5,
    )
  })
  it('the quantile residual of a continuous response is the normal score of its cdf, with no randomness', () => {
    const gdata = { x, y: gammaY }
    const g = linearModel({ family: 'gamma', tol: 1e-12 }).fit(gdata)
    const want = [
      -0.4619878134, 0.6335661817, 1.3263419445, -0.9391177401, 1.3428808454, -0.3768218169, 0.0504894798,
      -1.0853059139, 0.7829872973, -0.9226791609,
    ]
    near(toFlat(glmResiduals(g, gdata, { kind: 'quantile' })), want, 4)
    near(toFlat(glmResiduals(g, gdata, { kind: 'quantile', key: key(5) })), want, 4)
  })
  it('the quantile residual of a count lies between the normal scores of the cdf below and at the response, replays under a key', () => {
    const r = toFlat(glmResiduals(fit, data, { kind: 'quantile', key: key(3) }))
    const law = fit.predictDistribution(x, { offset: logT })
    const upper = toFlat(law.cdf(counts))
    const lower = toFlat(law.cdf(counts.map((v) => v - 1)))
    r.forEach((v, i) => {
      expect(v).toBeGreaterThanOrEqual(ndtriOf(lower[i] ?? 0) - 1e-9)
      expect(v).toBeLessThanOrEqual(ndtriOf(upper[i] ?? 1) + 1e-9)
    })
    expect(toFlat(glmResiduals(fit, data, { kind: 'quantile', key: key(3) }))).toEqual(r)
    expect(toFlat(glmResiduals(fit, data, { kind: 'quantile', key: key(4) }))).not.toEqual(r)
  })
  it('for a Poisson sample from the fitted model the quantile residuals are standard normal in mean and spread', () => {
    const n = 300
    const feature = Array.from({ length: n }, (_, i) => [Math.sin(0.3 * i)])
    const mean = feature.map((r) => Math.exp(0.6 + 0.5 * (r[0] ?? 0)))
    const sample = { x: feature, y: Array.from(toFlat(poisson(mean).sample(key(12)))) }
    const f = linearModel({ family: 'poisson' }).fit(sample)
    const q = toFlat(glmResiduals(f, sample, { kind: 'quantile', key: key(13) }))
    const m = q.reduce((a, b) => a + b, 0) / n
    const v = q.reduce((a, b) => a + (b - m) ** 2, 0) / n
    expect(Math.abs(m)).toBeLessThan(0.2)
    expect(v).toBeGreaterThan(0.75)
    expect(v).toBeLessThan(1.3)
  })
  it('reads a negative binomial regression through the same verbs and rejects an unknown kind', () => {
    const nb = negativeBinomialRegression({ alpha: 0.5 }).fit(data)
    expect(toFlat(glmResiduals(nb, data, { kind: 'pearson' }))).toHaveLength(10)
    expect(() => glmResiduals(nb, data, { kind: 'raw' as never })).toThrow(/unknown kind/)
  })
})

describe('glmInfluence', () => {
  it('leverage, standardised residual and Cook distance match statsmodels (Poisson with an offset)', () => {
    const data = { x, y: counts, offset: logT }
    const fit = linearModel({ family: 'poisson', tol: 1e-12 }).fit(data)
    const infl = glmInfluence(fit, data)
    near(
      toFlat(infl.leverage),
      [
        0.1177647675, 0.2276752536, 0.1515845886, 0.0416947978, 0.2283622536, 0.1189502355, 0.750681897, 0.116513781,
        0.188155697, 0.0586167283,
      ],
      5,
    )
    near(
      toFlat(infl.standardised),
      [
        -0.8124661876, -0.5407056699, 0.172188889, 0.1222860458, 0.434657985, 0.573337727, -1.38039348, -0.8791444393,
        0.7997777001, 0.5821814945,
      ],
      5,
    )
    near(
      toFlat(infl.cooks),
      [
        0.0440566608, 0.0430930993, 0.0026486633, 0.0003253133, 0.0279560743, 0.022189929, 2.8686524316, 0.0509645258,
        0.074123038, 0.0105521728,
      ],
      5,
    )
    expect(toFlat(infl.leverage).reduce((a, b) => a + b, 0)).toBeCloseTo(2, 8)
  })
  it('matches statsmodels for a gamma fit with the expected-information hat matrix, the dispersion scaling the residuals', () => {
    const data = { x, y: gammaY }
    const fit = linearModel({ family: 'gamma', tol: 1e-12 }).fit(data)
    const infl = glmInfluence(fit, data)
    // statsmodels get_hat_matrix_diag(observed=False): the IRLS weights, as R's hatvalues (the log link is not canonical).
    near(
      toFlat(infl.leverage),
      [
        0.3037668471, 0.1996313789, 0.1212993895, 0.1005644511, 0.1374265638, 0.2318857275, 0.3839419422, 0.2470913489,
        0.106093768, 0.1682985831,
      ],
      6,
    )
    near(
      toFlat(infl.standardised),
      [
        -0.6828653668, 0.5637536211, 1.4979806159, -0.9663562478, 1.5374410307, -0.5711555217, -0.1502417349,
        -1.1632371316, 0.7227346384, -0.993068937,
      ],
      5,
    )
    near(
      toFlat(infl.cooks),
      [
        0.1017245676, 0.0396357834, 0.1548816898, 0.0522058247, 0.1882961961, 0.0492410095, 0.0070338823, 0.2220351698,
        0.0309974275, 0.0997796136,
      ],
      5,
    )
  })
})
