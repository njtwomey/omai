import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { survivalData } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { mul, tensor, toFlat } from '../tensor/index.ts'
import { metricSeries, recorder } from '../trace/index.ts'
import { coxData, coxPh, coxProblem } from './cox.ts'
import { coxPath, cvCoxPath } from './cox-path.ts'

function planted(n: number, features: number, seed: number) {
  const { data } = generate(survivalData, { knobs: { n, features, shape: 1.5 }, key: key(seed) })
  const y = toFlat(data.y)
  return {
    time: y.filter((_, i) => i % 2 === 0),
    event: y.filter((_, i) => i % 2 === 1),
    x: data.x,
  }
}

const d = planted(80, 5, 3)
const data = coxData(d.time, d.event, d.x)

describe('coxPath', () => {
  it('starts with every coefficient at zero and a decreasing grid that ends with a fuller model', () => {
    const path = coxPath(data, { nLambda: 12 })
    expect(path.df[0]).toBe(0)
    expect(path.lambdas[0]).toBeCloseTo(path.lambdaMax, 14)
    expect(path.lambdas.at(-1)).toBeCloseTo(path.lambdaMax * 0.01, 12)
    expect(path.df.at(-1)).toBeGreaterThanOrEqual(2)
    // The fit improves as the penalty falls.
    for (let k = 1; k < path.logLikelihood.length; k++)
      expect(path.logLikelihood[k]).toBeGreaterThanOrEqual((path.logLikelihood[k - 1] ?? 0) - 1e-9)
  })

  it('is the ridge fit of coxProblem with ridge = lambda when alpha is 0 and nothing is rescaled', () => {
    const path = coxPath(data, { alpha: 0, lambdas: [0.2, 0.02], standardise: false })
    for (const [k, lambda] of [0.2, 0.02].entries()) {
      const fit = coxPh(data, { ties: 'breslow', ridge: lambda })
      for (const [j, b] of fit.beta.entries()) expect(path.coefs[k]?.[j]).toBeCloseTo(b, 6)
    }
  })

  it('is the unpenalised fit as the penalty goes to zero', () => {
    const path = coxPath(data, { lambdas: [1e-7], standardise: false })
    const fit = coxPh(data, { ties: 'breslow' })
    for (const [j, b] of fit.beta.entries()) expect(path.coefs[0]?.[j]).toBeCloseTo(b, 4)
  })

  it('satisfies the lasso optimality conditions against the exact score of coxProblem', () => {
    const problem = coxProblem(data, { ties: 'breslow' })
    const n = data.sample.n
    const path = coxPath(data, { lambdas: [0.08, 0.03], standardise: false })
    for (const [k, lambda] of [0.08, 0.03].entries()) {
      const beta = path.coefs[k] ?? []
      const score = problem.score(beta).map((v) => v / n)
      for (const [j, b] of beta.entries()) {
        if (b === 0) expect(Math.abs(score[j] ?? 0)).toBeLessThanOrEqual(lambda + 1e-6)
        else expect(score[j]).toBeCloseTo(lambda * Math.sign(b), 6)
      }
    }
  })

  it('leaves a covariate with penalty factor zero unpenalised', () => {
    const problem = coxProblem(data, { ties: 'breslow' })
    const path = coxPath(data, { lambdas: [0.1], standardise: false, penaltyFactor: [0, 1, 1, 1, 1] })
    const beta = path.coefs[0] ?? []
    expect(beta[0]).not.toBe(0)
    expect((problem.score(beta)[0] ?? 1) / data.sample.n).toBeCloseTo(0, 6)
  })

  it('shares the baseline of a stratum only: the ridge fit with strata agrees with coxPh', () => {
    const strata = d.time.map((_, i) => i % 2)
    const stratified = coxData(d.time, d.event, d.x, { strata })
    const path = coxPath(stratified, { alpha: 0, lambdas: [0.05], standardise: false })
    const fit = coxPh(stratified, { ties: 'breslow', ridge: 0.05 })
    for (const [j, b] of fit.beta.entries()) expect(path.coefs[0]?.[j]).toBeCloseTo(b, 6)
  })

  it('returns coefficients on the scale of the covariates when it standardises', () => {
    const stretched = coxData(d.time, d.event, mul(d.x, tensor([10, 1, 1, 1, 1])))
    const plain = coxPath(data, { lambdas: [0.05] })
    const rescaled = coxPath(stretched, { lambdas: [0.05] })
    // The same model in other units: the coefficient of a covariate stretched by 10 is a tenth.
    expect(rescaled.coefs[0]?.[0]).toBeCloseTo((plain.coefs[0]?.[0] ?? 0) / 10, 8)
    expect(rescaled.coefs[0]?.[1]).toBeCloseTo(plain.coefs[0]?.[1] ?? 0, 8)
  })

  it('refuses a bad alpha, a bad penalty factor and data without events', () => {
    expect(() => coxPath(data, { alpha: 2 })).toThrow(/alpha/)
    expect(() => coxPath(data, { penaltyFactor: [1, 1] })).toThrow(/penaltyFactor/)
    expect(() => coxPath(coxData([1, 2], [0, 0], [0, 1]))).toThrow(/at least one event/)
  })
})

describe('cvCoxPath', () => {
  it('scores every penalty and picks the best and the sparsest within one standard error', () => {
    const cv = cvCoxPath(data, { nLambda: 8, folds: 4, key: key(1) })
    expect(cv.mean.length).toBe(8)
    expect(cv.se.every((v) => v >= 0)).toBe(true)
    expect(cv.mean[cv.bestIndex]).toBe(Math.max(...cv.mean))
    expect(cv.oneSeIndex).toBeLessThanOrEqual(cv.bestIndex)
    expect(cv.oneSe).toBeGreaterThanOrEqual(cv.best)
    expect(cv.path.lambdas).toEqual(cv.lambdas)
  })

  it('has a concordance of exactly one half at the penalty that zeroes every coefficient', () => {
    const cv = cvCoxPath(data, { lambdas: [100, 0.1, 0.02], folds: 4, criterion: 'concordance', key: key(2) })
    expect(cv.mean[0]).toBe(0.5)
    expect(Math.max(...cv.mean)).toBeGreaterThan(0.5)
  })

  it('refuses more folds than events', () => {
    expect(() => cvCoxPath(coxData([1, 2, 3, 4], [1, 0, 0, 0], [0, 1, 2, 3]), { folds: 3 })).toThrow(/events/)
  })
})

describe('what a path says about itself', () => {
  it('reports the penalties at which the rounds ran out', () => {
    expect(coxPath(data, { nLambda: 6 }).converged.every(Boolean)).toBe(true)
    const rushed = coxPath(data, { nLambda: 6, maxRounds: 1 })
    expect(rushed.converged).toContain(false)
    expect(rushed.converged).toHaveLength(6)
  })

  it('records a step per penalty under a tracer, in one run for the whole cross-validation too', () => {
    const rec = recorder()
    const path = coxPath(data, { nLambda: 4, tracer: rec })
    expect(path.coefs).toEqual(coxPath(data, { nLambda: 4 }).coefs)
    expect(metricSeries(rec.run(), 'df').values).toEqual(path.df)
    expect(metricSeries(rec.run(), 'converged').values).toEqual([1, 1, 1, 1])
    const folds = recorder()
    const cv = cvCoxPath(data, { nLambda: 4, folds: 2, tracer: folds })
    expect(metricSeries(folds.run(), 'cvMean').values).toEqual(cv.mean)
    expect(folds.events.filter((e) => e.type === 'run')).toHaveLength(1)
  })
})
