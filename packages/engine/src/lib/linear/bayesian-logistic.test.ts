import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { bayesianLogistic, linearModel } from './index.ts'

const x = [[-2.1], [-1.4], [-0.9], [-0.3], [0.2], [0.6], [1.1], [1.7], [2.2], [-0.1], [0.9], [-1.8]]
const y = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0]
const vw = 4
const vb = 9
const fitted = bayesianLogistic({ priorVariance: vw, interceptPriorVariance: vb }).fit({ x, y })

const expit = (v: number): number => 1 / (1 + Math.exp(-v))
const eta = (w: readonly number[], row: readonly number[]): number =>
  (w[0] as number) * (row[0] as number) + (w[1] as number)
const logLikelihood = (w: readonly number[]): number =>
  x.reduce((a, r, i) => a + (y[i] as number) * eta(w, r) - Math.log1p(Math.exp(eta(w, r))), 0)
const logPosterior = (w: readonly number[]): number =>
  logLikelihood(w) - ((w[0] as number) ** 2 / vw + (w[1] as number) ** 2 / vb) / 2
const gradient = (w: readonly number[]): number[] => [
  x.reduce((a, r, i) => a + ((y[i] as number) - expit(eta(w, r))) * (r[0] as number), 0) - (w[0] as number) / vw,
  x.reduce((a, r, i) => a + ((y[i] as number) - expit(eta(w, r))), 0) - (w[1] as number) / vb,
]

describe('bayesianLogistic', () => {
  it('has the mode of the log posterior as its mean: the gradient there is zero and a nearby point is lower', () => {
    const w = fitted.params.mean
    for (const g of gradient(w)) expect(Math.abs(g)).toBeLessThan(1e-9)
    for (const step of [
      [0.01, 0],
      [-0.01, 0],
      [0, 0.01],
      [0, -0.01],
    ])
      expect(
        logPosterior([(w[0] as number) + (step[0] as number), (w[1] as number) + (step[1] as number)]),
      ).toBeLessThan(logPosterior(w))
    expect(fitted.params.coef).toEqual([w[0]])
    expect(fitted.params.intercept).toBe(w[1])
  })

  it('has a precision equal to minus the finite-difference Hessian of the log posterior, and the covariance its inverse', () => {
    const w = fitted.params.mean
    const h = 1e-5
    const column = (j: number): number[] => {
      const up = [...w]
      const down = [...w]
      up[j] = (up[j] as number) + h
      down[j] = (down[j] as number) - h
      const a = gradient(up)
      const b = gradient(down)
      return [-((a[0] as number) - (b[0] as number)) / (2 * h), -((a[1] as number) - (b[1] as number)) / (2 * h)]
    }
    const numeric = [column(0), column(1)]
    for (let i = 0; i < 2; i++)
      for (let j = 0; j < 2; j++)
        expect(fitted.params.precision[i]?.[j]).toBeCloseTo((numeric[j] as number[])[i] as number, 6)
    const [[a, b], [c, d]] = fitted.params.precision as [[number, number], [number, number]]
    const det = a * d - b * c
    expect(fitted.params.covariance[0]?.[0]).toBeCloseTo(d / det, 12)
    expect(fitted.params.covariance[0]?.[1]).toBeCloseTo(-b / det, 12)
  })

  it('has a Laplace evidence within 0.15 of the evidence integrated over a grid of the two weights', () => {
    const grid = 300
    const half = 12
    let total = 0
    for (let i = 0; i < grid; i++)
      for (let j = 0; j < grid; j++) {
        const w = [-half + (2 * half * (i + 0.5)) / grid, -half + (2 * half * (j + 0.5)) / grid]
        total += Math.exp(logPosterior(w)) / (2 * Math.PI * Math.sqrt(vw * vb))
      }
    const exact = Math.log(total * ((2 * half) / grid) ** 2)
    expect(Math.abs(fitted.params.logEvidence - exact)).toBeLessThan(0.15)
    expect(fitted.params.logEvidence).toBeLessThan(fitted.params.logLikelihood)
  })

  it('tends to the maximum-likelihood fit as the prior flattens', () => {
    const flat = bayesianLogistic({ priorVariance: 1e8, interceptPriorVariance: 1e8 }).fit({ x, y })
    const mle = linearModel({ family: 'binomial', tol: 1e-12 }).fit({ x, y })
    expect(flat.params.coef[0] as number).toBeCloseTo(mle.params.coef[0] as number, 4)
    expect(flat.params.intercept).toBeCloseTo(mle.params.intercept, 4)
  })

  it('gives the same posterior from every solver of the slot', () => {
    const base = fitted.params.mean as number[]
    for (const solver of ['irls', 'lbfgs'] as const) {
      const f = bayesianLogistic({ priorVariance: vw, interceptPriorVariance: vb, solver }).fit({ x, y })
      expect(Math.max(...f.params.mean.map((v, i) => Math.abs(v - (base[i] as number))))).toBeLessThan(1e-8)
    }
  })

  it('moderates the probability away from the data: the latent variance grows, the probit and Monte Carlo agree, the plug-in does not', () => {
    const far = [[5]]
    const near = fitted.latentMoments([[0.6]]).variance
    const distant = fitted.latentMoments(far).variance
    expect(toFlat(distant)[0]).toBeGreaterThan(10 * (toFlat(near)[0] as number))
    const p = (method: 'plugin' | 'probit' | 'quadrature' | 'monteCarlo'): number =>
      toFlat(fitted.predictProba(far, { method, draws: 20000, key: key(1) }))[1] as number
    expect(p('plugin')).toBeGreaterThan(0.99)
    expect(Math.abs(p('monteCarlo') - p('quadrature'))).toBeLessThan(0.01)
    expect(Math.abs(p('probit') - p('quadrature'))).toBeLessThan(0.03)
    expect(p('quadrature')).toBeLessThan(p('plugin') - 0.03)
    const both = toArray(fitted.predictProba(far)) as number[][]
    expect(((both[0] as number[])[0] as number) + ((both[0] as number[])[1] as number)).toBeCloseTo(1, 12)
  })

  it('draws weights from the posterior: their mean and covariance match the Gaussian', () => {
    const draws = toArray(fitted.sample(key(2), 4000)) as number[][]
    const mean = [0, 1].map((j) => draws.reduce((a, r) => a + (r[j] as number), 0) / draws.length)
    const covariance = (i: number, j: number): number =>
      draws.reduce(
        (a, r) => a + ((r[i] as number) - (mean[i] as number)) * ((r[j] as number) - (mean[j] as number)),
        0,
      ) / draws.length
    for (let j = 0; j < 2; j++) {
      expect(mean[j]).toBeCloseTo(fitted.params.mean[j] as number, 1)
      for (let i = 0; i < 2; i++)
        expect(Math.abs(covariance(i, j) - (fitted.params.covariance[i]?.[j] as number))).toBeLessThan(
          0.1 * Math.abs(fitted.params.covariance[0]?.[0] as number),
        )
    }
  })

  it('takes a prior variance for each feature: a feature with a tiny variance is left out', () => {
    const two = x.map(([v], i) => [v as number, Math.sin(7 * i)])
    const f = bayesianLogistic({ priorVariance: [10, 1e-8] }).fit({ x: two, y })
    expect(Math.abs(f.params.coef[1] as number)).toBeLessThan(1e-3)
    expect(Math.abs(f.params.coef[0] as number)).toBeGreaterThan(0.5)
    expect(f.params.priorVariances).toEqual([10, 1e-8, 100])
  })

  it('classifies, reports its classes, and revives from its JSON parameters', () => {
    const labelled = bayesianLogistic().fit({ x, y: y.map((v) => (v === 1 ? 7 : 3)) })
    expect(labelled.classes).toEqual([3, 7])
    expect(toArray(labelled.predict([[-2], [2]]))).toEqual([3, 7])
    const revived = bayesianLogistic({ priorVariance: vw, interceptPriorVariance: vb }).revive(
      JSON.parse(JSON.stringify(fitted.params)),
    )
    expect(toFlat(revived.predictProba([[0.3], [1]]))).toEqual(toFlat(fitted.predictProba([[0.3], [1]])))
    expect(fitted.score({ x, y })).toBeCloseTo(8 / 12, 12)
  })

  it('refuses three classes, a prior variance that is not positive and one that has the wrong length', () => {
    expect(() => bayesianLogistic().fit({ x, y: y.map((v, i) => (i === 0 ? 2 : v)) })).toThrow(/two classes/)
    expect(() => bayesianLogistic({ priorVariance: 0 }).fit({ x, y })).toThrow(/positive/)
    expect(() => bayesianLogistic({ priorVariance: [1, 2] }).fit({ x, y })).toThrow(/one entry per feature/)
  })
})
