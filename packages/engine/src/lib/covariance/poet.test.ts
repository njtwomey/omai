import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { add, div, eye, matmul, mean, mul, ones, sub, toArray, toFlat, transpose } from '../tensor/index.ts'
import { poetAlgorithm, poetCovariance, poetEstimator } from './poet.ts'

// One strong factor loading equally on forty assets: covariance 11^T + I, from 40 observations of 100 assets.
const n = 40
const p = 100
const factor = normal(key(1), [n, 1])
const x = add(mul(factor, ones([1, p])), normal(key(2), [n, p]))
const truth = add(matmul(transpose(ones([1, p])), ones([1, p])), eye(p))
const centred = sub(x, mean(x, 0, true))
const sample = div(matmul(transpose(centred), centred), n)
const frobenius = (a: unknown, b: unknown): number =>
  Math.sqrt(toFlat(sub(a as never, b as never)).reduce((s, v) => s + v * v, 0))

describe('poetCovariance', () => {
  it('finds one factor in a one-factor model by the eigenvalue ratio and by the information criterion', () => {
    expect(poetCovariance(x).factors).toBe(1)
    expect(poetCovariance(x, { factors: 'ic' }).factors).toBe(1)
    expect(poetCovariance(x, { factors: 2 }).factors).toBe(2)
  })

  it('is the factor part plus the thresholded residual, with loadings that give the factor part', () => {
    const fit = poetCovariance(x, { factors: 1 })
    const lowRank = matmul(fit.loadings, transpose(fit.loadings))
    const total = toFlat(add(lowRank, fit.residual))
    const covariance = toFlat(fit.covariance)
    for (let i = 0; i < total.length; i++) expect(covariance[i]).toBeCloseTo(total[i] ?? 0, 12)
    expect(fit.loadings.shape).toEqual([p, 1])
    // The first loading column is sqrt(lambda_1) v_1, so its squared length is the largest eigenvalue.
    const column = toFlat(fit.loadings)
    expect(column.reduce((s, v) => s + v * v, 0)).toBeCloseTo(fit.eigenvalues[0] ?? 0, 8)
  })

  it('is the sample covariance with no threshold, and the strict factor model with a threshold above every correlation', () => {
    const open = toFlat(poetCovariance(x, { factors: 1, threshold: 0 }).covariance)
    const target = toFlat(sample)
    for (let i = 0; i < target.length; i++) expect(open[i]).toBeCloseTo(target[i] ?? 0, 9)
    const strict = poetCovariance(x, { factors: 1, threshold: 5 })
    const residual = toArray(strict.residual) as number[][]
    for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) if (i !== j) expect(residual[i]?.[j]).toBe(0)
  })

  it('estimates a one-factor covariance better than the sample covariance when there are more variables than observations', () => {
    expect(frobenius(poetCovariance(x).covariance, truth)).toBeLessThan(0.95 * frobenius(sample, truth))
  })

  it('takes a covariance matrix and the sample size and gives the same estimate as from the data', () => {
    const fromCovariance = poetCovariance(sample, { covariance: true, n, factors: 1 })
    const fromData = poetCovariance(x, { factors: 1 })
    const a = toFlat(fromCovariance.covariance)
    const b = toFlat(fromData.covariance)
    for (let i = 0; i < a.length; i += 37) expect(a[i]).toBeCloseTo(b[i] ?? 0, 9)
  })

  it('validates its inputs', () => {
    expect(() => poetCovariance(sample, { covariance: true, factors: 1 })).toThrow(/sample size/)
    expect(() => poetCovariance([[1, 2, 3]], { covariance: true, n: 5 })).toThrow(/square/)
    expect(() => poetCovariance(x, { factors: 1.5 })).toThrow(/factors must be an integer/)
    expect(() => poetCovariance(x, { factors: p })).toThrow(/factors must be an integer/)
  })
})

describe('poetEstimator', () => {
  const data = { x: div(x, 1) }
  const small = {
    x: [
      [1, 0, 1],
      [0, 1, 1],
      [1, 1, 0],
      [2, 1, 2],
      [1, 2, 1],
      [0, 0, 1],
    ],
  }

  it('fits the covariance of poetCovariance and reports its factors and threshold', () => {
    const fit = poetEstimator({ selection: 'fixed', factors: 1 }).fit(data)
    const direct = poetCovariance(x, { factors: 1 })
    expect(fit.params.factors).toBe(1)
    expect(fit.params.threshold).toBeCloseTo(direct.threshold, 14)
    expect(fit.params.covariance[0]?.[1]).toBeCloseTo(toFlat(direct.covariance)[1] ?? 0, 10)
  })

  it('has the verbs of a covariance and a precision that inverts a well conditioned estimate', () => {
    const fit = poetEstimator({ selection: 'fixed', factors: 1, constant: 2 }).fit(small)
    expect(fit.params.precision.length).toBe(3)
    expect(toFlat(fit.mahalanobis(small.x)).length).toBe(6)
    expect(Number.isFinite(fit.score({ x: small.x }))).toBe(true)
  })

  it('runs as an algorithm of one step', () => {
    expect(poetAlgorithm(small.x, { selection: 'fixed', factors: 1 }).name).toBe('poet')
  })
})
