import { describe, expect, it } from 'vitest'
import {
  coefficientsAt,
  designOf,
  enetPath,
  larsPath,
  lassoPath,
  linearModel,
  penaltyFactorsOf,
  projectOutUnpenalised,
} from './index.ts'

const n = 30
const d = 4
const x = Array.from({ length: n }, (_, i) =>
  Array.from({ length: d }, (_, j) => Math.sin(0.9 * i * (j + 1) + 1.3 * j) + 0.2 * Math.cos(0.37 * i * (j + 2))),
)
const y = x.map((r, i) => 2 * (r[0] ?? 0) - 1.5 * (r[1] ?? 0) + 0.3 * (r[3] ?? 0) + 0.1 * Math.sin(5 * i) + 0.5)
const data = { x, y }

/** The columns centred, and the residual of a fit, for the optimality conditions written out by hand. */
function conditions(coef: number[], intercept: number): { corr: number[] } {
  const r = y.map((v, i) => v - intercept - (x[i] ?? []).reduce((a, xv, j) => a + xv * (coef[j] ?? 0), 0))
  const meanR = r.reduce((a, v) => a + v, 0) / n
  const corr = Array.from({ length: d }, (_, j) => x.reduce((a, row, i) => a + (row[j] ?? 0) * (r[i] ?? 0), 0) / n)
  expect(Math.abs(meanR)).toBeLessThan(1e-9)
  return { corr }
}

const tight = { tol: 1e-12, maxIterations: 20000 }

describe('penaltyFactorsOf', () => {
  it('validates, and treats all ones as none', () => {
    expect(penaltyFactorsOf(undefined, 3, 't')).toBeUndefined()
    expect(penaltyFactorsOf([1, 1, 1], 3, 't')).toBeUndefined()
    expect(Array.from(penaltyFactorsOf([0, 2, Number.POSITIVE_INFINITY], 3, 't', true) ?? [])).toEqual([
      0,
      2,
      Number.POSITIVE_INFINITY,
    ])
    expect(() => penaltyFactorsOf([1, 2], 3, 't')).toThrow(/2 penalty factors for 3/)
    expect(() => penaltyFactorsOf([1, -1, 1], 3, 't')).toThrow(/non-negative/)
    expect(() => penaltyFactorsOf([1, Number.POSITIVE_INFINITY, 1], 3, 't')).toThrow(/finite/)
  })
})

describe('the elastic net with penalty factors', () => {
  it('satisfies the optimality conditions of the weighted penalty (lasso and elastic net)', () => {
    const factor = [1, 3, 0.5, 2]
    for (const l1Ratio of [1, 0.5]) {
      const alpha = 0.08
      const f = linearModel({ alpha, l1Ratio, penaltyFactor: factor, ...tight }).fit(data)
      const { corr } = conditions(f.params.coef, f.params.intercept)
      f.params.coef.forEach((b, j) => {
        const w = factor[j] ?? 1
        if (b !== 0) expect(corr[j]).toBeCloseTo(alpha * w * (l1Ratio * Math.sign(b) + (1 - l1Ratio) * b), 7)
        else expect(Math.abs(corr[j] ?? 0)).toBeLessThanOrEqual(alpha * w * l1Ratio + 1e-7)
      })
    }
  })
  it('is the plain model when every factor is 1, and a lasso on rescaled columns for factors on the L1 part', () => {
    const plain = linearModel({ alpha: 0.05, l1Ratio: 1, ...tight }).fit(data)
    const ones = linearModel({ alpha: 0.05, l1Ratio: 1, penaltyFactor: [1, 1, 1, 1], ...tight }).fit(data)
    expect(ones.params.coef).toEqual(plain.params.coef)
    const factor = [2, 1, 4, 0.5]
    const weighted = linearModel({ alpha: 0.05, l1Ratio: 1, penaltyFactor: factor, ...tight }).fit(data)
    const scaled = linearModel({ alpha: 0.05, l1Ratio: 1, ...tight }).fit({
      x: x.map((r) => r.map((v, j) => v / (factor[j] ?? 1))),
      y,
    })
    weighted.params.coef.forEach((b, j) => {
      expect(b).toBeCloseTo((scaled.params.coef[j] ?? 0) / (factor[j] ?? 1), 6)
    })
  })
  it('leaves a coefficient with factor 0 unpenalised and drops one with an infinite factor', () => {
    const alpha = 0.5
    const f = linearModel({ alpha, l1Ratio: 1, penaltyFactor: [0, 1, 1, 1], ...tight }).fit(data)
    const { corr } = conditions(f.params.coef, f.params.intercept)
    // Unpenalised: its correlation with the residual is zero even where the penalty has shrunk the others to 0.
    expect(Math.abs(corr[0] ?? 1)).toBeLessThan(1e-8)
    expect(f.params.coef[0]).not.toBe(0)
    const dropped = linearModel({
      alpha: 0.01,
      l1Ratio: 1,
      penaltyFactor: [1, 1, Number.POSITIVE_INFINITY, 1],
      ...tight,
    }).fit(data)
    expect(dropped.params.coef[2]).toBe(0)
    const without = linearModel({ alpha: 0.01, l1Ratio: 1, ...tight }).fit({
      x: x.map((r) => [r[0] ?? 0, r[1] ?? 0, r[3] ?? 0]),
      y,
    })
    expect(dropped.params.coef[3]).toBeCloseTo(without.params.coef[2] ?? Number.NaN, 7)
  })
  it('weights the ridge part, for least squares by the normal equations and for a Poisson fit against L-BFGS', () => {
    const factor = [0, 1, 4, 2]
    const alpha = 0.3
    const f = linearModel({ alpha, l1Ratio: 0, penaltyFactor: factor }).fit(data)
    const { corr } = conditions(f.params.coef, f.params.intercept)
    f.params.coef.forEach((b, j) => {
      expect(corr[j]).toBeCloseTo(alpha * (factor[j] ?? 1) * b, 9)
    })
    const counts = y.map((v) => Math.round(3 * Math.exp(0.4 * v)))
    const irls = linearModel({
      family: 'poisson',
      alpha: 0.05,
      l1Ratio: 0,
      penaltyFactor: [1, 3, 0, 2],
      solver: 'irls',
      tol: 1e-12,
    }).fit({ x, y: counts })
    const lbfgs = linearModel({
      family: 'poisson',
      alpha: 0.05,
      l1Ratio: 0,
      penaltyFactor: [1, 3, 0, 2],
      solver: 'lbfgs',
      tol: 1e-12,
    }).fit({ x, y: counts })
    irls.params.coef.forEach((b, j) => {
      expect(b).toBeCloseTo(lbfgs.params.coef[j] ?? Number.NaN, 5)
    })
  })
  it('works inside the IRLS of an L1-penalised Poisson fit: the optimality conditions of the weighted penalty hold', () => {
    const counts = y.map((v) => Math.round(3 * Math.exp(0.4 * v)))
    const factor = [1, 2, 0.5, 4]
    const alpha = 0.02
    const f = linearModel({ family: 'poisson', alpha, l1Ratio: 1, penaltyFactor: factor, tol: 1e-12 }).fit({
      x,
      y: counts,
    })
    const eta = x.map((r) => f.params.intercept + r.reduce((a, v, j) => a + v * (f.params.coef[j] ?? 0), 0))
    const mu = eta.map(Math.exp)
    f.params.coef.forEach((b, j) => {
      const score = x.reduce((a, r, i) => a + (r[j] ?? 0) * ((counts[i] ?? 0) - (mu[i] ?? 0)), 0) / n
      if (b !== 0) expect(score).toBeCloseTo(alpha * (factor[j] ?? 1) * Math.sign(b), 5)
      else expect(Math.abs(score)).toBeLessThanOrEqual(alpha * (factor[j] ?? 1) + 1e-5)
    })
  })
})

describe('paths with penalty factors', () => {
  const factor = [0.5, 2, 1, 3]
  it('starts at the smallest penalty that zeroes every penalised coefficient, and matches single fits along the grid', () => {
    const path = lassoPath(data, { penaltyFactor: factor, nAlphas: 6, tol: 1e-12, maxIterations: 20000 })
    expect(path.coefs[0]?.every((b) => b === 0)).toBe(true)
    expect(path.coefs[1]?.some((b) => b !== 0)).toBe(true)
    path.alphas.forEach((alpha, i) => {
      const single = linearModel({ alpha, l1Ratio: 1, penaltyFactor: factor, ...tight }).fit(data)
      path.coefs[i]?.forEach((b, j) => {
        expect(b).toBeCloseTo(single.params.coef[j] ?? Number.NaN, 5)
      })
    })
  })
  it('carries a zero factor through the Gram and the residual forms, with the same answer', () => {
    const f0 = [0, 1, 1, 1]
    const a = enetPath(data, {
      l1Ratio: 0.7,
      penaltyFactor: f0,
      nAlphas: 5,
      precompute: true,
      tol: 1e-12,
      maxIterations: 20000,
    })
    const b = enetPath(data, {
      l1Ratio: 0.7,
      penaltyFactor: f0,
      nAlphas: 5,
      precompute: false,
      tol: 1e-12,
      maxIterations: 20000,
    })
    a.coefs.forEach((row, i) => {
      row.forEach((v, j) => {
        expect(v).toBeCloseTo(b.coefs[i]?.[j] ?? Number.NaN, 6)
      })
    })
    expect(a.intercepts[2]).toBeCloseTo(b.intercepts[2] ?? Number.NaN, 6)
  })
  it('the least angle path with factors is the coordinate descent solution at each knot', () => {
    const path = larsPath(data, { method: 'lasso', penaltyFactor: factor })
    for (const k of [1, 2, path.alphas.length - 1]) {
      const alpha = path.alphas[k] ?? 0
      const single = linearModel({ alpha, l1Ratio: 1, penaltyFactor: factor, ...tight }).fit(data)
      coefficientsAt(path, alpha).forEach((b, j) => {
        expect(b).toBeCloseTo(single.params.coef[j] ?? Number.NaN, 5)
      })
    }
    expect(path.order).toHaveLength(4)
  })
  it('a zero factor is in the model from the first knot, and an infinite one never enters', () => {
    const path = larsPath(data, { method: 'lasso', penaltyFactor: [0, 1, Number.POSITIVE_INFINITY, 1] })
    expect(path.coefs[0]?.[0]).not.toBe(0)
    expect(path.coefs.every((c) => c[2] === 0)).toBe(true)
    expect(path.order).not.toContain(2)
  })
})

describe('projectOutUnpenalised', () => {
  it('leaves the penalised columns orthogonal to the unpenalised ones and recovers the least-squares coefficients', () => {
    const design = designOf(data, 'test')
    const red = projectOutUnpenalised(design, Float64Array.of(0, 1, 1, 1), true)
    expect(red.penalised).toEqual([1, 2, 3])
    const full = red.recover(Float64Array.of(0, 0, 0))
    // With the penalised coefficients at zero the recovered one is the simple regression of y on column 0.
    const mean = (v: number[]): number => v.reduce((a, b) => a + b, 0) / v.length
    const x0 = x.map((r) => r[0] ?? 0)
    const sxy = x0.reduce((a, v, i) => a + (v - mean(x0)) * ((y[i] ?? 0) - mean(y)), 0)
    const sxx = x0.reduce((a, v) => a + (v - mean(x0)) ** 2, 0)
    expect(full.coef[0]).toBeCloseTo(sxy / sxx, 10)
    expect(red.design.x.data).toHaveLength(n * 3)
    const centred0 = x0.map((v) => v - mean(x0))
    for (let j = 0; j < 3; j++)
      expect(centred0.reduce((a, v, i) => a + v * (red.design.x.data[i * 3 + j] ?? 0), 0)).toBeCloseTo(0, 10)
  })
})
