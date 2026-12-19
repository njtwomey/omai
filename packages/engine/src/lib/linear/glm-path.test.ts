import { describe, expect, it } from 'vitest'
import { kFold } from '../learn/model-selection/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { cvGlmPath, glmPath, lassoPath, linearModel } from './index.ts'

// 60 rows of five standard-normal features and Poisson counts with log mean 0.3 + 0.8 x0 - 0.5 x1 + 0.2 x3 (numpy,
// seed 3); the reference coefficients are statsmodels' GLM.fit_regularized(elastic_net, L1_wt=1) with the same objective
// (the Poisson deviance / 2 differs from the negative log-likelihood by a constant, so alpha means the same).
const x = [
  [2.041, -2.556, 0.418, -0.568, -0.453],
  [-0.216, -2.02, -0.232, -0.865, 3.323],
  [0.226, -0.353, -0.281, -0.668, -1.055],
  [-0.391, 0.482, -0.239, 0.958, -0.2],
  [0.024, 1.546, 0.545, -0.505, -0.183],
  [0.541, 1.935, -0.27, -0.244, 1.002],
  [-0.886, -0.292, 0.883, 0.58, 0.092],
  [0.67, -2.828, 1.021, -0.96, -1.669],
  [0.276, 0.701, -0.445, -1.076, 0.026],
  [-0.053, 1.406, 0.747, 0.194, 1.112],
  [-0.206, -0.926, 0.584, 0.583, -0.215],
  [-0.783, 0.229, -2.494, 0.69, 0.491],
  [-1.639, 0.061, -0.964, 0.757, -2.034],
  [-0.914, 0.71, 1.156, -2.158, -0.498],
  [0.328, -0.609, 1.591, -1.191, 0.355],
  [-1.048, 1.406, -0.022, -0.372, -1.718],
  [1.682, 0.753, 0.754, 1.138, 0.349],
  [-0.639, -0.8, -0.8, 1.37, -1.46],
  [-0.596, -0.321, 0.225, 0.575, -1.249],
  [-1.73, -0.004, 1.214, 0.757, 0.216],
  [-0.317, 0.293, -0.243, 0.817, -0.794],
  [0.134, -0.111, 0.543, 0.225, 2.55],
  [1.499, 1.497, -2.04, -0.34, -0.609],
  [0.533, -2.279, 1.174, 1.067, -1.302],
  [-0.979, -0.801, 0.043, 0.641, 2.048],
  [-0.197, 0.768, 0.155, 1.76, 0.742],
  [1.369, -1.078, -0.192, -0.814, 1.505],
  [0.658, -0.305, -0.452, 0.485, -0.701],
  [-0.931, 0.481, 2.463, -0.246, -0.556],
  [-1.171, -1.335, 0.525, 0.851, 0.009],
  [0.333, 0.116, 0.139, -1.526, -0.458],
  [0.111, -0.783, -0.476, -0.819, -0.333],
  [0.853, -0.407, -0.154, 0.814, 0.645],
  [1.695, -2.09, 0.857, -0.482, 0.135],
  [0.838, 1.083, 1.039, 0.155, 1.61],
  [-0.283, -0.141, 0.799, -0.551, 2.161],
  [1.019, 2.176, -0.027, -0.383, 0.167],
  [0.735, -0.587, 0.38, -0.017, 1.616],
  [-0.663, 1.046, -0.644, -0.961, -0.71],
  [-1.19, 0.146, 1.031, 0.164, 0.624],
  [1.632, 0.27, 0.195, -0.275, -1.608],
  [0.76, -1.756, 0.653, -0.014, 1.127],
  [-0.068, -0.823, 0.358, -0.56, -0.181],
  [0.042, -0.135, -0.189, -0.832, -0.189],
  [-2.138, -0.157, -1.198, 1.12, 1.27],
  [-1.951, 0.145, -0.126, -1.047, 0.532],
  [-0.462, -1.768, -0.267, -0.148, 0.106],
  [-1.231, 0.616, 0.735, -1.146, -0.659],
  [-0.08, -0.566, 1.744, 0.208, -1.011],
  [-0.788, -0.057, 2.296, -0.178, 0.127],
  [0.514, -0.04, 2.281, -0.532, 0.744],
  [0.16, 0.621, -1.177, 1.768, -0.122],
  [0.034, -0.935, -0.73, 0.564, 0.986],
  [0.753, 1.209, 0.714, 0.028, 0.837],
  [0.594, -0.101, 0.726, 1.286, 0.235],
  [-0.356, 0.719, 1.901, -0.211, -0.092],
  [-0.136, 1.223, -1.837, 0.366, 1.192],
  [-0.813, 1.489, 0.535, -0.549, 0.204],
  [-1.534, -0.566, 1.827, -0.894, 1.845],
  [-0.082, 0.995, 0.044, -2.241, -0.573],
]
const y = [
  21, 3, 1, 1, 1, 0, 2, 5, 0, 0, 1, 0, 0, 0, 4, 0, 4, 3, 0, 1, 1, 1, 4, 9, 1, 0, 2, 1, 1, 0, 3, 3, 3, 16, 1, 1, 1, 3, 2,
  0, 6, 2, 0, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 3, 1, 0, 2, 0, 1, 0,
]

describe('glmPath', () => {
  it('matches statsmodels elastic-net Poisson fits at three penalties (columns unstandardised)', () => {
    const path = glmPath({ x, y }, { family: 'poisson', alphas: [0.15, 0.05, 0.01], standardise: false, tol: 1e-10 })
    const want = [
      [0.287745, 0.788516, -0.395065, 0, 0, -0.02605],
      [0.245421, 0.844193, -0.419199, -0.028605, 0.091756, -0.059106],
      [0.229162, 0.867663, -0.436535, -0.069993, 0.137637, -0.072757],
    ]
    want.forEach((row, i) => {
      expect(path.intercepts[i]).toBeCloseTo(row[0] ?? Number.NaN, 3)
      for (let j = 0; j < 5; j++) expect(path.coefs[j]?.[i]).toBeCloseTo(row[j + 1] ?? Number.NaN, 3)
    })
    expect(path.df).toEqual([3, 5, 5])
  })
  it('each fit satisfies the optimality conditions of the penalised Poisson likelihood (statsmodels stops near 1e-4)', () => {
    const alphas = [0.15, 0.05, 0.01]
    const path = glmPath({ x, y }, { family: 'poisson', alphas, standardise: false, tol: 1e-12, maxIterations: 500 })
    alphas.forEach((alpha, i) => {
      const mu = x.map((r) =>
        Math.exp((path.intercepts[i] ?? 0) + r.reduce((a, v, j) => a + v * (path.coefs[j]?.[i] ?? 0), 0)),
      )
      const score = (column: (r: readonly number[]) => number): number =>
        x.reduce((a, r, k) => a + column(r) * ((y[k] ?? 0) - (mu[k] ?? 0)), 0) / x.length
      expect(score(() => 1)).toBeCloseTo(0, 6)
      for (let j = 0; j < 5; j++) {
        const b = path.coefs[j]?.[i] ?? 0
        const s = score((r) => r[j] ?? 0)
        if (b !== 0) expect(s).toBeCloseTo(alpha * Math.sign(b), 5)
        else expect(Math.abs(s)).toBeLessThanOrEqual(alpha + 1e-6)
      }
    })
  })
  it('the Gaussian family is the least-squares lasso path', () => {
    const gy = y.map((v, i) => v + 0.3 * (x[i]?.[2] ?? 0))
    const ours = glmPath({ x, y: gy }, { family: 'gaussian', nAlphas: 6, standardise: false, tol: 1e-10 })
    const ls = lassoPath({ x, y: gy }, { alphas: [...ours.alphas], tol: 1e-12 })
    ours.alphas.forEach((_, i) => {
      for (let j = 0; j < 5; j++) expect(ours.coefs[j]?.[i]).toBeCloseTo(ls.coefs[i]?.[j] ?? Number.NaN, 5)
      expect(ours.intercepts[i]).toBeCloseTo(ls.intercepts[i] ?? Number.NaN, 5)
    })
  })
  it('starts at the penalty that zeroes every coefficient and ends at a fraction of it', () => {
    const path = glmPath({ x, y }, { family: 'poisson', nAlphas: 8 })
    expect(path.alphas[0]).toBeCloseTo(path.alphaMax, 12)
    expect(path.alphas[7]).toBeCloseTo(path.alphaMax * 1e-3, 12)
    expect(path.df[0]).toBe(0)
    expect(path.df[7]).toBeGreaterThanOrEqual(3)
    // Just below alphaMax the first coefficient enters; the deviance falls monotonically along the path.
    const below = glmPath({ x, y }, { family: 'poisson', alphas: [path.alphaMax * 0.95] })
    expect(below.df[0]).toBe(1)
    path.deviance.forEach((v, i) => {
      if (i > 0) expect(v).toBeLessThanOrEqual((path.deviance[i - 1] ?? 0) + 1e-6)
    })
    expect(path.deviance[0]).toBeCloseTo(path.nullDeviance, 4)
  })
  it('standardising makes the path invariant to the scale of a column (coefficients scale back)', () => {
    const scaled = x.map((r) => r.map((v, j) => (j === 0 ? 10 * v : v)))
    const a = glmPath({ x, y }, { family: 'poisson', nAlphas: 5, tol: 1e-10 })
    const b = glmPath({ x: scaled, y }, { family: 'poisson', nAlphas: 5, tol: 1e-10 })
    expect(b.alphaMax).toBeCloseTo(a.alphaMax, 8)
    a.alphas.forEach((_, i) => {
      expect(b.coefs[0]?.[i]).toBeCloseTo((a.coefs[0]?.[i] ?? 0) / 10, 5)
      expect(b.coefs[1]?.[i]).toBeCloseTo(a.coefs[1]?.[i] ?? Number.NaN, 5)
    })
  })
  it('takes an offset into every fit, and penalty factors: a zero factor stays in, an infinite one stays out', () => {
    const offset = x.map((r) => 0.5 * (r[4] ?? 0))
    const path = glmPath({ x, y, offset }, { family: 'poisson', alphas: [0.08], standardise: false, tol: 1e-12 })
    const single = linearModel({ family: 'poisson', alpha: 0.08, l1Ratio: 1, tol: 1e-12 }).fit({ x, y, offset })
    for (let j = 0; j < 5; j++) expect(path.coefs[j]?.[0]).toBeCloseTo(single.params.coef[j] ?? Number.NaN, 5)
    const factors = glmPath(
      { x, y },
      { family: 'poisson', nAlphas: 4, penaltyFactor: [0, 1, 1, Number.POSITIVE_INFINITY, 1] },
    )
    expect(factors.coefs[0]?.every((b) => b !== 0)).toBe(true)
    expect(factors.coefs[3]?.every((b) => b === 0)).toBe(true)
    expect(factors.df[0]).toBe(1)
  })
  it('binomial and gamma families run, and bad options are refused', () => {
    const binary = y.map((v) => (v > 1 ? 1 : 0))
    expect(glmPath({ x, y: binary }, { family: 'binomial', nAlphas: 4 }).df[0]).toBe(0)
    const positive = y.map((v) => v + 0.5)
    expect(glmPath({ x, y: positive }, { family: 'gamma', nAlphas: 4 }).df[0]).toBe(0)
    expect(() => glmPath({ x, y }, { family: 'poisson', l1Ratio: 2 })).toThrow(/l1Ratio/)
    expect(() =>
      glmPath({ x, y }, { family: 'poisson', penaltyFactor: [0, 0, 0, 0, Number.POSITIVE_INFINITY] }),
    ).toThrow(/unpenalised or left out/)
  })
})

describe('cvGlmPath', () => {
  it('scores each penalty by the deviance per unit weight on the held-out rows, as fits on the training rows give', () => {
    const cv = cvGlmPath(
      { x, y },
      { family: 'poisson', alphas: [0.2, 0.05], standardise: false, cv: kFold(2), tol: 1e-10 },
    )
    const deviance = (rows: number[], model: ReturnType<ReturnType<typeof linearModel>['fit']>): number => {
      const mu = toFlat(model.predict(rows.map((r) => x[r] ?? [])))
      return (
        rows.reduce((a, r, k) => {
          const yy = y[r] ?? 0
          const m = mu[k] ?? 1
          return a + 2 * ((yy > 0 ? yy * Math.log(yy / m) : 0) - (yy - m))
        }, 0) / rows.length
      )
    }
    const first = Array.from({ length: 30 }, (_, i) => i)
    const second = Array.from({ length: 30 }, (_, i) => 30 + i)
    const rowsOf = (rows: number[]) => ({ x: rows.map((r) => x[r] ?? []), y: rows.map((r) => y[r] ?? 0) })
    ;[0.2, 0.05].forEach((alpha, i) => {
      const hyper = { family: 'poisson', alpha, l1Ratio: 1, tol: 1e-10 } as const
      const a = deviance(second, linearModel(hyper).fit(rowsOf(first)))
      const b = deviance(first, linearModel(hyper).fit(rowsOf(second)))
      expect(cv.cvMean[i]).toBeCloseTo((a + b) / 2, 3)
    })
  })
  it('chooses the best and one-standard-error penalties, replays under a key and carries the full-data path', () => {
    const cv = cvGlmPath({ x, y }, { family: 'poisson', nAlphas: 8, folds: 4, key: key(2) })
    expect(cv.cvMean).toHaveLength(8)
    expect(cv.cvSe.every((s) => s >= 0)).toBe(true)
    expect(cv.oneSe).toBeGreaterThanOrEqual(cv.best)
    expect(cv.cvMean[cv.bestIndex]).toBe(Math.min(...cv.cvMean))
    expect(cv.alphas[cv.oneSeIndex]).toBe(cv.oneSe)
    expect(cv.cvMean[cv.oneSeIndex] ?? Infinity).toBeLessThanOrEqual(
      (cv.cvMean[cv.bestIndex] ?? 0) + (cv.cvSe[cv.bestIndex] ?? 0) + 1e-12,
    )
    expect(cv.path.alphas).toEqual(cv.alphas)
    expect(cvGlmPath({ x, y }, { family: 'poisson', nAlphas: 8, folds: 4, key: key(2) }).cvMean).toEqual(cv.cvMean)
    expect(cvGlmPath({ x, y }, { family: 'poisson', nAlphas: 8, folds: 4, key: key(9) }).cvMean).not.toEqual(cv.cvMean)
  })
  it('carries the offset through the folds', () => {
    const offset = x.map((r) => 0.5 * (r[4] ?? 0))
    const cv = cvGlmPath({ x, y, offset }, { family: 'poisson', nAlphas: 4, folds: 3 })
    const plain = cvGlmPath({ x, y }, { family: 'poisson', nAlphas: 4, folds: 3 })
    expect(cv.cvMean).not.toEqual(plain.cvMean)
    expect(cv.cvMean.every(Number.isFinite)).toBe(true)
  })
})
