import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { metricSeries, runAlgorithm, tensorSeries } from '../trace/index.ts'
import {
  designOf,
  linearModel,
  robustLinearAlgorithm,
  robustLinearModel,
  robustNormDefaults,
  robustWeight,
} from './index.ts'

// A line with two wild targets (rows 8 and 11). The references are statsmodels 0.15 RLM at tol 1e-14.
const x = Array.from({ length: 12 }, (_, i) => [i])
const y = [0.3, 1.2, 1.8, 3.4, 3.9, 5.2, 5.8, 7.1, 30.0, 8.9, 10.2, -12.0]

describe('robustWeight', () => {
  it('is 1 at zero and follows each norm', () => {
    for (const norm of ['huber', 'tukey', 'hampel', 'andrews', 'cauchy'] as const) expect(robustWeight(norm, 0)).toBe(1)
    expect(robustWeight('huber', 2 * 1.345)).toBeCloseTo(0.5, 12)
    expect(robustWeight('tukey', 4.685 * 1.01)).toBe(0)
    expect(robustWeight('tukey', 2.3425)).toBeCloseTo(0.5625, 12)
    expect(robustWeight('cauchy', 2.3849)).toBeCloseTo(0.5, 12)
    expect(robustWeight('andrews', 1.339 * Math.PI * 1.01)).toBe(0)
    expect(robustWeight('andrews', (1.339 * Math.PI) / 2)).toBeCloseTo(2 / Math.PI, 12)
    // Hampel: flat to a = 2, 1/|u| to b = 4, descending to 0 at c = 8.
    expect(robustWeight('hampel', 2)).toBe(1)
    expect(robustWeight('hampel', 4)).toBeCloseTo(0.5, 12)
    // between b = 4 and c = 8: a (c - |u|) / ((c - b) |u|) = 2 * 2 / (4 * 6)
    expect(robustWeight('hampel', 6)).toBeCloseTo(1 / 6, 12)
    expect(robustWeight('hampel', 8.5)).toBe(0)
  })
})

describe('robustLinearModel agrees with statsmodels RLM', () => {
  const reference = {
    huber: [0.2154228198713699, 0.9711866340699213, 0.3281828821811248],
    tukey: [0.15847304235329807, 0.9838103700370331, 0.29439867667547837],
    hampel: [0.15324675324675446, 0.9844155844155837, 0.29170680013454564],
    andrews: [0.1585539355129223, 0.9838009958533752, 0.29444037123194267],
  } as const
  for (const norm of ['huber', 'tukey', 'hampel', 'andrews'] as const) {
    it(`norm ${norm}`, () => {
      const f = robustLinearModel({ norm, tol: 1e-13 }).fit({ x, y })
      const [b0, b1, s] = reference[norm]
      expect(f.params.intercept).toBeCloseTo(b0, 7)
      expect(f.params.coef[0]).toBeCloseTo(b1, 7)
      expect(f.params.scale).toBeCloseTo(s, 7)
      expect(f.params.converged).toBe(true)
    })
  }
  it('rejects the two wild rows with the redescending norms and down-weights them with Huber', () => {
    const t = robustLinearModel({ norm: 'tukey' }).fit({ x, y }).params.weights
    expect(t[8]).toBe(0)
    expect(t[11]).toBe(0)
    const h = robustLinearModel({ norm: 'huber' }).fit({ x, y }).params.weights
    expect(h[8]).toBeCloseTo(0.0201, 3)
    expect(h[0]).toBe(1)
  })
})

describe('robustLinearModel properties', () => {
  it('satisfies the estimating equations at the solution, for every norm', () => {
    for (const norm of ['huber', 'tukey', 'hampel', 'andrews', 'cauchy'] as const) {
      const f = robustLinearModel({ norm, tol: 1e-13 }).fit({ x, y })
      const { coef, intercept, weights } = f.params
      let sr = 0
      let sx = 0
      y.forEach((v, i) => {
        const r = v - intercept - (coef[0] ?? 0) * i
        sr += (weights[i] ?? 0) * r
        sx += (weights[i] ?? 0) * r * i
      })
      expect(Math.abs(sr)).toBeLessThan(1e-7)
      expect(Math.abs(sx)).toBeLessThan(1e-6)
    }
  })
  it('is least squares when the constant is huge', () => {
    const f = robustLinearModel({ norm: 'huber', c: 1e9 }).fit({ x, y })
    const ols = linearModel().fit({ x, y })
    expect(f.params.coef[0]).toBeCloseTo(ols.params.coef[0] ?? Number.NaN, 8)
    expect(f.params.intercept).toBeCloseTo(ols.params.intercept, 8)
  })
  it('takes a fixed scale, a least-absolute-deviation start and a numeric start', () => {
    const fixed = robustLinearModel({ norm: 'huber', scale: 'fixed', scaleValue: 0.5, tol: 1e-12 }).fit({ x, y })
    expect(fixed.params.scale).toBe(0.5)
    const lad = robustLinearModel({ norm: 'tukey', start: 'lad', tol: 1e-12 }).fit({ x, y })
    const given = robustLinearModel({ norm: 'tukey', start: [1], tol: 1e-12 }).fit({ x, y })
    expect(lad.params.coef[0]).toBeCloseTo(0.9838103700370331, 6)
    expect(given.params.coef[0]).toBeCloseTo(0.9838103700370331, 6)
  })
  it("Huber's proposal 2 scale solves its own equation", () => {
    const f = robustLinearModel({ norm: 'huber', scale: 'huber2', tol: 1e-12 }).fit({ x, y })
    const { coef, intercept, scale } = f.params
    const d = 2.5
    // gamma = E min(Z^2, d^2); the fixed point is sum min(r^2, (d s)^2) = (n - p) gamma s^2.
    const inside = 2 * 0.9937903346742238 - 1
    const gamma = d * d * (1 - inside) + inside - (2 * d * Math.exp(-0.5 * d * d)) / Math.sqrt(2 * Math.PI)
    let sum = 0
    y.forEach((v, i) => {
      sum += Math.min((v - intercept - (coef[0] ?? 0) * i) ** 2, (d * scale) ** 2)
    })
    expect(sum / ((12 - 2) * gamma * scale * scale)).toBeCloseTo(1, 8)
  })
  it('weights rows by their sample weights and fits without an intercept', () => {
    const f = robustLinearModel({ norm: 'tukey', fitIntercept: false }).fit({
      x: [[1], [2], [3], [4], [5], [6]],
      y: [2, 4, 6, 8, 10, 100],
    })
    expect(f.params.coef[0]).toBeCloseTo(2, 8)
    expect(f.params.intercept).toBe(0)
    expect(f.predict([[10]]).data[0]).toBeCloseTo(20, 6)
  })
})

describe('robustLinearModel as a session', () => {
  it('logs the weights and the scale at every step, and the algorithm stops when converged', () => {
    const design = designOf({ x, y }, 'test')
    const run = runAlgorithm(robustLinearAlgorithm(design, { norm: 'tukey' }), { maxSteps: 100 })
    expect(run.state.iterations).toBeGreaterThan(2)
    expect(run.state.iterations).toBeLessThan(100)
    expect(run.state.weights).toHaveLength(12)
    const s = robustLinearModel({ norm: 'tukey' }).session({ x, y }, { key: key(0), logs: 'all' })
    s.advance()
    expect(s.status).toBe('converged')
    expect(metricSeries(s.run(), 'solver/rejected').values.at(-1)).toBe(2)
    expect(tensorSeries(s.run(), 'solver/weights')).toHaveLength(s.t + 1)
    expect(s.fittedAt(s.t).params.weights[8]).toBe(0)
  })
  it('refuses a bad constant, a fixed scale without a value and a start of the wrong length', () => {
    const design = designOf({ x, y }, 'test')
    expect(() => robustLinearAlgorithm(design, { c: -1 })).toThrow(/positive/)
    expect(() => robustLinearAlgorithm(design, { scale: 'fixed' })).toThrow(/scaleValue/)
    expect(() => robustLinearAlgorithm(design, { start: [1, 2] })).toThrow(/slope/)
    expect(() => robustLinearAlgorithm(design, { start: { coef: [1, 2], intercept: 0 } })).toThrow(/slope/)
    expect(robustNormDefaults.tukey).toBe(4.685)
  })
  it('can start from a whole fit, slopes and intercept, which is where the weights are then computed', () => {
    const design = designOf({ x, y }, 'test')
    const start = { coef: [0.9], intercept: 0.2 }
    const algorithm = robustLinearAlgorithm(design, { norm: 'tukey', scale: 'fixed', scaleValue: 1.5, start })
    const first = algorithm.init(key(0))
    expect(first.coef).toEqual([0.9])
    expect(first.intercept).toBe(0.2)
    // The row nearest the start line has the largest weight, the two wild rows have weight 0.
    expect(first.weights[8]).toBe(0)
    expect(first.weights[11]).toBe(0)
    expect(first.weights[1]).toBeCloseTo(robustWeight('tukey', (1.2 - 0.2 - 0.9) / 1.5), 12)
    // Held at that scale, the iteration still finds the line through the clean rows.
    const done = runAlgorithm(algorithm, { maxSteps: 200 }).state
    expect(done.coef[0]).toBeCloseTo(0.9, 0)
    expect(done.scale).toBe(1.5)
  })
})
