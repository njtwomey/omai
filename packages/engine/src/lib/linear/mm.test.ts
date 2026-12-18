import { describe, expect, it } from 'vitest'
import { ndtri } from '../numerics/special/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { decodeState, encodeState, metricSeries, runAlgorithm } from '../trace/index.ts'
import {
  biweightConstant,
  biweightEfficiency,
  biweightEfficiencyConstant,
  biweightRho,
  designOf,
  linearModel,
  mmAlgorithm,
  mmEstimator,
  mScale,
  sAlgorithm,
  sEstimator,
} from './index.ts'

const density = (z: number): number => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)

/** The integral of f(z) phi(z) over [-limit, limit] by Simpson's rule on a fine grid: an oracle independent of the moment recurrence. */
function normalIntegral(f: (z: number) => number, limit: number, steps = 4000): number {
  const h = (2 * limit) / steps
  let total = f(-limit) * density(-limit) + f(limit) * density(limit)
  for (let i = 1; i < steps; i++) total += (i % 2 === 0 ? 2 : 4) * f(-limit + i * h) * density(-limit + i * h)
  return (total * h) / 3
}

describe('the biweight constants', () => {
  it('gives the literature values: 1.5476 for breakdown 0.5, 2.937 for 0.25', () => {
    expect(biweightConstant(0.5)).toBeCloseTo(1.547645, 5)
    expect(biweightConstant(0.25)).toBeCloseTo(2.937015, 5)
  })

  it('solves E rho(Z / c) = breakdown, checked against Simpson quadrature', () => {
    for (const b of [0.1, 0.25, 0.4, 0.5]) {
      const c = biweightConstant(b)
      const inside = normalIntegral((z) => biweightRho(z, c), c)
      const outside = 1 - normalIntegral(() => 1, c)
      expect(inside + outside).toBeCloseTo(b, 8)
    }
  })

  it('gives 4.685 for 95% efficiency and the table values for 80, 85 and 90%', () => {
    expect(biweightEfficiencyConstant(0.95)).toBeCloseTo(4.685065, 5)
    expect(biweightEfficiencyConstant(0.9)).toBeCloseTo(3.88266, 4)
    expect(biweightEfficiencyConstant(0.85)).toBeCloseTo(3.44369, 4)
    expect(biweightEfficiencyConstant(0.8)).toBeCloseTo(3.13691, 4)
  })

  it('has an efficiency equal to (E psi prime) squared over E psi squared, by quadrature, and rising with c', () => {
    for (const c of [2.5, 4.685, 7]) {
      const psi = (z: number): number => (Math.abs(z) < c ? z * (1 - (z / c) ** 2) ** 2 : 0)
      const dpsi = (z: number): number => (Math.abs(z) < c ? (1 - (z / c) ** 2) * (1 - 5 * (z / c) ** 2) : 0)
      const ratio = normalIntegral(dpsi, c) ** 2 / normalIntegral((z) => psi(z) ** 2, c)
      expect(biweightEfficiency(c)).toBeCloseTo(ratio, 8)
    }
    expect(biweightEfficiency(3)).toBeLessThan(biweightEfficiency(4))
  })

  it('refuses a breakdown above a half and an efficiency outside the range', () => {
    expect(() => biweightConstant(0.6)).toThrow(/breakdown/)
    expect(() => biweightConstant(0)).toThrow(/breakdown/)
    expect(() => biweightEfficiencyConstant(0.4)).toThrow(/efficiency/)
    expect(() => biweightEfficiencyConstant(1)).toThrow(/efficiency/)
  })
})

describe('mScale', () => {
  const sets = [
    [0.3, -1.2, 0.8, 2.5, -0.1, 0.9, -0.7, 1.4, -2.2, 0.05],
    [5, -4, 3, -3.5, 4.2, 0.1, -0.2, 9, -8, 2.2, 1.1, -0.4],
  ]

  it('solves the defining equation mean rho(r / s) = breakdown', () => {
    for (const r of sets)
      for (const b of [0.5, 0.3]) {
        const s = mScale(r, { breakdown: b })
        const c = biweightConstant(b)
        const mean = r.reduce((a, v) => a + biweightRho(v / s, c), 0) / r.length
        expect(mean).toBeCloseTo(b, 8)
      }
  })

  it('is equivariant under scaling and symmetric in sign', () => {
    const r = sets[0] as number[]
    expect(mScale(r.map((v) => 7 * v))).toBeCloseTo(7 * mScale(r), 8)
    expect(mScale(r.map((v) => -v))).toBeCloseTo(mScale(r), 10)
  })

  it('is consistent for normal errors: normal quantiles with sd 2 give 2', () => {
    const n = 2000
    const quantiles = Array.from(toFlat(ndtri(Array.from({ length: n }, (_, i) => (i + 0.5) / n))), (v) => 2 * v)
    expect(mScale(quantiles)).toBeCloseTo(2, 1)
  })

  it('stays bounded when 40% of the residuals are huge, and is 0 when all but a half are zero', () => {
    const clean = Array.from(toFlat(ndtri(Array.from({ length: 60 }, (_, i) => (i + 0.5) / 60))))
    const wild = Array.from({ length: 40 }, (_, i) => 1e6 * (1 + i))
    expect(mScale([...clean, ...wild])).toBeLessThan(5)
    expect(mScale([0, 0, 0, 0, 0, 3, -2, 7])).toBe(0)
    expect(() => mScale([])).toThrow(/at least one/)
  })
})

/** Rows of x with two features and y = 1 + 2 x0 - 1.5 x1 + 0.5 noise; the first nBad rows are leverage outliers on another line. */
function sample(n: number, nBad: number, seed: number): { x: number[][]; y: number[] } {
  const x = toArray(normal(key(seed), [n, 2])) as number[][]
  const e = Array.from(toFlat(normal(key(seed + 1), [n])))
  const y = x.map((r, i) => 1 + 2 * (r[0] as number) - 1.5 * (r[1] as number) + 0.5 * (e[i] as number))
  for (let i = 0; i < nBad; i++) {
    x[i] = [(x[i]?.[0] as number) + 6, (x[i]?.[1] as number) + 6]
    y[i] = -20 + 0.5 * (e[i] as number)
  }
  return { x, y }
}

describe('the S estimator', () => {
  const clean = sample(80, 0, 7)
  const dirty = sample(80, 24, 7)

  it('recovers the line when 30% of the rows are leverage outliers, where least squares is far away', () => {
    const s = sEstimator({ starts: 80 }).fit(dirty, { key: key(0) })
    expect(s.params.coef[0]).toBeCloseTo(2, 0)
    expect(s.params.coef[1]).toBeCloseTo(-1.5, 0)
    expect(Math.abs((s.params.coef[0] as number) - 2)).toBeLessThan(0.25)
    for (let i = 0; i < 24; i++) expect(s.params.weights[i]).toBe(0)
    const ols = linearModel({}).fit(dirty, { key: key(0) })
    expect(Math.abs((ols.params as { coef: number[] }).coef[0] as number)).toBeLessThan(1)
  })

  it('has a scale near the error sd on clean data, never above the M-scale of the true line', () => {
    const s = sEstimator({ starts: 80 }).fit(clean, { key: key(0) })
    expect(s.params.scale).toBeGreaterThan(0.35)
    expect(s.params.scale).toBeLessThan(0.65)
    const truth = clean.y.map(
      (v, i) => v - (1 + 2 * ((clean.x[i] as number[])[0] as number) - 1.5 * ((clean.x[i] as number[])[1] as number)),
    )
    expect(s.params.scale).toBeLessThanOrEqual(mScale(truth) * (1 + 1e-9))
  })

  it('lowers the best scale at every step and records the active candidates', () => {
    const model = sEstimator({ starts: 60 }).withObservables({ fit: { 'solver/scale': true, 'solver/active': true } })
    const s = model.fit(dirty, { key: key(0) })
    const scale = metricSeries(s.run, 'solver/scale').values
    scale.slice(1).forEach((v, i) => {
      expect(v).toBeLessThanOrEqual((scale[i] as number) + 1e-12)
    })
    expect(scale.length).toBeGreaterThan(3)
    expect(metricSeries(s.run, 'solver/active').values.at(-1)).toBe(0)
  })

  it('is equivariant: 3 y + 5 gives 3 times the coefficients and scale and the intercept 3 b + 5, with the same key', () => {
    const a = sEstimator({ starts: 40 }).fit(clean, { key: key(2) })
    const b = sEstimator({ starts: 40 }).fit({ x: clean.x, y: clean.y.map((v) => 3 * v + 5) }, { key: key(2) })
    expect(b.params.scale).toBeCloseTo(3 * a.params.scale, 6)
    expect(b.params.coef[0]).toBeCloseTo(3 * (a.params.coef[0] as number), 6)
    expect(b.params.intercept).toBeCloseTo(3 * a.params.intercept + 5, 6)
  })

  it('uses the consistency constant of its breakdown point', () => {
    const half = sEstimator({ starts: 40 }).fit(clean, { key: key(0) })
    const quarter = sEstimator({ starts: 40, breakdown: 0.25 }).fit(clean, { key: key(0) })
    expect(half.params.constant).toBeCloseTo(1.547645, 5)
    expect(quarter.params.constant).toBeCloseTo(2.937015, 5)
    expect(quarter.params.scale).toBeGreaterThan(0.3)
    expect(quarter.params.scale).toBeLessThan(0.7)
  })

  it('refuses a breakdown above a half and fewer rows than coefficients', () => {
    const design = designOf(clean, 'test')
    expect(() => sAlgorithm(design, { breakdown: 0.7 })).toThrow(/breakdown/)
    expect(() => sAlgorithm(designOf({ x: [[1, 2]], y: [1] }, 'test'), {})).toThrow(/cannot fit/)
  })
})

describe('the MM estimator', () => {
  const clean = sample(80, 0, 7)
  const dirty = sample(80, 24, 7)

  it('keeps the S scale, resists the same outliers, and rejects exactly the outlying rows', () => {
    const m = mmEstimator({ starts: 80 }).fit(dirty, { key: key(0) })
    expect(m.params.converged).toBe(true)
    expect(Math.abs((m.params.coef[0] as number) - 2)).toBeLessThan(0.2)
    expect(Math.abs((m.params.coef[1] as number) + 1.5)).toBeLessThan(0.2)
    expect(m.params.scale).toBe(m.params.start.scale)
    for (let i = 0; i < 24; i++) expect(m.params.weights[i]).toBe(0)
    expect(m.params.weights.filter((w) => w === 0).length).toBeLessThan(30)
  })

  it('is close to least squares on clean data, and lowers the M-loss at the S scale from the S start', () => {
    const m = mmEstimator({ starts: 80 }).fit(clean, { key: key(0) })
    const ols = (linearModel({}).fit(clean, { key: key(0) }).params as { coef: number[] }).coef
    expect(Math.abs((m.params.coef[0] as number) - (ols[0] as number))).toBeLessThan(0.08)
    const loss = (coef: number[], intercept: number): number =>
      clean.y.reduce((a, v, i) => {
        const row = clean.x[i] as number[]
        const r = v - intercept - (coef[0] as number) * (row[0] as number) - (coef[1] as number) * (row[1] as number)
        return a + biweightRho(r / m.params.scale, m.params.constant)
      }, 0)
    expect(loss(m.params.coef as [number, number], m.params.intercept)).toBeLessThanOrEqual(
      loss(m.params.start.coef as [number, number], m.params.start.intercept) + 1e-12,
    )
  })

  it('takes its constant from the efficiency, or from c', () => {
    expect(mmEstimator({ starts: 20 }).fit(clean, { key: key(0) }).params.constant).toBeCloseTo(4.685065, 5)
    expect(mmEstimator({ starts: 20, efficiency: 0.85 }).fit(clean, { key: key(0) }).params.constant).toBeCloseTo(
      3.44369,
      4,
    )
    expect(mmEstimator({ starts: 20, c: 5.5 }).fit(clean, { key: key(0) }).params.constant).toBe(5.5)
  })

  it('returns the S fit when more than half of the rows lie exactly on a line, without a scale to divide by', () => {
    const x = Array.from({ length: 10 }, (_, i) => [i])
    const y = x.map(([v], i) => (i < 6 ? 1 + 2 * (v as number) : 50 - 7 * i))
    const m = mmEstimator({ starts: 60 }).fit({ x, y }, { key: key(0) })
    expect(m.params.scale).toBe(0)
    expect(m.params.converged).toBe(true)
    expect(m.params.coef[0]).toBeCloseTo(2, 8)
    expect(m.params.intercept).toBeCloseTo(1, 8)
  })

  it('runs the S steps and then the M steps, and a state of either phase survives serialisation', () => {
    const design = designOf(dirty, 'test')
    const alg = mmAlgorithm(design, { starts: 30 }, key(0))
    const early = runAlgorithm(alg, { maxSteps: 3, key: key(0) })
    expect(early.state.m).toBeUndefined()
    const finished = runAlgorithm(alg, { maxSteps: 300, key: key(0) })
    expect(finished.status).toBe('converged')
    expect(finished.state.m).toBeDefined()
    const restored = decodeState(alg, encodeState(alg, finished.state) as never)
    expect(restored?.m?.coef).toEqual(finished.state.m?.coef)
    const restoredEarly = decodeState(alg, encodeState(alg, early.state) as never)
    expect(restoredEarly?.s.candidates).toHaveLength(early.state.s.candidates.length)
  })

  it('logs the M-step change falling below the tolerance and the rows it rejects', () => {
    const model = mmEstimator({ starts: 30 }).withObservables({
      fit: { 'solver/change': true, 'solver/rejected': true },
    })
    const m = model.fit(dirty, { key: key(0) })
    const change = metricSeries(m.run, 'solver/change').values
    expect(change.at(-1)).toBeLessThan(1e-6)
    expect(metricSeries(m.run, 'solver/rejected').values.at(-1)).toBeGreaterThanOrEqual(24)
  })
})
