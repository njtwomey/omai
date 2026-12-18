import { describe, expect, test } from 'vitest'
import { filtering } from '../dynamics/index.ts'
import { key, normal } from '../random/index.ts'
import { item, toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

/** A level that wanders, a season of period 4 and noise: the parts are kept. */
function simulated(n: number): { y: number[]; level: number[]; season: number[] } {
  const z = toFlat(normal(key(7), [2 * n]))
  const level: number[] = []
  const season: number[] = []
  const y: number[] = []
  let at = 20
  for (let t = 0; t < n; t++) {
    at += 0.6 * (z[t] ?? 0)
    level.push(at)
    season.push([3, -1, -4, 2][t % 4] ?? 0)
    y.push(at + (season[t] ?? 0) + 0.8 * (z[n + t] ?? 0))
  }
  return { y, level, season }
}

const rms = (a: readonly number[], b: readonly number[]): number =>
  Math.sqrt(a.reduce((s, v, i) => s + (v - (b[i] ?? 0)) ** 2, 0) / a.length)

describe('structuralForecaster', () => {
  const truth = simulated(200)
  const fitted = T.structuralForecaster({ trend: 'level', seasonal: 'dummy', period: 4 }).fit({ x: truth.y })

  test('recovers the variances and the components the series was made from', () => {
    const { irregular, level, seasonal, slope } = fitted.params.variances
    // The truth is 0.64, 0.36 and a fixed season: within the spread of 200 values.
    expect(irregular).toBeGreaterThan(0.35)
    expect(irregular).toBeLessThan(1.0)
    expect(level).toBeGreaterThan(0.15)
    expect(level).toBeLessThan(0.75)
    expect(seasonal).toBeLessThan(0.01)
    expect(slope).toBe(0)
    const c = fitted.components()
    expect(rms(toFlat(c.level), truth.level)).toBeLessThan(0.6)
    expect(rms(toFlat(c.seasonal), truth.season)).toBeLessThan(0.3)
    expect(fitted.params.converged).toBe(true)
  })

  test('forecasts carry the season on, with intervals that widen', () => {
    const f = fitted.forecast(8, { level: 0.9 })
    const season = toFlat(f.components.seasonal)
    expect(
      season
        .slice(0, 4)
        .map((v, i) => v - (season[i + 4] ?? 0))
        .every((d) => Math.abs(d) < 0.2),
    ).toBe(true)
    const lower = toFlat(f.interval?.lower ?? f.mean)
    const upper = toFlat(f.interval?.upper ?? f.mean)
    const width = upper.map((v, i) => v - (lower[i] ?? 0))
    expect(width[7]).toBeGreaterThan(width[0] ?? 0)
    const sum = toFlat(f.components.level).map((v, i) => v + (season[i] ?? 0))
    toFlat(f.mean).forEach((v, i) => {
      expect(v).toBeCloseTo(sum[i] ?? 0, 10)
    })
  })

  test('agrees with the general Kalman filter of dynamics on the likelihood', () => {
    const spec: T.StructuralSpec = { trend: 'local-linear', seasonal: 'trigonometric', period: 4 }
    const variances = { irregular: 0.9, level: 0.2, slope: 0.01, seasonal: 0.1 }
    const y = truth.y.slice(0, 40)
    const model = T.structuralModel(spec, variances)
    const general = filtering.kalmanFilter(
      model,
      y.map((v) => [v]),
    )
    const fast = T.structuralLogLikelihood(spec, variances, y)
    // The general filter counts every step: the first six, one a state, are what the structural likelihood leaves out.
    const head = filtering.kalmanFilter(
      model,
      y.slice(0, 6).map((v) => [v]),
    )
    // To four places: the start variance of 1e6 costs the general filter the rest in rounding.
    expect(item(general.logLikelihood) - item(head.logLikelihood)).toBeCloseTo(fast, 4)
  })

  test('filters over missing values and forecasts past them', () => {
    const y = truth.y.slice(0, 80).map((v, t) => (t % 9 === 4 || t > 76 ? Number.NaN : v))
    const holes = T.structuralForecaster({ trend: 'level', seasonal: 'dummy', period: 4 }).fit({ x: y })
    expect(toFlat(holes.components().level).every(Number.isFinite)).toBe(true)
    expect(toFlat(holes.forecast(3).mean).every(Number.isFinite)).toBe(true)
  })

  test('is maximised by whichever solver it is given', () => {
    const options = { trend: 'level', seasonal: 'dummy', period: 4 } as const
    const lbfgs = T.structuralForecaster({ ...options, solver: { kind: 'lbfgs' } }).fit({ x: truth.y })
    expect(lbfgs.params.logLikelihood).toBeGreaterThan(fitted.params.logLikelihood - 0.05)
  })

  test('records the variances, the components and the one-step errors at every iterate', () => {
    const watched = T.structuralForecaster({ trend: 'level', seasonal: 'dummy', period: 4 })
      .withObservables({ fit: 'all' })
      .fit({ x: truth.y })
    const variances = watched.observed['structural/variances'].values
    expect(variances.length).toBeGreaterThan(3)
    expect(variances.at(-1)).toEqual(watched.params.variances)
    const level = watched.observed['structural/level'].values.at(-1)
    expect(level && toFlat(level)).toEqual(toFlat(watched.components().level))
    const predicted = watched.observed['structural/predicted'].values.at(-1)
    const errors = watched.observed['structural/innovations'].values.at(-1)
    expect(predicted && errors && (toFlat(predicted)[10] ?? 0) + (toFlat(errors)[10] ?? 0)).toBeCloseTo(
      truth.y[10] ?? 0,
    )
    const likelihoods = toFlat(watched.observed['solver/logLikelihood'].values)
    expect(likelihoods.at(-1)).toBeCloseTo(watched.params.logLikelihood, 8)
  })

  test('steps through the maximisation', () => {
    const session = T.structuralForecaster({ trend: 'level', seasonal: 'dummy', period: 4 }).session({ x: truth.y })
    const first = session.advance({ steps: 1 })
    expect(first.status).toBeUndefined()
    const last = session.advance()
    expect(last.status).toBe('converged')
    expect(last.state.objective).toBeLessThan(first.state.objective)
  })

  test('refuses what it cannot fit', () => {
    expect(() => T.structuralForecaster({ seasonal: 'dummy', period: 12 }).fit({ x: [1, 2, 3, 4] })).toThrow(
      /too short/,
    )
    expect(() =>
      T.structuralForecaster({ seasonal: 'trigonometric', period: 4, harmonics: 3 }).fit({ x: truth.y }),
    ).toThrow(/harmonics/)
    expect(() => T.structuralForecaster().fit({ x: [1, Number.POSITIVE_INFINITY, 2] })).toThrow(/NaN for missing/)
    expect(() => fitted.forecast(0)).toThrow(/horizon/)
  })
})
