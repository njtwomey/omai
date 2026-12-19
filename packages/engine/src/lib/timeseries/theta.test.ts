import { describe, expect, test } from 'vitest'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

const noise = toFlat(normal(key(9), [96]))
const series = noise.map((e, t) => (30 + 0.4 * t) * (1 + 0.15 * Math.sin((2 * Math.PI * t) / 12)) + e)

describe('thetaForecaster', () => {
  test('finds the season, and its forecasts are the level and trend times it', () => {
    const fitted = T.thetaForecaster({ period: 12 }).fit({ x: series })
    expect(fitted.params.season.multiplicative).toBe(true)
    expect(fitted.params.season.seasonal).toHaveLength(12)
    // Half the slope of 0.4 a step.
    expect(fitted.params.slope).toBeGreaterThan(0.3)
    const f = fitted.forecast(12)
    const { level, trend, seasonal } = f.components
    toFlat(f.mean).forEach((v, i) => {
      expect(v).toBeCloseTo(((toFlat(level)[i] ?? 0) + (toFlat(trend)[i] ?? 0)) * (toFlat(seasonal)[i] ?? 0), 10)
    })
    expect((toFlat(trend)[1] ?? 0) - (toFlat(trend)[0] ?? 0)).toBeCloseTo(fitted.params.slope / 2, 10)
    expect(toFlat(f.interval?.lower ?? f.mean)[0]).toBeLessThan(toFlat(f.mean)[0] ?? 0)
  })

  test('leaves a series without a season alone', () => {
    const fitted = T.thetaForecaster({ period: 4 }).fit({ x: noise })
    expect(fitted.params.season.seasonal).toEqual([])
    expect(fitted.params.season.statistic).toBeLessThan(2.71)
    expect(
      T.thetaForecaster({ period: 4, deseasonalise: 'always' }).fit({ x: noise }).params.season.seasonal,
    ).toHaveLength(4)
  })

  test('steps through the fit of the weight, and records it', () => {
    const watched = T.thetaForecaster({ period: 12 }).withObservables({ fit: 'all' }).fit({ x: series })
    const weights = toFlat(watched.observed['theta/alpha'].values)
    expect(weights.length).toBeGreaterThan(2)
    expect(weights.at(-1)).toBeCloseTo(watched.params.alpha, 10)
    const last = watched.observed['theta/fitted'].values.at(-1)
    expect(last && toFlat(last)).toHaveLength(96)
    const session = T.thetaForecaster().session({ x: series })
    expect(session.advance({ steps: 1 }).status).toBeUndefined()
    expect(session.advance().status).toBe('converged')
  })

  test('refuses what it cannot fit', () => {
    expect(() => T.thetaForecaster({ theta: 0.5 }).fit({ x: series })).toThrow(/theta/)
    expect(() => T.thetaForecaster().fit({ x: [1, 2] })).toThrow(/three/)
  })
})

describe('theta at the edges (P3-16)', () => {
  test('finds no season on a series of two periods or less, and says why it cannot take one out', () => {
    // Before: the test for a season asked the autocovariance for more lags than the series has.
    const short = T.thetaForecaster({ period: 4 }).fit({ x: [1, 2, 3] })
    expect(short.params.season.seasonal).toEqual([])
    expect(() => T.thetaSeason([1, 2, 3, 4, 5, 6, 7, 8], 4, 'always')).toThrow(/season of 4 needs more than 8 values/)
  })
})
