import { describe, expect, it } from 'vitest'
import { airPassengers } from '../datasets/index.ts'
import { kNeighboursClassifier } from '../learn/index.ts'
import { timeSeriesSplit } from '../learn/model-selection/index.ts'
import { asTensor, toFlat } from '../tensor/index.ts'
import { decisionTreeRegressor } from '../trees/index.ts'
import { backtest } from './backtest.ts'
import { seasonalNaive } from './forecasters.ts'
import { lagForecaster } from './lag-forecaster.ts'

const passengers = Array.from(toFlat(airPassengers().values))

describe('lagForecaster', () => {
  it('continues a straight line from one lag', () => {
    const x = [1, 3, 5, 7, 9, 11, 13]
    const { mean, interval } = lagForecaster({ lags: [1], calibration: 0 })
      .fit({ x })
      .forecast(3)
    for (const [i, v] of toFlat(mean).entries()) expect(v).toBeCloseTo(15 + 2 * i, 8)
    expect(interval).toBeUndefined()
  })

  it('feeds each forecast back as a lag and adds the differences back', () => {
    const fitted = lagForecaster({ lags: [1, 12], difference: 1, calibration: 0 }).fit({ x: passengers })
    const { coef, intercept } = fitted.regressor.params as { coef: number[]; intercept: number }
    const y = [...passengers]
    const changes = y.slice(1).map((v, i) => v - (y[i] as number))
    for (let step = 0; step < 14; step++) {
      const next =
        intercept + (coef[0] as number) * (changes.at(-1) as number) + (coef[1] as number) * (changes.at(-12) as number)
      changes.push(next)
      y.push((y.at(-1) as number) + next)
    }
    const found = toFlat(fitted.forecast(14).mean)
    for (const [i, v] of found.entries()) expect(v).toBeCloseTo(y[passengers.length + i] as number, 8)
  })

  it('measures its interval on rows held back from the model that forecasts them', () => {
    const settings = { lags: [1, 2, 3], difference: 12 }
    const fitted = lagForecaster(settings).fit({ x: passengers })
    const cut = passengers.length - 36
    // The same model fitted only to what came before the held-back part.
    const early = lagForecaster({ ...settings, calibration: 0 }).fit({ x: passengers.slice(0, cut) })
    const ahead = toFlat(early.forecast(36).mean)
    const { errors } = fitted.params
    expect(errors.length).toBe(36)
    expect(errors.map((e) => e.length)).toEqual(errors.map((_, step) => 36 - step))
    for (const [step, e] of errors.entries())
      expect(e[0]).toBeCloseTo(Math.abs((passengers[cut + step] as number) - (ahead[step] as number)), 8)
  })

  it('beats the seasonal naive forecast of air passengers, and covers about what it says', () => {
    const scores = backtest(
      { naive: seasonalNaive({ period: 12 }), lags: lagForecaster({ lags: [1, 2, 3], difference: 12 }) },
      airPassengers(),
      timeSeriesSplit(5, { testSize: 12 }),
    ).scores
    const mae = (name: string): number => scores.find((s) => s.name === name)?.mae as number
    expect(mae('lags')).toBeLessThan(0.6 * mae('naive'))
    let inside = 0
    let total = 0
    for (let origin = 96; origin <= 132; origin += 4) {
      const model = lagForecaster({ lags: [1, 2, 3], difference: 12, calibration: 0.3 }).fit({
        x: passengers.slice(0, origin),
      })
      const { interval } = model.forecast(12, { level: 0.9 })
      const lower = toFlat(asTensor(interval?.lower ?? []))
      const upper = toFlat(asTensor(interval?.upper ?? []))
      for (let h = 0; h < 12; h++) {
        const actual = passengers[origin + h] as number
        total++
        if (actual >= (lower[h] as number) && actual <= (upper[h] as number)) inside++
      }
    }
    expect(inside / total).toBeGreaterThan(0.8)
    expect(inside / total).toBeLessThan(0.98)
  })

  it('takes any regressor: a tree goes no higher than it has seen until the series is differenced', () => {
    const tree = decisionTreeRegressor()
    const highest = (difference: number): number =>
      Math.max(
        ...toFlat(
          lagForecaster({ estimator: tree, lags: [1, 2, 12], difference })
            .fit({ x: passengers })
            .forecast(24).mean,
        ),
      )
    expect(highest(0)).toBeLessThanOrEqual(Math.max(...passengers))
    expect(highest(12)).toBeGreaterThan(Math.max(...passengers))
  })

  it('gives no interval when too little was held back, and comes back from its parameters', () => {
    const fitted = lagForecaster({ lags: [1, 12], calibration: 0.1 }).fit({ x: passengers })
    expect(fitted.forecast(3).interval).toBeUndefined()
    expect(fitted.forecast(3, { level: 0.5 }).interval?.level).toBe(0.5)
    const again = lagForecaster().revive(fitted.params)
    expect(toFlat(again.forecast(8).mean)).toEqual(toFlat(fitted.forecast(8).mean))
  })

  it('records the errors and refuses what it cannot use', () => {
    const watched = lagForecaster({ lags: [1, 2] })
      .withObservables({ fit: 'all' })
      .fit({ x: passengers })
    expect(watched.observed['calibration/error'].shape).toEqual([36])
    expect(watched.observed['forecast/residuals'].shape).toEqual([142])
    expect(watched.params).toEqual(lagForecaster({ lags: [1, 2] }).fit({ x: passengers }).params)
    const x = passengers.slice(0, 20)
    expect(() => lagForecaster({ estimator: kNeighboursClassifier() }).fit({ x })).toThrow('regressor')
    expect(() => lagForecaster({ lags: [0] }).fit({ x })).toThrow('lags')
    expect(() => lagForecaster({ difference: -1 }).fit({ x })).toThrow('differencing')
    expect(() => lagForecaster({ lags: [18] }).fit({ x })).toThrow('too short')
    expect(() => lagForecaster().fit({ x }).forecast(0)).toThrow('horizon')
  })
})
