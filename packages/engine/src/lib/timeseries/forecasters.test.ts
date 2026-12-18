import { describe, expect, it } from 'vitest'
import { airPassengers } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { arimaFit, arimaForecast } from './arima.ts'
import { arimaForecaster, etsForecaster, seasonalNaive } from './forecasters.ts'
import { etsFit, etsForecast } from './smoothing.ts'

const passengers = toFlat(airPassengers().values)

describe('seasonalNaive', () => {
  const x = [1, 10, 2, 12, 3, 14]

  it('repeats the last season', () => {
    const fitted = seasonalNaive({ period: 2 }).fit({ x })
    expect(toFlat(fitted.forecast(5).mean)).toEqual([3, 14, 3, 14, 3])
    expect(toFlat(seasonalNaive().fit({ x }).forecast(3).mean)).toEqual([14, 14, 14])
  })

  it('widens its interval by the number of seasons ahead', () => {
    const fitted = seasonalNaive({ period: 2 }).fit({ x })
    // The differences one season apart are 1, 2, 1, 2.
    const sigma = Math.sqrt((1 + 4 + 1 + 4) / 4)
    const { mean, interval } = fitted.forecast(4)
    const half = toFlat(interval?.upper ?? mean).map((u, h) => u - (toFlat(mean)[h] ?? 0))
    const expected = [1, 1, 2, 2].map((k) => 1.959963984540054 * sigma * Math.sqrt(k))
    for (let h = 0; h < 4; h++) expect(half[h]).toBeCloseTo(expected[h] ?? 0, 10)
    expect(interval?.level).toBe(0.95)
  })

  it('refuses a period, a series and a horizon it cannot use', () => {
    expect(() => seasonalNaive({ period: 6 }).fit({ x })).toThrow('shorter than the series')
    expect(() => seasonalNaive({ period: 0 }).fit({ x })).toThrow('positive whole number')
    expect(() => seasonalNaive().fit({ x: [1, Number.NaN, 2] })).toThrow('finite')
    expect(() => seasonalNaive().fit({ x }).forecast(0)).toThrow('horizon')
  })
})

describe('etsForecaster', () => {
  const additive = { error: 'add', trend: 'add', seasonal: 'add', period: 12 } as const

  it('fits and forecasts as etsFit and etsForecast do', () => {
    const fitted = etsForecaster(additive).fit({ x: passengers })
    const fit = etsFit(passengers, additive)
    expect(fitted.params.params).toEqual(fit.params)
    expect(fitted.params.aic).toBe(fit.aic)
    expect(fitted.params.converged).toBe(fit.converged)
    const { mean, interval } = fitted.forecast(6)
    const reference = etsForecast(fit, 6)
    expect(toFlat(mean)).toEqual(reference.mean)
    expect(toFlat(interval?.lower ?? mean)).toEqual(reference.intervals?.[0]?.lower)
  })

  it('simulates the interval of a multiplicative model from a key, and gives none without', () => {
    const fitted = etsForecaster({ error: 'mul', seasonal: 'mul' }).fit({ x: passengers })
    expect(fitted.forecast(3).interval).toBeUndefined()
    const { mean, interval } = fitted.forecast(3, { key: key(0), level: 0.8 })
    expect(interval?.level).toBe(0.8)
    const lower = toFlat(interval?.lower ?? mean)
    for (const [h, m] of toFlat(mean).entries()) expect(lower[h]).toBeLessThan(m)
  })

  it('steps through its fit, and records the likelihood when asked', () => {
    const session = etsForecaster(additive).session({ x: passengers })
    session.advance({ steps: 3 })
    expect(session.fittedAt(3).forecast(2).mean.shape).toEqual([2])
    expect(etsForecaster(additive).fit({ x: passengers }).observed).toEqual({})
    const fitted = etsForecaster(additive).withObservables({ fit: 'all' }).fit({ x: passengers })
    const seen = toFlat(fitted.observed['solver/logLikelihood'].values)
    expect(seen.at(-1)).toBeCloseTo(fitted.params.logLikelihood, 8)
    expect(seen.at(-1)).toBeGreaterThan(seen[0] ?? 0)
  })

  it('comes back from its parameters', () => {
    const estimator = etsForecaster(additive)
    const fitted = estimator.fit({ x: passengers })
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.forecast(3).mean)).toEqual(toFlat(fitted.forecast(3).mean))
  })
})

describe('arimaForecaster', () => {
  const airline = { order: [0, 1, 1], seasonalOrder: [0, 1, 1], period: 12 } as const
  const spec = { order: [0, 1, 1], seasonal: { order: [0, 1, 1], period: 12 } } as const

  it('fits and forecasts as arimaFit and arimaForecast do', () => {
    const fitted = arimaForecaster(airline).fit({ x: passengers })
    const fit = arimaFit(passengers, spec)
    expect(fitted.params.fit.ma).toEqual(fit.ma)
    expect(fitted.params.fit.seasonalMa).toEqual(fit.seasonalMa)
    expect(fitted.params.fit.aic).toBe(fit.aic)
    const { mean, interval } = fitted.forecast(6)
    const reference = arimaForecast(fit, passengers, 6)
    expect(toFlat(mean)).toEqual(reference.mean)
    expect(toFlat(interval?.upper ?? mean)).toEqual(reference.intervals[0]?.upper)
  })

  it('comes back from its parameters', () => {
    const estimator = arimaForecaster(airline)
    const fitted = estimator.fit({ x: passengers })
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.forecast(3).mean)).toEqual(toFlat(fitted.forecast(3).mean))
  })

  it('refuses a seasonal order without a season', () => {
    expect(() => arimaForecaster({ seasonalOrder: [0, 1, 1] }).fit({ x: passengers })).toThrow('period above 1')
  })
})
