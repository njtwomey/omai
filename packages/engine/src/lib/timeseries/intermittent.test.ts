import { describe, expect, test } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

/** Demands at rate 0.3, of sizes 1 to 9: 1.5 a period on average. */
const draws = toFlat(uniform(key(13), [4000]))
const sizes = toFlat(uniform(key(14), [4000]))
const demand = draws.map((u, t) => (u < 0.3 ? 1 + Math.floor(9 * (sizes[t] ?? 0)) : 0))

describe('intermittent demand', () => {
  const series = [0, 0, 3, 0, 0, 0, 5]

  test('smooths sizes and intervals apart (by hand)', () => {
    // Demands of 3 after 3 periods and 5 after 4 more: sizes 3 then 4, intervals 3 then 3.5.
    const end = T.intermittentDemand(series, { alpha: 0.5 })
    expect(end).toMatchObject({ size: 4, interval: 3.5, demands: 2 })
    expect(end.forecast).toBeCloseTo(4 / 3.5, 12)
    expect(T.intermittentDemand(series, { method: 'sba', alpha: 0.5 }).forecast).toBeCloseTo((0.75 * 4) / 3.5, 12)
  })

  test('tsb smooths the probability every period, so it falls while nothing is asked for (by hand)', () => {
    const end = T.intermittentDemand(series, { method: 'tsb', alpha: 0.5 })
    // 0, 0, 0.5, 0.25, 0.125, 0.0625, 0.53125, times a size of 4.
    expect(end.probability).toBe(0.53125)
    expect(end.forecast).toBe(2.125)
    const quiet = T.intermittentDemand([...series, 0, 0], { method: 'tsb', alpha: 0.5 })
    expect(quiet.forecast).toBe(2.125 / 4)
    expect(T.intermittentDemand([...series, 0, 0], { alpha: 0.5 }).forecast).toBeCloseTo(4 / 3.5, 12)
  })

  test('comes near the true rate on average, the correction below the uncorrected', () => {
    // The mean forecast over the last three thousand periods.
    const rate = (method: T.IntermittentMethod): number => {
      const { fitted } = T.crostonForecaster({ method, alpha: 0.1 }).fit({ x: demand }).params
      return fitted.slice(1000).reduce((a, b) => a + b, 0) / 3000
    }
    // Against what those periods held: Croston overshoots it, the correction takes that out, TSB is unbiased.
    const actual = demand.slice(1000).reduce((a, b) => a + b, 0) / 3000
    expect(rate('croston') - actual).toBeGreaterThan(0.03)
    expect(Math.abs(rate('sba') - actual)).toBeLessThan(0.08)
    expect(Math.abs(rate('tsb') - actual)).toBeLessThan(0.05)
    expect(rate('sba')).toBeCloseTo(0.95 * rate('croston'), 12)
  })

  test('forecasts the same rate at every step, and keeps the forecasts it made on the way', () => {
    const fitted = T.crostonForecaster({ alpha: 0.5 }).fit({ x: series })
    expect(toFlat(fitted.forecast(3).mean)).toEqual([4 / 3.5, 4 / 3.5, 4 / 3.5])
    expect(fitted.forecast(3).interval).toBeUndefined()
    expect(fitted.params.fitted).toEqual([0, 0, 0, 1, 1, 1, 1])
    expect(
      toFlat(
        T.crostonForecaster()
          .fit({ x: [0, 0, 0] })
          .forecast(2).mean,
      ),
    ).toEqual([0, 0])
  })

  test('records the parts a period at a time and steps through them', () => {
    const watched = T.crostonForecaster({ alpha: 0.5 }).withObservables({ fit: 'all' }).fit({ x: series })
    expect(toFlat(watched.observed['intermittent/size'].values)).toEqual([0, 0, 3, 3, 3, 3, 4])
    expect(toFlat(watched.observed['intermittent/interval'].values)).toEqual([0, 0, 3, 3, 3, 3, 3.5])
    const session = T.crostonForecaster({ method: 'tsb', alpha: 0.5 }).session({ x: series })
    expect(session.advance({ steps: 3 }).state.probability).toBe(0.5)
    expect(session.advance().status).toBe('completed')
  })

  test('refuses what is not demand', () => {
    expect(() => T.intermittentDemand([1, -1])).toThrow(/negative/)
    expect(() => T.intermittentDemand([1, 2], { alpha: 0 })).toThrow(/weight/)
  })
})
