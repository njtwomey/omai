import { describe, expect, test } from 'vitest'
import { airPassengers } from '../datasets/index.ts'
import { key, normal } from '../random/index.ts'
import { add, cumsum, toFlat } from '../tensor/index.ts'
import { recorder, runTree } from '../trace/index.ts'
import * as T from './index.ts'

const passengers = toFlat(airPassengers().values)
const draws = normal(key(5), [120])
const noise = toFlat(draws)
/** A random walk with a drift of 0.5. */
const walk = toFlat(cumsum(add(draws, 0.5)))

describe('autoArima', () => {
  test("chooses what R's auto.arima chooses on AirPassengers, with its corrected AIC", () => {
    const raw = T.autoArima(passengers, { period: 12 })
    const chosen = raw.models.reduce((a, b) => (b.criterion < a.criterion ? b : a))
    expect(chosen.label).toBe('ARIMA(2,1,1)(0,1,0)[12]')
    expect(chosen.criterion).toBeCloseTo(1018.17, 0)
    const logged = T.autoArima(passengers.map(Math.log), { period: 12 })
    const best = logged.models.reduce((a, b) => (b.criterion < a.criterion ? b : a))
    expect(best.label).toBe('ARIMA(0,1,1)(0,1,1)[12]')
    expect(best.criterion).toBeCloseTo(-483.21, 0)
  })

  test('compares by AIC on a series of three values, so the mean is kept (as R does)', () => {
    const f = T.autoArimaForecaster().fit({ x: [10, 10.3, 10.6] })
    expect(f.params.chosen).toBe('ARIMA(0,0,0) with mean')
    expect(toFlat(f.forecast(2).mean)[0]).toBeCloseTo(10.3, 6)
  })

  test('differences a random walk once and keeps the drift', () => {
    const found = T.autoArima(walk)
    expect(found.differences.d).toBe(1)
    expect(found.spec.order[1]).toBe(1)
    expect(found.spec.trend).toBe('t')
    expect(found.models.map((m) => m.label)).toContain('ARIMA(0,1,0) with drift')
  })

  test('finds nothing to add to white noise', () => {
    const found = T.autoArima(
      noise.map((e) => 3 + e),
      { criterion: 'bic' },
    )
    expect(found.spec.order).toEqual([0, 0, 0])
    expect(found.spec.trend).toBe('c')
  })

  test('a grid is never worse than the stepwise search', () => {
    const options = { maxP: 2, maxQ: 2 }
    const least = (models: readonly { criterion: number }[]) => Math.min(...models.map((m) => m.criterion))
    const grid = T.autoArima(walk, { ...options, search: 'grid' })
    expect(grid.models).toHaveLength(18)
    expect(least(grid.models)).toBeLessThanOrEqual(least(T.autoArima(walk, options).models) + 1e-9)
  })

  test('writes a child run for each candidate fitted', () => {
    const tape = recorder()
    const found = T.autoArima(walk, { maxP: 1, maxQ: 1, tracer: tape })
    const [root] = runTree(tape.run())
    expect(root?.children.length).toBe(found.models.length)
  })

  test('says so when no model can be fitted', () => {
    expect(() => T.autoArima([1, 2])).toThrow(/no model could be fitted/)
  })
})

describe('autoEts', () => {
  test('gives a seasonal positive series a multiplicative season, among fifteen structures', () => {
    const found = T.autoEts(passengers, { period: 12 })
    expect(found.models).toHaveLength(15)
    expect(found.spec.seasonal).toBe('mul')
    expect(found.spec.error).toBe('mul')
  })

  test('keeps to additive parts on a series that is not positive', () => {
    const found = T.autoEts(noise)
    expect(found.models.map((m) => m.label)).toEqual(['ETS(A,N,N)', 'ETS(A,A,N)', 'ETS(A,Ad,N)'])
    expect(found.spec.trend).toBe('none')
  })
})

describe('the automatic forecasters', () => {
  test('forecast with the model chosen and keep the record of the search', () => {
    const fitted = T.autoArimaForecaster({ maxP: 2, maxQ: 2 }).fit({ x: walk })
    expect(fitted.params.chosen).toMatch(/^ARIMA\(\d,1,\d\)/)
    expect(fitted.params.models.length).toBeGreaterThan(3)
    expect(toFlat(fitted.forecast(4).mean).every(Number.isFinite)).toBe(true)
    const smooth = T.autoEtsForecaster({ period: 12 }).fit({ x: passengers })
    expect(smooth.params.chosen).toBe('ETS(M,A,M)')
    expect(toFlat(smooth.forecast(12, { key: key(1) }).mean)).toHaveLength(12)
  })

  test('record a candidate a step, and step through the search', () => {
    const watched = T.autoEtsForecaster().withObservables({ fit: 'all' }).fit({ x: walk })
    const labels = watched.observed['search/model'].values
    expect(labels).toEqual(watched.params.models.map((m) => m.label))
    expect(toFlat(watched.observed['search/criterion'].values)).toEqual(watched.params.models.map((m) => m.criterion))
    expect(watched.observed['search/best'].values.at(-1)).toBe(watched.params.chosen)
    const session = T.autoArimaForecaster({ maxP: 1, maxQ: 1 }).session({ x: walk })
    expect(session.advance({ steps: 2 }).state.tried).toHaveLength(2)
    expect(session.advance().status).toBe('converged')
  })

  test('end with the status of the search, and keep the verdict of the structure chosen in its params', () => {
    const fitted = T.autoEtsForecaster().fit({ x: walk })
    const root = fitted.run.events.find((e) => e.type === 'run' && e.parent === undefined)
    const end = fitted.run.events.find((e) => e.type === 'end' && e.runId === root?.runId)
    expect(end).toMatchObject({ status: 'completed', reason: 'every candidate is fitted' })
    expect('converged' in fitted.params).toBe(false)
    expect(typeof fitted.params.chosenConverged).toBe('boolean')
  })
})
