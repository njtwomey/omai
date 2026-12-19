import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { recorder, runAlgorithm, runTree } from '../trace/index.ts'
import * as T from './index.ts'

// A line that rises by 0.2 a step and falls by 0.15 from step 100, a season of 12 and a fair that adds 6.
const noise = toFlat(normal(key(1), [200]))
const fair = [30, 90, 150, 210]
const truth = Array.from({ length: 212 }, (_, t) => ({
  trend: 20 + 0.2 * t - 0.35 * Math.max(0, t - 100),
  season: 4 * Math.sin((2 * Math.PI * t) / 12) + 1.5 * Math.cos((4 * Math.PI * t) / 12),
  holiday: fair.includes(t) ? 6 : 0,
}))
const x = truth.slice(0, 200).map((p, t) => p.trend + p.season + p.holiday + 0.5 * (noise[t] as number))
const spec = { changepoints: 15, seasonalities: [{ period: 12, order: 3 }], holidays: { fair } }

describe('the trend, season and holiday model', () => {
  const fitted = T.decomposableForecaster(spec).fit({ x })

  it('recovers the parts the series was made of', () => {
    const p = fitted.params
    expect(p.converged).toBe(true)
    expect(p.sigma).toBeGreaterThan(0.4)
    expect(p.sigma).toBeLessThan(0.6)
    expect(p.holidayEffects['fair']?.[0]).toBeCloseTo(6, 0)
    // Most changes are exactly zero, and those left add to the fall at step 100.
    expect(p.slopeChanges.filter((d) => d === 0).length).toBeGreaterThan(8)
    expect(p.slopeChanges.reduce((a, d) => a + d, 0)).toBeCloseTo(-0.35, 1)
    const parts = fitted.components(12)
    const season = toFlat(parts.seasonal[0] as never)
    const trend = toFlat(parts.trend)
    truth.forEach((at, t) => {
      expect(Math.abs((season[t] as number) - at.season)).toBeLessThan(0.6)
      expect(Math.abs((trend[t] as number) - at.trend)).toBeLessThan(1.5)
    })
  })

  it('forecasts the steps ahead, holidays included, with an interval that widens', () => {
    const { mean, interval } = fitted.forecast(12)
    const found = toFlat(mean)
    truth.slice(200).forEach((at, h) => {
      expect(Math.abs((found[h] as number) - (at.trend + at.season + at.holiday))).toBeLessThan(2)
    })
    const half = toFlat(interval?.upper as never).map((u, h) => u - (found[h] as number))
    for (let h = 1; h < 12; h++) expect(half[h]).toBeGreaterThanOrEqual(half[h - 1] as number)
    expect(half[11]).toBeGreaterThan((half[0] as number) * 1.05)
  })

  it('reaches the same optimum by a smooth solver as by the alternating lasso', () => {
    const run = (kind: string) =>
      runAlgorithm(T.decomposableAlgorithm(x, { ...spec, solver: { kind } }), { maxSteps: 2000 }).state.objective
    expect(run('bfgs')).toBeCloseTo(run('lasso'), 3)
  })

  it('runs each inner lasso as a child run of its step, and checks that it converged', () => {
    // P3-D5: the inner coordinate descent ran out of sight, and a lasso cut short at its budget went unnoticed.
    const rec = recorder()
    const run = runAlgorithm(T.decomposableAlgorithm(x, spec), { maxSteps: 2000, tracer: rec })
    const [root] = runTree(rec.run())
    const children = root?.children ?? []
    expect(children.length).toBe(run.steps)
    expect(children.every((c) => c.end?.status === 'converged')).toBe(true)
    expect(run.status).toBe('converged')
    expect((run.state.solver as { inner?: unknown }).inner).toBeUndefined()
  })

  it('keeps a straight line straight when the prior of a change is narrow', () => {
    const line = Array.from({ length: 60 }, (_, t) => 5 + 0.5 * t + 0.3 * (noise[t] as number))
    const p = T.decomposableForecaster({ changepointScale: 0.001 }).fit({ x: line }).params
    expect(p.slope).toBeCloseTo(0.5, 2)
    expect(p.slopeChanges.every((d) => d === 0)).toBe(true)
  })

  it('records the trend and the changes of slope at every step', () => {
    const observed = T.decomposableForecaster(spec).withObservables({ fit: 'all' }).fit({ x }).observed
    const objective = toFlat(observed['solver/objective'].values)
    expect(objective.length).toBeGreaterThan(2)
    expect(objective.at(-1)).toBeLessThan(objective[0] as number)
    const last = (path: 'decomposable/trend' | 'decomposable/slopeChanges' | 'decomposable/seasonal') =>
      observed[path].values.at(-1)?.shape
    expect(observed['decomposable/trend'].values.length).toBe(objective.length)
    expect(last('decomposable/trend')).toEqual([200])
    expect(last('decomposable/slopeChanges')).toEqual([15])
    expect(last('decomposable/seasonal')).toEqual([1, 200])
  })

  it('refuses parts that make no model', () => {
    expect(() => T.decomposableForecaster({ seasonalities: [{ period: 4, order: 3 }] }).fit({ x })).toThrow(/half/)
    expect(() => T.decomposableForecaster({ changepointScale: 0 }).fit({ x })).toThrow(/positive/)
    expect(() => T.decomposableForecaster().fit({ x: [1, 2] })).toThrow(/at least 3/)
  })
})
