import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { learningCurveSurface, learningRateSurface, svmTuningSurface, tuningTable } from './objectives.ts'

const grid = (low: number, high: number, n: number): number[] =>
  Array.from({ length: n }, (_, i) => low + ((high - low) * i) / (n - 1))

describe('svmTuningSurface', () => {
  const s = svmTuningSurface()

  it('has its stated optimum, and nothing in the box is lower', () => {
    expect(s.mean(s.optimum)).toBeCloseTo(0.04, 12)
    expect(s.optimalValue).toBe(0.04)
    let lowest = Number.POSITIVE_INFINITY
    for (const u of grid(-2, 3, 101))
      for (const v of grid(-4, 2, 121)) lowest = Math.min(lowest, s.mean({ C: 10 ** u, gamma: 10 ** v }))
    expect(lowest).toBeGreaterThanOrEqual(0.04 - 1e-12)
  })

  it('has a diagonal valley: C and gamma trade off, the error away from it is that of guessing', () => {
    // along the valley (log gamma = -2 - 0.5 (log C - 1)) the error stays low over three decades of C
    for (const u of [-1, 0, 1, 2, 3]) {
      const v = -2 - 0.5 * (u - 1)
      expect(s.mean({ C: 10 ** u, gamma: 10 ** v })).toBeLessThan(0.1)
    }
    // two decades of gamma across it, the error is near the ceiling
    expect(s.mean({ C: 10, gamma: 10 ** 0 })).toBeGreaterThan(0.45)
    expect(s.mean({ C: 10, gamma: 10 ** -4 })).toBeGreaterThan(0.45)
  })

  it('adds the same cost to every configuration at a smaller budget', () => {
    const a = { C: 10, gamma: 0.01 }
    const b = { C: 0.1, gamma: 1 }
    const extra = (p: { C: number; gamma: number }): number => s.mean(p, 0.25) - s.mean(p, 1)
    expect(extra(a)).toBeCloseTo(0.06, 12)
    expect(extra(b)).toBeCloseTo(0.06, 12)
  })

  it('evaluates with noise of the stated size around the mean, and the same key gives the same value', () => {
    const p = { C: 1, gamma: 0.1 }
    const draws = Array.from({ length: 400 }, (_, i) => s.evaluate(p, key(i)))
    const m = draws.reduce((t, v) => t + v, 0) / draws.length
    const sd = Math.sqrt(draws.reduce((t, v) => t + (v - m) ** 2, 0) / (draws.length - 1))
    expect(m).toBeCloseTo(s.mean(p), 2)
    expect(sd).toBeGreaterThan(0.008)
    expect(sd).toBeLessThan(0.012)
    expect(s.evaluate(p, key(3))).toBe(s.evaluate(p, key(3)))
  })
})

describe('learningCurveSurface', () => {
  const s = learningCurveSurface()

  it('has the best capacity 4 ln(n / 30), clamped to the box', () => {
    expect(s.bestCapacity(30 * Math.E ** 2.5)).toBeCloseTo(10, 12)
    expect(s.bestCapacity(31)).toBe(1)
    expect(s.bestCapacity(1e9)).toBe(30)
  })

  it('has that capacity as the minimiser at each size, and the stated optimum', () => {
    for (const n of [100, 500, 2000, 20000]) {
      const caps = grid(1, 30, 2901)
      const errors = caps.map((c) => s.mean({ trainingSize: n, capacity: c }))
      const best = caps[errors.indexOf(Math.min(...errors))] as number
      expect(Math.abs(best - s.bestCapacity(n)), String(n)).toBeLessThan(0.02)
    }
    expect(s.mean(s.optimum)).toBe(s.optimalValue)
    expect(s.optimum['trainingSize']).toBe(20000)
    expect(s.optimalValue).toBeGreaterThan(s.irreducible)
  })

  it('makes learning curves of different capacities cross', () => {
    const at = (n: number, c: number): number => s.mean({ trainingSize: n, capacity: c })
    expect(at(100, 2)).toBeLessThan(at(100, 20))
    expect(at(20000, 20)).toBeLessThan(at(20000, 2))
  })
})

describe('tuningTable', () => {
  it('is a grid with log-spaced axes for log parameters, and the surface as its regression function', () => {
    const { data, truth } = generate(tuningTable, { knobs: { surface: 'svm', points: 5, noise: 0 }, key: key(1) })
    expect(data.x.shape).toEqual([25, 2])
    expect(data.featureNames).toEqual(['C', 'gamma'])
    const rows = toArray(data.x) as number[][]
    const cs = [...new Set(rows.map((r) => r[0]))]
    expect(cs).toHaveLength(5)
    expect((cs[1] as number) / (cs[0] as number)).toBeCloseTo((cs[2] as number) / (cs[1] as number), 10)
    const clean = toFlat(truth.regressionFunction?.(data.x) as never)
    expect(toFlat(data.y)).toEqual(clean)
  })

  it('records the optimum and noise, and a noisy table differs from the clean one by about the noise', () => {
    const { data, truth } = generate(tuningTable, {
      knobs: { surface: 'learningRate', points: 8, noise: 0.05 },
      key: key(2),
    })
    expect(truth.noiseScale).toBe(0.05)
    expect(((truth.extra ?? {})['optimum'] as Record<string, number>)['learningRate']).toBe(3e-3)
    const clean = toFlat(truth.regressionFunction?.(data.x) as never)
    const diff = toFlat(data.y).map((v, i) => v - (clean[i] as number))
    const sd = Math.sqrt(diff.reduce((t, v) => t + v * v, 0) / diff.length)
    expect(sd).toBeGreaterThan(0.025)
    expect(sd).toBeLessThan(0.1)
  })

  it('makes every surface, with the same seed giving the same table', () => {
    for (const surface of ['learningRate', 'svm', 'branin', 'learningCurve'] as const) {
      const a = generate(tuningTable, { knobs: { surface, points: 4 }, key: key(5) })
      const b = generate(tuningTable, { knobs: { surface, points: 4 }, key: key(5) })
      expect(a.data.x.shape, surface).toEqual([16, 2])
      expect(toFlat(a.data.y), surface).toEqual(toFlat(b.data.y))
    }
    expect(learningRateSurface().name).toBe('learningRateSurface')
  })
})
