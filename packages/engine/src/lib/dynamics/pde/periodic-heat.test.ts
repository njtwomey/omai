import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { arange, mul, sub, toArray, toFlat, zeros } from '../../tensor/index.ts'
import {
  applyModeMultiplier,
  evaluateSeries,
  fitPhysicsInformedMultiplier,
  fourierSeries,
  heatSeriesSolution,
} from './periodic-heat.ts'

const batch = (seed: number, n: number, modes: number) =>
  fourierSeries(normal(key(seed), [n]), normal(key(seed + 1), [n, modes]), normal(key(seed + 2), [n, modes]))

describe('fourierSeries and evaluateSeries', () => {
  it('evaluates a series on a grid and at points by the same sum of terms', () => {
    const f = batch(1, 3, 4)
    const grid = evaluateSeries(f, 12)
    expect(grid.shape).toEqual([3, 12])
    const points = mul(arange(0, 12), 1 / 12)
    const direct = evaluateSeries(f, points)
    toFlat(grid).forEach((v, i) => {
      expect(v).toBeCloseTo(toFlat(direct)[i] ?? Number.NaN, 12)
    })
    // By hand: 1 + 2 cos(2 pi x) at x = 0, 1/4, 1/2, 3/4.
    expect(toFlat(evaluateSeries(fourierSeries(1, [2], [0]), 4))).toEqual(
      [3, 1, -1, 1].map((v) => expect.closeTo(v, 12)),
    )
  })

  it('takes one function as a vector of coefficients and a matrix of points', () => {
    const one = fourierSeries(0.5, [1, 0], [0, 2])
    expect(evaluateSeries(one, 8).shape).toEqual([8])
    const points = evaluateSeries(one, [
      [0, 0.25],
      [0.5, 0.75],
    ])
    expect(points.shape).toEqual([2, 2])
    // 0.5 + cos(2 pi x) + 2 sin(4 pi x): at 0.25 it is 0.5 + 0 + 0.
    expect(toArray(points)).toEqual([
      [expect.closeTo(1.5, 12), expect.closeTo(0.5, 12)],
      [expect.closeTo(-0.5, 12), expect.closeTo(0.5, 12)],
    ])
  })

  it('refuses coefficients that do not fit together and a grid too coarse for the modes', () => {
    expect(() => fourierSeries(0, [1, 2], [1])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => fourierSeries([0, 1], [1, 2], [1, 2])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => evaluateSeries(fourierSeries(0, [1, 2], [1, 2]), 4)).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
  })
})

describe('heatSeriesSolution', () => {
  it('satisfies the equation: its time derivative is D times the second derivative in space', () => {
    const f = batch(3, 2, 5)
    const [D, t, h] = [0.02, 0.4, 1e-5]
    const up = evaluateSeries(heatSeriesSolution(f, D, t + h), 16)
    const down = evaluateSeries(heatSeriesSolution(f, D, t - h), 16)
    const solution = heatSeriesSolution(f, D, t)
    const curvature = mul(arange(1, 6), 2 * Math.PI)
    const second = fourierSeries(
      zeros([2]),
      mul(mul(solution.cos, curvature), mul(curvature, -1)),
      mul(mul(solution.sin, curvature), mul(curvature, -1)),
    )
    const lhs = toFlat(mul(sub(up, down), 1 / (2 * h)))
    const rhs = toFlat(mul(evaluateSeries(second, 16), D))
    lhs.forEach((v, i) => {
      expect(v).toBeCloseTo(rhs[i] ?? Number.NaN, 6)
    })
  })

  it('is a semigroup, keeps the mean and is the identity at time zero', () => {
    const f = batch(4, 3, 4)
    const twice = heatSeriesSolution(heatSeriesSolution(f, 0.03, 0.2), 0.03, 0.5)
    const once = heatSeriesSolution(f, 0.03, 0.7)
    toFlat(twice.cos).forEach((v, i) => {
      expect(v).toBeCloseTo(toFlat(once.cos)[i] ?? Number.NaN, 14)
    })
    expect(toFlat(once.mean)).toEqual(toFlat(f.mean))
    expect(toFlat(heatSeriesSolution(f, 0.03, 0).sin)).toEqual(toFlat(f.sin))
    expect(() => heatSeriesSolution(f, -1, 1)).toThrow(expect.objectContaining({ code: 'value' }))
  })
})

describe('fitPhysicsInformedMultiplier', () => {
  const modes = 4
  const [D, T] = [0.02, 0.5]
  const exact = (k: number): number => Math.exp(-D * (2 * Math.PI * k) ** 2 * T)
  const inputs = batch(5, 12, modes)
  const outputs = heatSeriesSolution(inputs, D, T)

  it('from the equation alone is the backward-Euler solution, which tends to the exact decay as the levels grow', () => {
    const virtual = batch(6, 5, modes)
    const errors = [4, 32, 256].map((levels) => {
      const fit = fitPhysicsInformedMultiplier({ virtual, diffusivity: D, time: T, levels, weight: 1 })
      return Math.max(...toFlat(fit.final).map((m, k) => Math.abs(m - exact(k + 1))))
    })
    expect(errors[1]).toBeLessThan((errors[0] ?? 0) / 4)
    expect(errors[2]).toBeLessThan((errors[1] ?? 0) / 4)
    expect(errors[2]).toBeLessThan(2e-3)
    // Backward Euler by hand for one level: 1 / (1 + D (2 pi k)^2 T).
    const one = fitPhysicsInformedMultiplier({ virtual, diffusivity: D, time: T, levels: 1, weight: 1 })
    toFlat(one.final).forEach((m, k) => {
      expect(m).toBeCloseTo(1 / (1 + D * (2 * Math.PI * (k + 1)) ** 2 * T), 8)
    })
  })

  it('from solved pairs alone is their least squares ratio, and exact for noiseless pairs', () => {
    const fit = fitPhysicsInformedMultiplier({
      train: { input: inputs, output: outputs },
      diffusivity: D,
      time: T,
      levels: 5,
      weight: 0,
    })
    toFlat(fit.final).forEach((m, k) => {
      expect(m).toBeCloseTo(exact(k + 1), 8)
    })
    expect(fit.multipliers.shape).toEqual([5, modes])
    expect(toFlat(fit.multipliers).slice(-modes)).toEqual(toFlat(fit.final))
  })

  it('combines them: pairs that are wrong pull the multiplier away from the equation by an amount that falls as its weight rises', () => {
    const wrong = applyModeMultiplier(zeros([modes]), outputs)
    const virtual = batch(7, 6, modes)
    const gaps = [0, 10, 1000].map((weight) => {
      const fit = fitPhysicsInformedMultiplier({
        train: { input: inputs, output: wrong },
        virtual,
        diffusivity: D,
        time: T,
        levels: 64,
        weight,
      })
      return Math.abs((toFlat(fit.final)[0] ?? 0) - exact(1))
    })
    expect(gaps[0]).toBeGreaterThan(gaps[1] ?? 0)
    expect(gaps[1]).toBeGreaterThan(gaps[2] ?? 0)
  })

  it('refuses nothing to fit, bad levels, time, diffusivity, weight and series with different numbers of modes', () => {
    const virtual = batch(8, 2, modes)
    const base = { virtual, diffusivity: D, time: T, levels: 3, weight: 1 }
    expect(() => fitPhysicsInformedMultiplier({ diffusivity: D, time: T, levels: 3, weight: 1 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() => fitPhysicsInformedMultiplier({ ...base, levels: 0 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() => fitPhysicsInformedMultiplier({ ...base, time: 0 })).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => fitPhysicsInformedMultiplier({ ...base, weight: -1 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() =>
      fitPhysicsInformedMultiplier({ ...base, virtual: batch(9, 2, 3), train: { input: inputs, output: outputs } }),
    ).toThrow(expect.objectContaining({ code: 'shape' }))
  })
})

describe('applyModeMultiplier', () => {
  it('scales each mode and keeps the mean, and needs one multiplier a mode', () => {
    const f = fourierSeries(2, [1, 2, 3], [4, 5, 6])
    const g = applyModeMultiplier([1, 0.5, 0], f)
    expect(toFlat(g.cos)).toEqual([1, 1, 0])
    expect(toFlat(g.sin)).toEqual([4, 2.5, 0])
    expect(toFlat(g.mean)).toEqual([2])
    expect(() => applyModeMultiplier([1, 2], f)).toThrow(expect.objectContaining({ code: 'shape' }))
  })
})
