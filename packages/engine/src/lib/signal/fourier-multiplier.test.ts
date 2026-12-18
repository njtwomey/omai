import { describe, expect, it } from 'vitest'
import { evaluateSeries, fourierSeries, heatSeriesSolution } from '../dynamics/pde/index.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { applyFourierMultiplier, fitFourierMultiplier } from './fourier-multiplier.ts'

describe('fitFourierMultiplier and applyFourierMultiplier', () => {
  it('recovers the heat semigroup from solved pairs and applies it on a finer grid than it was fitted on', () => {
    const [D, T, modes] = [0.01, 0.7, 5]
    const f = fourierSeries(normal(key(1), [10]), normal(key(2), [10, modes]), normal(key(3), [10, modes]))
    const g = heatSeriesSolution(f, D, T)
    const coarse = 16
    const m = fitFourierMultiplier(evaluateSeries(f, coarse), evaluateSeries(g, coarse))
    // The multiplier of frequency k is exp(-D (2 pi k)^2 T) for the modes the inputs hold and does not matter above them.
    toFlat(m.re)
      .slice(0, modes + 1)
      .forEach((v, k) => {
        expect(v).toBeCloseTo(Math.exp(-D * (2 * Math.PI * k) ** 2 * T), 9)
      })
    toFlat(m.im).forEach((v) => {
      expect(Math.abs(v)).toBeLessThan(1e-9)
    })
    // The same map on a grid three times as fine gives the exact solution there.
    const fine = 48
    const predicted = applyFourierMultiplier(m, evaluateSeries(f, fine))
    const truth = evaluateSeries(g, fine)
    toFlat(predicted).forEach((v, i) => {
      expect(v).toBeCloseTo(toFlat(truth)[i] ?? Number.NaN, 8)
    })
    expect(predicted.shape).toEqual([10, fine])
  })

  it('recovers a shift of the grid exactly and is linear in the input', () => {
    const x = normal(key(4), [3, 8]) as Tensor
    const rows = toArray(x) as number[][]
    const shifted = rows.map((r) => r.map((_, j) => r[(j + 7) % 8] ?? 0))
    const m = fitFourierMultiplier(x, shifted)
    const out = toArray(applyFourierMultiplier(m, x)) as number[][]
    out.forEach((row, i) => {
      row.forEach((v, j) => {
        expect(v).toBeCloseTo(shifted[i]?.[j] ?? Number.NaN, 8)
      })
    })
    const sum = applyFourierMultiplier(m, [
      toFlat(x)
        .slice(0, 8)
        .map((v, j) => v + (toFlat(x)[8 + j] ?? 0)),
    ])
    const parts = [0, 1].map((r) => toFlat(applyFourierMultiplier(m, [toFlat(x).slice(8 * r, 8 * r + 8)])))
    toFlat(sum).forEach((v, j) => {
      expect(v).toBeCloseTo((parts[0]?.[j] ?? 0) + (parts[1]?.[j] ?? 0), 10)
    })
  })

  it('shrinks the multipliers with the ridge, and zeroes a frequency no input excites', () => {
    const a = [[1, 1, 1, 1]]
    const b = [[2, 2, 2, 2]]
    expect(toFlat(fitFourierMultiplier(a, b).re)[0]).toBeCloseTo(2, 10)
    // The constant has energy 16 and cross product 32 at frequency 0: 32 / (16 + ridge).
    expect(toFlat(fitFourierMultiplier(a, b, { ridge: 16 }).re)[0]).toBeCloseTo(1, 10)
    expect(toFlat(fitFourierMultiplier(a, b, { ridge: 48 }).re)[0]).toBeCloseTo(0.5, 10)
    expect(toFlat(fitFourierMultiplier(a, b).re)[1]).toBeCloseTo(0, 10)
  })

  it('refuses inputs that are not matrices of the same shape and a negative ridge', () => {
    expect(() => fitFourierMultiplier([1, 2, 3], [1, 2, 3])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => fitFourierMultiplier([[1, 2, 3, 4]], [[1, 2, 3]])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => fitFourierMultiplier([[1, 2, 3, 4]], [[1, 2, 3, 4]], { ridge: -1 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() => applyFourierMultiplier({ re: tensor([1, 2]), im: tensor([1]) }, [[1, 2, 3, 4]])).toThrow(
      expect.objectContaining({ code: 'shape' }),
    )
  })
})
