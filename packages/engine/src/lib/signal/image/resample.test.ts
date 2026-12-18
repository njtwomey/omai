import { describe, expect, it } from 'vitest'
import { generate } from '../../data/index.ts'
import { zonePlate } from '../../datasets/index.ts'
import { key, uniform } from '../../random/index.ts'
import { full, reshape, sliceAxis, type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { type ResampleMethod, resample, resampleFilters, resampleWeights } from './resample.ts'

const METHODS: readonly ResampleMethod[] = ['nearest', 'area', ...(Object.keys(resampleFilters) as ResampleMethod[])]
const flat = (x: Tensor): number[] => Array.from(toFlat(x) as ArrayLike<number>)

describe('resample', () => {
  it.each(METHODS)('keeps a flat picture flat and the same size unchanged with %s', (method) => {
    for (const value of flat(resample(full([9, 13], 0.7), [4, 20], { method }))) expect(value).toBeCloseTo(0.7, 12)
    const image = uniform(key(1), [7, 9])
    const same = flat(resample(image, [7, 9], { method }))
    for (const [i, value] of flat(image).entries()) expect(same[i]).toBeCloseTo(value, 12)
  })

  it('takes block means by area when the factor is whole', () => {
    const image = [
      [1, 2, 3, 4],
      [5, 6, 7, 8],
    ]
    expect(toArray(resample(image, [1, 2], { method: 'area' }))).toEqual([[3.5, 5.5]])
  })

  it('gives weights that sum to one, some negative for the kernels that sharpen', () => {
    for (const method of METHODS) {
      const weights = toArray(resampleWeights(11, 4, { method })) as number[][]
      for (const row of weights) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
      const negative = weights.flat().some((v) => v < -1e-12)
      expect(negative).toBe(method === 'bicubic' || method === 'lanczos')
    }
  })

  it('removes the rings a smaller zone plate cannot hold, where nearest aliases them', () => {
    const size = 128
    const plate = generate(zonePlate, { knobs: { size } })
    const image = reshape(sliceAxis(plate.data.images, 0, 0, 1), [size, size])
    const frequency = plate.truth.latents?.['frequency'] as Tensor
    const small = 32
    // Rings above the small picture's limit of half a cycle per new pixel, with a margin for the filter's roll-off.
    const limit = (0.5 * small) / size
    const rate = flat(
      resample(reshape(sliceAxis(frequency, 0, 0, 1), [size, size]), [small, small], { method: 'area' }),
    )
    const spread = (method: ResampleMethod): number => {
      const out = flat(resample(image, [small, small], { method })).filter((_, i) => (rate[i] as number) > 2 * limit)
      const mean = out.reduce((a, b) => a + b, 0) / out.length
      return Math.sqrt(out.reduce((a, b) => a + (b - mean) ** 2, 0) / out.length)
    }
    expect(spread('nearest')).toBeGreaterThan(0.25)
    expect(spread('area')).toBeLessThan(0.1)
    expect(spread('lanczos')).toBeLessThan(0.05)
    expect(spread('bicubic')).toBeLessThan(0.08)
  })

  it('rejects a bad picture, size, box or method', () => {
    expect(() => resample([1, 2], [1, 1])).toThrow(/images are/)
    expect(() => resample([[1]], [0, 1])).toThrow(/positive whole numbers/)
    expect(() => resample([[1, 2]], [1, 1], { box: [0, 0, 3, 1] })).toThrow(/part of the image/)
    expect(() => resample([[1]], [1, 1], { method: 'sharp' as ResampleMethod })).toThrow(/no method/)
    expect(() => resampleWeights(0, 2)).toThrow(/positive whole numbers/)
    expect(() => resampleWeights(4, 2, { range: [2, 2] })).toThrow(/part of the axis/)
  })
})
