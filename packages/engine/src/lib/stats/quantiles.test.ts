import { describe, expect, it } from 'vitest'
import { quantileOf, quantilesOf } from '../base/index.ts'
import { toFlat } from '../tensor/index.ts'
import { iqr, median, quantile } from './quantiles.ts'

// The values below were read from the code before the median and the quantiles went onto selection (a full sort of a copy of
// the sample): the order statistics a level reads are the same numbers, signed zeros and infinities included.
const sets: Record<string, number[]> = {
  odd: [2, -4, 0, -4, -1.5, -0, 6.5, 1, -2],
  even: [-0.02, -1.8800000000000001, 1.82, 2.0100000000000002, 4.13, 1.06, -1.06, -4.39, -6.08, 0.14, -1.75, 0.76],
  zeros: [0, -0, 3, 0, -0, 1, -1, 0, 2, -0],
  negz: [-0, -0, -0, 1, 2],
  infs: [-Infinity, 1, 2, Infinity, 5, 5, Infinity],
  large: [
    -0.8999999999999999, 1.5, 0.8999999999999999, 2.1, -1.7999999999999998, -1.5, -1.2, 0.6, 1.5, -0.3,
    -0.8999999999999999, 0.3, 2.4, 2.4, -0.8999999999999999, 0.3, 0.8999999999999999, -0.8999999999999999, 0.6,
    -1.7999999999999998, -0.3, 0.3, -0.6, -0.8999999999999999, 1.7999999999999998, -1.2, -1.2, 2.4, 1.5, 0.6,
    -0.8999999999999999, -0.6, 1.2, 0, -2.1, 0.3, -1.2, -0.3, 1.2, -1.2, 0.3, -0.6, 0.6, 0.6, -0.3, -0.3,
    0.8999999999999999, 0.6, -0.8999999999999999, 0.3, 0.6, -0.8999999999999999, -0.6, -0.8999999999999999,
    0.8999999999999999, -0.3, 1.5, 0.6, -0.8999999999999999, -0.6,
  ],
}
const levels = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
const methods = [
  'inverted_cdf',
  'averaged_inverted_cdf',
  'closest_observation',
  'interpolated_inverted_cdf',
  'hazen',
  'weibull',
  'linear',
  'median_unbiased',
  'normal_unbiased',
] as const

const expected: Record<string, number | number[]> = {
  odd_inverted_cdf: [-4, -4, -2, -0, 1, 6.5, 6.5],
  odd_averaged_inverted_cdf: [-4, -4, -2, -0, 1, 6.5, 6.5],
  odd_closest_observation: [-4, -4, -4, -1.5, 1, 6.5, 6.5],
  odd_interpolated_inverted_cdf: [-4, -4, -3.5, -0.75, 0.75, 4.474999999999995, 6.5],
  odd_hazen: [-4, -4, -2.5, 0, 1.25, 6.5, 6.5],
  odd_weibull: [-4, -4, -3, 0, 1.5, 6.5, 6.5],
  odd_linear: [-4, -4, -2, 0, 1, 4.699999999999998, 6.5],
  odd_median_unbiased: [-4, -4, -2.666666666666667, 0, 1.333333333333333, 6.5, 6.5],
  odd_normal_unbiased: [-4, -4, -2.625, 0, 1.3125, 6.5, 6.5],
  odd_median: 0,
  odd_iqr: 3,
  odd_of: [-4, -4, -2, -0, 1, 4.699999999999998, 6.5],
  odd_ofs: [-4, -0, 4.699999999999998],
  even_inverted_cdf: [-6.08, -6.08, -1.8800000000000001, -0.02, 1.06, 4.13, 4.13],
  even_averaged_inverted_cdf: [-6.08, -6.08, -1.815, 0.06000000000000001, 1.44, 4.13, 4.13],
  even_closest_observation: [-6.08, -6.08, -1.8800000000000001, -0.02, 1.06, 2.0100000000000002, 4.13],
  even_interpolated_inverted_cdf: [-6.08, -6.08, -1.8800000000000001, -0.02, 1.06, 2.857999999999997, 4.13],
  even_hazen: [-6.08, -5.911, -1.815, 0.06000000000000001, 1.44, 3.917999999999997, 4.13],
  even_weibull: [-6.08, -6.08, -1.8475000000000001, 0.06000000000000001, 1.6300000000000001, 4.13, 4.13],
  even_linear: [-6.08, -5.1505, -1.7825, 0.06000000000000001, 1.25, 2.9639999999999986, 4.13],
  even_median_unbiased: [-6.08, -6.08, -1.8258333333333334, 0.06000000000000001, 1.5033333333333339, 4.13, 4.13],
  even_normal_unbiased: [-6.08, -6.08, -1.823125, 0.06000000000000001, 1.4875, 4.13, 4.13],
  even_median: 0.06000000000000001,
  even_iqr: 3.0324999999999998,
  even_of: [-6.08, -5.1505, -1.7825, 0.06, 1.25, 2.9639999999999986, 4.13],
  even_ofs: [-5.1505, 0.06, 2.9639999999999986],
  zeros_inverted_cdf: [-1, -1, -0, 0, 1, 3, 3],
  zeros_averaged_inverted_cdf: [-1, -1, -0, 0, 1, 3, 3],
  zeros_closest_observation: [-1, -1, -0, 0, 1, 3, 3],
  zeros_interpolated_inverted_cdf: [-1, -1, -0, 0, 0.5, 2.5, 3],
  zeros_hazen: [-1, -1, 0, 0, 1, 3, 3],
  zeros_weibull: [-1, -1, -0, 0, 1.25, 3, 3],
  zeros_linear: [-1, -0.55, 0, 0, 0.75, 2.5500000000000007, 3],
  zeros_median_unbiased: [-1, -1, -0, 0, 1.083333333333334, 3, 3],
  zeros_normal_unbiased: [-1, -1, -0, 0, 1.0625, 3, 3],
  zeros_median: 0,
  zeros_iqr: 0.75,
  zeros_of: [-1, -0.55, -0, 0, 0.75, 2.549999999999999, 3],
  zeros_ofs: [-0.55, 0, 2.549999999999999],
  negz_inverted_cdf: [-0, -0, -0, -0, 1, 2, 2],
  negz_averaged_inverted_cdf: [-0, -0, -0, -0, 1, 2, 2],
  negz_closest_observation: [-0, -0, -0, -0, 1, 2, 2],
  negz_interpolated_inverted_cdf: [-0, -0, 0, -0, 0.75, 1.75, 2],
  negz_hazen: [-0, -0, -0, 0, 1.25, 2, 2],
  negz_weibull: [-0, -0, -0, 0, 1.5, 2, 2],
  negz_linear: [0, 0, 0, 0, 1, 1.7999999999999998, 2],
  negz_median_unbiased: [-0, -0, -0, 0, 1.333333333333333, 2, 2],
  negz_normal_unbiased: [-0, -0, -0, 0, 1.3125, 2, 2],
  negz_median: 0,
  negz_iqr: 1,
  negz_of: [-0, -0, -0, -0, 1, 1.7999999999999998, 2],
  negz_ofs: [-0, -0, 1.7999999999999998],
  infs_inverted_cdf: [-Infinity, -Infinity, 1, 5, Infinity, Infinity, Infinity],
  infs_averaged_inverted_cdf: [-Infinity, -Infinity, Number.NaN, 5, Number.NaN, Number.NaN, Infinity],
  infs_closest_observation: [-Infinity, -Infinity, 1, 5, 5, Infinity, Infinity],
  infs_interpolated_inverted_cdf: [-Infinity, -Infinity, -Infinity, 3.5, Infinity, Number.NaN, Infinity],
  infs_hazen: [-Infinity, -Infinity, 1.25, 5, Number.NaN, Infinity, Infinity],
  infs_weibull: [-Infinity, -Infinity, 1, 5, Number.NaN, Infinity, Infinity],
  infs_linear: [Number.NaN, Number.NaN, 1.5, 5, Number.NaN, Number.NaN, Infinity],
  infs_median_unbiased: [-Infinity, -Infinity, 1.1666666666666665, 5, Number.NaN, Infinity, Infinity],
  infs_normal_unbiased: [-Infinity, -Infinity, 1.1875, 5, Number.NaN, Infinity, Infinity],
  infs_median: 5,
  infs_iqr: Number.NaN,
  infs_of: [-Infinity, -Infinity, 1.5, 5, Infinity, Infinity, Infinity],
  infs_ofs: [-Infinity, 5, Infinity],
  large_inverted_cdf: [-2.1, -1.7999999999999998, -0.8999999999999999, -0.3, 0.6, 2.1, 2.4],
  large_averaged_inverted_cdf: [-2.1, -1.65, -0.8999999999999999, -0.15, 0.75, 2.25, 2.4],
  large_closest_observation: [-2.1, -1.7999999999999998, -0.8999999999999999, -0.3, 0.6, 2.1, 2.4],
  large_interpolated_inverted_cdf: [-2.1, -1.7999999999999998, -0.8999999999999999, -0.3, 0.6, 2.1, 2.4],
  large_hazen: [-2.1, -1.65, -0.8999999999999999, -0.15, 0.75, 2.25, 2.4],
  large_weibull: [-2.1, -1.785, -0.8999999999999999, -0.15, 0.825, 2.3850000000000007, 2.4],
  large_linear: [-2.1, -1.515, -0.8999999999999999, -0.15, 0.6749999999999999, 2.1149999999999993, 2.4],
  large_median_unbiased: [
    -2.1, -1.6949999999999998, -0.8999999999999999, -0.15, 0.7750000000000007, 2.2949999999999995, 2.4,
  ],
  large_normal_unbiased: [
    -2.1, -1.6837499999999999, -0.8999999999999999, -0.15, 0.7687499999999999, 2.283749999999999, 2.4,
  ],
  large_median: -0.15,
  large_iqr: 1.5749999999999997,
  large_of: [-2.1, -1.515, -0.8999999999999999, -0.15, 0.6749999999999999, 2.1149999999999993, 2.4],
  large_ofs: [-1.515, -0.15, 2.1149999999999993],
}

describe('quantile, median and iqr read the order statistics a sort would', () => {
  for (const [name, x] of Object.entries(sets)) {
    it(`${name}: every method at seven levels, the median, the interquartile range`, () => {
      for (const method of methods) {
        expect(Array.from(toFlat(quantile(x, levels, { method }))), method).toEqual(expected[`${name}_${method}`])
        // One level at a time is the same as all together.
        expect(
          levels.map((q) => quantile(x, q, { method })),
          method,
        ).toEqual(expected[`${name}_${method}`])
      }
      expect(median(x)).toBe(expected[`${name}_median`])
      expect(iqr(x)).toBe(expected[`${name}_iqr`])
    })
    it(`${name}: quantileOf and quantilesOf of the base`, () => {
      expect(levels.map((q) => quantileOf(x, q))).toEqual(expected[`${name}_of`])
      expect(quantilesOf(x, [0.05, 0.5, 0.95])).toEqual(expected[`${name}_ofs`])
    })
  }
  it('a sample with a NaN gives NaN at every level and is not rearranged for the caller', () => {
    const x = [3, Number.NaN, 1]
    expect(Array.from(toFlat(quantile(x, [0.1, 0.9])))).toEqual([Number.NaN, Number.NaN])
    expect(x).toEqual([3, Number.NaN, 1])
  })
  it('the input is left as it was', () => {
    const x = [5, 3, 9, 1, 7, 2, 8]
    quantile(x, 0.4)
    median(x)
    expect(x).toEqual([5, 3, 9, 1, 7, 2, 8])
  })
})
