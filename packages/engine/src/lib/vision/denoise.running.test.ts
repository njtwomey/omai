// Non-local means by running patch sums against the direct sums: the same bits where the patch distances are exact in binary, the last bits
// of the denoised values elsewhere, and the fall-back to the direct sums for images with a NaN or huge values.
import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { RUNS } from '../../testing/arbitrary.ts'
import { key, normal } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

/** A step edge with a gradient and noise of standard deviation `sigma`, `[h, w]` or `[h, w, c]`. */
function noisy(seed: number, h: number, w: number, sigma: number, c = 0): Tensor<'float64'> {
  const shape = c === 0 ? [h, w] : [h, w, c]
  const n = toFlat(normal(key(seed), shape))
  const cc = c === 0 ? 1 : c
  const out = new Float64Array(n.length)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let k = 0; k < cc; k++) {
        const i = (y * w + x) * cc + k
        out[i] =
          0.5 + 0.3 * Math.sin(x * 0.21) * Math.cos(y * 0.17) + (x > w / 2 ? 0.1 : 0) + 0.05 * k + sigma * (n[i] ?? 0)
      }
  return fromStorage(out, shape, 'float64')
}

/** The largest distance between two images. */
function farthest(a: Tensor, b: Tensor): number {
  const x = toFlat(a)
  const y = toFlat(b)
  expect(x.length).toBe(y.length)
  let d = 0
  for (let i = 0; i < x.length; i++) d = Math.max(d, Math.abs((x[i] ?? 0) - (y[i] ?? 0)))
  return d
}

describe('non-local means by running patch sums', () => {
  it('is the direct result to the bit when the distances are exact in binary', () => {
    const dyadic = (t: Tensor<'float64'>): Tensor<'float64'> =>
      fromStorage(
        Float64Array.from(toFlat(t), (v) => Math.round(v * 64) / 64),
        [...t.shape],
        'float64',
      )
    for (const img of [dyadic(noisy(1, 20, 24, 0.1)), dyadic(noisy(2, 12, 13, 0.1, 3))])
      for (const patchSize of [1, 3, 4, 5, 9])
        for (const sigma of [0, 0.05]) {
          const o = { patchSize, searchRadius: 3, h: 0.15, sigma }
          const a = toFlat(V.nonLocalMeans(img, { ...o, windowSums: 'running' }))
          const b = toFlat(V.nonLocalMeans(img, { ...o, windowSums: 'direct' }))
          expect(
            a.every((v, i) => Object.is(v, b[i])),
            `patch ${patchSize}, sigma ${sigma}`,
          ).toBe(true)
        }
  })

  it('moves the denoised values by a few ulps on arbitrary images', () => {
    let worst = 0
    for (const img of [noisy(3, 40, 40, 0.05), noisy(4, 24, 24, 0.05, 3), noisy(5, 50, 50, 0.3)])
      for (const patchSize of [3, 5, 7, 11])
        for (const [h, sigma] of [
          [0.1, 0],
          [0.1, 0.05],
          [0.02, 0],
          [1, 0],
        ] as const) {
          const o = { patchSize, searchRadius: 4, h, sigma }
          worst = Math.max(
            worst,
            farthest(
              V.nonLocalMeans(img, { ...o, windowSums: 'running' }),
              V.nonLocalMeans(img, { ...o, windowSums: 'direct' }),
            ),
          )
        }
    expect(worst).toBeLessThan(1e-12)
  })

  it('takes the direct sums for an image with a NaN or huge values', () => {
    const img = noisy(6, 12, 12, 0.05)
    const withNaN = fromStorage(
      Float64Array.from(toFlat(img), (v, i) => (i === 30 ? Number.NaN : v)),
      [12, 12],
      'float64',
    )
    const huge = fromStorage(
      Float64Array.from(toFlat(img), (v, i) => (i % 29 === 0 ? 1e200 : v)),
      [12, 12],
      'float64',
    )
    for (const bad of [withNaN, huge]) {
      const a = toFlat(V.nonLocalMeans(bad, { patchSize: 3, searchRadius: 2, windowSums: 'running' }))
      const b = toFlat(V.nonLocalMeans(bad, { patchSize: 3, searchRadius: 2, windowSums: 'direct' }))
      expect(a.every((v, i) => Object.is(v, b[i]))).toBe(true)
    }
  })

  it('holds for random images, patches, search radii and strengths', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 500 }),
        fc.integer({ min: 1, max: 14 }),
        fc.integer({ min: 1, max: 14 }),
        fc.constantFrom(1, 3, 5, 7),
        fc.integer({ min: 0, max: 5 }),
        fc.double({ min: 0.02, max: 2, noNaN: true }),
        (seed, h, w, patchSize, searchRadius, strength) => {
          const img = noisy(seed, h, w, 0.1)
          const o = { patchSize, searchRadius, h: strength }
          expect(
            farthest(
              V.nonLocalMeans(img, { ...o, windowSums: 'running' }),
              V.nonLocalMeans(img, { ...o, windowSums: 'direct' }),
            ),
          ).toBeLessThan(1e-12)
        },
      ),
      { numRuns: RUNS },
    )
  })
})
