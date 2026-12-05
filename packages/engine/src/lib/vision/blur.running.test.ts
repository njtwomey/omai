// The box blur by running sums (windows of nine values or more) against the weighted sums: the same pictures to a few units in the last
// place, to the bit where the sums are exact in binary, over every border, with the grey and colour layouts.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { image } from '../signal/index.ts'
import { fromStorage, primalOf, type Tensor, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

/** Values in [0, 1), in steps of `step` if given. */
function picture(seed: number, shape: readonly number[], step?: number): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => (step === undefined ? v : Math.round(v / step) * step)),
    [...shape],
    'float64',
  )
}

/** The box blur by the weighted sums of each window: rows by `kw`, then columns by `kh`. */
function weighted(x: Tensor, kw: number, kh: number, border: V.CvBorder): number[] {
  const mode = V.borderMode(border)
  const across = image.uniformFilter1d(x, kw, 1, { mode, windowSums: 'direct' })
  return toFlat(primalOf(image.uniformFilter1d(across, kh, 0, { mode, windowSums: 'direct' })) as Tensor)
}

const BORDERS: readonly V.CvBorder[] = ['reflect101', 'replicate', 'reflect', 'constant', 'wrap']

describe('the box blur by running sums', () => {
  it('is the weighted sums to a few units in the last place, over every border and layout', () => {
    for (const x of [picture(1, [37, 41]), picture(2, [30, 25, 3])])
      for (const border of BORDERS)
        for (const [kw, kh] of [
          [9, 9],
          [15, 11],
          [31, 3],
          [4, 21],
        ] as const) {
          const a = toFlat(V.blur(x, [kw, kh], { border }))
          const b = weighted(x, kw, kh, border)
          expect(a.length).toBe(b.length)
          let worst = 0
          for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs((a[i] ?? 0) - (b[i] ?? 0)))
          expect(worst, `${border}, ${kw} x ${kh}`).toBeLessThan(2e-13)
        }
  })

  it('is the weighted sums to the bit where the values and the window are exact in binary', () => {
    const x = picture(3, [32, 34], 1 / 16)
    for (const border of BORDERS) {
      const a = toFlat(V.blur(x, [16, 16], { border }))
      const b = weighted(x, 16, 16, border)
      expect(
        a.every((v, i) => Object.is(v, b[i])),
        border,
      ).toBe(true)
    }
  })

  it('keeps the box blur of the smaller and the fractional windows as it was', () => {
    const x = picture(4, [20, 22])
    // Below nine values the weighted sums are taken, as before; a window of a fractional length is OpenCV's box with a partial weight.
    const small = toFlat(V.blur(x, [5, 7]))
    const reference = weighted(x, 5, 7, 'reflect101')
    expect(small.every((v, i) => Object.is(v, reference[i]))).toBe(true)
    expect(V.blur(x, [2.5, 3]).shape).toEqual([20, 22])
    expect(() => V.blur(x, [0, 3])).toThrow()
  })
})
