// The uniform filters by a running sum (from a window of nine values, on an input that is not traced) against the weighted sums of
// `correlate1d`: to the bit where the means are exact in binary, within the drift bound elsewhere, with the same borders, origins and
// errors, and the traced route as it was.
import { describe, expect, it } from 'vitest'
import { expectConformant } from '../../../testing/check.ts'
import { jvp } from '../../autodiff/index.ts'
import type { BorderMode } from '../../numerics/convolution/index.ts'
import { key, normal, uniform } from '../../random/index.ts'
import { fromStorage, primalOf, type Tensor, tensor, toFlat, type Value } from '../../tensor/index.ts'
import * as I from './index.ts'

/** Values in [0, 1), in steps of `step` if given, in the given shape. */
function picture(seed: number, shape: readonly number[], step?: number): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => (step === undefined ? v : Math.round(v / step) * step)),
    [...shape],
    'float64',
  )
}

/** Whether two arrays are the same, bit for bit. */
function identical(a: Value, b: Value): boolean {
  const x = toFlat(a)
  const y = toFlat(b)
  return x.length === y.length && x.every((v, i) => Object.is(v, y[i]))
}

/** The largest distance between two arrays. */
function farthest(a: Value, b: Value): number {
  const x = toFlat(a)
  const y = toFlat(b)
  expect(x.length).toBe(y.length)
  let d = 0
  for (let i = 0; i < x.length; i++) d = Math.max(d, Math.abs((x[i] ?? 0) - (y[i] ?? 0)))
  return d
}

const MODES: readonly BorderMode[] = ['reflect', 'mirror', 'nearest', 'wrap', 'constant']

describe('uniform filters by a running sum', () => {
  const img = picture(1, [40, 50])
  const vol = picture(2, [6, 30, 12])

  it('sum the weighted values below nine, and run the sums from nine', () => {
    for (const size of [2, 3, 5, 8])
      expect(
        identical(I.uniformFilter1d(img, size, 1), I.uniformFilter1d(img, size, 1, { windowSums: 'direct' })),
      ).toBe(true)
    for (const size of [9, 10, 15, 31]) {
      const byDefault = I.uniformFilter1d(img, size, 1)
      expect(identical(byDefault, I.uniformFilter1d(img, size, 1, { windowSums: 'running' }))).toBe(true)
      // The means of values in [0, 1) differ from the weighted sums by a few units in the last place.
      expect(farthest(byDefault, I.uniformFilter1d(img, size, 1, { windowSums: 'direct' }))).toBeLessThan(1e-13)
    }
  })

  it('agree with the weighted sums over every border, origin and axis', () => {
    for (const mode of MODES)
      for (const axis of [0, 1, 2, -1])
        for (const [size, origin] of [
          [9, 0],
          [10, 0],
          [15, -3],
          [15, 7],
          [16, -8],
          [31, 5],
        ] as const) {
          const o = { mode, cval: 0.25, origin }
          expect(
            farthest(
              I.uniformFilter1d(vol, size, axis, o),
              I.uniformFilter1d(vol, size, axis, { ...o, windowSums: 'direct' }),
            ),
            `${mode}, axis ${axis}, size ${size}, origin ${origin}`,
          ).toBeLessThan(1e-13)
        }
    for (const mode of MODES) {
      const o = { mode, cval: -1 }
      expect(
        farthest(I.uniformFilter(img, [11, 15], o), I.uniformFilter(img, [11, 15], { ...o, windowSums: 'direct' })),
      ).toBeLessThan(2e-13)
      expect(
        farthest(
          I.uniformFilter(vol, [9, 1, 13], { ...o, origin: [1, 0, -2] }),
          I.uniformFilter(vol, [9, 1, 13], { ...o, origin: [1, 0, -2], windowSums: 'direct' }),
        ),
      ).toBeLessThan(2e-13)
    }
  })

  it('are the weighted sums to the bit when the values and the window are exact in binary', () => {
    const dyadic = picture(3, [30, 33], 1 / 16)
    for (const mode of MODES)
      for (const axis of [0, 1]) {
        const o = { mode, cval: 0.25 }
        expect(
          identical(
            I.uniformFilter1d(dyadic, 16, axis, o),
            I.uniformFilter1d(dyadic, 16, axis, { ...o, windowSums: 'direct' }),
          ),
          `${mode}, axis ${axis}`,
        ).toBe(true)
      }
  })

  it('leave what is not finite to the weighted sums', () => {
    const base = toFlat(img)
    const withNaN = fromStorage(
      Float64Array.from(base, (v, i) => (i === 333 ? Number.NaN : v)),
      [40, 50],
      'float64',
    )
    const withInfinity = fromStorage(
      Float64Array.from(base, (v, i) => (i === 777 ? Number.POSITIVE_INFINITY : v)),
      [40, 50],
      'float64',
    )
    const huge = fromStorage(
      Float64Array.from(base, (v, i) => (i % 101 === 0 ? 1e200 : v)),
      [40, 50],
      'float64',
    )
    for (const bad of [withNaN, withInfinity, huge])
      for (const axis of [0, 1])
        expect(
          identical(I.uniformFilter1d(bad, 15, axis), I.uniformFilter1d(bad, 15, axis, { windowSums: 'direct' })),
        ).toBe(true)
  })

  it('give exactly zero where every value of a window is zero', () => {
    const u = toFlat(uniform(key(4), [60, 70]))
    const sparse = fromStorage(
      Float64Array.from(u, (v, i) => (i % 211 === 5 ? v : 0)),
      [60, 70],
      'float64',
    )
    const out = toFlat(I.uniformFilter1d(sparse, 15, 1, { mode: 'constant' }))
    const x = toFlat(sparse)
    let zeros = 0
    for (let r = 0; r < 60; r++)
      for (let c = 0; c < 70; c++) {
        let any = false
        for (let j = -7; j <= 7; j++) if ((x[r * 70 + c + j] ?? 0) !== 0 && c + j >= 0 && c + j < 70) any = true
        if (any) continue
        zeros++
        expect(out[r * 70 + c], `row ${r}, column ${c}`).toBe(0)
      }
    expect(zeros).toBeGreaterThan(1000)
  })

  it('sum a traced input as before, so that it differentiates', () => {
    const x = picture(5, [4, 30])
    const t = picture(6, [4, 30])
    const f = (v: Value): Value => I.uniformFilter1d(v, 15, 1, { mode: 'mirror' })
    const { out, tangent } = jvp(f, x as Value, t as Value)
    expect(identical(primalOf(out), I.uniformFilter1d(x, 15, 1, { mode: 'mirror', windowSums: 'direct' }))).toBe(true)
    expect(
      farthest(tangent as Value, I.uniformFilter1d(t, 15, 1, { mode: 'mirror', windowSums: 'direct' })),
    ).toBeLessThan(1e-14)
    expectConformant((v) => I.uniformFilter1d(v, 9, 1, { mode: 'mirror' }), [picture(7, [3, 12])])
  })

  it('give single-precision and integer input the double-precision means', () => {
    const f32 = fromStorage(Float32Array.from(toFlat(picture(8, [20, 30]))), [20, 30], 'float32')
    const a = I.uniformFilter1d(f32, 11, 1)
    expect(a.dtype).toBe('float64')
    expect(farthest(a, I.uniformFilter1d(f32, 11, 1, { windowSums: 'direct' }))).toBeLessThan(1e-13)
    const ints = fromStorage(
      Int32Array.from({ length: 60 }, (_, i) => (i * 7) % 5),
      [2, 30],
      'int32',
    )
    expect(farthest(I.uniformFilter1d(ints, 9), I.uniformFilter1d(ints, 9, -1, { windowSums: 'direct' }))).toBeLessThan(
      1e-13,
    )
  })

  it('reject what correlate1d rejects: an axis or origin out of range, a size that is not a count', () => {
    expect(() => I.uniformFilter1d(img, 15, 2)).toThrow()
    expect(() => I.uniformFilter1d(img, 15, 1, { origin: 9 })).toThrow()
    expect(() => I.uniformFilter1d(img, 15, 1, { origin: -8 })).toThrow()
    expect(() => I.uniformFilter1d(img, 0)).toThrow()
    expect(() => I.uniformFilter1d(img, 9.5)).toThrow()
  })

  it('reject an empty axis as the weighted sums do, and filter a line shorter than the window', () => {
    const empty = tensor([[], []])
    expect(() => I.uniformFilter1d(empty, 9, 1, { windowSums: 'direct' })).toThrow()
    expect(() => I.uniformFilter1d(empty, 9, 1)).toThrow()
    const short = picture(9, [3, 4])
    expect(
      farthest(
        I.uniformFilter1d(short, 15, 1, { mode: 'wrap' }),
        I.uniformFilter1d(short, 15, 1, { mode: 'wrap', windowSums: 'direct' }),
      ),
    ).toBeLessThan(1e-13)
  })

  it('smooth noise to the same means whichever way the windows are summed', () => {
    const e = toFlat(normal(key(10), [64, 64]))
    const noisy = fromStorage(Float64Array.from(e), [64, 64], 'float64')
    const a = I.uniformFilter(noisy, 17, { mode: 'mirror' })
    const b = I.uniformFilter(noisy, 17, { mode: 'mirror', windowSums: 'direct' })
    // Means of values of both signs: the error is the one of adding the window up, a few units in the last place of the values.
    expect(farthest(a, b)).toBeLessThan(1e-14)
  })
})
