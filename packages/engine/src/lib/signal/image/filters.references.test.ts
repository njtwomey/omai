// The rank filters (median, minimum, maximum, any rank or percentile in a box) and the bilateral filter against plain references: the window
// of every element read through the border rule, sorted, and the element of the rank taken; the bilateral sum written out with its
// two Gaussian weights. The golden tests hold the filters to scipy.ndimage and scikit-image.
import { describe, expect, it } from 'vitest'
import { borderSource } from '../../../testing/rasters.ts'
import { key, uniform } from '../../random/index.ts'
import { fromStorage, type Tensor, tensor, toFlat } from '../../tensor/index.ts'
import * as I from './index.ts'

/** Values in steps of 1/8 from -1/2 to 1/2 (many ties, zeros of both signs) in the given shape. */
function noise(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 8) / 8 - 0.5),
    [...shape],
    'float64',
  )
}

type BorderMode = 'reflect' | 'mirror' | 'nearest' | 'wrap' | 'constant'

const MODES: readonly BorderMode[] = ['reflect', 'mirror', 'nearest', 'wrap', 'constant']
const RULE = {
  reflect: 'reflect',
  mirror: 'reflect101',
  nearest: 'replicate',
  wrap: 'wrap',
  constant: 'constant',
} as const
const IMG = noise(1, [19, 23])
const VOL = noise(2, [6, 7, 5])
const VEC = noise(3, [40])
const SIZES: readonly (number | readonly number[])[] = [1, 2, 3, [3, 5], [4, 1], 5, [1, 7]]

/** The windows by definition: element i of each window reads x[p + j - size // 2 - origin] through the border rule (cval outside). */
function windows(
  x: Tensor,
  size: readonly number[],
  origin: readonly number[],
  mode: BorderMode,
  cval: number,
): number[][] {
  const shape = x.shape
  const rank = shape.length
  const data = toFlat(x)
  const wlen = size.reduce((a, b) => a * b, 1)
  const coords = (flat: number, dims: readonly number[]): number[] => {
    const out = new Array<number>(rank)
    let rem = flat
    for (let d = rank - 1; d >= 0; d--) {
      out[d] = rem % (dims[d] as number)
      rem = Math.floor(rem / (dims[d] as number))
    }
    return out
  }
  return Array.from({ length: data.length }, (_, i) => {
    const p = coords(i, shape)
    return Array.from({ length: wlen }, (_, j) => {
      const q = coords(j, size)
      let flat = 0
      let outside = false
      for (let d = 0; d < rank; d++) {
        const n = shape[d] as number
        const s = borderSource(
          (p[d] as number) + (q[d] as number) - Math.floor((size[d] as number) / 2) - (origin[d] as number),
          n,
          RULE[mode],
        )
        if (s < 0) outside = true
        flat = flat * n + s
      }
      return outside ? cval : (data[flat] as number)
    })
  })
}

const sorted = (w: readonly number[]): number[] => [...w].sort((a, b) => a - b)
const sizeVector = (size: number | readonly number[], rank: number): number[] =>
  typeof size === 'number' ? new Array<number>(rank).fill(size) : [...size]
/** The same numbers, the two zeros alike. */
const plain = (xs: readonly number[]): number[] => xs.map((v) => v + 0)

function expectEqual(got: Tensor, want: readonly number[], label: string): void {
  expect(plain(toFlat(got)), label).toEqual(plain(want))
}

describe('rank filters are the element of the rank in the sorted window', () => {
  it.each(MODES)('the median, minimum and maximum over every size under %s', (mode) => {
    const options = { mode, cval: 0.375 }
    for (const size of SIZES) {
      const w = windows(IMG, sizeVector(size, 2), [0, 0], mode, 0.375).map(sorted)
      expectEqual(
        I.medianFilter(IMG, size, options),
        w.map((s) => s[Math.floor(s.length / 2)] as number),
        `median/${size}`,
      )
      expectEqual(
        I.minimumFilter(IMG, size, options),
        w.map((s) => s[0] as number),
        `min/${size}`,
      )
      expectEqual(
        I.maximumFilter(IMG, size, options),
        w.map((s) => s[s.length - 1] as number),
        `max/${size}`,
      )
    }
    const median = windows(IMG, [3, 4], [1, -2], mode, 0).map(sorted)
    expectEqual(
      I.medianFilter(IMG, [3, 4], { mode, origin: [1, -2] }),
      median.map((s) => s[6] as number),
      'median/origin',
    )
    const max = windows(IMG, [4, 4], [-2, -2], mode, 0).map(sorted)
    expectEqual(
      I.maximumFilter(IMG, 4, { mode, origin: -2 }),
      max.map((s) => s[15] as number),
      'max/origin',
    )
  })

  it.each(MODES)('any rank (negative counts from the top) and percentile under %s', (mode) => {
    const at = (size: readonly number[], origin: readonly number[], rank: (n: number) => number): number[] =>
      windows(IMG, size, origin, mode, 0).map((w) => sorted(w)[rank(w.length)] as number)
    expectEqual(
      I.rankFilter(IMG, 0, 3, { mode }),
      at([3, 3], [0, 0], () => 0),
      'rank/0',
    )
    expectEqual(
      I.rankFilter(IMG, 2, [3, 3], { mode }),
      at([3, 3], [0, 0], () => 2),
      'rank/2',
    )
    expectEqual(
      I.rankFilter(IMG, -1, 5, { mode }),
      at([5, 5], [0, 0], (n) => n - 1),
      'rank/-1',
    )
    expectEqual(
      I.rankFilter(IMG, -3, [2, 4], { mode, origin: [0, 1] }),
      at([2, 4], [0, 1], (n) => n - 3),
      'rank/-3',
    )
    // The percentile p is the rank floor(n p / 100), at most n - 1; a negative p counts from 100.
    for (const p of [0, 10, 50, 90, 100, -25]) {
      const q = p < 0 ? 100 + p : p
      expectEqual(
        I.percentileFilter(IMG, p, [3, 5], { mode }),
        at([3, 5], [0, 0], (n) => Math.min(Math.floor((n * q) / 100), n - 1)),
        `percentile/${p}`,
      )
    }
  })

  it.each(MODES)('vectors and volumes under %s', (mode) => {
    const take = (
      x: Tensor,
      size: readonly number[],
      origin: readonly number[],
      rank: (n: number) => number,
    ): number[] => windows(x, size, origin, mode, 0).map((w) => sorted(w)[rank(w.length)] as number)
    expectEqual(
      I.medianFilter(VEC, 7, { mode }),
      take(VEC, [7], [0], (n) => Math.floor(n / 2)),
      'vec/median',
    )
    expectEqual(
      I.minimumFilter(VEC, 4, { mode }),
      take(VEC, [4], [0], () => 0),
      'vec/min',
    )
    expectEqual(
      I.rankFilter(VEC, 1, 6, { mode, origin: -1 }),
      take(VEC, [6], [-1], () => 1),
      'vec/rank',
    )
    expectEqual(
      I.medianFilter(VOL, [3, 3, 3], { mode }),
      take(VOL, [3, 3, 3], [0, 0, 0], (n) => Math.floor(n / 2)),
      'vol/median',
    )
    expectEqual(
      I.maximumFilter(VOL, [2, 3, 1], { mode }),
      take(VOL, [2, 3, 1], [0, 0, 0], (n) => n - 1),
      'vol/max',
    )
    expectEqual(
      I.percentileFilter(VOL, 30, [3, 1, 2], { mode }),
      take(VOL, [3, 1, 2], [0, 0, 0], (n) => Math.floor((n * 30) / 100)),
      'vol/percentile',
    )
    expectEqual(
      I.medianFilter(VOL, 3, { mode }),
      take(VOL, [3, 3, 3], [0, 0, 0], (n) => Math.floor(n / 2)),
      'vol/size',
    )
  })

  it('infinities and the two zeros are ordered as numbers, and a window with a NaN leaves the others alone', () => {
    const special = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) =>
        i % 37 === 3 ? Number.POSITIVE_INFINITY : i % 41 === 5 ? Number.NEGATIVE_INFINITY : i % 3 === 0 ? -0 : v,
      ),
      [19, 23],
      'float64',
    )
    const w = windows(special, [3, 3], [0, 0], 'reflect', 0).map(sorted)
    expectEqual(
      I.medianFilter(special, 3),
      w.map((s) => s[4] as number),
      'median',
    )
    expectEqual(
      I.minimumFilter(special, 3),
      w.map((s) => s[0] as number),
      'min',
    )
    expectEqual(
      I.maximumFilter(special, [3, 5]),
      windows(special, [3, 5], [0, 0], 'reflect', 0).map((s) => Math.max(...s)),
      'max',
    )
    expectEqual(
      I.percentileFilter(special, 75, 3, { mode: 'wrap' }),
      windows(special, [3, 3], [0, 0], 'wrap', 0).map((s) => sorted(s)[6] as number),
      'percentile',
    )
    const withNaN = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) => (i % 29 === 7 ? Number.NaN : v)),
      [19, 23],
      'float64',
    )
    const clean = windows(withNaN, [3, 3], [0, 0], 'reflect', 0)
    const got = toFlat(I.medianFilter(withNaN, 3))
    for (const [i, win] of clean.entries()) if (win.every((v) => !Number.isNaN(v))) expect(got[i]).toBe(sorted(win)[4])
  })

  it('single-precision, integer, empty and one-element inputs, and a window longer than the array', () => {
    const f32 = tensor(toFlat(IMG), { dtype: 'float32' })
    expectEqual(
      I.medianFilter(f32, 3),
      windows(f32, [3], [0], 'reflect', 0).map((s) => sorted(s)[1] as number),
      'f32',
    )
    const ints = tensor(
      [
        [1, 2, 3, 4],
        [5, 6, 7, 9],
      ],
      { dtype: 'int32' },
    )
    expectEqual(
      I.maximumFilter(ints, 3),
      windows(ints, [3, 3], [0, 0], 'reflect', 0).map((s) => Math.max(...s)),
      'int',
    )
    expect(I.medianFilter(tensor([[], []]), 3).shape).toEqual([2, 0])
    expect(toFlat(I.medianFilter(tensor([[3]]), 5, { mode: 'reflect' }))).toEqual([3])
    expect(toFlat(I.minimumFilter(tensor([[3]]), 5, { mode: 'mirror' }))).toEqual([3])
    // A window of nine over three values wraps round the row three times: the median of 1, 5, 2 each three times.
    expect(toFlat(I.medianFilter(tensor([[1, 5, 2]]), [1, 9], { mode: 'wrap' }))).toEqual([2, 2, 2])
  })

  it('rejects a rank out of range and a percentile out of range', () => {
    expect(() => I.rankFilter(IMG, 9, 3)).toThrow()
    expect(() => I.rankFilter(IMG, -10, 3)).toThrow()
    expect(() => I.percentileFilter(IMG, 101, 3)).toThrow()
    expect(() => I.medianFilter(IMG, [3])).toThrow()
  })

  it('the median of a monotone ramp is the ramp, and minimum <= median <= maximum everywhere', () => {
    const ramp = fromStorage(
      Float64Array.from({ length: 30 }, (_, i) => i),
      [30],
      'float64',
    )
    expect(toFlat(I.medianFilter(ramp, 5, { mode: 'nearest' }))).toEqual(toFlat(ramp))
    const lo = toFlat(I.minimumFilter(IMG, [3, 5]))
    const mid = toFlat(I.medianFilter(IMG, [3, 5]))
    const hi = toFlat(I.maximumFilter(IMG, [3, 5]))
    for (const [i, v] of mid.entries()) {
      expect(v).toBeGreaterThanOrEqual(lo[i] as number)
      expect(v).toBeLessThanOrEqual(hi[i] as number)
    }
  })
})

describe('the bilateral filter is the weighted window mean', () => {
  /** Tomasi and Manduchi: weights exp(-(dy^2 + dx^2) / 2 s^2 - |difference|^2 / 2 c^2) over the window, the border by the mode. */
  function bilateral(
    x: Tensor,
    o: { mode?: BorderMode; cval?: number; winSize?: number; sigmaSpatial?: number; sigmaColor?: number },
  ): number[] {
    const [h, w] = x.shape as [number, number]
    const c = x.shape.length === 3 ? (x.shape[2] as number) : 1
    const data = toFlat(x)
    const sigmaS = o.sigmaSpatial ?? 1
    const win = o.winSize ?? Math.max(5, 2 * Math.ceil(3 * sigmaS) + 1)
    const mean = data.reduce((a, b) => a + b, 0) / data.length
    const sigmaC = o.sigmaColor ?? Math.sqrt(data.reduce((a, b) => a + (b - mean) ** 2, 0) / data.length)
    const half = Math.floor(win / 2)
    const mode = o.mode ?? 'constant'
    const out: number[] = []
    for (let y = 0; y < h; y++)
      for (let xx = 0; xx < w; xx++) {
        const sum = new Array<number>(c).fill(0)
        let total = 0
        for (let dy = -half; dy <= half; dy++)
          for (let dx = -half; dx <= half; dx++) {
            const sy = borderSource(y + dy, h, RULE[mode])
            const sx = borderSource(xx + dx, w, RULE[mode])
            const value = (k: number): number =>
              sy < 0 || sx < 0 ? (o.cval ?? 0) : (data[(sy * w + sx) * c + k] as number)
            let d2 = 0
            for (let k = 0; k < c; k++) d2 += (value(k) - (data[(y * w + xx) * c + k] as number)) ** 2
            const weight = Math.exp(-(dy * dy + dx * dx) / (2 * sigmaS * sigmaS) - d2 / (2 * sigmaC * sigmaC))
            total += weight
            for (let k = 0; k < c; k++) sum[k] = (sum[k] as number) + weight * value(k)
          }
        for (let k = 0; k < c; k++) out.push((sum[k] as number) / total)
      }
    return out
  }

  const grey = noise(7, [11, 14])
  const rgb = noise(8, [7, 9, 3])
  const close = (got: Tensor, want: readonly number[], label: string): void => {
    const g = toFlat(got)
    expect(g.length, label).toBe(want.length)
    for (const [i, v] of want.entries()) expect(Math.abs((g[i] as number) - v), `${label} ${i}`).toBeLessThan(1e-12)
  }

  it.each(MODES)('grey and colour images under %s', (mode) => {
    close(I.bilateralFilter(grey, { mode, cval: 0.2 }), bilateral(grey, { mode, cval: 0.2 }), 'grey')
    close(
      I.bilateralFilter(grey, { mode, winSize: 7, sigmaSpatial: 2, sigmaColor: 0.3 }),
      bilateral(grey, { mode, winSize: 7, sigmaSpatial: 2, sigmaColor: 0.3 }),
      'grey/wide',
    )
    close(
      I.bilateralFilter(grey, { mode, winSize: 4, sigmaColor: 0.5 }),
      bilateral(grey, { mode, winSize: 4, sigmaColor: 0.5 }),
      'grey/even',
    )
    close(I.bilateralFilter(rgb, { mode, sigmaSpatial: 1.5 }), bilateral(rgb, { mode, sigmaSpatial: 1.5 }), 'rgb')
    const small = noise(9, [2, 3])
    close(
      I.bilateralFilter(small, { mode, winSize: 9, sigmaColor: 0.4 }),
      bilateral(small, { mode, winSize: 9, sigmaColor: 0.4 }),
      'small',
    )
  })

  it('a flat image is unchanged away from the constant border, and a huge range sigma is a Gaussian blur', () => {
    const flat = fromStorage(new Float64Array(10 * 10).fill(0.25), [10, 10], 'float64')
    for (const v of toFlat(I.bilateralFilter(flat, { mode: 'nearest', sigmaColor: 0.1 })))
      expect(v).toBeCloseTo(0.25, 12)
    const blurred = I.bilateralFilter(grey, { mode: 'nearest', sigmaColor: 1e6, sigmaSpatial: 1.2, winSize: 7 })
    const g = toFlat(I.gaussianFilter(grey, 1.2, { mode: 'nearest', radius: 3 }))
    const got = toFlat(blurred)
    for (const [i, v] of got.entries()) expect(Math.abs(v - (g[i] as number))).toBeLessThan(1e-3)
  })
})
