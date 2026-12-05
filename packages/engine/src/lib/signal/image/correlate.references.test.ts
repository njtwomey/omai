// The ndimage-style correlations and the filters built on them against a direct reference: out[i] = sum_j w[j] x[i + j - k // 2 - origin]
// written as loops over the output and the kernel, with the border of each mode read out of the image position by position, and the
// Gaussian, uniform, edge and Laplacian filters rebuilt from it with their kernels written out. The golden tests hold the library to
// scipy.ndimage; the last block compares the plain pass with the traced one on the same inputs, entry for entry.
import { describe, expect, it } from 'vitest'
import { borderSource } from '../../../testing/rasters.ts'
import { jvp } from '../../autodiff/index.ts'
import { key, uniform } from '../../random/index.ts'
import { fromStorage, primalOf, type Tensor, tensor, toFlat, type Value } from '../../tensor/index.ts'
import * as I from './index.ts'

/** Values in steps of 1/16 from -1/2 to 1/2 (zeros, ties and both signs) in the given shape. */
function noise(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 16) / 16 - 0.5),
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
const IMG = noise(1, [17, 23])
const VOL = noise(2, [6, 7, 5])
const VEC = noise(3, [31])

interface Raster {
  readonly data: readonly number[]
  readonly shape: readonly number[]
}
const raster = (t: Tensor): Raster => ({ data: toFlat(t), shape: t.shape })

/** out[i] = sum_j w[j] x[i + j - k // 2 - origin], every axis alike, the border read out of the image by the mode. */
function correlate(x: Raster, w: Raster, mode: BorderMode, cval: number, origins: readonly number[]): Raster {
  const rank = x.shape.length
  const size = x.data.length
  const wsize = w.data.length
  const out = new Array<number>(size)
  const at = (flat: number, shape: readonly number[]): number[] => {
    const idx = new Array<number>(rank)
    let rem = flat
    for (let d = rank - 1; d >= 0; d--) {
      idx[d] = rem % (shape[d] as number)
      rem = Math.floor(rem / (shape[d] as number))
    }
    return idx
  }
  for (let i = 0; i < size; i++) {
    const p = at(i, x.shape)
    let total = 0
    for (let j = 0; j < wsize; j++) {
      const q = at(j, w.shape)
      let flat = 0
      let outside = false
      for (let d = 0; d < rank; d++) {
        const n = x.shape[d] as number
        const s = borderSource(
          (p[d] as number) + (q[d] as number) - Math.floor((w.shape[d] as number) / 2) - (origins[d] as number),
          n,
          RULE[mode],
        )
        if (s < 0) outside = true
        flat = flat * n + s
      }
      total += (w.data[j] as number) * (outside ? cval : (x.data[flat] as number))
    }
    out[i] = total
  }
  return { data: out, shape: x.shape }
}

/** The correlation along one axis. */
function correlate1d(x: Raster, w: readonly number[], axis: number, mode: BorderMode, cval = 0, origin = 0): Raster {
  const rank = x.shape.length
  const a = axis < 0 ? axis + rank : axis
  const shape = x.shape.map((_, d) => (d === a ? w.length : 1))
  return correlate(
    x,
    { data: w, shape },
    mode,
    cval,
    x.shape.map((_, d) => (d === a ? origin : 0)),
  )
}

/** Every entry within a tolerance, a NaN matching a NaN and an infinity the same infinity. */
function expectSame(got: Value, want: Raster, label: string, tolerance = 1e-12): void {
  const g = toFlat(got)
  expect(got.shape, label).toEqual(want.shape)
  for (const [i, v] of want.data.entries()) {
    const x = g[i] as number
    if (Number.isNaN(v)) expect(x, `${label} ${i}`).toBeNaN()
    else if (!Number.isFinite(v)) expect(x, `${label} ${i}`).toBe(v)
    else expect(Math.abs(x - v), `${label} ${i}: ${x} against ${v}`).toBeLessThanOrEqual(tolerance)
  }
}

/** scipy's Gaussian kernel: exp(-x^2 / 2 s^2) summing to 1, times -x / s^2 for the first derivative and (x^2 / s^2 - 1) / s^2 for the second. */
function gaussian(sigma: number, order: number, radius: number): number[] {
  const xs = Array.from({ length: 2 * radius + 1 }, (_, i) => i - radius)
  const phi = xs.map((x) => Math.exp((-0.5 * x * x) / (sigma * sigma)))
  const total = phi.reduce((a, b) => a + b, 0)
  return xs.map((x, i) => {
    const p = (phi[i] as number) / total
    if (order === 0) return p
    if (order === 1) return (-x / (sigma * sigma)) * p
    return ((x * x) / (sigma * sigma) - 1) * (1 / (sigma * sigma)) * p
  })
}

describe('one-dimensional correlation is the sum over the kernel', () => {
  it.each(MODES)('every axis, length and origin under %s', (mode) => {
    for (const k of [1, 2, 3, 4, 5, 8]) {
      const w = noise(10 + k, [k])
      const wv = Array.from(toFlat(w))
      for (const origin of new Set([0, -Math.floor(k / 2), Math.floor((k - 1) / 2)])) {
        const options = { mode, cval: 0.25, origin }
        expectSame(
          I.correlate1d(IMG, w, 0, options),
          correlate1d(raster(IMG), wv, 0, mode, 0.25, origin),
          `img0/${k}/${origin}`,
        )
        expectSame(
          I.correlate1d(IMG, w, 1, options),
          correlate1d(raster(IMG), wv, 1, mode, 0.25, origin),
          `img1/${k}/${origin}`,
        )
      }
      expectSame(I.correlate1d(VOL, w, 1, { mode }), correlate1d(raster(VOL), wv, 1, mode), `vol1/${k}`)
      expectSame(I.correlate1d(VOL, w, 0, { mode }), correlate1d(raster(VOL), wv, 0, mode), `vol0/${k}`)
      expectSame(I.correlate1d(VEC, w, -1, { mode }), correlate1d(raster(VEC), wv, -1, mode), `vec/${k}`)
      // Convolution is correlation with the reversed weights, the origin mirrored and shifted by one for an even length.
      expectSame(
        I.convolve1d(IMG, w, 1, { mode }),
        correlate1d(raster(IMG), [...wv].reverse(), 1, mode, 0, k % 2 === 0 ? -1 : 0),
        `conv/${k}`,
      )
    }
  })

  it.each(MODES)('the Gaussian, derivative and uniform filters under %s', (mode) => {
    const img = raster(IMG)
    const g = (sigma: number, order: number): number[] => gaussian(sigma, order, Math.floor(4 * sigma + 0.5)).reverse()
    expectSame(I.gaussianFilter1d(IMG, 1.5, 1, { mode }), correlate1d(img, g(1.5, 0), 1, mode), 'gauss')
    expectSame(I.gaussianFilter1d(IMG, 1.2, 0, { mode, order: 1 }), correlate1d(img, g(1.2, 1), 0, mode), 'gauss-d1')
    expectSame(I.uniformFilter1d(IMG, 4, 0, { mode }), correlate1d(img, [0.25, 0.25, 0.25, 0.25], 0, mode), 'uniform')
    // A window of nine or more is summed by a running sum, which differs only in the last bits.
    expectSame(
      I.uniformFilter1d(IMG, 9, 1, { mode }),
      correlate1d(img, new Array<number>(9).fill(1 / 9), 1, mode),
      'uniform/9',
      1e-12,
    )
    expectSame(
      I.uniformFilter1d(IMG, 12, 0, { mode }),
      correlate1d(img, new Array<number>(12).fill(1 / 12), 0, mode),
      'uniform/12',
      1e-12,
    )
  })
})

describe('multidimensional correlation is the sum over the kernel', () => {
  it.each(MODES)('kernels of several shapes, origins and the volume, under %s', (mode) => {
    for (const shape of [
      [3, 3],
      [2, 4],
      [5, 1],
      [1, 6],
      [4, 4],
    ]) {
      const w = noise(30 + (shape[0] ?? 0) * 7 + (shape[1] ?? 0), shape)
      expectSame(
        I.correlateNd(IMG, w, { mode, cval: -0.125 }),
        correlate(raster(IMG), raster(w), mode, -0.125, [0, 0]),
        `img/${shape.join('x')}`,
      )
      // Convolution reverses the kernel on every axis and mirrors the origins, shifted by one on an even axis.
      const flipped = { data: [...toFlat(w)].reverse(), shape }
      expectSame(
        I.convolveNd(IMG, w, { mode }),
        correlate(
          raster(IMG),
          flipped,
          mode,
          0,
          shape.map((s) => (s % 2 === 0 ? -1 : 0)),
        ),
        `conv/${shape.join('x')}`,
      )
    }
    const w35 = noise(40, [3, 5])
    expectSame(
      I.correlateNd(IMG, w35, { mode, origin: [-1, 2] }),
      correlate(raster(IMG), raster(w35), mode, 0, [-1, 2]),
      'img/origin',
    )
    const w331 = noise(41, [3, 3, 1])
    expectSame(
      I.correlateNd(VOL, w331, { mode }),
      correlate(raster(VOL), raster(w331), mode, 0, [0, 0, 0]),
      'vol/3x3x1',
    )
    const w232 = noise(42, [2, 3, 2])
    expectSame(
      I.correlateNd(VOL, w232, { mode, origin: 0 }),
      correlate(raster(VOL), raster(w232), mode, 0, [0, 0, 0]),
      'vol/2x3x2',
    )
    expectSame(
      I.correlateNd(VEC, noise(43, [5]), { mode }),
      correlate(raster(VEC), raster(noise(43, [5])), mode, 0, [0]),
      'vec',
    )
  })

  it.each(MODES)('the Gaussian, uniform, edge and Laplacian filters built on them, under %s', (mode) => {
    const img = raster(IMG)
    const along = (x: Raster, w: readonly number[], axis: number): Raster => correlate1d(x, w, axis, mode)
    const g = (sigma: number, order: number, truncate = 4): number[] =>
      gaussian(sigma, order, Math.floor(truncate * sigma + 0.5)).reverse()
    expectSame(I.gaussianFilter(IMG, [1.5, 0.8], { mode }), along(along(img, g(1.5, 0), 0), g(0.8, 0), 1), 'gauss')
    expectSame(
      I.gaussianFilter(VOL, 1, { mode, truncate: 2 }),
      [0, 1, 2].reduce((acc, d) => along(acc, g(1, 0, 2), d), raster(VOL)),
      'gauss/vol',
    )
    expectSame(
      I.gaussianFilter(IMG, 1.1, { mode, order: [1, 0] }),
      along(along(img, g(1.1, 1), 0), g(1.1, 0), 1),
      'gauss-d',
    )
    // The Laplacian of Gaussian is the sum over the axes of the second derivative along that axis; the gradient magnitude the root of the sum of squares.
    const second0 = along(along(img, g(1.3, 2), 0), g(1.3, 0), 1)
    const second1 = along(along(img, g(1.3, 0), 0), g(1.3, 2), 1)
    expectSame(
      I.gaussianLaplace(IMG, 1.3, { mode }),
      { data: second0.data.map((v, i) => v + (second1.data[i] as number)), shape: img.shape },
      'log',
    )
    const first0 = along(along(img, g(1.3, 1), 0), g(1.3, 0), 1)
    const first1 = along(along(img, g(1.3, 0), 0), g(1.3, 1), 1)
    expectSame(
      I.gaussianGradientMagnitude(IMG, 1.3, { mode }),
      { data: first0.data.map((v, i) => Math.hypot(v, first1.data[i] as number)), shape: img.shape },
      'ggm',
    )
    const box = (size: number): number[] => new Array<number>(size).fill(1 / size)
    expectSame(I.uniformFilter(IMG, [3, 5], { mode }), along(along(img, box(3), 0), box(5), 1), 'uniform')
    // Edge filters: [-1, 0, 1] along the axis, the smoother along the other; both axes: the magnitude over the square root of the rank.
    const edge = (smooth: readonly number[], axis: number): Raster =>
      along(along(img, [-1, 0, 1], axis), smooth, 1 - axis)
    for (const [name, smooth, f] of [
      ['sobel', [0.25, 0.5, 0.25], I.sobel],
      ['scharr', [3 / 16, 10 / 16, 3 / 16], I.scharr],
      ['prewitt', [1 / 3, 1 / 3, 1 / 3], I.prewitt],
    ] as const) {
      const e0 = edge(smooth, 0)
      const e1 = edge(smooth, 1)
      expectSame(f(IMG, { mode, axis: 1 }), e1, `${name}-h`)
      expectSame(
        f(IMG, { mode }),
        { data: e0.data.map((v, i) => Math.hypot(v, e1.data[i] as number) / Math.SQRT2), shape: img.shape },
        name,
      )
    }
    const l0 = along(img, [1, -2, 1], 0)
    const l1 = along(img, [1, -2, 1], 1)
    expectSame(
      I.laplace(IMG, { mode }),
      { data: l0.data.map((v, i) => v + (l1.data[i] as number)), shape: img.shape },
      'laplace',
    )
  })

  it('Gabor responses are the convolutions with the real and imaginary kernels, and the bank holds their magnitudes', () => {
    const k = I.gaborKernel(0.3, {})
    const flip = (t: Tensor): Raster => ({ data: [...toFlat(t)].reverse(), shape: t.shape })
    const evenShift = (t: Tensor): number[] => t.shape.map((s) => (s % 2 === 0 ? -1 : 0))
    const response = I.gabor(IMG, 0.3)
    expectSame(response.real, correlate(raster(IMG), flip(k.real), 'reflect', 0, evenShift(k.real)), 'real')
    expectSame(response.imag, correlate(raster(IMG), flip(k.imag), 'reflect', 0, evenShift(k.imag)), 'imag')
    const bank = I.gaborBank(IMG, [0.2, 0.4], [0, 1])
    expect(bank.shape).toEqual([2, 2, 17, 23])
    const first = I.gabor(IMG, 0.2, { theta: 0 })
    const magnitude = toFlat(bank).slice(0, 17 * 23)
    for (const [i, v] of toFlat(first.real).entries())
      expect(magnitude[i] as number).toBeCloseTo(Math.hypot(v, toFlat(first.imag)[i] as number), 12)
    // A constant image answers with the constant times the sum of the kernel.
    const flat = fromStorage(new Float64Array(17 * 23).fill(0.5), [17, 23], 'float64')
    const sum = toFlat(k.real).reduce((a, b) => a + b, 0)
    expect(toFlat(I.gabor(flat, 0.3, { mode: 'nearest' }).real)[17 * 11 + 11] as number).toBeCloseTo(0.5 * sum, 12)
  })
})

describe('correlation of what is not a plain float64 array', () => {
  const special = (v: number, i: number): number =>
    i % 29 === 7 ? Number.NaN : i % 31 === 3 ? Number.POSITIVE_INFINITY : v
  const nan = fromStorage(Float64Array.from(toFlat(IMG), special), [17, 23], 'float64')

  it('NaN and infinities spread under zero weights', () => {
    expectSame(
      I.correlate1d(nan, [0.5, 0, -1, 0.25], 1),
      correlate1d(raster(nan), [0.5, 0, -1, 0.25], 1, 'reflect'),
      'c1d',
    )
    const lap = [
      [0, 1, 0],
      [1, -4, 1],
    ]
    expectSame(
      I.correlateNd(nan, lap),
      correlate(raster(nan), { data: lap.flat(), shape: [2, 3] }, 'reflect', 0, [0, 0]),
      'cnd',
    )
    const gauss = gaussian(1, 0, 4).reverse()
    expectSame(
      I.gaussianFilter(nan, 1),
      correlate1d(correlate1d(raster(nan), gauss, 0, 'reflect'), gauss, 1, 'reflect'),
      'gauss',
    )
  })

  it('negative zeros: an image of zeros of both signs filters to zeros', () => {
    const zeros = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) => (i % 3 === 0 ? -0 : v * 0)),
      [17, 23],
      'float64',
    )
    for (const v of toFlat(I.correlate1d(zeros, [0.5, 0.25, -1], 1))) expect(v + 0).toBe(0)
    for (const v of toFlat(
      I.correlateNd(zeros, [
        [1, -1],
        [0, 2],
      ]),
    ))
      expect(v + 0).toBe(0)
  })

  it('single-precision, integer and empty inputs', () => {
    const f32 = tensor(toFlat(IMG), { dtype: 'float32' })
    const want = correlate1d(
      raster(fromStorage(Float64Array.from(toFlat(f32)), [391], 'float64')),
      [0.5, 0.25, -1],
      0,
      'reflect',
    )
    expect(I.correlate1d(f32, [0.5, 0.25, -1]).shape).toEqual([391])
    // Exact in binary, so single precision gives the same numbers.
    for (const [i, v] of toFlat(I.correlate1d(f32, [0.5, 0.25, -1])).entries()) expect(v).toBe(want.data[i])
    const inexact = toFlat(I.correlate1d(f32, [0.1, 0.3, -0.7]))
    const exact = correlate1d(
      raster(fromStorage(Float64Array.from(toFlat(f32)), [391], 'float64')),
      [0.1, 0.3, -0.7],
      0,
      'reflect',
    )
    for (const [i, v] of exact.data.entries()) expect(Math.abs((inexact[i] as number) - v)).toBeLessThan(1e-6)
    const ints = tensor(
      [
        [1, 2, 3, 4],
        [5, 6, 7, 9],
      ],
      { dtype: 'int32' },
    )
    expectSame(
      I.correlate1d(ints, [1, 0, -1]),
      correlate1d({ data: [1, 2, 3, 4, 5, 6, 7, 9], shape: [2, 4] }, [1, 0, -1], -1, 'reflect'),
      'int',
    )
    expect(I.correlate1d(tensor([[], []]), [1]).shape).toEqual([2, 0])
    expect(I.correlateNd(tensor([[], []]), [[1]]).shape).toEqual([2, 0])
    expectSame(I.correlateNd(IMG, [[2]]), { data: toFlat(IMG).map((v) => 2 * v), shape: [17, 23] }, 'one-tap')
  })

  it('rejects what it rejects', () => {
    expect(() => I.correlate1d(IMG, [1, 2, 3], 0, { origin: 2 })).toThrow()
    expect(() => I.correlate1d(IMG, [[1, 2]], 0)).toThrow()
    expect(() => I.correlateNd(IMG, [1, 2, 3])).toThrow()
    expect(() => I.correlate1d(IMG, [1], 2)).toThrow()
  })
})

describe('the plain pass and the traced pass agree entry for entry', () => {
  const same = (a: Value, b: Value): void => {
    const x = toFlat(a)
    const y = toFlat(b)
    expect(x.length).toBe(y.length)
    for (let i = 0; i < x.length; i++) expect(Object.is(x[i], y[i]), `entry ${i}: ${x[i]} against ${y[i]}`).toBe(true)
  }
  const traced = (f: (x: Value) => Value, x: Tensor<'float64'>): Value => primalOf(jvp(f, x as Value, x as Value).out)

  it('one-dimensional, multidimensional and composite filters over every border', () => {
    for (const mode of MODES) {
      const k = noise(50, [5])
      const w2 = noise(51, [3, 4])
      for (const f of [
        (x: Value): Value => I.correlate1d(x, k, 1, { mode, origin: -1 }),
        (x: Value): Value => I.correlate1d(x, k, 0, { mode }),
        (x: Value): Value => I.correlateNd(x, w2, { mode, cval: 0.5 }),
        (x: Value): Value => I.convolveNd(x, w2, { mode }),
        (x: Value): Value => I.gaussianFilter(x, [1.2, 2], { mode }),
        (x: Value): Value => I.sobel(x, { mode }),
      ])
        same(f(IMG), traced(f, IMG))
    }
  })

  it('with the weights traced as well', () => {
    const w = noise(52, [4])
    const out = jvp((p: { x: Value; w: Value }) => I.correlate1d(p.x, p.w, 1), { x: IMG, w }, { x: IMG, w }).out
    same(I.correlate1d(IMG, w, 1), primalOf(out))
  })
})
