// The OpenCV-style smoothing filters against a plain reference: a direct double loop over the window with the border rule written out
// pixel by pixel (the library runs separable passes over the storage). The filters of OpenCV itself are held in blur.golden.test.ts.
import { describe, expect, it } from 'vitest'
import { BORDERS, borderSource, correlateImage, picture } from '../../testing/rasters.ts'
import { fromStorage, type Tensor, tensor, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

const GREY = picture(1, [27, 33])
const RGB = picture(2, [15, 19, 3])

const correlate = correlateImage
const source = borderSource

const expectClose = (got: Tensor, want: readonly number[], label: string): void => {
  const g = toFlat(got)
  expect(g.length, label).toBe(want.length)
  for (const [i, v] of want.entries()) expect(Math.abs((g[i] as number) - v), `${label} ${i}`).toBeLessThan(1e-12)
}

/** The Gaussian window of the library's own 1-D kernels, as the outer product (the golden tests hold the kernels to OpenCV). */
const gaussianKernel2d = (kw: number, kh: number, sigmaX: number, sigmaY: number): number[][] => {
  const gx = Array.from(V.getGaussianKernel(kw, sigmaX))
  const gy = Array.from(V.getGaussianKernel(kh, sigmaY))
  return gy.map((b) => gx.map((a) => a * b))
}

describe('the smoothing filters equal the direct window sums', () => {
  it.each(BORDERS)('Gaussian blur of grey and colour images, border %s', (border) => {
    expectClose(
      V.gaussianBlur(GREY, [3, 3], 0, { border }),
      correlate(GREY, gaussianKernel2d(3, 3, 0, 0), border),
      'grey/3',
    )
    expectClose(
      V.gaussianBlur(GREY, [5, 5], 1.2, { border }),
      correlate(GREY, gaussianKernel2d(5, 5, 1.2, 1.2), border),
      'grey/5',
    )
    // A zero size is derived from sigma as round(8 sigma + 1) made odd.
    expectClose(
      V.gaussianBlur(GREY, [0, 0], 2, { border }),
      correlate(GREY, gaussianKernel2d(17, 17, 2, 2), border),
      'grey/derived',
    )
    expectClose(
      V.gaussianBlur(GREY, [7, 3], 1.5, { sigmaY: 0.7, border }),
      correlate(GREY, gaussianKernel2d(7, 3, 1.5, 0.7), border),
      'grey/aniso',
    )
    expectClose(
      V.gaussianBlur(RGB, [9, 9], 0, { border }),
      correlate(RGB, gaussianKernel2d(9, 9, 0, 0), border),
      'rgb/9',
    )
    expectClose(
      V.gaussianBlur(RGB, [11, 5], 2.5, { border }),
      correlate(RGB, gaussianKernel2d(11, 5, 2.5, 2.5), border),
      'rgb/11',
    )
  })

  const ones = (kh: number, kw: number): number[][] =>
    Array.from({ length: kh }, () => Array.from({ length: kw }, () => 1 / (kh * kw)))
  const laplacian = [
    [0, 1, 0],
    [1, -4, 1],
    [0, 1, 0],
  ]
  const even = [
    [1, 2],
    [3, 4],
  ]
  const sobel = [
    [1, 0, -1],
    [2, 0, -2],
    [1, 0, -1],
  ]

  it.each(BORDERS)('box blur and filter2D, border %s', (border) => {
    expectClose(V.blur(GREY, [3, 3], { border }), correlate(GREY, ones(3, 3), border), 'blur/3')
    // The window is [width, height].
    expectClose(V.blur(RGB, [5, 2], { border }), correlate(RGB, ones(2, 5), border), 'blur/5x2')
    expectClose(V.filter2D(GREY, tensor(laplacian), { border }), correlate(GREY, laplacian, border), 'filter2D/3')
    expectClose(V.filter2D(GREY, tensor(even), { border }), correlate(GREY, even, border), 'filter2D/even')
    expectClose(V.filter2D(RGB, tensor(sobel), { border }), correlate(RGB, sobel, border), 'filter2D/rgb')
  })

  /** The median over a k x k window with the image extended by replication. */
  function median(img: Tensor, k: number): number[] {
    const [h, w] = img.shape as [number, number]
    const c = img.shape.length === 3 ? (img.shape[2] as number) : 1
    const data = toFlat(img)
    const r = Math.floor(k / 2)
    const out: number[] = []
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        for (let ch = 0; ch < c; ch++) {
          const window: number[] = []
          for (let i = -r; i <= r; i++)
            for (let j = -r; j <= r; j++)
              window.push(data[(source(y + i, h, 'replicate') * w + source(x + j, w, 'replicate')) * c + ch] as number)
          window.sort((a, b) => a - b)
          out.push(window[(k * k - 1) / 2] as number)
        }
    return out
  }

  it('median blur is the median of the window, replicated at the edges', () => {
    expectClose(V.medianBlur(GREY, 3), median(GREY, 3), 'grey/3')
    expectClose(V.medianBlur(GREY, 5), median(GREY, 5), 'grey/5')
    expectClose(V.medianBlur(RGB, 3), median(RGB, 3), 'rgb/3')
    expectClose(V.medianBlur(RGB, 7), median(RGB, 7), 'rgb/7')
  })

  it('images given as nested arrays, integers and single precision', () => {
    const impulse = [
      [0, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 0, 0],
    ]
    expect(toFlat(V.gaussianBlur(impulse, [3, 3], 0, { border: 'constant' })).reduce((a, b) => a + b, 0)).toBeCloseTo(
      1,
      12,
    )
    expectClose(
      V.gaussianBlur(impulse, [3, 3], 0),
      correlate(tensor(impulse), gaussianKernel2d(3, 3, 0, 0), 'reflect101'),
      'nested',
    )
    const single = fromStorage(Float32Array.from(toFlat(GREY)), [27, 33], 'float32')
    const got = toFlat(V.blur(single, [3, 3]))
    const want = correlate(GREY, ones(3, 3), 'reflect101')
    // Single precision: the same filter to the precision of the dtype.
    for (const [i, v] of want.entries()) expect(Math.abs((got[i] as number) - v)).toBeLessThan(1e-6)
    const grid = tensor(
      [
        [1, 5, 2],
        [8, 3, 9],
        [4, 7, 6],
      ],
      { dtype: 'int32' },
    )
    expect(Array.from(toFlat(V.medianBlur(grid, 3)))).toEqual(median(grid, 3))
  })

  it('a constant image is left as it is by every normalised filter, and a delta spreads into the kernel', () => {
    const flat = fromStorage(
      Float64Array.from({ length: 12 * 9 }, () => 0.375),
      [12, 9],
      'float64',
    )
    for (const border of BORDERS.filter((b) => b !== 'constant')) {
      for (const out of [
        V.gaussianBlur(flat, [5, 5], 1, { border }),
        V.blur(flat, [3, 3], { border }),
        V.medianBlur(flat, 3),
      ])
        for (const v of toFlat(out)) expect(v).toBeCloseTo(0.375, 12)
    }
    const delta = fromStorage(
      Float64Array.from({ length: 81 }, (_, i) => (i === 40 ? 1 : 0)),
      [9, 9],
      'float64',
    )
    const kernel = gaussianKernel2d(5, 5, 1, 1)
    const out = toFlat(V.gaussianBlur(delta, [5, 5], 1, { border: 'constant' }))
    for (let i = 0; i < 5; i++)
      for (let j = 0; j < 5; j++)
        expect(out[(2 + i) * 9 + 2 + j] as number).toBeCloseTo((kernel[4 - i] as number[])[4 - j] as number, 12)
  })
})
