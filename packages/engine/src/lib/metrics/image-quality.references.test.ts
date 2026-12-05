// The image quality metrics against their definitions written out with plain loops: window statistics taken pixel by pixel over the windows
// that lie wholly inside the image, the means and angles and ratios of the formulas, and the multi-scale and visual-information measures
// built from the same loops. The golden tests hold the metrics to skimage, sewar and torchmetrics; here the metrics must agree with the
// textbook, give their ideal value on identical images and rank a degraded image below an intact one.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as M from './index.ts'

interface Img {
  readonly h: number
  readonly w: number
  readonly c: number
  readonly data: readonly number[]
}

/** An image in [0, 1] in steps of 1/255. */
function picture(seed: number, h: number, w: number, c = 1): Img {
  const u = toFlat(uniform(key(seed), [h * w * c]))
  return { h, w, c, data: Array.from(u, (v) => Math.round(v * 255) / 255) }
}

/** A degraded copy: the picture plus a little of another, clipped to [0, 1]. */
function degraded(a: Img, seed: number): Img {
  const b = toFlat(uniform(key(seed), [a.data.length]))
  return { ...a, data: a.data.map((v, i) => Math.min(1, Math.max(0, v + 0.1 * ((b[i] as number) - 0.5)))) }
}

const tensorOf = (img: Img, grey: boolean): Tensor<'float64'> =>
  fromStorage(Float64Array.from(img.data), grey ? [img.h, img.w] : [img.h, img.w, img.c], 'float64')
const value = (r: { estimate: { value: unknown } }): number => Number(r.estimate.value)
const mean = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length
const at = (img: Img, y: number, x: number, k: number): number => img.data[(y * img.w + x) * img.c + k] as number
const plane = (img: Img, k: number): Img => ({
  h: img.h,
  w: img.w,
  c: 1,
  data: Array.from({ length: img.h * img.w }, (_, i) => img.data[i * img.c + k] as number),
})
const planes = (img: Img): Img[] => Array.from({ length: img.c }, (_, k) => plane(img, k))

/** Window moments at every position whose whole window (the weights' size n) lies inside the image. */
function windowed(
  x: Img,
  y: Img,
  weights: readonly (readonly number[])[],
): { mx: number; my: number; mxx: number; myy: number; mxy: number }[] {
  const n = weights.length
  const out: { mx: number; my: number; mxx: number; myy: number; mxy: number }[] = []
  for (let i = 0; i + n <= x.h; i++)
    for (let j = 0; j + n <= x.w; j++) {
      let mx = 0
      let my = 0
      let mxx = 0
      let myy = 0
      let mxy = 0
      for (let a = 0; a < n; a++)
        for (let b = 0; b < n; b++) {
          const wt = (weights[a] as number[])[b] as number
          const p = x.data[(i + a) * x.w + j + b] as number
          const q = y.data[(i + a) * y.w + j + b] as number
          mx += wt * p
          my += wt * q
          mxx += wt * p * p
          myy += wt * q * q
          mxy += wt * p * q
        }
      out.push({ mx, my, mxx, myy, mxy })
    }
  return out
}

const box = (n: number): number[][] => Array.from({ length: n }, () => new Array<number>(n).fill(1 / (n * n)))
/** exp(-d^2 / 2 sigma^2) over -r .. r, normalised, as an outer product. */
function gauss2d(radius: number, sigma: number): number[][] {
  const g = Array.from({ length: 2 * radius + 1 }, (_, i) => Math.exp((-0.5 * (i - radius) ** 2) / (sigma * sigma)))
  const s = g.reduce((a, b) => a + b, 0)
  return g.map((p) => g.map((q) => (p / s) * (q / s)))
}

const range = (img: Img): number => Math.max(...img.data) - Math.min(...img.data)

/** skimage's SSIM: the mean over the windows inside the image, sample covariance np / (np - 1). */
function ssim(a: Img, b: Img, weights: readonly (readonly number[])[], r: number, sample = true): number {
  const np = weights.length ** 2
  const norm = sample ? np / (np - 1) : 1
  const c1 = (0.01 * r) ** 2
  const c2 = (0.03 * r) ** 2
  return mean(
    planes(a).map((p, k) =>
      mean(
        windowed(p, plane(b, k), weights).map(({ mx, my, mxx, myy, mxy }) => {
          const vx = norm * (mxx - mx * mx)
          const vy = norm * (myy - my * my)
          const vxy = norm * (mxy - mx * my)
          return ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        }),
      ),
    ),
  )
}

/** The window of sewar and MATLAB's fspecial('gaussian'): coordinates from floor(-n / 2) + 1, weights under eps * max set to zero. */
function fspecial(n: number, sigma: number): number[][] {
  const coords = Array.from({ length: n }, (_, i) => Math.floor(-n / 2) + 1 + i)
  const g = coords.map((y) => coords.map((x) => Math.exp(-(x * x + y * y) / (2 * sigma * sigma))))
  const max = Math.max(...g.flat())
  const kept = g.map((row) => row.map((v) => (v < Number.EPSILON * max ? 0 : v)))
  const total = kept.flat().reduce((a, b) => a + b, 0)
  return kept.map((row) => row.map((v) => v / total))
}

/** The valid correlation of a plane with a kernel: out[i][j] = sum kernel[a][b] x[i + a][j + b]. */
function valid(x: Img, kernel: readonly (readonly number[])[]): Img {
  const n = kernel.length
  const h = x.h - n + 1
  const w = x.w - n + 1
  const data: number[] = []
  for (let i = 0; i < h; i++)
    for (let j = 0; j < w; j++) {
      let total = 0
      for (let a = 0; a < n; a++)
        for (let b = 0; b < n; b++)
          total += ((kernel[a] as number[])[b] as number) * (x.data[(i + a) * x.w + j + b] as number)
      data.push(total)
    }
  return { h, w, c: 1, data }
}
const _pointwise = (a: Img, b: Img, f: (u: number, v: number) => number): Img => ({
  ...a,
  data: a.data.map((u, i) => f(u, b.data[i] as number)),
})
const decimate = (x: Img): Img => {
  const h = Math.ceil(x.h / 2)
  const w = Math.ceil(x.w / 2)
  return {
    h,
    w,
    c: 1,
    data: Array.from({ length: h * w }, (_, i) => x.data[2 * Math.floor(i / w) * x.w + 2 * (i % w)] as number),
  }
}
/** x[::2, ::2] of the mean of each 2 x 2 block ending at the pixel (the pixel before the first read as the first). */
function halve(x: Img): Img {
  const get = (i: number, j: number): number => x.data[Math.max(i, 0) * x.w + Math.max(j, 0)] as number
  const smoothed = Array.from({ length: x.h * x.w }, (_, k) => {
    const i = Math.floor(k / x.w)
    const j = k % x.w
    return (get(i - 1, j - 1) + get(i - 1, j) + get(i, j - 1) + get(i, j)) / 4
  })
  return decimate({ ...x, data: smoothed })
}

describe('the image quality metrics are their definitions', () => {
  const grey = picture(1, 40, 44)
  const noisy = degraded(grey, 2)
  const rgb = picture(3, 24, 26, 3)
  const noisyRgb = degraded(rgb, 4)
  const pairs = [
    ['grey', grey, noisy, true],
    ['rgb', rgb, noisyRgb, false],
  ] as const

  it.each(pairs)('%s: mean squared error and peak signal-to-noise ratio', (_name, a, b, isGrey) => {
    const mse = mean(a.data.map((v, i) => (v - (b.data[i] as number)) ** 2))
    expect(value(M.imageMeanSquaredError(tensorOf(a, isGrey), tensorOf(b, isGrey)))).toBeCloseTo(mse, 14)
    const psnr = 10 * Math.log10(range(a) ** 2 / mse)
    expect(value(M.peakSignalNoiseRatio(tensorOf(a, isGrey), tensorOf(b, isGrey)))).toBeCloseTo(psnr, 10)
    expect(value(M.peakSignalNoiseRatio(tensorOf(a, isGrey), tensorOf(b, isGrey), { dataRange: 1 }))).toBeCloseTo(
      10 * Math.log10(1 / mse),
      10,
    )
  })

  it.each(pairs)('%s: structural similarity, uniform and Gaussian windows', (_name, a, b, isGrey) => {
    const r = range(a)
    expect(value(M.structuralSimilarity(tensorOf(a, isGrey), tensorOf(b, isGrey)))).toBeCloseTo(
      ssim(a, b, box(7), r),
      10,
    )
    expect(
      value(
        M.structuralSimilarity(tensorOf(a, isGrey), tensorOf(b, isGrey), { winSize: 5, useSampleCovariance: false }),
      ),
    ).toBeCloseTo(ssim(a, b, box(5), r, false), 10)
    expect(
      value(M.structuralSimilarity(tensorOf(a, isGrey), tensorOf(b, isGrey), { gaussianWeights: true, winSize: 11 })),
    ).toBeCloseTo(ssim(a, b, gauss2d(5, 1.5), r), 10)
  })

  it.each(pairs)('%s: universal image quality index', (_name, a, b, isGrey) => {
    const weights = gauss2d(5, 1.5)
    const q = mean(
      planes(a).map((p, k) =>
        mean(
          windowed(p, plane(b, k), weights).map(({ mx, my, mxx, myy, mxy }) => {
            const vp = Math.max(mxx - mx * mx, 0)
            const vt = Math.max(myy - my * my, 0)
            return (4 * (mxy - mx * my) * mx * my) / ((mx * mx + my * my) * (vp + vt) + Number.EPSILON)
          }),
        ),
      ),
    )
    expect(value(M.universalImageQualityIndex(tensorOf(a, isGrey), tensorOf(b, isGrey)))).toBeCloseTo(q, 10)
  })

  it('the spectral angle mapper, ERGAS and RASE of a colour image', () => {
    const a = tensorOf(rgb, false)
    const b = tensorOf(noisyRgb, false)
    // The mean over pixels of the angle between the two spectra.
    const angles = Array.from({ length: rgb.h * rgb.w }, (_, i) => {
      let dot = 0
      let na = 0
      let nb = 0
      for (let k = 0; k < 3; k++) {
        const p = rgb.data[i * 3 + k] as number
        const q = noisyRgb.data[i * 3 + k] as number
        dot += p * q
        na += p * p
        nb += q * q
      }
      return Math.acos(dot / Math.sqrt(na * nb))
    })
    expect(value(M.spectralAngleMapper(a, b))).toBeCloseTo(mean(angles), 10)
    // (100 / ratio) sqrt(mean over bands of (RMSE / mean)^2).
    const bands = planes(rgb).map((p, k) => {
      const q = plane(noisyRgb, k)
      return Math.sqrt(mean(p.data.map((v, i) => (v - (q.data[i] as number)) ** 2))) / mean(p.data)
    })
    expect(value(M.ergas(a, b))).toBeCloseTo((100 / 4) * Math.sqrt(mean(bands.map((v) => v * v))), 10)
    expect(value(M.ergas(a, b, { ratio: 2 }))).toBeCloseTo((100 / 2) * Math.sqrt(mean(bands.map((v) => v * v))), 10)
    // RASE: over each 8 x 8 window, 100 / (mean of the band means) sqrt(mean over bands of the windowed squared error), the map cropped by 4.
    const ws = 8
    const maps: number[] = []
    for (let i = 4; i < rgb.h - 4; i++)
      for (let j = 4; j < rgb.w - 4; j++) {
        let err = 0
        let m = 0
        for (let k = 0; k < 3; k++) {
          let e = 0
          let s = 0
          for (let y = i - 4; y < i - 4 + ws; y++)
            for (let x = j - 4; x < j - 4 + ws; x++) {
              e += (at(rgb, y, x, k) - at(noisyRgb, y, x, k)) ** 2
              s += at(rgb, y, x, k)
            }
          err += e / (ws * ws)
          m += s / (ws * ws) / 3
        }
        maps.push((100 / m) * Math.sqrt(err / 3))
      }
    expect(value(M.relativeAverageSpectralError(a, b))).toBeCloseTo(mean(maps), 9)
  })

  it('multi-scale SSIM: contrast-structure at each scale and the structure at the last, raised to the weights', () => {
    const big = picture(5, 70, 72)
    const bigNoisy = degraded(big, 6)
    const window = fspecial(11, 1.5)
    const c1 = 0.01 ** 2
    const c2 = 0.03 ** 2
    // 70 / 11 gives floor(log2) + 1 = 3 scales.
    const weights = [0.0448, 0.2856, 0.3001]
    let x = big
    let y = bigNoisy
    const css: number[] = []
    const ssims: number[] = []
    for (let s = 0; s < weights.length; s++) {
      const stats = windowed(x, y, window)
      const terms = stats.map(({ mx, my, mxx, myy, mxy }) => {
        const cs = (2 * (mxy - mx * my) + c2) / (mxx - mx * mx + (myy - my * my) + c2)
        return { cs, ssim: ((2 * mx * my + c1) / (mx * mx + my * my + c1)) * cs }
      })
      css.push(mean(terms.map((t) => t.cs)))
      ssims.push(mean(terms.map((t) => t.ssim)))
      x = halve(x)
      y = halve(y)
    }
    const want =
      css.slice(0, 2).reduce((acc, cs, i) => acc * cs ** (weights[i] as number), 1) * (ssims[2] as number) ** 0.3001
    expect(css.every((v) => v > 0)).toBe(true)
    expect(value(M.multiScaleSsim(tensorOf(big, true), tensorOf(bigNoisy, true)))).toBeCloseTo(want, 10)
  })

  it('visual information fidelity: the information preserved over four scales against the information in the reference', () => {
    const big = picture(5, 70, 72)
    const bigNoisy = degraded(big, 6)
    let x = big
    let y = bigNoisy
    let num = 0
    let den = 0
    const eps = 1e-10
    for (let scale = 1; scale <= 4; scale++) {
      const n = 2 ** (4 - scale + 1) + 1
      const win = fspecial(n, n / 5)
      if (scale > 1) {
        x = decimate(valid(x, win))
        y = decimate(valid(y, win))
      }
      const stats = windowed(x, y, win)
      for (const { mx, my, mxx, myy, mxy } of stats) {
        let sigX = Math.max(mxx - mx * mx, 0)
        const sigY = Math.max(myy - my * my, 0)
        const sigXY = mxy - mx * my
        let g = sigXY / (sigX + eps)
        let sv = sigY - g * sigXY
        if (sigX < eps) {
          g = 0
          sv = sigY
          sigX = 0
        }
        if (sigY < eps) {
          g = 0
          sv = 0
        }
        if (g < 0) {
          sv = sigY
          g = 0
        }
        if (sv <= eps) sv = eps
        num += Math.log10(1 + (g * g * sigX) / (sv + 2))
        den += Math.log10(1 + sigX / 2)
      }
    }
    expect(value(M.visualInformationFidelity(tensorOf(big, true), tensorOf(bigNoisy, true)))).toBeCloseTo(num / den, 9)
  })
})

describe('identical images have the ideal value, and a degraded image falls below it', () => {
  const grey = picture(1, 40, 44)
  const noisy = degraded(grey, 2)
  const rgb = picture(3, 24, 26, 3)
  const big = picture(5, 70, 72)

  it('identical', () => {
    const g = tensorOf(grey, true)
    const c = tensorOf(rgb, false)
    expect(value(M.imageMeanSquaredError(g, g))).toBe(0)
    expect(value(M.peakSignalNoiseRatio(g, g))).toBe(Number.POSITIVE_INFINITY)
    expect(value(M.structuralSimilarity(g, g))).toBeCloseTo(1, 12)
    expect(value(M.structuralSimilarity(c, c, { gaussianWeights: true, winSize: 11 }))).toBeCloseTo(1, 12)
    expect(value(M.universalImageQualityIndex(g, g))).toBeCloseTo(1, 9)
    expect(value(M.spectralAngleMapper(c, c))).toBeCloseTo(0, 6)
    expect(value(M.ergas(c, c))).toBe(0)
    expect(value(M.relativeAverageSpectralError(c, c))).toBe(0)
    expect(value(M.multiScaleSsim(tensorOf(big, true), tensorOf(big, true)))).toBeCloseTo(1, 10)
    expect(value(M.visualInformationFidelity(tensorOf(big, true), tensorOf(big, true)))).toBeCloseTo(1, 8)
  })

  it('a degraded copy is worse, and a heavier degradation worse still', () => {
    const heavy = degraded(grey, 2)
    const worse = {
      ...heavy,
      data: heavy.data.map((v, i) =>
        Math.min(1, Math.max(0, grey.data[i] as number) + 4 * (v - (grey.data[i] as number))),
      ),
    }
    const g = tensorOf(grey, true)
    for (const metric of [M.structuralSimilarity, M.universalImageQualityIndex] as const) {
      const one = value(metric(g, tensorOf(noisy, true)))
      expect(one).toBeLessThan(1)
      expect(value(metric(g, tensorOf(worse, true)))).toBeLessThan(one)
    }
    expect(value(M.imageMeanSquaredError(g, tensorOf(worse, true)))).toBeGreaterThan(
      value(M.imageMeanSquaredError(g, tensorOf(noisy, true))),
    )
    expect(value(M.peakSignalNoiseRatio(g, tensorOf(worse, true)))).toBeLessThan(
      value(M.peakSignalNoiseRatio(g, tensorOf(noisy, true))),
    )
  })

  it('refuses images of different shapes', () => {
    expect(() => M.structuralSimilarity(tensorOf(grey, true), tensorOf(rgb, false))).toThrow()
    expect(() => M.imageMeanSquaredError(tensorOf(grey, true), tensorOf(picture(1, 20, 44), true))).toThrow()
  })
})
