// The point-wise image passes of the vision folder (pyramids, thresholds, histograms, colour balance, background models, SIFT) against plain
// references written from their definitions: the kernels of the pyramids, the formulas of the thresholds and rescalings, the
// quantile map of histogram matching, the transfer curve of sRGB, and invariants where the definition is a procedure.
import { describe, expect, it } from 'vitest'
import { borderSource, closeToFlat, correlateImage, picture } from '../../testing/rasters.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

const grey = picture(1, [26, 31])
const rgb = picture(2, [14, 17, 3])
const other = picture(3, [26, 31])
const same = (got: Tensor, want: readonly number[], label: string, tolerance = 1e-12): void => {
  expect(closeToFlat(got, want, tolerance), label).toBeUndefined()
}

describe('pyramids and blending', () => {
  const k = [1, 4, 6, 4, 1].map((v) => v / 16)
  const kernel = k.map((a) => k.map((b) => a * b))

  /** The 5 x 5 correlation sampled at even rows and columns. */
  function down(img: Tensor, border: 'reflect101' | 'replicate'): { shape: number[]; data: number[] } {
    const [h, w] = img.shape as [number, number]
    const c = img.shape.length === 3 ? (img.shape[2] as number) : 1
    const full = correlateImage(img, kernel, border)
    const data: number[] = []
    for (let y = 0; y < h; y += 2)
      for (let x = 0; x < w; x += 2) for (let ch = 0; ch < c; ch++) data.push(full[(y * w + x) * c + ch] as number)
    return { shape: [Math.ceil(h / 2), Math.ceil(w / 2), ...(c > 1 ? [c] : [])], data }
  }

  it.each([
    ['grey', grey, 'reflect101'],
    ['rgb', rgb, 'reflect101'],
    ['grey, replicated', grey, 'replicate'],
  ] as const)('pyrDown of %s keeps even rows and columns of the 5 x 5 binomial correlation', (label, img, border) => {
    const want = down(img, border)
    const got = V.pyrDown(img, { border })
    expect(got.shape).toEqual(want.shape)
    same(got, want.data, label)
  })

  it('pyrUp of a constant image is that constant, and its size is twice the input or the cropped size', () => {
    const flat = fromStorage(
      Float64Array.from({ length: 5 * 7 }, () => 0.375),
      [5, 7],
      'float64',
    )
    const up = V.pyrUp(flat)
    expect(up.shape).toEqual([10, 14])
    for (const v of toFlat(up)) expect(v).toBeCloseTo(0.375, 12)
    expect(V.pyrUp(flat, [9, 13]).shape).toEqual([9, 13])
  })

  it('pyrUp interleaves the source: even outputs src[x - 1] + 6 src[x] + src[x + 1] over 8, odd ones 4 (src[x] + src[x + 1]) over 8, along each axis', () => {
    // Along one axis, with a reflection at the start and the last sample repeated at the end.
    const line = [0.5, 0.125, 0.75, 0.25, 0.875]
    const at = (i: number): number => line[i < 0 ? -i : Math.min(i, line.length - 1)] as number
    const want = line.flatMap((_, x) => [(at(x - 1) + 6 * at(x) + at(x + 1)) / 8, (4 * (at(x) + at(x + 1))) / 8])
    const row = V.pyrUp([line, line.map((v) => v)])
    expect(row.shape).toEqual([4, 10])
    const got = toFlat(row)
    // A row of two equal lines is constant down its columns, so each output row is the one-axis result.
    for (let y = 0; y < 4; y++)
      for (const [i, v] of want.entries()) expect(got[y * 10 + i] as number).toBeCloseTo(v, 12)
  })

  it('the Laplacian pyramid is each Gaussian level minus the expansion of the next, and reconstructs the image', () => {
    for (const img of [grey, rgb]) {
      const levels = 3
      const pyramid = V.laplacianPyramid(img, levels)
      expect(pyramid.length).toBe(levels + 1)
      let g = img as Tensor
      for (let l = 0; l < levels; l++) {
        const next = V.pyrDown(g)
        const band = toFlat(g).map(
          (v, i) => v - (toFlat(V.pyrUp(next, [g.shape[0] as number, g.shape[1] as number]))[i] as number),
        )
        same(pyramid[l] as Tensor, band, `band ${l}`)
        g = next
      }
      same(pyramid[levels] as Tensor, toFlat(g), 'coarsest')
      same(V.reconstructLaplacian(V.laplacianPyramid(img, 2)), toFlat(img), 'reconstruction', 1e-12)
    }
  })

  it('blending with a mask of ones gives the first image, with zeros the second, and a half-and-half mask lies between them', () => {
    const ones = fromStorage(
      Float64Array.from({ length: 26 * 31 }, () => 1),
      [26, 31],
      'float64',
    )
    const zeros = fromStorage(new Float64Array(26 * 31), [26, 31], 'float64')
    same(V.pyramidBlend(grey, other, ones, 3), toFlat(grey), 'ones')
    same(V.pyramidBlend(grey, other, zeros, 3), toFlat(other), 'zeros')
    const half = fromStorage(
      Float64Array.from({ length: 26 * 31 }, (_, i) => (i % 31 < 15 ? 1 : 0)),
      [26, 31],
      'float64',
    )
    const blend = toFlat(V.pyramidBlend(grey, other, half, 3))
    const a = toFlat(grey)
    const b = toFlat(other)
    // Far from the seam the blend is one image or the other.
    for (let y = 0; y < 26; y++) {
      expect(blend[y * 31 + 1] as number).toBeCloseTo(a[y * 31 + 1] as number, 1)
      expect(blend[y * 31 + 29] as number).toBeCloseTo(b[y * 31 + 29] as number, 1)
    }
    const colour = V.pyramidBlend(rgb, picture(5, [14, 17, 3]), picture(6, [14, 17]), 2)
    expect(colour.shape).toEqual([14, 17, 3])
  })
})

describe('thresholds', () => {
  const x = toFlat(grey)

  it.each([
    ['binary', (v: number, t: number, m: number) => (v > t ? m : 0)],
    ['binary-inv', (v: number, t: number, m: number) => (v > t ? 0 : m)],
    ['trunc', (v: number, t: number) => Math.min(v, t)],
    ['tozero', (v: number, t: number) => (v > t ? v : 0)],
    ['tozero-inv', (v: number, t: number) => (v > t ? 0 : v)],
  ] as const)('%s', (type, rule) => {
    const out = V.threshold(grey, 0.4, { type, maxValue: 0.9 })
    same(
      out.image,
      x.map((v) => rule(v, 0.4, 0.9)),
      type,
    )
    expect(out.threshold).toBe(0.4)
  })

  it('Otsu takes the split that maximises the variance between the two classes', () => {
    const { image, threshold } = V.threshold(grey, 'otsu')
    same(
      image,
      x.map((v) => (v > threshold ? 1 : 0)),
      'otsu image',
    )
    const between = (t: number): number => {
      const low = x.filter((v) => v <= t)
      const high = x.filter((v) => v > t)
      if (low.length === 0 || high.length === 0) return 0
      const m = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length
      return (low.length * high.length * (m(low) - m(high)) ** 2) / (x.length * x.length)
    }
    let best = 0
    for (let k = 0; k < 64; k++) best = Math.max(best, between((k + 0.5) / 64))
    expect(between(threshold)).toBeGreaterThan(best - 1e-9)
  })

  /** The mean over a b x b window with the image extended by replication, then (OpenCV's 8-bit arithmetic) rounded to a level. */
  const local = (weights: number[][], b: number): number[] => {
    const levels = x.map((v) => Math.round(v * 255))
    const [h, w] = grey.shape as [number, number]
    const out: number[] = []
    const r = (b - 1) / 2
    for (let y = 0; y < h; y++)
      for (let xx = 0; xx < w; xx++) {
        let total = 0
        for (let i = 0; i < b; i++)
          for (let j = 0; j < b; j++)
            total +=
              ((weights[i] as number[])[j] as number) *
              (levels[borderSource(y + i - r, h, 'replicate') * w + borderSource(xx + j - r, w, 'replicate')] as number)
        out.push(Math.round(total))
      }
    return out
  }

  it('adaptive thresholds compare each level with the local mean, plain or Gaussian-weighted', () => {
    const levels = x.map((v) => Math.round(v * 255))
    const box = (b: number): number[][] => Array.from({ length: b }, () => Array.from({ length: b }, () => 1 / (b * b)))
    const m5 = local(box(5), 5)
    same(
      V.adaptiveThreshold(grey, { blockSize: 5, C: 0.02 }),
      levels.map((l, i) => (l - (m5[i] as number) > -0.02 * 255 ? 1 : 0)),
      'mean',
    )
    const g = Array.from(V.getGaussianKernel(7))
    const m7 = local(
      g.map((a) => g.map((b) => a * b)),
      7,
    )
    same(
      V.adaptiveThreshold(grey, { method: 'gaussian', type: 'binary-inv', blockSize: 7 }),
      levels.map((l, i) => (l - (m7[i] as number) > 0 ? 0 : 1)),
      'gaussian, inverted',
    )
  })

  it("Niblack's T = m - k s and Sauvola's T = m (1 + k (s / r - 1)) over a mirrored window", () => {
    const [h, w] = grey.shape as [number, number]
    const stats = (win: number): { m: number; s: number }[] => {
      const r = (win - 1) / 2
      const out: { m: number; s: number }[] = []
      for (let y = 0; y < h; y++)
        for (let xx = 0; xx < w; xx++) {
          const values: number[] = []
          for (let i = -r; i <= r; i++)
            for (let j = -r; j <= r; j++)
              values.push(x[borderSource(y + i, h, 'reflect101') * w + borderSource(xx + j, w, 'reflect101')] as number)
          const m = values.reduce((a, b) => a + b, 0) / values.length
          out.push({ m, s: Math.sqrt(Math.max(0, values.reduce((a, b) => a + b * b, 0) / values.length - m * m)) })
        }
      return out
    }
    const s7 = stats(7)
    same(
      V.thresholdNiblack(grey, { windowSize: 7 }),
      s7.map(({ m, s }) => m - 0.2 * s),
      'niblack',
      1e-9,
    )
    const s9 = stats(9)
    same(
      V.thresholdSauvola(grey, { windowSize: 9, k: 0.3, r: 0.5 }),
      s9.map(({ m, s }) => m * (1 + 0.3 * (s / 0.5 - 1))),
      'sauvola',
      1e-9,
    )
  })
})

describe('histograms and intensity rescaling', () => {
  const x = toFlat(grey)
  const lo = Math.min(...x)
  const hi = Math.max(...x)

  it('equalisation is the cumulative histogram of the 256 levels scaled from the first occupied level', () => {
    const levels = x.map((v) => Math.round(v * 255))
    const count = new Array<number>(256).fill(0)
    for (const l of levels) count[l] = (count[l] as number) + 1
    const first = count.findIndex((c) => c > 0)
    const cdf: number[] = []
    let run = 0
    for (const c of count) {
      run += c
      cdf.push(run)
    }
    const base = cdf[first] as number
    const lut = cdf.map((c) => Math.round(((c - base) * 255) / (levels.length - base)))
    same(
      V.equalizeHist(grey),
      levels.map((l) => (lut[l] as number) / 255),
      'equalize',
    )
    // The ranks are kept: equalisation is a monotone map of the levels.
    const out = toFlat(V.equalizeHist(grey))
    for (const [i, l] of levels.entries())
      for (const j of [0, 7, 100, 500])
        if (l < (levels[j] as number)) expect(out[i] as number).toBeLessThanOrEqual(out[j] as number)
  })

  it('rescaling clips to the input range and maps it linearly onto the output range', () => {
    same(
      V.rescaleIntensity(grey),
      x.map((v) => (v - lo) / (hi - lo)),
      'default',
    )
    same(
      V.rescaleIntensity(grey, { inRange: [0.2, 0.8], outRange: [-1, 3] }),
      x.map((v) => -1 + ((Math.min(Math.max(v, 0.2), 0.8) - 0.2) / 0.6) * 4),
      'ranges',
    )
  })

  it('normalisation by the L2, L1 and infinity norms and to a range', () => {
    const l2 = Math.sqrt(x.reduce((a, v) => a + v * v, 0))
    same(
      V.normalize(grey),
      x.map((v) => v / l2),
      'l2',
    )
    same(
      V.normalize(grey, { normType: 'l1', alpha: 2 }),
      x.map((v) => (2 * v) / x.reduce((a, b) => a + Math.abs(b), 0)),
      'l1',
    )
    same(
      V.normalize(grey, { normType: 'inf' }),
      x.map((v) => v / hi),
      'inf',
    )
    same(
      V.normalize(grey, { normType: 'minmax', alpha: 5, beta: 9 }),
      x.map((v) => 5 + ((v - lo) / (hi - lo)) * 4),
      'minmax',
    )
  })

  it("contrast stretching clips at two percentiles, with numpy's linear interpolation", () => {
    const sorted = [...x].sort((a, b) => a - b)
    const percentile = (p: number): number => {
      const pos = ((sorted.length - 1) * p) / 100
      const i = Math.floor(pos)
      return (
        (sorted[i] as number) +
        ((sorted[Math.min(i + 1, sorted.length - 1)] as number) - (sorted[i] as number)) * (pos - i)
      )
    }
    const a = percentile(10)
    const b = percentile(90)
    same(
      V.contrastStretch(grey, { low: 10, high: 90 }),
      x.map((v) => Math.min(Math.max((v - a) / (b - a), 0), 1)),
      'stretch',
      1e-12,
    )
  })

  it('histogram matching maps each value to the reference value at its quantile, channel by channel', () => {
    /** skimage.exposure.match_histograms for one channel: np.interp of the source quantiles over the reference's. */
    const match = (src: number[], ref: number[]): number[] => {
      const table = (values: number[]): { v: number[]; q: number[] } => {
        const sorted = [...new Set(values)].sort((a, b) => a - b)
        let run = 0
        const q = sorted.map((u) => {
          run += values.filter((w) => w === u).length
          return run / values.length
        })
        return { v: sorted, q }
      }
      const s = table(src)
      const r = table(ref)
      return src.map((v) => {
        const q = s.q[s.v.indexOf(v)] as number
        if (q <= (r.q[0] as number)) return r.v[0] as number
        for (let i = 1; i < r.q.length; i++)
          if (q <= (r.q[i] as number))
            return (
              (r.v[i - 1] as number) +
              ((q - (r.q[i - 1] as number)) / ((r.q[i] as number) - (r.q[i - 1] as number))) *
                ((r.v[i] as number) - (r.v[i - 1] as number))
            )
        return r.v[r.v.length - 1] as number
      })
    }
    same(V.matchHistograms(grey, other), match(x, toFlat(other)), 'grey', 1e-12)
    expect(toFlat(V.matchHistograms(grey, grey))).toEqual(x)
    const ref = picture(7, [9, 11, 3])
    const got = toFlat(V.matchHistograms(rgb, ref))
    for (let ch = 0; ch < 3; ch++) {
      const want = match(
        toFlat(rgb).filter((_, i) => i % 3 === ch),
        toFlat(ref).filter((_, i) => i % 3 === ch),
      )
      for (const [i, v] of want.entries()) expect(got[i * 3 + ch] as number).toBeCloseTo(v, 12)
    }
  })

  it('CLAHE returns levels of 1 / 255 in the shape of the image, leaves a flat image flat, and keeps the extremes ordered', () => {
    const out = V.clahe(grey, { tileGridSize: [2, 3] })
    expect(out.shape).toEqual([26, 31])
    for (const v of toFlat(out)) {
      expect(v).toBeGreaterThanOrEqual(0)
      expect(v).toBeLessThanOrEqual(1)
      expect(Math.abs(v * 255 - Math.round(v * 255))).toBeLessThan(1e-9)
    }
    const flat = fromStorage(
      Float64Array.from({ length: 16 * 16 }, () => 0.5),
      [16, 16],
      'float64',
    )
    const flatOut = toFlat(V.clahe(flat, { tileGridSize: [2, 2] }))
    expect(new Set(flatOut).size).toBe(1)
    const ramp = fromStorage(
      Float64Array.from({ length: 16 * 16 }, (_, i) => (i % 16) / 15),
      [16, 16],
      'float64',
    )
    const r = toFlat(V.clahe(ramp, { tileGridSize: [2, 2] }))
    for (let y = 0; y < 16; y++) expect((r[y * 16 + 15] as number) >= (r[y * 16] as number)).toBe(true)
  })

  it('a flat image equalises to a constant image', () => {
    const flat = fromStorage(new Float64Array(12).fill(0.5), [3, 4], 'float64')
    expect(new Set(toFlat(V.equalizeHist(flat))).size).toBe(1)
  })
})

describe('colour balance', () => {
  const v = toFlat(rgb)

  it('the sRGB curve is v / 12.92 below 0.04045 and ((v + 0.055) / 1.055)^2.4 above, and the encoding inverts it', () => {
    const decode = (c: number): number => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
    same(V.srgbToLinear(rgb), v.map(decode), 'decode', 1e-12)
    const encode = (c: number): number => (c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055)
    same(V.linearToSrgb(rgb), v.map(encode), 'encode', 1e-12)
    same(V.linearToSrgb(V.srgbToLinear(rgb)), v, 'round trip', 1e-12)
  })

  it('gamma correction is gain * v^gamma', () => {
    same(
      V.adjustGamma(rgb, 2.2, 0.9),
      v.map((c) => 0.9 * c ** 2.2),
      'gamma',
      1e-12,
    )
  })

  it('grey world scales each channel to the mean of the channel means, and white patch to a maximum of 1', () => {
    const mean = (ch: number): number => v.filter((_, i) => i % 3 === ch).reduce((a, b) => a + b, 0) / (v.length / 3)
    const all = (mean(0) + mean(1) + mean(2)) / 3
    same(
      V.whiteBalance(rgb, { method: 'grey-world' }),
      v.map((c, i) => Math.min(1, (c * all) / mean(i % 3))),
      'grey world',
      1e-12,
    )
    const patch = toFlat(V.whiteBalance(rgb, { method: 'white-patch' }))
    for (let ch = 0; ch < 3; ch++) {
      const top = Math.max(...v.filter((_, i) => i % 3 === ch))
      for (let i = ch; i < v.length; i += 3)
        expect(patch[i] as number).toBeCloseTo(Math.min(1, (v[i] as number) / top), 12)
    }
  })

  it('splitting and merging channels are inverse, and a plane is a channel', () => {
    const planes = V.splitChannels(rgb)
    expect(planes.length).toBe(3)
    for (const [ch, p] of planes.entries())
      same(
        p,
        v.filter((_, i) => i % 3 === ch),
        `plane ${ch}`,
      )
    same(V.mergeChannels(planes), v, 'merge')
  })
})

describe('background models', () => {
  it('the weighted accumulation is (1 - alpha) average + alpha image', () => {
    const a = toFlat(grey)
    const b = toFlat(other)
    same(
      V.accumulateWeighted(grey, other, 0.3),
      a.map((v, i) => 0.7 * (b[i] as number) + 0.3 * v),
      'accumulate',
      1e-12,
    )
  })

  it.each([
    ['running-average', { method: 'running-average', alpha: 0.2, threshold: 0.2 }],
    ['mixture', { components: 2 }],
  ] as const)('%s: a still scene has no foreground, and a pixel that jumps is the foreground', (_name, options) => {
    const still = picture(10, [9, 11])
    const moved = Float64Array.from(toFlat(still))
    moved[4 * 11 + 5] = (moved[4 * 11 + 5] as number) > 0.5 ? 0 : 1
    const frames = [...Array.from({ length: 10 }, () => still), fromStorage(moved, [9, 11], 'float64')]
    const masks = V.subtractBackground(frames, options)
    expect(masks.length).toBe(frames.length)
    for (const m of masks.slice(2, 10)) expect(toFlat(m).reduce((a, b) => a + b, 0)).toBe(0)
    const last = toFlat(masks[10] as Tensor)
    expect(last[4 * 11 + 5]).toBe(1)
    expect(last.reduce((a, b) => a + b, 0)).toBe(1)
  })
})

describe('SIFT keypoints', () => {
  // Three Gaussian blobs of one scale: every blob has a keypoint at its centre.
  const centres = [
    [14, 16],
    [34, 30],
    [20, 42],
  ]
  const scene = fromStorage(
    Float64Array.from({ length: 48 * 52 }, (_, i) => {
      const y = Math.floor(i / 52)
      const x = i % 52
      return centres.reduce(
        (a, [cy, cx]) => a + Math.exp(-(((y - (cy as number)) ** 2 + (x - (cx as number)) ** 2) / 18)),
        0,
      )
    }),
    [48, 52],
    'float64',
  )
  const keypoints = V.detectSift(scene, { contrastThreshold: 0.01 })

  it('finds a keypoint at the centre of every blob, inside the image, with positive sizes and angles in [0, 360)', () => {
    expect(keypoints.length).toBeGreaterThanOrEqual(3)
    for (const [cy, cx] of centres)
      expect(
        keypoints.some((k) => Math.hypot(k.x - (cx as number), k.y - (cy as number)) < 2),
        `blob at ${cy},${cx}`,
      ).toBe(true)
    for (const k of keypoints) {
      expect(k.x).toBeGreaterThanOrEqual(0)
      expect(k.x).toBeLessThanOrEqual(52)
      expect(k.y).toBeGreaterThanOrEqual(0)
      expect(k.y).toBeLessThanOrEqual(48)
      expect(k.size).toBeGreaterThan(0)
      expect(k.angle).toBeGreaterThanOrEqual(0)
      expect(k.angle).toBeLessThan(360)
    }
  })

  it('lists the strongest first, and a stricter contrast threshold keeps a subset', () => {
    for (let i = 1; i < keypoints.length; i++)
      expect(Math.abs((keypoints[i] as { response: number }).response)).toBeLessThanOrEqual(
        Math.abs((keypoints[i - 1] as { response: number }).response) + 1e-12,
      )
    const strict = V.detectSift(scene, { contrastThreshold: 0.08 })
    expect(strict.length).toBeLessThanOrEqual(keypoints.length)
  })

  it('the keypoints of the scene moved by whole pixels are the same ones, moved', () => {
    const shifted = fromStorage(
      Float64Array.from({ length: 48 * 52 }, (_, i) => {
        const y = Math.floor(i / 52)
        const x = i % 52
        return centres.reduce(
          (a, [cy, cx]) => a + Math.exp(-(((y - (cy as number) - 3) ** 2 + (x - (cx as number) - 4) ** 2) / 18)),
          0,
        )
      }),
      [48, 52],
      'float64',
    )
    const moved = V.detectSift(shifted, { contrastThreshold: 0.01 })
    for (const [cy, cx] of centres.slice(0, 2))
      expect(moved.some((k) => Math.hypot(k.x - (cx as number) - 4, k.y - (cy as number) - 3) < 2)).toBe(true)
  })
})
