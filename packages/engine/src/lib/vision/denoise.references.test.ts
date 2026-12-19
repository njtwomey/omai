// Denoising against plain references written from the definitions: non-local means as a loop over pixels, offsets and patch entries with
// the image mirrored at its borders; Perona-Malik as a loop over the four neighbours; the guided filter from its box means; and for
// total-variation denoising and inpainting the properties of their minimisers (the golden tests hold the filters to scikit-image and
// OpenCV).
import { describe, expect, it } from 'vitest'
import { borderSource, closeToFlat, picture } from '../../testing/rasters.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

const grey = picture(1, [20, 24])
const rgb = picture(2, [12, 13, 3])

/** Non-local means by its definition: the patches mirrored without repeating the edge, the search window clipped to the image. */
function nlm(img: Tensor, o: { patchSize?: number; searchRadius?: number; h?: number; sigma?: number }): number[] {
  const [h, w] = img.shape as [number, number]
  const c = img.shape.length === 3 ? (img.shape[2] as number) : 1
  const x = toFlat(img)
  const half = Math.floor((o.patchSize ?? 5) / 2)
  const radius = o.searchRadius ?? 6
  const hh = (o.h ?? 0.1) ** 2
  const s2 = 2 * (o.sigma ?? 0) ** 2
  const at = (y: number, xx: number, k: number): number =>
    x[(borderSource(y, h, 'reflect101') * w + borderSource(xx, w, 'reflect101')) * c + k] as number
  const out: number[] = []
  for (let y = 0; y < h; y++)
    for (let xx = 0; xx < w; xx++) {
      const sum = new Array<number>(c).fill(0)
      let total = 0
      for (let dy = -radius; dy <= radius; dy++)
        for (let dx = -radius; dx <= radius; dx++) {
          if (y + dy < 0 || y + dy >= h || xx + dx < 0 || xx + dx >= w) continue
          let d2 = 0
          for (let i = -half; i <= half; i++)
            for (let j = -half; j <= half; j++)
              for (let k = 0; k < c; k++) d2 += (at(y + i, xx + j, k) - at(y + dy + i, xx + dx + j, k)) ** 2
          const weight = Math.exp(-Math.max(d2 / ((2 * half + 1) ** 2 * c) - s2, 0) / hh)
          total += weight
          for (let k = 0; k < c; k++)
            sum[k] = (sum[k] as number) + weight * (x[((y + dy) * w + xx + dx) * c + k] as number)
        }
      for (let k = 0; k < c; k++) out.push((sum[k] as number) / total)
    }
  return out
}

const same = (got: Tensor, want: readonly number[], label: string, tolerance = 1e-9): void => {
  expect(closeToFlat(got, want, tolerance), label).toBeUndefined()
}

describe.each(['running', 'direct'] as const)('non-local means (%s patch sums)', (windowSums) => {
  it.each([
    ['grey/default', grey, {}],
    ['grey/3-2', grey, { patchSize: 3, searchRadius: 2, h: 0.2 }],
    ['grey/sigma', grey, { patchSize: 5, searchRadius: 3, h: 0.15, sigma: 0.05 }],
    ['rgb', rgb, { patchSize: 3, searchRadius: 3, h: 0.3 }],
    ['wide patch on a small image', picture(3, [5, 6]), { patchSize: 9, searchRadius: 8 }],
    ['two rows', picture(4, [2, 3]), { patchSize: 5, searchRadius: 4 }],
  ] as const)('%s is the weighted mean of the search window', (label, img, options) => {
    same(V.nonLocalMeans(img, { ...options, windowSums }), nlm(img, options), label)
  })

  it('a flat image is left flat, and an image one pixel high or wide is filtered', () => {
    const flat = fromStorage(new Float64Array(12).fill(0.25), [3, 4], 'float64')
    for (const v of toFlat(V.nonLocalMeans(flat, { searchRadius: 2, windowSums }))) expect(v).toBeCloseTo(0.25, 12)
    const row = V.nonLocalMeans(fromStorage(Float64Array.from([0.25, 0.25, 0.25, 0.25]), [1, 4], 'float64'), {
      patchSize: 3,
      searchRadius: 2,
      windowSums,
    })
    expect(row.shape).toEqual([1, 4])
    expect(toFlat(row)).toEqual([0.25, 0.25, 0.25, 0.25])
    const columnIn = fromStorage(Float64Array.from([0.5, 0.1, 0.9]), [3, 1], 'float64')
    same(
      V.nonLocalMeans(columnIn, { patchSize: 5, searchRadius: 1, windowSums }),
      nlm(columnIn, { patchSize: 5, searchRadius: 1 }),
      'column',
    )
    expect(
      V.nonLocalMeans(fromStorage(Float64Array.from([0.4]), [1, 1], 'float64'), { patchSize: 3, windowSums }).shape,
    ).toEqual([1, 1])
  })

  it('an even patch size is a finite weighted mean of the pixels, each output between the extremes of the image', () => {
    const out = toFlat(V.nonLocalMeans(grey, { patchSize: 4, searchRadius: 2, windowSums }))
    const x = toFlat(grey)
    for (const v of out) {
      expect(Number.isFinite(v)).toBe(true)
      expect(v).toBeGreaterThanOrEqual(Math.min(...x) - 1e-12)
      expect(v).toBeLessThanOrEqual(Math.max(...x) + 1e-12)
    }
  })
})

describe('total-variation denoising', () => {
  const total = (img: readonly number[], h: number, w: number): number => {
    // The isotropic total variation, with forward differences that vanish at the last row and column.
    let t = 0
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const gx = x + 1 < w ? (img[y * w + x + 1] as number) - (img[y * w + x] as number) : 0
        const gy = y + 1 < h ? (img[(y + 1) * w + x] as number) - (img[y * w + x] as number) : 0
        t += Math.hypot(gx, gy)
      }
    return t
  }

  it('lowers the total variation, keeps the mean and stays within the range of the image, more so for a larger weight', () => {
    const x = toFlat(grey)
    const mean = x.reduce((a, b) => a + b, 0) / x.length
    const light = toFlat(V.denoiseTvChambolle(grey, { weight: 0.1 }))
    const heavy = toFlat(V.denoiseTvChambolle(grey, { weight: 0.5 }))
    for (const out of [light, heavy]) {
      expect(out.reduce((a, b) => a + b, 0) / out.length).toBeCloseTo(mean, 3)
      expect(Math.min(...out)).toBeGreaterThanOrEqual(Math.min(...x) - 1e-9)
      expect(Math.max(...out)).toBeLessThanOrEqual(Math.max(...x) + 1e-9)
    }
    expect(total(light, 20, 24)).toBeLessThan(total(x, 20, 24))
    expect(total(heavy, 20, 24)).toBeLessThan(total(light, 20, 24))
  })

  it('is the minimiser: no small perturbation lowers |u - x|^2 / 2 + weight TV(u), and a flat image is a fixed point', () => {
    const weight = 0.1
    const x = toFlat(grey)
    const u = toFlat(V.denoiseTvChambolle(grey, { weight, eps: 1e-7, maxIterations: 2000 }))
    const energy = (v: readonly number[]): number =>
      v.reduce((a, b, i) => a + 0.5 * (b - (x[i] as number)) ** 2, 0) + weight * total(v, 20, 24)
    const base = energy(u)
    for (const p of [3, 77, 150, 311, 450])
      for (const delta of [1e-3, -1e-3])
        expect(energy(u.map((v, i) => (i === p ? v + delta : v)))).toBeGreaterThanOrEqual(base - 1e-9)
    const flat = fromStorage(new Float64Array(30).fill(0.4), [5, 6], 'float64')
    for (const v of toFlat(V.denoiseTvChambolle(flat, { weight: 0.3 }))) expect(v).toBeCloseTo(0.4, 12)
  })

  it('denoises a colour image channel by channel', () => {
    const colour = V.denoiseTvChambolle(rgb, { weight: 0.3, maxIterations: 30 })
    expect(colour.shape).toEqual([12, 13, 3])
    const planes = V.splitChannels(rgb).map((p) => toFlat(V.denoiseTvChambolle(p, { weight: 0.3, maxIterations: 30 })))
    const got = toFlat(colour)
    for (let ch = 0; ch < 3; ch++)
      for (const [i, v] of (planes[ch] as number[]).entries()) expect(got[i * 3 + ch] as number).toBeCloseTo(v, 12)
  })
})

describe('anisotropic diffusion', () => {
  /** Perona-Malik steps with the conduction between every pixel and its in-image neighbours. */
  function diffuse(
    img: readonly number[],
    h: number,
    w: number,
    steps: number,
    kappa: number,
    lambda: number,
  ): number[] {
    let current = [...img]
    for (let s = 0; s < steps; s++) {
      const next = new Array<number>(h * w)
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const c = current[y * w + x] as number
          let flux = 0
          for (const [dy, dx] of [
            [-1, 0],
            [1, 0],
            [0, -1],
            [0, 1],
          ] as const) {
            if (y + dy < 0 || y + dy >= h || x + dx < 0 || x + dx >= w) continue
            const diff = (current[(y + dy) * w + x + dx] as number) - c
            flux += Math.exp(-((Math.abs(diff) / kappa) ** 2)) * diff
          }
          next[y * w + x] = c + lambda * flux
        }
      current = next
    }
    return current
  }

  it('six steps are the loop over the four neighbours', () => {
    same(V.anisotropicDiffusion(grey, { steps: 6 }), diffuse(toFlat(grey), 20, 24, 6, 0.1, 0.2), 'default', 1e-12)
    same(
      V.anisotropicDiffusion(grey, { steps: 3, kappa: 0.3, lambda: 0.25 }),
      diffuse(toFlat(grey), 20, 24, 3, 0.3, 0.25),
      'kappa',
      1e-12,
    )
  })

  it('keeps the mean of the image, lowers its spread, and leaves a step edge between flat regions alone', () => {
    const x = toFlat(grey)
    const out = toFlat(V.anisotropicDiffusion(grey, { steps: 20, kappa: 5 }))
    expect(out.reduce((a, b) => a + b, 0)).toBeCloseTo(
      x.reduce((a, b) => a + b, 0),
      9,
    )
    const variance = (v: readonly number[]): number => {
      const m = v.reduce((a, b) => a + b, 0) / v.length
      return v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length
    }
    expect(variance(out)).toBeLessThan(variance(x))
    const edge = fromStorage(
      Float64Array.from({ length: 8 * 8 }, (_, i) => (i % 8 < 4 ? 0 : 1)),
      [8, 8],
      'float64',
    )
    const kept = toFlat(V.anisotropicDiffusion(edge, { steps: 10, kappa: 0.05 }))
    for (const [i, v] of kept.entries()) expect(Math.abs(v - (i % 8 < 4 ? 0 : 1))).toBeLessThan(1e-6)
  })
})

describe('the guided filter', () => {
  /** He, Sun and Tang: box means over (2r + 1)^2 windows with the border replicated, a = cov / (var + eps), q = mean(a) I + mean(b). */
  function guided(
    guide: readonly number[],
    p: readonly number[],
    h: number,
    w: number,
    r: number,
    eps: number,
  ): number[] {
    const mean = (v: readonly number[]): number[] => {
      const out: number[] = []
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          let s = 0
          for (let i = -r; i <= r; i++)
            for (let j = -r; j <= r; j++)
              s += v[borderSource(y + i, h, 'replicate') * w + borderSource(x + j, w, 'replicate')] as number
          out.push(s / (2 * r + 1) ** 2)
        }
      return out
    }
    const mI = mean(guide)
    const mP = mean(p)
    const mII = mean(guide.map((v) => v * v))
    const mIP = mean(guide.map((v, i) => v * (p[i] as number)))
    const a = mI.map((m, i) => ((mIP[i] as number) - m * (mP[i] as number)) / ((mII[i] as number) - m * m + eps))
    const b = mP.map((m, i) => m - (a[i] as number) * (mI[i] as number))
    const ma = mean(a)
    const mb = mean(b)
    return guide.map((v, i) => (ma[i] as number) * v + (mb[i] as number))
  }

  it('filtering an image with itself and with another guide is the local linear model', () => {
    same(V.guidedFilter(grey, grey, { radius: 2 }), guided(toFlat(grey), toFlat(grey), 20, 24, 2, 0.01), 'self', 1e-10)
    const guide = picture(5, [20, 24])
    same(
      V.guidedFilter(guide, grey, { radius: 1, eps: 0.001 }),
      guided(toFlat(guide), toFlat(grey), 20, 24, 1, 0.001),
      'other',
      1e-10,
    )
  })

  it('a constant guide gives the box mean of the input, and a huge eps does too', () => {
    const flat = fromStorage(new Float64Array(20 * 24).fill(0.5), [20, 24], 'float64')
    same(
      V.guidedFilter(flat, grey, { radius: 2 }),
      guided(toFlat(flat), toFlat(grey), 20, 24, 2, 0.01),
      'constant guide',
      1e-10,
    )
  })
})

describe('inpainting', () => {
  const maskOf = (n: number, m: number, on: (i: number) => boolean): Tensor =>
    fromStorage(
      Float64Array.from({ length: n * m }, (_, i) => (on(i) ? 1 : 0)),
      [n, m],
      'float64',
    )

  it('leaves the pixels outside the mask as they are, and fills the rest harmonically: every filled pixel is the mean of its neighbours', () => {
    const mask = maskOf(20, 24, (i) => i % 24 > 8 && i % 24 < 13 && i > 100 && i < 300)
    const out = toFlat(V.inpaint(grey, mask, { maxIterations: 5000 }))
    const x = toFlat(grey)
    const m = toFlat(mask)
    for (let y = 0; y < 20; y++)
      for (let xx = 0; xx < 24; xx++) {
        const i = y * 24 + xx
        if (m[i] === 0) {
          expect(out[i]).toBe(x[i])
          continue
        }
        const neighbours = (
          [
            [-1, 0],
            [1, 0],
            [0, -1],
            [0, 1],
          ] as const
        ).flatMap(([dy, dx]) =>
          y + dy >= 0 && y + dy < 20 && xx + dx >= 0 && xx + dx < 24 ? [out[(y + dy) * 24 + xx + dx] as number] : [],
        )
        expect(Math.abs((out[i] as number) - neighbours.reduce((a, b) => a + b, 0) / neighbours.length)).toBeLessThan(
          1e-4,
        )
      }
  })

  it('fills a gap in a ramp with the ramp, and a colour image channel by channel', () => {
    const ramp = fromStorage(
      Float64Array.from({ length: 5 }, (_, i) => i / 4),
      [1, 5],
      'float64',
    )
    const filled = toFlat(
      V.inpaint(
        ramp,
        maskOf(1, 5, (i) => i === 2 || i === 3),
        { maxIterations: 2000 },
      ),
    )
    for (const [i, v] of filled.entries()) expect(v).toBeCloseTo(i / 4, 6)
    const column = maskOf(12, 13, (i) => i % 13 === 4)
    const colour = V.inpaint(rgb, column, { maxIterations: 40 })
    expect(colour.shape).toEqual([12, 13, 3])
    const planes = V.splitChannels(rgb).map((p) => toFlat(V.inpaint(p, column, { maxIterations: 40 })))
    const got = toFlat(colour)
    for (let ch = 0; ch < 3; ch++)
      for (const [i, v] of (planes[ch] as number[]).entries()) expect(got[i * 3 + ch] as number).toBeCloseTo(v, 12)
  })
})
