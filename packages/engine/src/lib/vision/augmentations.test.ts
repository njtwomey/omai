import { describe, expect, it } from 'vitest'
import { asGenerated, type Generated, type ImageData, images } from '../data/index.ts'
import { foldIn, key, uniform } from '../random/index.ts'
import { item, reshape, sum, type Tensor, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import {
  augmentedViews,
  withColourJitter,
  withGaussianBlur,
  withRandomGreyscale,
  withRandomResizedCrop,
  withSolarize,
} from './augmentations.ts'
import { gaussianBlur } from './blur.ts'
import { rgbToHsv } from './colour.ts'

const flat = (t: Value): number[] => Array.from(toFlat(t))
const pixels = (g: Generated<ImageData>): number[] => flat(g.data.images)
const latent = (g: Generated, name: string): number[] => flat((g.truth.latents ?? {})[name] as Tensor)
const rgb = (n: number, h = 8, w = 8, seed = 1): Generated<ImageData> =>
  asGenerated(images(uniform(key(seed), [n, h, w, 3]))) as Generated<ImageData>
const close = (a: readonly number[], b: readonly number[], digits = 12): void => {
  expect(a.length).toBe(b.length)
  for (const [i, v] of a.entries()) expect(v).toBeCloseTo(b[i] as number, digits)
}
const clip01 = (v: number): number => Math.min(1, Math.max(0, v))

describe('withRandomResizedCrop', () => {
  it('gives the output size, windows inside the image whose area and ratio follow the ranges', () => {
    const d = rgb(12, 16, 16)
    const out = withRandomResizedCrop(d, { size: 6, scale: [0.25, 0.5], ratio: [1, 1], key: key(2) })
    expect(out.data.images.shape).toEqual([12, 6, 6, 3])
    const boxes = latent(out, 'cropBoxes')
    for (let i = 0; i < 12; i++) {
      const [x0, y0, x1, y1] = boxes.slice(i * 4, i * 4 + 4) as [number, number, number, number]
      expect(x0).toBeGreaterThanOrEqual(0)
      expect(y0).toBeGreaterThanOrEqual(0)
      expect(x1).toBeLessThanOrEqual(16)
      expect(y1).toBeLessThanOrEqual(16)
      // Area in [64, 128] and a square: the side is 8 to 11 pixels.
      expect(x1 - x0).toBe(y1 - y0)
      expect(x1 - x0).toBeGreaterThanOrEqual(8)
      expect(x1 - x0).toBeLessThanOrEqual(11)
    }
  })

  it('returns the image itself for the whole image at its own size, and the centred window when no draw fits', () => {
    const square = rgb(2, 6, 6)
    const same = withRandomResizedCrop(square, { size: 6, scale: [1, 1], ratio: [1, 1], key: key(3) })
    close(pixels(same), pixels(square), 12)
    // A 4 by 8 image cannot give a square of the whole area: the fallback is the centred 4 by 4 square.
    const wide = rgb(2, 4, 8)
    const out = withRandomResizedCrop(wide, { size: 4, scale: [1, 1], ratio: [1, 1], key: key(4) })
    expect(latent(out, 'cropBoxes')).toEqual([2, 0, 6, 4, 2, 0, 6, 4])
  })

  it('is repeatable, depends on the key, keeps boxes inside the output, and refuses bad ranges', () => {
    const d = rgb(6, 16, 16)
    const one = withRandomResizedCrop(d, { size: 4, key: key(5) })
    expect(pixels(withRandomResizedCrop(d, { size: 4, key: key(5) }))).toEqual(pixels(one))
    expect(
      [6, 7, 8].some(
        (k) =>
          latent(withRandomResizedCrop(d, { size: 4, key: key(k) }), 'cropBoxes').join() !==
          latent(one, 'cropBoxes').join(),
      ),
    ).toBe(true)
    const withBoxes = asGenerated(
      images(uniform(key(1), [2, 8, 8, 1]), { boxes: [[[0, 0, 4, 4]], [[1, 1, 3, 3]]], boxLabels: [[0], [1]] }),
    )
    const moved = withRandomResizedCrop(withBoxes, { size: 4, key: key(0) }).data.boxes ?? []
    expect(moved).toHaveLength(2)
    for (const boxes of moved) expect(flat(boxes).every((v) => v >= 0 && v <= 4)).toBe(true)
    expect(() => withRandomResizedCrop(d, { size: 4, scale: [0, 1], key: key(0) })).toThrow(/scale/)
    expect(() => withRandomResizedCrop(d, { size: 0, key: key(0) })).toThrow(/size/)
  })
})

describe('withColourJitter', () => {
  const d = rgb(6, 4, 4, 9)
  const x = pixels(d)

  it('leaves the images alone with no strength or with p = 0', () => {
    expect(pixels(withColourJitter(d, { key: key(0) }))).toEqual(x)
    expect(
      pixels(withColourJitter(d, { brightness: 0.5, contrast: 0.5, saturation: 0.5, hue: 0.2, p: 0, key: key(0) })),
    ).toEqual(x)
    expect(latent(withColourJitter(d, { brightness: 0.5, p: 0, key: key(0) }), 'brightnessFactors')).toEqual([
      1, 1, 1, 1, 1, 1,
    ])
  })

  it('scales brightness by the recorded factors, each in [1 - b, 1 + b], and clips', () => {
    const out = withColourJitter(d, { brightness: 0.4, key: key(1) })
    const factors = latent(out, 'brightnessFactors')
    for (const f of factors) {
      expect(f).toBeGreaterThanOrEqual(0.6)
      expect(f).toBeLessThanOrEqual(1.4)
    }
    close(
      pixels(out),
      x.map((v, k) => clip01(v * (factors[Math.floor(k / 48)] as number))),
    )
  })

  it('stretches contrast about the mean grey and saturation about the pixel grey, as recorded', () => {
    const grey = (r: number, g: number, b: number): number => 0.299 * r + 0.587 * g + 0.114 * b
    const sat = withColourJitter(d, { saturation: 0.8, key: key(2) })
    const fs = latent(sat, 'saturationFactors')
    const out = pixels(sat)
    for (let i = 0; i < 6; i++)
      for (let p = 0; p < 16; p++) {
        const base = i * 48 + p * 3
        const gr = grey(x[base] as number, x[base + 1] as number, x[base + 2] as number)
        for (let k = 0; k < 3; k++)
          expect(out[base + k] as number).toBeCloseTo(
            clip01(gr + ((x[base + k] as number) - gr) * (fs[i] as number)),
            12,
          )
      }
    const con = withColourJitter(d, { contrast: 0.8, key: key(3) })
    const fc = latent(con, 'contrastFactors')
    const res = pixels(con)
    for (let i = 0; i < 6; i++) {
      let m = 0
      for (let p = 0; p < 16; p++)
        m += grey(x[i * 48 + p * 3] as number, x[i * 48 + p * 3 + 1] as number, x[i * 48 + p * 3 + 2] as number) / 16
      for (let k = 0; k < 48; k++)
        expect(res[i * 48 + k] as number).toBeCloseTo(
          clip01(((x[i * 48 + k] as number) - m) * (fc[i] as number) + m),
          12,
        )
    }
  })

  it('turns the hue by the recorded shift and keeps saturation and value', () => {
    const red = asGenerated(
      images(tensor([[[[1, 0, 0]]], [[[1, 0, 0]]], [[[1, 0, 0]]], [[[1, 0, 0]]]])),
    ) as Generated<ImageData>
    const out = withColourJitter(red, { hue: 0.5, key: key(4) })
    const shifts = latent(out, 'hueShifts')
    expect(shifts.some((s) => s !== 0)).toBe(true)
    for (let i = 0; i < 4; i++) {
      const hsv = flat(rgbToHsv(tensor([[pixels(out).slice(i * 3, i * 3 + 3)]])))
      const turns = (((shifts[i] as number) % 1) + 1) % 1
      expect(
        Math.min(Math.abs((hsv[0] as number) - turns * 360), 360 - Math.abs((hsv[0] as number) - turns * 360)),
      ).toBeLessThan(1e-9)
      expect(hsv[1]).toBeCloseTo(1, 12)
      expect(hsv[2]).toBeCloseTo(1, 12)
    }
  })

  it('jitters about a share p of the images and refuses bad input', () => {
    const many = rgb(1000, 1, 1, 3)
    const share =
      latent(withColourJitter(many, { brightness: 0.2, p: 0.3, key: key(5) }), 'jittered').reduce((a, b) => a + b, 0) /
      1000
    expect(Math.abs(share - 0.3)).toBeLessThan(0.06)
    expect(() => withColourJitter(asGenerated(images(uniform(key(0), [2, 4, 4, 1]))), { key: key(0) })).toThrow(
      /3 channels/,
    )
    expect(() => withColourJitter(d, { hue: 0.8, key: key(0) })).toThrow(/hue/)
    expect(() => withColourJitter(d, { brightness: -1, key: key(0) })).toThrow(/negative/)
    expect(() => withColourJitter(d, { p: 2, key: key(0) })).toThrow(/p must/)
  })
})

describe('withRandomGreyscale', () => {
  it('writes the BT.601 luma to all three channels when applied, and keeps the image when not', () => {
    const d = rgb(5, 3, 3, 4)
    const x = pixels(d)
    const out = pixels(withRandomGreyscale(d, { p: 1, key: key(0) }))
    for (let p = 0; p < 45; p++) {
      const g = 0.299 * (x[p * 3] as number) + 0.587 * (x[p * 3 + 1] as number) + 0.114 * (x[p * 3 + 2] as number)
      for (let k = 0; k < 3; k++) expect(out[p * 3 + k] as number).toBeCloseTo(g, 12)
    }
    expect(pixels(withRandomGreyscale(d, { p: 0, key: key(0) }))).toEqual(x)
  })

  it('turns about a share p of the images grey, leaves one channel alone, and refuses other channel counts', () => {
    const many = rgb(1000, 1, 1, 6)
    const mask = latent(withRandomGreyscale(many, { p: 0.2, key: key(1) }), 'greyscaled')
    expect(Math.abs(mask.reduce((a, b) => a + b, 0) / 1000 - 0.2)).toBeLessThan(0.05)
    const grey = asGenerated(images(uniform(key(0), [2, 3, 3, 1]))) as Generated<ImageData>
    expect(pixels(withRandomGreyscale(grey, { p: 1, key: key(0) }))).toEqual(pixels(grey))
    expect(() => withRandomGreyscale(asGenerated(images(uniform(key(0), [2, 3, 3, 2]))), { key: key(0) })).toThrow(
      /1 or 3/,
    )
  })
})

describe('withGaussianBlur', () => {
  it('blurs each chosen image by vision.gaussianBlur at the recorded sigma, and leaves the others', () => {
    const d = rgb(6, 8, 8, 5)
    const x = pixels(d)
    const out = withGaussianBlur(d, { sigma: [0.5, 1.5], p: 0.5, key: key(2) })
    const blurred = latent(out, 'blurred')
    const sigmas = latent(out, 'blurSigmas')
    expect(blurred.some((b) => b === 1)).toBe(true)
    expect(blurred.some((b) => b === 0)).toBe(true)
    const result = pixels(out)
    for (let i = 0; i < 6; i++) {
      const own = x.slice(i * 192, (i + 1) * 192)
      if (blurred[i] === 1) {
        expect(sigmas[i] as number).toBeGreaterThanOrEqual(0.5)
        expect(sigmas[i] as number).toBeLessThanOrEqual(1.5)
        const expected = flat(gaussianBlur(reshape(tensor(own), [8, 8, 3]), [3, 3], sigmas[i] as number))
        close(result.slice(i * 192, (i + 1) * 192), expected)
      } else {
        expect(sigmas[i]).toBe(0)
        expect(result.slice(i * 192, (i + 1) * 192)).toEqual(own)
      }
    }
  })

  it('keeps a constant image constant, smooths a random one, takes the odd kernel of the image fraction, and refuses bad input', () => {
    const flatImages = asGenerated(
      images(
        tensor([
          [[[0.4]], [[0.4]]],
          [[[0.4]], [[0.4]]],
        ]),
      ),
    ) as Generated<ImageData>
    expect(pixels(withGaussianBlur(flatImages, { p: 1, key: key(0) }))).toEqual([0.4, 0.4, 0.4, 0.4])
    const noisy = rgb(2, 20, 20, 8)
    const smooth = pixels(withGaussianBlur(noisy, { sigma: [2, 2], p: 1, kernelFraction: 0.2, key: key(0) }))
    const spread = (v: number[]): number => {
      const m = v.reduce((a, b) => a + b, 0) / v.length
      return v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length
    }
    expect(spread(smooth)).toBeLessThan(spread(pixels(noisy)) / 2)
    expect(() => withGaussianBlur(noisy, { sigma: [2, 1], key: key(0) })).toThrow(/sigma/)
    expect(() => withGaussianBlur(noisy, { kernelFraction: 0, key: key(0) })).toThrow(/kernelFraction/)
  })
})

describe('withSolarize', () => {
  it('inverts the pixels at or above the threshold of the chosen images', () => {
    const d = rgb(4, 3, 3, 12)
    const x = pixels(d)
    close(
      pixels(withSolarize(d, { p: 1, key: key(0) })),
      x.map((v) => (v >= 0.5 ? 1 - v : v)),
    )
    close(
      pixels(withSolarize(d, { p: 1, threshold: 0.8, key: key(0) })),
      x.map((v) => (v >= 0.8 ? 1 - v : v)),
    )
    expect(pixels(withSolarize(d, { p: 0, key: key(0) }))).toEqual(x)
    const mask = latent(withSolarize(rgb(1000, 1, 1), { p: 0.2, key: key(1) }), 'solarized')
    expect(Math.abs(mask.reduce((a, b) => a + b, 0) / 1000 - 0.2)).toBeLessThan(0.05)
    expect(() => withSolarize(d, { p: 1.5, key: key(0) })).toThrow(/p must/)
  })
})

describe('augmentedViews', () => {
  it('runs the pipeline twice with the folded keys, giving two different views of the same images', () => {
    const d = rgb(4, 6, 6, 3)
    const pipeline = (x: Generated<ImageData>, k: ReturnType<typeof key>): Generated<ImageData> =>
      withColourJitter(withSolarize(x, { p: 0.5, key: foldIn(k, 9) }), { brightness: 0.4, key: foldIn(k, 10) })
    const { first, second } = augmentedViews(d, pipeline, key(7))
    expect(pixels(first)).toEqual(pixels(pipeline(d, foldIn(key(7), 0))))
    expect(pixels(second)).toEqual(pixels(pipeline(d, foldIn(key(7), 1))))
    expect(pixels(first)).not.toEqual(pixels(second))
    expect(latent(first, 'brightnessFactors')).not.toEqual(latent(second, 'brightnessFactors'))
    expect(() => augmentedViews(asGenerated({ kind: 'tabular' } as never), pipeline, key(0))).toThrow(/image/)
  })
})

describe('a resized crop of an annotated image', () => {
  /** A dark 20 by 24 image with a bright 4 by 4 square whose box and mask are recorded. */
  const square = () => {
    const pixels = Array.from({ length: 20 }, (_, y) =>
      Array.from({ length: 24 }, (_, x) => (x >= 8 && x < 12 && y >= 6 && y < 10 ? 1 : 0)),
    )
    return asGenerated(images([pixels], { boxes: [[[8, 6, 12, 10]]], boxLabels: [[3]], masks: [pixels] }))
  }

  it('keeps boxes and masks, and drops a box the crop misses', () => {
    const out = withRandomResizedCrop(square(), { size: [40, 48], scale: [1, 1], ratio: [1.2, 1.2], key: key(0) })
    expect(toArray(out.data.boxes?.[0] as Tensor)).toEqual([[16, 12, 24, 20]])
    expect(item(sum(out.data.masks as Tensor))).toBe(64)
    const corner = withRandomResizedCrop(square(), { size: 8, scale: [0.02, 0.02], ratio: [1, 1], key: key(5) })
    const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = toFlat(corner.truth.latents?.['cropBoxes'] as Tensor)
    const meets = x0 < 12 && x1 > 8 && y0 < 10 && y1 > 6
    expect(corner.data.boxes?.[0]?.shape[0]).toBe(meets ? 1 : 0)
  })
})
