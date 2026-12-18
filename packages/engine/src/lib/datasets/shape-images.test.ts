import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import {
  concat,
  item,
  reshape,
  sliceAxis,
  sum,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { coverage, polygon, regular } from './_raster.ts'
import { pairedShapes, renderShapes, SHAPE_KINDS, shapeTexture } from './shape-images.ts'

const area = (spec: number[], size = 40): number => item(sum(renderShapes(tensor([spec]), size)))

describe('renderShapes', () => {
  it('draws the areas of its shapes: pi r^2, 2 r^2 and 3 sqrt(3) r^2 / 4', () => {
    expect(area([0, 20, 20, 10, 0, 1])).toBeCloseTo(Math.PI * 100, -1)
    expect(Math.abs(area([0, 20, 20, 10, 0, 1]) / (Math.PI * 100) - 1)).toBeLessThan(0.01)
    for (const angle of [0, 0.3, 0.785]) {
      expect(Math.abs(area([1, 20, 20, 8, angle, 1]) / 128 - 1)).toBeLessThan(0.02)
      expect(Math.abs(area([2, 20, 20, 9, angle, 1]) / ((3 * Math.sqrt(3) * 81) / 4) - 1)).toBeLessThan(0.03)
    }
  })

  it('agrees with the supersampled rasteriser of the shapes generator', () => {
    for (const [kind, sides] of [
      [1, 4],
      [2, 3],
    ] as const)
      for (const angle of [0, 0.5, 1.9]) {
        const spec = [kind, 14.3, 13.1, 8.5, angle, 1]
        const drawn = toFlat(renderShapes(tensor([spec]), 28))
        const shape = polygon(regular(14.3, 13.1, 8.5, sides, angle))
        let worst = 0
        let total = 0
        for (let y = 0; y < 28; y++)
          for (let x = 0; x < 28; x++) {
            const d = Math.abs((drawn[y * 28 + x] as number) - coverage(shape, x, y))
            total += d
            worst = Math.max(worst, d)
          }
        expect(total / 784).toBeLessThan(0.01)
        expect(worst).toBeLessThan(0.45)
      }
    const circle = {
      inside: (x: number, y: number) => (x - 14) ** 2 + (y - 12.5) ** 2 <= 7.2 ** 2,
      box: [0, 0, 28, 28] as const,
    }
    const drawn = toFlat(renderShapes(tensor([[0, 14, 12.5, 7.2, 0, 1]]), 28))
    let total = 0
    for (let y = 0; y < 28; y++)
      for (let x = 0; x < 28; x++) total += Math.abs((drawn[y * 28 + x] as number) - coverage(circle, x, y))
    expect(total / 784).toBeLessThan(0.01)
  })

  it('shows the brighter of overlapping shapes and takes one or several shapes per image', () => {
    const both = renderShapes(
      tensor([
        [
          [0, 12, 12, 6, 0, 0.4],
          [0, 16, 12, 6, 0, 0.9],
        ],
      ]),
      28,
    )
    const one = renderShapes(tensor([[0, 12, 12, 6, 0, 0.4]]), 28)
    const two = renderShapes(tensor([[0, 16, 12, 6, 0, 0.9]]), 28)
    const a = toFlat(both)
    toFlat(one).forEach((v, i) => {
      expect(a[i]).toBeCloseTo(Math.max(v, toFlat(two)[i] as number), 12)
    })
    expect(both.shape).toEqual([1, 28, 28, 1])
  })

  it('has a gradient with respect to the radius that matches a finite difference and is near the circumference', () => {
    const areaOf = (r: Value): Value =>
      sum(renderShapes(concat([tensor([[0, 16.3, 15.8]]), reshape(r, [1, 1]), tensor([[0, 1]])], 1), 32))
    const slope = item(grad(areaOf)(tensor([10])) as Value)
    const step = 0.01
    const difference = (item(areaOf(tensor([10 + step]))) - item(areaOf(tensor([10 - step])))) / (2 * step)
    expect(Math.abs(slope / difference - 1)).toBeLessThan(0.02)
    expect(Math.abs(slope / (2 * Math.PI * 10) - 1)).toBeLessThan(0.1)
  })

  it('refuses specs without six columns', () => {
    expect(() => renderShapes(tensor([[0, 1, 2, 3, 4]]), 8)).toThrow(/expected specs/)
  })
})

describe('shapeTexture', () => {
  const made = (agreement: number, seed = 1, n = 600) =>
    generate(shapeTexture, { key: key(seed), knobs: { n, size: 24, agreement, noise: 0 } })
  const textureOf = (truth: { latents?: Readonly<Record<string, unknown>> }): number[] =>
    toFlat((truth.latents ?? {})['texture'] as Tensor)

  it('has the texture of the shape at agreement one and another texture at zero', () => {
    const agree = made(1)
    expect(textureOf(agree.truth)).toEqual(toFlat(agree.data.labels as Tensor))
    const clash = made(0)
    const labels = toFlat(clash.data.labels as Tensor)
    textureOf(clash.truth).forEach((t, i) => {
      expect(t).not.toBe(labels[i])
      expect([0, 1, 2]).toContain(t)
    })
  })

  it('has a texture that tells nothing about the shape at agreement one third', () => {
    const { data, truth } = made(1 / 3, 2, 3000)
    const labels = toFlat(data.labels as Tensor)
    const textures = textureOf(truth)
    const counts = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ]
    labels.forEach((l, i) => {
      const row = counts[l] as number[]
      row[textures[i] as number] = ((row[textures[i] as number] as number) ?? 0) + 1
    })
    // Pearson chi-square of the 3 by 3 table, 4 degrees of freedom: 18.5 is the 0.001 point.
    let chi = 0
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++) {
        const rowSum = (counts[a] as number[]).reduce((s, v) => s + v, 0)
        const colSum = counts.reduce((s, r) => s + (r[b] as number), 0)
        const expected = (rowSum * colSum) / 3000
        chi += (((counts[a] as number[])[b] as number) - expected) ** 2 / expected
      }
    expect(chi).toBeLessThan(18.5)
  })

  it('fills the shape and only the shape, with the mask and specs of the truth', () => {
    const { data, truth } = made(0.9, 3, 40)
    const mask = toFlat((truth.latents ?? {})['mask'] as Tensor)
    const px = toFlat(data.images)
    px.forEach((v, i) => {
      if ((mask[i] as number) === 0) expect(v).toBe(0)
      else expect(v).toBeGreaterThanOrEqual(0.3 * (mask[i] as number) - 1e-12)
    })
    const again = toFlat(renderShapes((truth.latents ?? {})['specs'] as Tensor, 24))
    again.forEach((v, i) => {
      expect(v).toBeCloseTo(mask[i] as number, 12)
    })
    expect(data.classes).toEqual([...SHAPE_KINDS])
  })

  it('is the same for the same key', () => {
    expect(toFlat(made(0.5, 4).data.images)).toEqual(toFlat(made(0.5, 4).data.images))
  })
})

describe('pairedShapes', () => {
  const made = (seed = 1, knobs: Record<string, number> = {}) =>
    generate(pairedShapes, { key: key(seed), knobs: { n: 1200, size: 24, noise: 0, ...knobs } })

  it('labels a pair 1 exactly when its two shapes are of the same kind, at the asked rate', () => {
    const { data, truth } = made(1)
    expect(data.images.shape).toEqual([1200, 24, 24, 2])
    const kinds = toArray((truth.latents ?? {})['kinds'] as Tensor) as number[][]
    const labels = toFlat(data.labels as Tensor)
    kinds.forEach(([a, b], i) => {
      expect(labels[i]).toBe(a === b ? 1 : 0)
    })
    const rate = labels.reduce((s, v) => s + v, 0) / labels.length
    expect(Math.abs(rate - 0.5)).toBeLessThan(0.05)
    expect(
      Math.abs(toFlat(made(2, { sameFraction: 0.9 }).data.labels as Tensor).reduce((s, v) => s + v, 0) / 1200 - 0.9),
    ).toBeLessThan(0.04)
  })

  it('draws each channel from its specs, and the shape overlap does not tell same from different', () => {
    const { data, truth } = made(3)
    const specs = (truth.latents ?? {})['specs'] as Tensor
    expect(specs.shape).toEqual([1200, 2, 6])
    const channels = [0, 1].map((c) => toFlat(renderShapes(sliceAxis(specs, 1, c, c + 1), 24)))
    const pixels = toFlat(data.images)
    pixels.forEach((v, i) => {
      expect(v).toBeCloseTo(channels[i % 2]?.[Math.floor(i / 2)] as number, 12)
    })
    const px = toArray(data.images) as number[][][][]
    const labels = toFlat(data.labels as Tensor)
    const overlap = [0, 0]
    const counts = [0, 0]
    px.forEach((image, i) => {
      let o = 0
      for (const row of image) for (const [a, b] of row as unknown as number[][]) o += (a as number) * (b as number)
      const label = labels[i] as number
      overlap[label] = (overlap[label] ?? 0) + o
      counts[label] = (counts[label] ?? 0) + 1
    })
    const same = (overlap[1] as number) / (counts[1] as number)
    const different = (overlap[0] as number) / (counts[0] as number)
    expect(Math.abs(same / different - 1)).toBeLessThan(0.1)
  })

  it('is the same for the same key', () => {
    expect(toFlat(made(5).data.images)).toEqual(toFlat(made(5).data.images))
  })
})
