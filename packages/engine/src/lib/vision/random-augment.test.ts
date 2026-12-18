import { describe, expect, it } from 'vitest'
import { asGenerated, images } from '../data/index.ts'
import { key } from '../random/index.ts'
import { allclose, arange, item, mul, reshape, sum, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { withRandomResizedCrop } from './augmentations.ts'
import { AUGMENT_OPS, withMovedAffine, withMovedRandAugment, withTrivialAugment } from './random-augment.ts'

/** A dark 20 by 24 image with a bright 4 by 4 square whose box and mask are recorded. */
function square() {
  const pixels = Array.from({ length: 20 }, (_, y) =>
    Array.from({ length: 24 }, (_, x) => (x >= 8 && x < 12 && y >= 6 && y < 10 ? 1 : 0)),
  )
  return asGenerated(images([pixels], { boxes: [[[8, 6, 12, 10]]], boxLabels: [[3]], masks: [pixels] }))
}

/** The mean position of the mass of the first image, in continuous coordinates. */
function centroid(image: Tensor): [number, number] {
  const [, h = 0, w = 0] = image.shape
  const plane = reshape(image, [h, w]) as Tensor
  const total = item(sum(plane))
  const x = item(sum(mul(plane, arange(0, w)))) / total + 0.5
  const y = item(sum(mul(plane, reshape(arange(0, h), [h, 1])))) / total + 0.5
  return [x, y]
}

describe('annotations under random geometry', () => {
  it('move with the pixels under a random affine map', () => {
    for (let seed = 0; seed < 8; seed++) {
      const out = withMovedAffine(square(), {
        degrees: 40,
        translate: [0.1, 0.1],
        scale: [0.8, 1.3],
        shear: 15,
        key: key(seed),
      })
      const [m] = toArray(out.truth.latents?.['matrices'] as Tensor) as number[][][]
      const [a = [], b = []] = m ?? []
      const [cx, cy] = [
        (a[0] ?? 0) * 10 + (a[1] ?? 0) * 8 + (a[2] ?? 0),
        (b[0] ?? 0) * 10 + (b[1] ?? 0) * 8 + (b[2] ?? 0),
      ]
      const [x, y] = centroid(out.data.images)
      expect(Math.abs(x - cx)).toBeLessThan(0.1)
      expect(Math.abs(y - cy)).toBeLessThan(0.1)
      const box = toFlat(out.data.boxes?.[0] as Tensor) as number[]
      expect(((box[0] ?? 0) + (box[2] ?? 0)) / 2).toBeCloseTo(cx, 8)
      expect(((box[1] ?? 0) + (box[3] ?? 0)) / 2).toBeCloseTo(cy, 8)
      expect(toFlat(out.data.boxLabels?.[0] as Tensor)).toEqual([3])
      const mask = centroid(mul(out.data.masks as Tensor, 1) as Tensor)
      expect(Math.hypot(mask[0] - cx, mask[1] - cy)).toBeLessThan(0.5)
    }
  })

  it('keeps boxes and masks through a resized crop, and drops a box the crop misses', () => {
    const out = withRandomResizedCrop(square(), { size: [40, 48], scale: [1, 1], ratio: [1.2, 1.2], key: key(0) })
    expect(toArray(out.data.boxes?.[0] as Tensor)).toEqual([[16, 12, 24, 20]])
    expect(item(sum(out.data.masks as Tensor))).toBe(64)
    const corner = withRandomResizedCrop(square(), { size: 8, scale: [0.02, 0.02], ratio: [1, 1], key: key(5) })
    const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = toFlat(corner.truth.latents?.['cropBoxes'] as Tensor)
    const meets = x0 < 12 && x1 > 8 && y0 < 10 && y1 > 6
    expect(corner.data.boxes?.[0]?.shape[0]).toBe(meets ? 1 : 0)
  })
})

describe('the automatic policies', () => {
  const batch = asGenerated(images(reshape(mul(arange(0, 6 * 8 * 8 * 3), 1 / (6 * 8 * 8 * 3)), [6, 8, 8, 3])))

  it('repeat with the same key and stay in [0, 1]', () => {
    for (const policy of [withMovedRandAugment, withTrivialAugment]) {
      const once = policy(batch, { key: key(3) })
      expect(allclose(once.data.images, policy(batch, { key: key(3) }).data.images)).toBe(true)
      const values = toFlat(once.data.images)
      expect(values.every((v) => v >= 0 && v <= 1)).toBe(true)
    }
    const drawn = withMovedRandAugment(batch, { n: 40, magnitude: 30, key: key(1) })
    expect(new Set(toFlat(drawn.truth.latents?.['augmentOps'] as Tensor)).size).toBe(AUGMENT_OPS.length)
  })

  it('leaves the images alone at magnitude 0 except where an operation has none', () => {
    const still = withMovedRandAugment(batch, { n: 1, magnitude: 0, key: key(2) })
    const ops = toFlat(still.truth.latents?.['augmentOps'] as Tensor)
    const before = toArray(batch.data.images) as number[][][][]
    const after = toArray(still.data.images) as number[][][][]
    for (const [i, op] of ops.entries()) {
      const name = AUGMENT_OPS[op] ?? 'identity'
      // Shears, shifts, rotations and factor changes of 0, a threshold of 1 and 8 bits all leave the values.
      if (name !== 'autocontrast' && name !== 'equalize' && name !== 'posterize') {
        const was = before[i]?.flat(2) ?? []
        for (const [at, v] of (after[i]?.flat(2) ?? []).entries()) expect(v).toBeCloseTo(was[at] ?? 0, 10)
      }
    }
  })
})
