import { describe, expect, it } from 'vitest'
import { asGenerated, images } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { encodeState, iterate, observedRun, runAlgorithm } from '../trace/index.ts'
import {
  affineMatrix,
  augmentOperations,
  randAugmentAlgorithm,
  randAugmentChannels,
  warpBoxes,
  withRandAugment,
  withRandomAffine,
} from './index.ts'

const H = 32
const W = 40

/** A picture of one bright rectangle per image, with its box and a mask of it. */
function rectangles(n: number) {
  const corner = (i: number): [number, number, number, number] => [
    12 + (i % 3),
    9 + (i % 4),
    24 + (i % 5),
    19 + (i % 2),
  ]
  const inside = (i: number, r: number, c: number): number => {
    const [x0, y0, x1, y1] = corner(i)
    return c >= x0 && c < x1 && r >= y0 && r < y1 ? 1 : 0
  }
  const picture = (i: number) =>
    Array.from({ length: H }, (_, r) => Array.from({ length: W }, (_, c) => inside(i, r, c)))
  return asGenerated(
    images(
      Array.from({ length: n }, (_, i) => picture(i)),
      {
        boxes: Array.from({ length: n }, (_, i) => [corner(i)]),
        boxLabels: Array.from({ length: n }, (_, i) => [i % 3]),
        masks: Array.from({ length: n }, (_, i) => picture(i)),
      },
    ),
  )
}

/** The upright box around the bright pixels of image `i`, at their edges. */
function brightBox(pixels: Tensor, i: number): [number, number, number, number] {
  const [, h = 0, w = 0] = pixels.shape
  const flat = toFlat(pixels) as number[]
  let [x0, y0, x1, y1] = [w, h, 0, 0]
  for (let r = 0; r < h; r++)
    for (let c = 0; c < w; c++)
      if ((flat[(i * h + r) * w + c] as number) > 0.5) {
        x0 = Math.min(x0, c)
        y0 = Math.min(y0, r)
        x1 = Math.max(x1, c + 1)
        y1 = Math.max(y1, r + 1)
      }
  return [x0, y0, x1, y1]
}

const boxOf = (boxes: readonly Tensor[] | undefined, i: number): number[] => toFlat(boxes?.[i] as Tensor) as number[]

describe('random affine', () => {
  const data = rectangles(12)
  const options = { degrees: 40, translate: [0.15, 0.15], scale: [0.7, 1.2], shear: 10, key: key(3) } as const

  it('moves every box with its pixels', () => {
    const out = withRandomAffine(data, options)
    for (let i = 0; i < 12; i++) {
      const seen = brightBox(out.data.images, i)
      const box = boxOf(out.data.boxes, i)
      // A pixel at a corner of the rotated rectangle may fall under one half, so the box can be up to 2 pixels wider.
      seen.forEach((v, k) => {
        expect(Math.abs(v - (box[k] as number))).toBeLessThanOrEqual(2)
      })
    }
  })

  it('moves the mask with the pixels', () => {
    const out = withRandomAffine(data, options)
    const pixels = toFlat(out.data.images) as number[]
    const mask = toFlat(out.data.masks as Tensor) as number[]
    const differ = mask.filter((v, j) => v !== ((pixels[j] as number) > 0.5 ? 1 : 0)).length
    expect(differ / mask.filter((v) => v === 1).length).toBeLessThan(0.1)
  })

  it('is exact for a whole shift and leaves an image alone when not drawn', () => {
    const shifted = withRandomAffine(data, { translate: [0.2, 0], key: key(5) })
    const moves = toArray(shifted.truth.latents?.['translations'] as Tensor) as number[][]
    for (let i = 0; i < 12; i++) {
      const before = boxOf(data.data.boxes, i)
      const [tx = 0] = moves[i] ?? []
      expect(boxOf(shifted.data.boxes, i)).toEqual(before.map((v, k) => (k % 2 === 0 ? v + tx : v)))
      expect(brightBox(shifted.data.images, i)).toEqual(boxOf(shifted.data.boxes, i))
    }
    const same = withRandomAffine(data, { ...options, p: 0 })
    expect(toArray(same.data.images)).toEqual(toArray(data.data.images))
  })

  it('gives the same pictures for the same key and others for another', () => {
    const first = withRandomAffine(data, options)
    expect(toFlat(withRandomAffine(data, options).data.images)).toEqual(toFlat(first.data.images))
    expect(toFlat(withRandomAffine(data, { ...options, key: key(4) }).data.images)).not.toEqual(
      toFlat(first.data.images),
    )
  })

  it('drops the boxes that leave the picture, with their labels', () => {
    const boxes = [
      [0, 0, 4, 4],
      [10, 10, 20, 20],
      [28, 0, 40, 10],
    ]
    const moved = warpBoxes(boxes, affineMatrix([32, 40], { translate: [34, 0] }), [32, 40])
    expect(moved.kept).toEqual([0])
    expect(toArray(moved.boxes)).toEqual([[34, 0, 38, 4]])
    // The middle box keeps a fifth of itself at this shift.
    const right = affineMatrix([32, 40], { translate: [28, 0] })
    expect(warpBoxes(boxes, right, [32, 40]).kept).toEqual([0, 1])
    expect(warpBoxes(boxes, right, [32, 40], { minVisibility: 0.5 }).kept).toEqual([0])
  })

  it('refuses ranges that make no sense', () => {
    expect(() => withRandomAffine(data, { scale: [2, 1], key: key(0) })).toThrow(/ranges/)
    expect(() => withRandomAffine(data, { p: 2, key: key(0) })).toThrow(/ranges/)
  })
})

describe('RandAugment', () => {
  const data = rectangles(6)

  it('records the operation and strength of every step for every image', () => {
    const out = withRandAugment(data, { operations: 3, key: key(1) })
    const operations = out.truth.latents?.['operations'] as string[][]
    expect(operations).toHaveLength(6)
    expect(operations.every((o) => o.length === 3 && o.every((name) => name in augmentOperations))).toBe(true)
    expect(new Set(operations.flat()).size).toBeGreaterThan(4)
    const magnitudes = out.truth.latents?.['magnitudes'] as Tensor
    expect(magnitudes.shape).toEqual([6, 3])
    expect(toFlat(withRandAugment(data, { operations: 3, key: key(1) }).data.images)).toEqual(toFlat(out.data.images))
  })

  it('moves boxes with the geometric operations', () => {
    const out = withRandAugment(data, {
      operations: 2,
      magnitude: 20,
      choices: ['rotate', 'translateX', 'translateY', 'shearX', 'shearY'],
      key: key(2),
    })
    const kept = out.truth.latents?.['keptBoxes'] as number[][]
    for (let i = 0; i < 6; i++) {
      if (kept[i]?.length === 0) continue
      const box = boxOf(out.data.boxes, i)
      const seen = brightBox(out.data.images, i)
      // Two warps in a row take the upright box of an upright box, which may be larger than the pixels.
      expect(seen[0]).toBeGreaterThanOrEqual((box[0] as number) - 2)
      expect(seen[1]).toBeGreaterThanOrEqual((box[1] as number) - 2)
      expect(seen[2]).toBeLessThanOrEqual((box[2] as number) + 2)
      expect(seen[3]).toBeLessThanOrEqual((box[3] as number) + 2)
    }
  })

  it('leaves boxes where they are when only colours change', () => {
    const out = withRandAugment(data, { choices: ['brightness', 'contrast', 'solarize'], key: key(6) })
    for (let i = 0; i < 6; i++) expect(boxOf(out.data.boxes, i)).toEqual(boxOf(data.data.boxes, i))
  })

  it('steps one operation at a time, writes the pictures and resumes from a saved state', () => {
    const options = { operations: 3, key: key(8) }
    const algorithm = randAugmentAlgorithm(data, options)
    const states = Array.from(iterate(algorithm, { seed: 0, maxSteps: 3 }))
    expect(states.map((s) => s.state.step)).toEqual([0, 1, 2, 3])
    const saved = JSON.parse(JSON.stringify(encodeState(algorithm, states[1]?.state as never)))
    const resumed = runAlgorithm(algorithm, {
      seed: 0,
      maxSteps: 3,
      start: { step: 1, state: saved, serialised: true },
    })
    expect(toFlat(resumed.state.items[0]?.image as Tensor)).toEqual(toFlat(states[3]?.state.items[0]?.image as Tensor))
    const seen = observedRun(algorithm, randAugmentChannels, 'all', { maxSteps: 3 }).observed
    expect(seen['augment/operation'].values).toHaveLength(3)
    expect(seen['augment/images'].values.map((t) => t.shape)).toEqual([
      [6, H, W, 1],
      [6, H, W, 1],
      [6, H, W, 1],
    ])
    expect(seen['augment/boxes'].values[0]?.shape[1]).toBe(5)
    const whole = withRandAugment(data, options)
    expect(toFlat(seen['augment/images'].values[2] as Tensor)).toEqual(toFlat(whole.data.images))
  })

  it('refuses a level outside the bins and an unknown operation', () => {
    expect(() => randAugmentAlgorithm(data, { magnitude: 31, key: key(0) })).toThrow(/levels/)
    expect(() => randAugmentAlgorithm(data, { choices: ['blur' as never], key: key(0) })).toThrow(/no operation blur/)
  })
})
