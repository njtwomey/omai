import { describe, expect, it } from 'vitest'
import { asGenerated, images } from '../data/index.ts'
import { type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { warpBoxes } from './affine.ts'
import { coverCrop, cropToShape, letterbox, resizeShorterSide, withImageShape } from './letterbox.ts'

/** A dark picture with one bright rectangle, its box and its mask. */
function planted(h: number, w: number, box: readonly [number, number, number, number]) {
  const [x0, y0, x1, y1] = box
  const pixels = Array.from({ length: h }, (_, r) =>
    Array.from({ length: w }, (_, c) => (c >= x0 && c < x1 && r >= y0 && r < y1 ? 1 : 0)),
  )
  return { pixels, mask: pixels.map((row) => row.map((v) => 2 * v)), box: [...box] }
}

function first<T>(items: readonly T[] | undefined): T {
  const [item] = items ?? []
  if (item === undefined) throw new Error('nothing to take')
  return item
}

/** The box around the pixels that pass. */
function around(rows: readonly (readonly number[])[], passes: (v: number) => boolean): number[] {
  const found = rows.flatMap((row, r) => row.flatMap((v, c) => (passes(v) ? [[c, r] as const] : [])))
  const xs = found.map((p) => p[0])
  const ys = found.map((p) => p[1])
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs) + 1, Math.max(...ys) + 1]
}

describe('pictures brought to a shape', () => {
  it.each([
    { mode: 'letterbox' as const, size: [48, 48] },
    { mode: 'letterbox' as const, size: [20, 30] },
    { mode: 'cover' as const, size: [32, 32] },
    { mode: 'cover' as const, size: [60, 90] },
    { mode: 'crop' as const, size: [30, 30] },
    { mode: 'crop' as const, size: [50, 70] },
  ])('moves boxes and masks with the pixels: $mode to $size', ({ mode, size }) => {
    const [oh, ow] = size as [number, number]
    const d = planted(40, 56, [20, 14, 36, 26])
    const input = asGenerated(images([d.pixels], { boxes: [[d.box]], boxLabels: [[3]], masks: [d.mask] }))
    const out = withImageShape(input, { size: [oh, ow], mode }).data
    expect(out.images.shape).toEqual([1, oh, ow, 1])
    const picture = first(toArray(out.images) as number[][][][]).map((row) => row.map((v) => v[0] as number))
    const box = first(toArray(first(out.boxes)) as number[][])
    const bright = around(picture, (v) => v > 0.5)
    const masked = around(first(toArray(out.masks as Tensor) as number[][][]), (v) => v === 2)
    for (let k = 0; k < 4; k++) {
      expect(Math.abs((bright[k] as number) - (box[k] as number))).toBeLessThanOrEqual(1)
      expect(Math.abs((masked[k] as number) - (box[k] as number))).toBeLessThanOrEqual(1)
    }
    expect(toArray(first(out.boxLabels))).toEqual([3])
  })

  it('pads a letterbox with the fill and keeps the proportions', () => {
    const out = letterbox(planted(10, 30, [0, 0, 30, 10]).pixels, [30, 30], { fill: 0.5 })
    expect(out.content).toEqual([10, 0, 10, 30])
    const rows = toArray(out.image) as number[][]
    expect(rows[9]).toEqual(Array.from({ length: 30 }, () => 0.5))
    expect(rows[10]).toEqual(Array.from({ length: 30 }, () => 1))
    expect(rows[20]).toEqual(Array.from({ length: 30 }, () => 0.5))
    expect(toArray(warpBoxes([[0, 0, 30, 10]], out.matrix, [30, 30]).boxes)).toEqual([[0, 10, 30, 20]])
  })

  it('drops the boxes a crop cuts away, or cuts too far', () => {
    const d = planted(20, 40, [0, 0, 4, 4])
    const input = asGenerated(
      images([d.pixels], {
        boxes: [
          [
            [0, 0, 4, 4],
            [8, 4, 20, 12],
            [16, 4, 24, 12],
          ],
        ],
        boxLabels: [[0, 1, 2]],
      }),
    )
    const cut = withImageShape(input, { size: [20, 20], mode: 'crop' })
    expect(cut.truth.latents?.['keptBoxes']).toEqual([[1, 2]])
    expect(toArray(first(cut.data.boxLabels))).toEqual([1, 2])
    expect(toArray(first(cut.data.boxes))).toEqual([
      [0, 4, 10, 12],
      [6, 4, 14, 12],
    ])
    const strict = withImageShape(input, { size: [20, 20], mode: 'crop', minVisibility: 0.9 })
    expect(strict.truth.latents?.['keptBoxes']).toEqual([[2]])
  })

  it('moves the window with the centering', () => {
    const row = [[1, 2, 3, 4, 5, 6]]
    expect(toArray(cropToShape(row, [1, 2], { centering: [0, 0] }).image)).toEqual([[1, 2]])
    expect(toArray(cropToShape(row, [1, 2], { centering: [1, 0] }).image)).toEqual([[5, 6]])
    expect(toArray(coverCrop(row, [1, 2], { method: 'nearest', centering: [1, 0.5] }).image)).toEqual([[5, 6]])
    expect(toArray(letterbox([[1]], [1, 3], { method: 'nearest', centering: [1, 0] }).image)).toEqual([[0, 0, 1]])
  })

  it('keeps colour channels and the matrix of what it did', () => {
    const colour = tensor([[[0.1, 0.2, 0.3]]])
    const out = letterbox(colour, [3, 3], { method: 'nearest' })
    expect(out.image.shape).toEqual([3, 3, 3])
    expect(toFlat(out.image)).toHaveLength(27)
    expect(toArray(out.matrix)).toEqual([
      [3, 0, 0],
      [0, 3, 0],
      [0, 0, 1],
    ])
  })

  it('resizes the shorter side as torchvision does, the longer one rounded down and held under maxSize', () => {
    // torchvision 0.29.1: F.resize(torch.zeros(1, h, w), side, max_size=m, antialias=True).shape
    const cases: [number, number, number, number | undefined, number[]][] = [
      [4, 6, 2, undefined, [2, 3]],
      [6, 4, 3, undefined, [4, 3]],
      [5, 7, 3, undefined, [3, 4]],
      [4, 6, 2, 3, [2, 3]],
      [4, 12, 2, 5, [1, 5]],
      [3, 9, 4, 8, [2, 8]],
    ]
    for (const [h, w, side, maxSize, shape] of cases) {
      const out = resizeShorterSide(tensor(Array.from({ length: h }, () => Array.from({ length: w }, () => 0))), side, {
        ...(maxSize === undefined ? {} : { maxSize }),
      })
      expect(out.image.shape).toEqual(shape)
      expect(out.content).toEqual([0, 0, ...shape])
    }
    // the pixels of torchvision's antialiased bilinear resize of arange(24) as 4 by 6, to side 2
    const ramp = tensor(Array.from({ length: 4 }, (_, r) => Array.from({ length: 6 }, (_, c) => 6 * r + c)))
    const out = resizeShorterSide(ramp, 2)
    const want = [5, 6.785714285714286, 8.571428571428571, 14.428571428571427, 16.21428571428571, 18]
    const got = Array.from(toFlat(out.image) as ArrayLike<number>)
    expect(Math.max(...got.map((v, i) => Math.abs(v - (want[i] as number))))).toBeLessThan(1e-12)
    expect(toArray(out.matrix)).toEqual([
      [0.5, 0, 0],
      [0, 0.5, 0],
      [0, 0, 1],
    ])
    expect(() => resizeShorterSide(ramp, 0)).toThrow(/side/)
    expect(() => resizeShorterSide(ramp, 2, { maxSize: 2 })).toThrow(/maxSize/)
  })

  it('rejects a bad shape, size, centering or mode', () => {
    expect(() => letterbox([1, 2], [2, 2])).toThrow(/images are/)
    expect(() => coverCrop([[1]], [0, 2])).toThrow(/positive whole numbers/)
    expect(() => cropToShape([[1]], [1, 1], { centering: [2, 0] })).toThrow(/from 0 to 1/)
    const input = asGenerated(images([[[1]]]))
    expect(() => withImageShape(input, { size: [1, 1], mode: 'stretch' as 'crop' })).toThrow(/no mode/)
  })
})
