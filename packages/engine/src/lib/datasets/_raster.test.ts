import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import {
  coverage,
  firstPixelAtOrAfter,
  paintPolygon,
  polygon,
  type RasterShape,
  regular,
  samplePixels,
} from './_raster.ts'

// The scanline fill of a polygon against the test it replaces: every pixel of a random image, whose centre the even-odd test
// `polygon(points).inside(x + 0.5, y + 0.5)` accepts, is written, and no other (corners on pixel centres and edges, polygons
// that run out of the image, self-intersecting ones and a label that overwrites an earlier one included). And the pixels of a
// shape's box are all the pixels with any coverage.

/** The pixels of a `size` by `size` image a polygon holds, by testing every pixel. */
function byTest(points: readonly (readonly [number, number])[], size: number): number[] {
  const shape = polygon(points)
  const out: number[] = []
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) out.push(shape.inside(x + 0.5, y + 0.5) ? 1 : 0)
  return out
}

const point = fc.tuple(fc.double({ min: -4, max: 36, noNaN: true }), fc.double({ min: -4, max: 36, noNaN: true }))
/** Corners on half-integers (the generators' grid), where pixel centres and edges meet. */
const onGrid = fc.tuple(
  fc.integer({ min: -4, max: 36 }).map((v) => v + 0.5),
  fc.integer({ min: -4, max: 36 }).map((v) => v + 0.5),
)
const polygons = fc.oneof(
  fc.array(point, { minLength: 3, maxLength: 7 }),
  fc.array(onGrid, { minLength: 3, maxLength: 7 }),
  fc.tuple(onGrid, onGrid).map(([[x0, y0], [x1, y1]]): [number, number][] => [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ]),
)

describe('paintPolygon', () => {
  it('writes the pixels the even-odd test accepts and no others, over random polygons', () => {
    fc.assert(
      fc.property(polygons, fc.integer({ min: 1, max: 32 }), (points, size) => {
        const into = new Int32Array(size * size)
        paintPolygon(points as [number, number][], size, into, 0, 1)
        expect(Array.from(into)).toEqual(byTest(points, size))
      }),
      { numRuns: 400 },
    )
  })

  it('a later label overwrites an earlier one where they overlap, and an offset picks the image', () => {
    const into = new Int32Array(2 * 6 * 6)
    paintPolygon(
      [
        [0.5, 0.5],
        [4.5, 0.5],
        [4.5, 4.5],
        [0.5, 4.5],
      ],
      6,
      into,
      36,
      1,
    )
    paintPolygon(
      [
        [2.5, 2.5],
        [5.5, 2.5],
        [5.5, 5.5],
        [2.5, 5.5],
      ],
      6,
      into,
      36,
      2,
    )
    expect(Array.from(into.subarray(0, 36)).every((v) => v === 0)).toBe(true)
    const rows = Array.from({ length: 6 }, (_, y) => Array.from(into.subarray(36 + 6 * y, 36 + 6 * y + 6)).join(''))
    // A rectangle holds its first row and column of pixel centres and not its last: x and y from 0 to 3 and from 2 to 4.
    expect(rows).toEqual(['111100', '111100', '112220', '112220', '002220', '000000'])
  })

  it('a polygon outside the image, or with no area, writes nothing', () => {
    const into = new Int32Array(16)
    paintPolygon(
      [
        [10.5, 10.5],
        [14.5, 10.5],
        [12.5, 14.5],
      ],
      4,
      into,
      0,
      1,
    )
    paintPolygon(
      [
        [1.5, 1.5],
        [3.5, 1.5],
        [2.5, 1.5],
      ],
      4,
      into,
      0,
      1,
    )
    expect(into.every((v) => v === 0)).toBe(true)
  })
})

describe('firstPixelAtOrAfter', () => {
  it('is the first pixel whose centre is not before the edge', () => {
    fc.assert(
      fc.property(fc.double({ min: -50, max: 50, noNaN: true }), (edge) => {
        const x = firstPixelAtOrAfter(edge)
        expect(x + 0.5 >= edge).toBe(true)
        expect(x - 1 + 0.5 >= edge).toBe(false)
      }),
      { numRuns: 500 },
    )
    expect(firstPixelAtOrAfter(2.5)).toBe(2)
    expect(firstPixelAtOrAfter(2.5000000001)).toBe(3)
  })
})

describe('samplePixels', () => {
  it('holds every pixel with any coverage by a polygon, a regular polygon or a circle', () => {
    fc.assert(
      fc.property(
        fc.record({
          cx: fc.double({ min: 0, max: 40, noNaN: true }),
          cy: fc.double({ min: 0, max: 40, noNaN: true }),
          r: fc.double({ min: 0.5, max: 14, noNaN: true }),
          sides: fc.constantFrom(0, 3, 4, 5),
          angle: fc.double({ min: 0, max: 7, noNaN: true }),
          size: fc.integer({ min: 4, max: 40 }),
        }),
        ({ cx, cy, r, sides, angle, size }) => {
          const shape: RasterShape =
            sides === 0
              ? { inside: (x, y) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r, box: [cx - r, cy - r, cx + r, cy + r] }
              : polygon(regular(cx, cy, r, sides, angle))
          const [x0, x1] = samplePixels(shape.box[0], shape.box[2], size)
          const [y0, y1] = samplePixels(shape.box[1], shape.box[3], size)
          for (let y = 0; y < size; y++)
            for (let x = 0; x < size; x++)
              if (coverage(shape, x, y) > 0) expect(x >= x0 && x < x1 && y >= y0 && y < y1).toBe(true)
        },
      ),
      { numRuns: 200 },
    )
  })
})
