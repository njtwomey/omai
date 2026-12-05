// Raster helpers of the image generators: a shape as a membership test with its bounding box, polygons (even-odd rule) and regular
// polygons, the coverage of a pixel by 2 by 2 samples, and the scanline fill that writes a polygon's pixels without a test of every
// pixel of the image. Private: the generators are the public face, and `_raster.test.ts` checks the fill against the test.
import { maxOf, minOf } from '../base/index.ts'

/** A shape to rasterise: a membership test in pixel coordinates and its bounding box. */
export interface RasterShape {
  readonly inside: (x: number, y: number) => boolean
  readonly box: readonly [number, number, number, number]
}

/** The pixels (first, and one past the last) whose 2 by 2 samples can fall between `low` and `high`, with one pixel to spare. */
export function samplePixels(low: number, high: number, size: number): [number, number] {
  return [Math.max(0, Math.floor(low - 0.75) - 1), Math.min(size, Math.ceil(high - 0.25) + 2)]
}

/** Fraction of 2 by 2 sub-pixel samples inside a shape (light anti-aliasing). */
export function coverage(shape: RasterShape, px: number, py: number): number {
  let c = 0
  for (const dx of [0.25, 0.75]) for (const dy of [0.25, 0.75]) if (shape.inside(px + dx, py + dy)) c++
  return c / 4
}

/** A polygon by the even-odd rule: the crossings of the edges to the right of a point, in the arithmetic the scanline fill repeats. */
export function polygon(points: readonly (readonly [number, number])[]): RasterShape {
  const inside = (x: number, y: number) => {
    let odd = false
    for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
      const [xi, yi] = points[i] as readonly [number, number]
      const [xj, yj] = points[j] as readonly [number, number]
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) odd = !odd
    }
    return odd
  }
  const xs = points.map((p) => p[0])
  const ys = points.map((p) => p[1])
  return { inside, box: [minOf(xs), minOf(ys), maxOf(xs), maxOf(ys)] }
}

/** The corners of a regular polygon of `sides` corners around `(cx, cy)` at radius `r`, the first at `angle`. */
export function regular(cx: number, cy: number, r: number, sides: number, angle: number): [number, number][] {
  return Array.from({ length: sides }, (_, i) => {
    const t = angle + (2 * Math.PI * i) / sides
    return [cx + r * Math.cos(t), cy + r * Math.sin(t)] as [number, number]
  })
}

/** The first pixel whose centre `x + 0.5` is at or after `edge` (a pixel column or row, counted from the left or top). */
export function firstPixelAtOrAfter(edge: number): number {
  let x = Math.ceil(edge - 0.5)
  while (x + 0.5 < edge) x++
  while (x - 1 + 0.5 >= edge) x--
  return x
}

/**
 * Write `label` into every pixel of a `size` by `size` image (at `offset` in `into`) whose centre is inside the polygon, by
 * scanlines instead of a test of every pixel: the edges that cross a row's centre line give, in the arithmetic of {@link polygon}'s
 * test and sorted, the stretches of the row that are inside (from one crossing up to the next, as the test's parity), so the
 * pixels written are the ones that test accepts.
 */
export function paintPolygon(
  points: readonly (readonly [number, number])[],
  size: number,
  into: Int32Array,
  offset: number,
  label: number,
): void {
  const ys = points.map((p) => p[1])
  const first = Math.max(0, Math.floor(minOf(ys) - 0.5) - 1)
  const last = Math.min(size - 1, Math.ceil(maxOf(ys) - 0.5) + 1)
  const crossings: number[] = []
  for (let y = first; y <= last; y++) {
    const centre = y + 0.5
    crossings.length = 0
    for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
      const [xi, yi] = points[i] as readonly [number, number]
      const [xj, yj] = points[j] as readonly [number, number]
      if (yi > centre !== yj > centre) crossings.push(((xj - xi) * (centre - yi)) / (yj - yi) + xi)
    }
    crossings.sort((a, b) => a - b)
    for (let c = 0; c + 1 < crossings.length; c += 2) {
      const to = Math.min(size, firstPixelAtOrAfter(crossings[c + 1] as number))
      for (let x = Math.max(0, firstPixelAtOrAfter(crossings[c] as number)); x < to; x++)
        into[offset + y * size + x] = label
    }
  }
}
