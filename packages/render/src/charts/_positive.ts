// Internal: the extent of the positive values of layers, which is what a log axis can show.

import type { Range } from '../figure/aspect.ts'
import { unionRange } from '../figure/limits.ts'
import type { Layer } from './plot.ts'

// The coordinate of a series point along a dimension: points are `[x, y, ...]` or `{ value: [x, y, ...] }`.
function coordinate(point: unknown, at: number): number | undefined {
  const pair = Array.isArray(point) ? point : (point as { value?: unknown } | null)?.value
  const v = Array.isArray(pair) ? pair[at] : undefined
  return typeof v === 'number' ? v : undefined
}

/**
 * The extent of the positive values of some layers along a dimension. A layer whose extent lies above zero gives its
 * extent. A layer that reaches zero or below gives the positive coordinates of its series' points; when they cannot be
 * read (a custom series), only its upper end, so a log axis never stretches down to a clamp of zero.
 *
 * @param layers - The layers.
 * @param dim - The dimension: `x` reads the first coordinate of a point, `y` the second.
 * @param extentOf - The extent of a layer along the axis (default its `extent[dim]`).
 * @returns The positive extent, or `undefined` when nothing is positive.
 */
export function positiveExtent(
  layers: readonly Layer[],
  dim: 'x' | 'y',
  extentOf: (l: Layer) => Range | undefined = (l) => l.extent[dim],
): Range | undefined {
  const at = dim === 'x' ? 0 : 1
  return unionRange(
    layers.map((l): Range | undefined => {
      const e = extentOf(l)
      if (e === undefined || !(e[1] > 0)) return undefined
      if (e[0] > 0) return e
      let lo = Number.POSITIVE_INFINITY
      let hi = Number.NEGATIVE_INFINITY
      for (const s of l.series) {
        const data = (s as { data?: unknown }).data
        if (!Array.isArray(data)) continue
        for (const p of data) {
          const v = coordinate(p, at)
          if (v === undefined || !(v > 0) || !Number.isFinite(v)) continue
          if (v < lo) lo = v
          if (v > hi) hi = v
        }
      }
      return lo <= hi ? [lo, hi] : [e[1], e[1]]
    }),
  )
}
