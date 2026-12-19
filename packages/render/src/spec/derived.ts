/**
 * Marks computed from data: a histogram's bins as rectangles (binned by omai-engine's `stats.histogram›, so the bin
 * rules, explicit edges, weights and densities are the engine's), and a grid of values as cells on two band scales with
 * their values written in them (a confusion matrix, a correlation matrix). They return ordinary marks, so they combine
 * with any other.
 */

import { type HistogramOptions, histogram } from 'omai-engine/stats'
import type { TensorLike } from 'omai-engine/tensor'
import { toFlat } from 'omai-engine/tensor'
import { grid2d, numbers } from '../charts/_data.ts'
import { formatNumber } from '../theme/format.ts'
import { indices } from './_scales.ts'
import { type RectMark, rectMark, type Values } from './spec.ts'

/** Options of {@link histogramMark}: the engine's binning, the bars' style and direction. */
export interface HistogramMarkOptions extends HistogramOptions {
  /** Normalise to a density that integrates to one (default false: counts). */
  readonly density?: boolean
  /** Accumulate the bins (default false). */
  readonly cumulative?: boolean
  /** Bins along y, bars growing to the right (a marginal histogram beside a scatter plot). */
  readonly horizontal?: boolean
  readonly key?: string
  readonly colour?: string
  /** Fill opacity (default 0.75). */
  readonly opacity?: number
  /** A gap in pixels between bins (default 0.5). */
  readonly gap?: number
}

/**
 * A histogram as a rectangle mark: one rectangle per bin, from zero to its count (or density), across the bin's edges.
 *
 * @param values - The data.
 * @param options - Bins, range, weights, density, cumulative, direction and style.
 * @returns The mark.
 * @index function A histogram of values as a figure-spec mark: `histogramMark(values, { bins: 20 })›.
 * @example
 * ```ts
 * import { histogramMark } from 'omai-render/spec'
 * const m = histogramMark([0, 1, 1, 2, 3], { bins: 3 })
 * [m.x0, m.x1, m.y1] // => [[0, 1, 2], [1, 2, 3], [1, 2, 2]]
 * ```
 */
export function histogramMark(values: Values, options: HistogramMarkOptions = {}): RectMark {
  const { density = false, cumulative = false } = options
  const h = histogram(values as TensorLike, {
    ...(options.bins === undefined ? {} : { bins: options.bins }),
    ...(options.range === undefined ? {} : { range: options.range }),
    ...(options.weights === undefined ? {} : { weights: options.weights }),
    density: density && !cumulative,
  })
  const edges = toFlat(h.edges)
  let counts = toFlat(h.counts)
  if (cumulative) {
    const total = counts.reduce((a, b) => a + b, 0)
    let acc = 0
    counts = counts.map((c) => {
      acc += c
      return density && total > 0 ? acc / total : acc
    })
  }
  const lo = edges.slice(0, -1)
  const hi = edges.slice(1)
  const zero = counts.map(() => 0)
  const across =
    options.horizontal === true ? { y0: lo, y1: hi, x0: zero, x1: counts } : { x0: lo, x1: hi, y0: zero, y1: counts }
  return rectMark({
    ...across,
    opacity: options.opacity ?? 0.75,
    gap: options.gap ?? 0.5,
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(options.colour === undefined ? {} : { colour: options.colour }),
  })
}

/** Options of {@link cellMark}. */
export interface CellMarkOptions {
  /** Write each cell's value (default true), with this writer (default three significant digits). */
  readonly labels?: boolean | ((value: number) => string)
  /** The colour scale (default `colour›). */
  readonly colourScale?: string
  /** Fill opacity (default 1). */
  readonly opacity?: number
  /** A gap in pixels between cells (default 1). */
  readonly gap?: number
}

/**
 * A grid of values (`[rows, cols]›) as cells: cell (r, c) covers column c of the x band scale and row r of the y band
 * scale (put row 0 at the top with `reverse› on the y scale), coloured by value, its value written in it. A cell that
 * is not finite is left empty.
 *
 * @param values - The grid.
 * @param options - Labels, colour scale, opacity and gap.
 * @returns The mark.
 * @index function A grid of values as labelled cells on two band scales: `cellMark(counts)›.
 * @example
 * ```ts
 * import { cellMark } from 'omai-render/spec'
 * const m = cellMark([[5, 1], [2, 7]])
 * [m.x0, m.y0, m.labels] // => [[-0.5, 0.5, -0.5, 0.5], [-0.5, -0.5, 0.5, 0.5], ['5', '1', '2', '7']]
 * ```
 */
export function cellMark(values: TensorLike, options: CellMarkOptions = {}): RectMark {
  const g = grid2d(values, 'cellMark')
  const flat = numbers(g.values)
  const cells = indices(g.rows * g.cols)
  const col = cells.map((k) => k % g.cols)
  const row = cells.map((k) => Math.floor(k / g.cols))
  const write = typeof options.labels === 'function' ? options.labels : (v: number) => formatNumber(v, { digits: 3 })
  return rectMark({
    x0: col.map((c) => c - 0.5),
    x1: col.map((c) => c + 0.5),
    y0: row.map((r) => r - 0.5),
    y1: row.map((r) => r + 0.5),
    values: flat,
    opacity: options.opacity ?? 1,
    gap: options.gap ?? 1,
    ...(options.colourScale === undefined ? {} : { colourScale: options.colourScale }),
    ...(options.labels === false ? {} : { labels: flat.map((v) => (Number.isFinite(v) ? write(v) : '')) }),
  })
}
