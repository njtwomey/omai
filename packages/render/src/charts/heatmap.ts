/**
 * A heatmap as a figure spec: a gridded field painted on a sequential (or, with a centre, diverging) colour scale with
 * its colour bar, and the hover text of its cells as transparent rectangles over it. Drawn by `SpecChart`, a drag
 * along the colour bar selects a range of values through the link store and the field dims the values outside it.
 */

import type { EChartsOption } from 'echarts'
import { arange, type TensorLike, toFlat } from 'omai-engine/tensor'
import { extentOf } from '../figure/limits.ts'
import { specToECharts } from '../spec/echarts.ts'
import { plotSpec } from '../spec/plot.ts'
import { type FigureSpec, fieldMark, type Mark, rectMark, type ScaleSpec } from '../spec/spec.ts'
import { axisCoords, grid2d, modeOf } from './_data.ts'
import type { HeatmapOptions } from './matrices.ts'
import type { PlotOptions } from './plot.ts'

/**
 * A heatmap of a gridded field (smooth by default) with its colour bar, as a figure spec: the field on the scale
 * `colour`, row 0 at the bottom, and with `cellText` a transparent rectangle per cell carrying its hover text. Drawn
 * by `SpecChart`, a drag along the bar selects a range of values (the link store's `colourRange`) and a click on the
 * bar clears it. Uneven column or row coordinates are drawn evenly between the first and the last.
 *
 * @param z - Values `[rows, cols]`.
 * @param heat - Heatmap options (coordinates, smoothing, ramp, range, centre, levels, colour bar, cell text).
 * @param options - Plot options.
 * @returns The figure spec.
 * @index function A heatmap of a 2-D array as a figure spec, its colour bar selectable.
 * @example
 * ```ts
 * import { heatmapSpec } from 'omai-render/charts'
 * const spec = heatmapSpec([[0, 1], [2, 3]], { cellText: (v) => `${v}` })
 * spec.panels[0].marks.map((m) => m.kind) // => ['field', 'rects']
 * spec.scales['colour'].kind // => 'sequential'
 * ```
 */
export function heatmapSpec(z: TensorLike, heat: HeatmapOptions = {}, options: PlotOptions = {}): FigureSpec {
  const g = grid2d(z, 'heatmap')
  const xs = axisCoords(heat.x, g.cols)
  const ys = axisCoords(heat.y, g.rows)
  const first = (v: readonly number[]): number => v[0] ?? 0
  const last = (v: readonly number[]): number => v[v.length - 1] ?? 0
  const domain = heat.range ?? extentOf(g.values) ?? [0, 1]
  const bar = heat.colourBar === false ? { bar: 'none' as const } : {}
  const common = {
    domain,
    ...(heat.ramp === undefined ? {} : { ramp: heat.ramp }),
    ...(heat.label === undefined ? {} : { label: heat.label }),
    ...bar,
  }
  const colour: ScaleSpec =
    heat.centre === undefined
      ? { kind: 'sequential', ...common }
      : { kind: 'diverging', ...common, centre: heat.centre }
  const marks: Mark[] = [
    fieldMark({
      x: [first(xs), last(xs)],
      y: [first(ys), last(ys)],
      values: z,
      colourScale: 'colour',
      ...(heat.smooth === undefined ? {} : { smooth: heat.smooth }),
      ...(heat.levels === undefined ? {} : { levels: heat.levels }),
      ...(heat.opacity === undefined ? {} : { opacity: heat.opacity }),
    }),
  ]
  const text = heat.cellText
  if (text !== undefined) {
    // One rectangle per cell, row by row from the bottom, as wide and tall as the spacing of the grid.
    const dx = g.cols > 1 ? (last(xs) - first(xs)) / (g.cols - 1) : 1
    const dy = g.rows > 1 ? (last(ys) - first(ys)) / (g.rows - 1) : 1
    const cells = toFlat(arange(g.rows * g.cols))
    const col = (i: number): number => i % g.cols
    const row = (i: number): number => Math.floor(i / g.cols)
    const cx = (i: number): number => first(xs) + col(i) * dx
    const cy = (i: number): number => first(ys) + row(i) * dy
    // A smooth field ends at its first and last nodes, a field of cells half a cell beyond: the cells stay inside it.
    const blocky = heat.smooth === 'cells' || g.rows < 2 || g.cols < 2
    const within = (v: number, lo: number, hi: number): number => (blocky ? v : Math.min(Math.max(v, lo), hi))
    const inX = (v: number): number => within(v, first(xs), last(xs))
    const inY = (v: number): number => within(v, first(ys), last(ys))
    marks.push(
      rectMark({
        x0: cells.map((i) => inX(cx(i) - dx / 2)),
        x1: cells.map((i) => inX(cx(i) + dx / 2)),
        y0: cells.map((i) => inY(cy(i) - dy / 2)),
        y1: cells.map((i) => inY(cy(i) + dy / 2)),
        opacity: 0,
        tooltip: cells.map((i) => text(g.values[i] ?? Number.NaN, row(i), col(i), xs[col(i)] ?? 0, ys[row(i)] ?? 0)),
      }),
    )
  }
  const mode = heat.mode ?? modeOf(options)
  return plotSpec(marks, { ...options, mode }, { colour })
}

/**
 * A heatmap chart of a gridded field (smooth by default) with its colour bar: {@link heatmapSpec} drawn by the ECharts
 * backend. For the live colour-bar selection, draw the spec with `SpecChart`.
 *
 * @param z - Values `[rows, cols]`.
 * @param heat - Heatmap options (coordinates, smoothing, ramp, range, colour bar, cell text).
 * @param options - Plot options.
 * @returns The ECharts option.
 * @index function A heatmap of a 2-D array: `heatmapChart(z)`.
 * @example
 * ```ts
 * import { heatmapChart } from 'omai-render/charts'
 * heatmapChart([[0, 1], [2, 3]], { smooth: 'cells' }).xAxis[0].min // => -0.5
 * ```
 */
export function heatmapChart(z: TensorLike, heat: HeatmapOptions = {}, options: PlotOptions = {}): EChartsOption {
  return specToECharts(heatmapSpec(z, heat, options))
}
