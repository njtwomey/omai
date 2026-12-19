/**
 * The ECharts backend of the figure spec: a resolved figure turned into one ECharts option, for live charts in the
 * browser and for `chartToSvg`. Every decision is the spec's (colours, domains, ticks, rectangles, legend); this file
 * only translates, through the chart builders' layers and `panelParts`, so the axes look as every other chart's.
 */

import type { EChartsOption, SeriesOption } from 'echarts'
import { referenceLines } from '../charts/functions.ts'
import { band, lines } from '../charts/lines.ts'
import { imageSeries } from '../charts/matrices.ts'
import { type AxisSpec, chartFrame, type Layer, layer, panelParts } from '../charts/plot.ts'
import { points } from '../charts/points.ts'
import { chartToSvg } from '../svg/export.ts'
import { tokens } from '../theme/tokens.ts'
import {
  type ResolvedAxis,
  type ResolvedFigure,
  type ResolvedMark,
  type ResolvedPanel,
  resolveFigure,
} from './resolve.ts'
import type { FigureSpec } from './spec.ts'

// The layer of one resolved mark, in the builders' terms, with the colour the spec chose.
function layerOf(mark: ResolvedMark, panel: ResolvedPanel, mode: ResolvedFigure['mode']): Layer {
  switch (mark.kind) {
    case 'line':
      return lines(
        [
          {
            x: mark.x,
            y: mark.y,
            colour: mark.colour,
            width: mark.width,
            dash: mark.dash,
            opacity: mark.opacity,
            name: mark.key ?? '__line',
          },
        ],
        { mode },
      )
    case 'band':
      return band(
        [
          {
            x: mark.x,
            lower: mark.lower,
            upper: mark.upper,
            colour: mark.colour,
            opacity: mark.opacity,
            name: mark.key ?? '__band',
          },
        ],
        { mode },
      )
    case 'points':
      return points(
        [
          {
            x: mark.x,
            y: mark.y,
            colour: mark.colour,
            size: mark.size,
            opacity: mark.opacity,
            name: mark.key ?? '__points',
          },
        ],
        { mode },
      )
    case 'image': {
      const bar = panel.colourBar
      const series: SeriesOption[] = [imageSeries(mark.pixels, mark.x, mark.y, { opacity: mark.opacity })]
      if (bar === undefined) return layer(series, { x: mark.x, y: mark.y, tight: true })
      // A visual map needs a series to describe: an empty one after the image, as `heatmap` does.
      series.push({ type: 'scatter', name: '__colourbar', data: [], silent: true } as SeriesOption)
      return layer(
        series,
        { x: mark.x, y: mark.y, tight: true },
        {
          colourBar: {
            min: bar.min,
            max: bar.max,
            colours: bar.colours,
            target: 1,
            ...(bar.label === undefined ? {} : { label: bar.label }),
          },
        },
      )
    }
    case 'paths':
      return lines(
        mark.paths.map((p) => ({
          x: p.map((q) => q[0]),
          y: p.map((q) => q[1]),
          colour: mark.colour,
          width: mark.width,
          opacity: mark.opacity,
          name: '__paths',
        })),
        { mode },
      )
    case 'rule':
      return referenceLines(mark.x === undefined ? { y: [mark.y ?? 0] } : { x: [mark.x] }, {
        colour: mark.colour,
        dash: mark.dash,
        mode,
      })
  }
}

function axisSpec(a: ResolvedAxis): AxisSpec {
  return {
    scale: a.kind,
    limits: a.domain,
    show: a.showLabels,
    ...(a.label === undefined ? {} : { label: a.label }),
    ...(a.step === undefined ? {} : { ticks: { interval: a.step } }),
  }
}

// Legend icons in a 14 by 10 box: a bar for a line (the empty sub-paths at the corners hold the box, so the bar is not
// stretched to fill it), a filled square for a band, a dot for points.
const ICONS: Readonly<Record<'line' | 'band' | 'points', string>> = {
  line: 'path://M0 0L14 0L14 0ZM0 3L14 3L14 7L0 7ZM0 10L14 10L14 10Z',
  band: 'rect',
  points: 'circle',
}

/** Options of {@link specToECharts}. */
export interface EChartsSpecOptions {
  /** Tooltip trigger (default `item`). */
  readonly tooltip?: 'axis' | 'item' | false
}

/**
 * A figure spec (or a resolved one) as one ECharts option: a grid and axes per panel, placed and ticked as the spec
 * decided, the marks drawn by the chart builders in the spec's colours, panel titles, colour bars, one legend for the
 * figure with an icon by mark kind, and hover linked across the panels that share an x scale.
 *
 * @param spec - The figure spec, or the figure already resolved.
 * @param options - The tooltip trigger.
 * @returns The ECharts option.
 * @index function The ECharts backend: a figure spec as one ECharts option.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark, specToECharts } from 'omai-render/spec'
 * const o = specToECharts(figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [lineMark({ y: [0, 4] })] }] }))
 * [o.xAxis[0].min, o.yAxis[0].max] // => [-0.04, 4.16]
 * ```
 */
export function specToECharts(spec: FigureSpec | ResolvedFigure, options: EChartsSpecOptions = {}): EChartsOption {
  const r = 'kind' in spec ? resolveFigure(spec) : spec
  const fig = r.figure
  const mode = r.mode
  const t = tokens(mode)
  const grids: Record<string, unknown>[] = []
  const xAxes: Record<string, unknown>[] = []
  const yAxes: Record<string, unknown>[] = []
  const series: SeriesOption[] = []
  const visualMap: Record<string, unknown>[] = []
  const titles: Record<string, unknown>[] = []
  const byScale = new Map<string, number[]>()
  for (const panel of r.panels) {
    const parts = panelParts(
      panel.marks.map((m) => layerOf(m, panel, mode)),
      { mode, fontSize: r.fontSize, x: axisSpec(panel.x), y: axisSpec(panel.y) },
      panel.rect,
      grids.length,
      yAxes.length,
      series.length,
    )
    byScale.set(panel.x.scale, [...(byScale.get(panel.x.scale) ?? []), grids.length])
    // The rectangle is the spec's: ECharts 6 would otherwise shrink a grid to fit its labels inside the canvas.
    grids.push({ ...parts.grid, outerBoundsMode: 'none' })
    xAxes.push({ ...parts.xAxis })
    yAxes.push(...parts.yAxis.map((a) => ({ ...a })))
    series.push(...parts.series)
    visualMap.push(...parts.visualMap)
    if (panel.title !== undefined)
      titles.push({
        text: panel.title,
        left: panel.rect.x,
        top: Math.max(0, panel.rect.y - r.fontSize - 8),
        textStyle: { fontSize: r.fontSize + 1, fontWeight: 600, color: t.fg },
      })
  }
  const frame = chartFrame(
    { ...fig, mode },
    {
      ...(r.title === undefined ? {} : { title: r.title }),
      legend: false,
      ...(options.tooltip === undefined ? {} : { tooltip: options.tooltip }),
    },
  )
  const frameTitle = frame['title']
  const linked = [...byScale.values()].filter((g) => g.length > 1)
  const option: Record<string, unknown> = {
    ...frame,
    ...(titles.length > 0 || frameTitle !== undefined
      ? { title: [...(frameTitle === undefined ? [] : [frameTitle]), ...titles] }
      : {}),
    legend: {
      ...(frame['legend'] as Record<string, unknown>),
      show: r.legend.show,
      data: r.legend.entries.map((e) => ({
        name: e.label,
        icon: ICONS[e.icon],
        itemStyle: { color: e.colour, opacity: e.icon === 'band' ? 0.4 : 1, borderWidth: 0 },
      })),
      right: fig.padding.right,
      top: r.legend.top,
      itemWidth: 14,
      itemHeight: 10,
    },
    grid: grids,
    xAxis: xAxes,
    yAxis: yAxes,
    series,
    ...(visualMap.length > 0 ? { visualMap } : {}),
    ...(linked.length > 0 ? { axisPointer: { link: linked.map((g) => ({ xAxisIndex: g })) } } : {}),
  }
  return option as EChartsOption
}

/**
 * A figure spec drawn to SVG text through the ECharts backend and ECharts' server-side renderer (`chartToSvg`): the
 * picture a live chart of the spec shows, deterministic, in Node or the browser.
 *
 * @param spec - The figure spec, or the figure already resolved.
 * @returns The SVG text.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark, specToChartSvg } from 'omai-render/spec'
 * specToChartSvg(figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [lineMark({ y: [0, 1] })] }] })).startsWith('<svg') // => true
 * ```
 */
export function specToChartSvg(spec: FigureSpec | ResolvedFigure): string {
  const r = 'kind' in spec ? resolveFigure(spec) : spec
  return chartToSvg(specToECharts(r), { width: r.width, height: r.height, mode: r.mode })
}
