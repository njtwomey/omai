/**
 * One-panel figures from the options every cartesian chart builder takes (`PlotOptions›): the bridge that lets the
 * builders of `charts/› draw through the figure spec, so the figure owns their colours, padding and legend. An axis
 * spec becomes a position scale (its label, limits, direction, grid, format and ticks), the aspect goes to the panel,
 * the legend, tooltip and zoom to the figure.
 */

import type { EChartsOption } from 'echarts'
import type { AxisSpec, PlotOptions } from '../charts/plot.ts'
import { figure as makeFigure } from '../figure/figure.ts'
import { defaultMode } from '../theme/tokens.ts'
import { specToECharts } from './echarts.ts'
import { type FigureSpec, figureSpec, type Mark, type PositionScale, type ScaleSpec } from './spec.ts'

/**
 * A chart builder's axis as a figure-spec position scale: its label, visibility, grid, direction, format and ticks, a
 * `category` axis as a band scale, and its limits (with `previous`, the range shown before, kept in reach when the
 * limits expand).
 *
 * @param axis - The axis spec.
 * @param previous - The range shown before.
 * @returns The scale.
 * @index function A chart builder's axis spec as a figure-spec position scale.
 * @example
 * ```ts
 * import { axisScale } from 'omai-render/spec'
 * axisScale({ label: 'class', scale: 'category', inverse: true }) // => { kind: 'band', label: 'class', reverse: true }
 * ```
 */
export function axisScale(axis?: AxisSpec, previous?: readonly [number, number]): PositionScale {
  const a = axis ?? {}
  const common = {
    ...(a.label === undefined ? {} : { label: a.label }),
    ...(a.show === undefined ? {} : { show: a.show }),
    ...(a.splitLine === undefined ? {} : { grid: a.splitLine }),
    ...(a.inverse === undefined ? {} : { reverse: a.inverse }),
    ...(a.format === undefined ? {} : { format: a.format }),
  }
  const t = a.ticks
  // The tick labels' turn and font, on any axis.
  const look = {
    ...(t?.rotate === undefined ? {} : { rotate: t.rotate }),
    ...(t?.fontSize === undefined ? {} : { size: t.fontSize }),
    ...(t?.fontFamily === undefined ? {} : { family: t.fontFamily }),
    ...(t?.fontWeight === undefined ? {} : { weight: t.fontWeight }),
  }
  const wrap = (o: object): { ticks?: object } => (Object.keys(o).length === 0 ? {} : { ticks: o })
  if (a.scale === 'category') {
    // ECharts' `interval` counts the labels skipped between shown ones; the spec's `every` counts one shown in so many.
    const every = t?.interval === undefined ? undefined : t.interval === 'auto' ? 'auto' : t.interval + 1
    return { kind: 'band', ...common, ...wrap({ ...look, ...(every === undefined ? {} : { every }) }) } as PositionScale
  }
  const step = typeof t?.interval === 'number' ? t.interval : undefined
  const ticks = wrap({ ...(step === undefined ? {} : { step }), ...look })
  const reach = {
    ...(a.limits === undefined ? {} : { limits: a.limits }),
    ...(previous === undefined || a.limits === undefined || Array.isArray(a.limits) ? {} : { include: [...previous] }),
  }
  const kind = a.scale === 'log' ? 'log' : a.scale === 'time' ? 'time' : 'linear'
  return { kind, ...common, ...ticks, ...reach } as PositionScale
}

/**
 * A one-panel figure spec of marks under a chart builder's options: the figure (or one in the options' mode), the
 * title, the x, y and secondary y axes as scales, the data aspect, and the legend (shown, unless the options say,
 * when more than one mark has a key), tooltip and zoom.
 *
 * @param marks - The marks, drawn in order.
 * @param options - The builder's plot options.
 * @param scales - Further scales (colour, size, shape) by name.
 * @returns The figure spec.
 * @index function A chart builder's plot options and marks as a one-panel figure spec.
 * @example
 * ```ts
 * import { lineMark, plotSpec } from 'omai-render/spec'
 * const spec = plotSpec([lineMark({ y: [1, 2] })], { x: { label: 'step', scale: 'log' } })
 * spec.scales.x // => { kind: 'log', label: 'step' }
 * ```
 */
export function plotSpec(
  marks: readonly Mark[],
  options: PlotOptions = {},
  scales: Readonly<Record<string, ScaleSpec>> = {},
): FigureSpec {
  const given = options.figure ?? makeFigure({ mode: options.mode ?? defaultMode })
  const fig = options.mode === undefined || options.mode === given.mode ? given : { ...given, mode: options.mode }
  const keys = new Set(marks.flatMap((m) => (m.key === undefined ? [] : [m.key])))
  const y2 = marks.some((m) => m.secondary === true)
  return figureSpec({
    figure: fig,
    ...(options.title === undefined ? {} : { title: options.title }),
    scales: {
      x: axisScale(options.x, options.previous?.x),
      y: axisScale(options.y, options.previous?.y),
      ...(y2 ? { y2: axisScale(options.y2, undefined) } : {}),
      ...scales,
    },
    panels: [
      {
        id: 'plot',
        marks,
        ...(options.aspect === undefined ? {} : { aspect: options.aspect }),
        ...(options.adjustable === undefined ? {} : { adjustable: options.adjustable }),
      },
    ],
    legend: options.legend ?? keys.size > 1,
    interaction: {
      ...(options.tooltip === undefined ? {} : { tooltip: options.tooltip }),
      ...(options.zoom === undefined ? {} : { zoom: options.zoom }),
    },
  })
}

/**
 * A one-panel chart of marks under a chart builder's options, drawn by the spec's ECharts backend: what the builders
 * of `charts/› that go through the figure spec return.
 *
 * @param marks - The marks, drawn in order.
 * @param options - The builder's plot options.
 * @param scales - Further scales (colour, size, shape) by name.
 * @returns The ECharts option.
 * @index function Marks under a chart builder's plot options, as an ECharts option.
 * @example
 * ```ts
 * import { lineMark, plotChart } from 'omai-render/spec'
 * const o = plotChart([lineMark({ y: [1, 2], key: 'a' }), lineMark({ y: [2, 1], key: 'b' })])
 * o.legend.data.map((d) => d.name) // => ['a', 'b']
 * ```
 */
export function plotChart(
  marks: readonly Mark[],
  options: PlotOptions = {},
  scales: Readonly<Record<string, ScaleSpec>> = {},
): EChartsOption {
  return specToECharts(plotSpec(marks, options, scales))
}
