/**
 * The ECharts backend of the figure spec: a resolved figure turned into one ECharts option, for live charts in the
 * browser and for `chartToSvg`. Every decision is the spec's (colours, domains, ticks, rectangles, legend, colour bars);
 * this file only translates: curves, bands, images and rules through the chart builders' layers and `panelParts`, so
 * the axes look as every other chart's; points, rectangles, error bars, text, arrows and spans as series of its own;
 * colour bars and text cells as graphic elements placed where the spec put them.
 */

import type { EChartsOption, SeriesOption } from 'echarts'
import { dashType } from '../charts/_data.ts'
import { imageSeries } from '../charts/matrices.ts'
import { type AxisSpec, chartFrame, type Layer, layer, panelParts } from '../charts/plot.ts'
import { SYMBOLS } from '../charts/symbols.ts'
import { chartToSvg, svgDataUrl } from '../svg/export.ts'
import { escapeXml, sceneToSvg } from '../svg/svg.ts'
import { builtIn } from '../theme/_built.ts'
import { formatNumber } from '../theme/format.ts'
import { tokens } from '../theme/tokens.ts'
import {
  barSelection,
  type LegendEntry,
  type ResolvedAxis,
  type ResolvedFigure,
  type ResolvedMark,
  type ResolvedPanel,
  resolveFigure,
} from './resolve.ts'
import type { FigureSpec, MarkShape } from './spec.ts'

/** What a custom series' renderItem is given: the value of a dimension, a point's pixel, and a band's size. */
interface ItemApi {
  value(dim: number): number
  coord(p: readonly number[]): number[]
  size(p: readonly number[]): number[]
}

interface ItemParams {
  readonly dataIndex: number
  readonly coordSys: { readonly x: number; readonly y: number; readonly width: number; readonly height: number }
}

const SYMBOL: Readonly<Record<MarkShape, string>> = {
  circle: 'circle',
  square: 'rect',
  triangle: 'triangle',
  diamond: 'diamond',
  cross: SYMBOLS.cross,
}

// A data point's pixel in a custom series: ECharts' own converter (so zoom follows), with the fraction of a band a
// position lies off its category's centre added on a band axis (ECharts snaps a category axis to whole categories).
function pixelOf(panel: ResolvedPanel, secondary: boolean): (api: ItemApi, x: number, y: number) => [number, number] {
  const xa = panel.x
  const ya = secondary && panel.y2 !== undefined ? panel.y2 : panel.y
  const xb = xa.kind === 'band'
  const yb = ya.kind === 'band'
  // The nearest category, kept inside the axis: the edge of the last band (a half past it) rounds past the axis, where
  // ECharts has no category to measure from (on a one-category axis, everything would land on its centre).
  const inside = (v: number, a: ResolvedPanel['x']): number =>
    Math.min(Math.max(Math.round(v), 0), Math.max(0, (a.categories?.length ?? 1) - 1))
  return (api, x, y) => {
    const xi = xb ? inside(x, xa) : x
    const yi = yb ? inside(y, ya) : y
    const [cx = Number.NaN, cy = Number.NaN] = api.coord([xi, yi])
    if (!xb && !yb) return [cx, cy]
    const [sx = 0, sy = 0] = api.size([1, 1])
    const dx = xb ? (x - xi) * sx * (xa.reverse ? -1 : 1) : 0
    const dy = yb ? (y - yi) * sy * (ya.reverse ? 1 : -1) : 0
    return [cx + dx, cy + dy]
  }
}

// A curve as an ECharts line series: broken where a value is not finite, clipped to its grid.
function curve(
  name: string,
  x: readonly number[],
  y: readonly number[],
  style: {
    readonly colour: string
    readonly width: number
    readonly dash: 'solid' | 'dashed' | 'dotted'
    readonly opacity: number
  },
): SeriesOption {
  return {
    type: 'line',
    name,
    data: x.map((v, i) => {
      const w = y[i] ?? Number.NaN
      return [v, Number.isFinite(v) && Number.isFinite(w) ? w : null]
    }),
    showSymbol: false,
    connectNulls: false,
    color: style.colour,
    lineStyle: { color: style.colour, width: style.width, type: dashType(style.dash), opacity: style.opacity },
    emphasis: { disabled: true },
    clip: true,
  } as SeriesOption
}

// The polygons of a band: one per run of points where x and both edges are finite, along the top and back along the
// bottom.
function bandPolygons(
  x: readonly number[],
  lower: readonly number[],
  upper: readonly number[],
): (readonly [number, number])[][] {
  const out: (readonly [number, number])[][] = []
  let run: number[] = []
  const flush = (): void => {
    if (run.length >= 2)
      out.push([
        ...run.map((k) => [x[k] ?? 0, upper[k] ?? 0] as const),
        ...run.map((k) => [x[k] ?? 0, lower[k] ?? 0] as const).reverse(),
      ])
    run = []
  }
  x.forEach((v, k) => {
    if (Number.isFinite(v) && Number.isFinite(lower[k]) && Number.isFinite(upper[k])) run.push(k)
    else flush()
  })
  flush()
  return out
}

// A series of the builders' kind for a custom drawing: silent unless asked, clipped to its grid, no tooltip of its own.
function custom(
  name: string,
  data: readonly (readonly number[])[],
  render: (p: ItemParams, api: ItemApi) => unknown,
  extra: Record<string, unknown> = {},
): SeriesOption {
  return {
    type: 'custom',
    name,
    data,
    renderItem: render,
    clip: true,
    silent: true,
    tooltip: { show: false },
    ...extra,
  } as unknown as SeriesOption
}

// The layer of one resolved mark, in the builders' terms where they have one, with the colour the spec chose.
function layerOf(mark: ResolvedMark, panel: ResolvedPanel, fig: ResolvedFigure): Layer {
  const mode = fig.mode
  const secondary = 'secondary' in mark && mark.secondary === true
  const placed = (l: Layer): Layer => (secondary ? { ...l, secondary: true } : l)
  const at = pixelOf(panel, secondary)
  switch (mark.kind) {
    case 'line': {
      // A line off a category's centre on a band axis (the edge of a cell) is drawn in pixels, one polyline per run of
      // finite points: an ECharts line series would snap it to the nearest category.
      const ya = secondary && panel.y2 !== undefined ? panel.y2 : panel.y
      const offCentre = (vs: readonly number[], kind: string): boolean =>
        kind === 'band' && vs.some((v) => Number.isFinite(v) && v !== Math.round(v))
      if (!offCentre(mark.x, panel.x.kind) && !offCentre(mark.y, ya.kind))
        return placed(layer([curve(mark.key ?? '__line', mark.x, mark.y, mark)]))
      const runs = mark.x
        .map((x, i): [number, number] => [x, mark.y[i] ?? Number.NaN])
        .reduce<[number, number][][]>(
          (acc, p) => {
            const ok = Number.isFinite(p[0]) && Number.isFinite(p[1])
            if (!ok) acc.push([])
            else acc[acc.length - 1]?.push(p)
            return acc
          },
          [[]],
        )
        .filter((run) => run.length > 1)
      return placed(
        layer([
          custom(
            mark.key ?? '__line',
            runs.map((_, k) => [k]),
            (p, api) => ({
              type: 'polyline',
              shape: { points: (runs[p.dataIndex] ?? []).map(([x, y]) => at(api, x, y)) },
              style: {
                stroke: mark.colour,
                lineWidth: mark.width,
                opacity: mark.opacity,
                fill: 'none',
                lineDash: dashType(mark.dash),
              },
            }),
            { color: mark.colour },
          ),
        ]),
      )
    }
    case 'band': {
      const polygons = bandPolygons(mark.x, mark.lower, mark.upper)
      return placed(
        layer([
          custom(
            mark.key ?? '__band',
            polygons.map((_, k) => [k]),
            (p, api) => ({
              type: 'polygon',
              shape: { points: (polygons[p.dataIndex] ?? []).map(([x, y]) => at(api, x, y)) },
              style: { fill: mark.colour, opacity: mark.opacity },
            }),
            { color: mark.colour },
          ),
        ]),
      )
    }
    case 'points': {
      const bg = tokens(mode).bg
      // A hollow marker is its outline in the colour, over nothing.
      const paint = (c: string | undefined): Record<string, unknown> =>
        mark.hollow ? { color: 'transparent', borderColor: c, borderWidth: 1.5 } : { color: c }
      const data = mark.x.map((x, i) => ({
        value: [x, mark.y[i] ?? Number.NaN],
        ...(mark.sizes === undefined ? {} : { symbolSize: mark.sizes[i] ?? 0 }),
        ...(mark.shapes === undefined || mark.symbol !== undefined
          ? {}
          : { symbol: SYMBOL[mark.shapes[i] ?? 'circle'] }),
        // ECharts turns a symbol anticlockwise; the spec's angle is clockwise.
        ...(mark.rotations === undefined ? {} : { symbolRotate: -(mark.rotations[i] ?? 0) }),
        ...(mark.colours === undefined ? {} : { itemStyle: paint(mark.colours[i]) }),
        ...(mark.ids?.[i] === undefined ? {} : { id: mark.ids[i] }),
        ...(mark.tooltip?.[i] === undefined ? {} : { text: mark.tooltip[i] }),
      }))
      const labels = mark.labels
      const style = mark.label
      const label =
        labels === undefined || style === undefined
          ? {}
          : {
              label: {
                show: true,
                position: style.position,
                distance: 4,
                offset: [...style.offset],
                fontSize: style.size,
                color: style.colour,
                fontWeight: style.weight,
                fontFamily: style.family ?? tokens(mode).font,
                formatter: (p: { readonly dataIndex: number }) => labels[p.dataIndex] ?? '',
              },
            }
      // A mark's own tooltip text per datum, when it has some.
      const own =
        mark.tooltip === undefined
          ? {}
          : { tooltip: { formatter: (p: { readonly data?: { readonly text?: string } }) => p.data?.text ?? '' } }
      return placed(
        layer([
          {
            type: 'scatter',
            name: mark.key ?? '__points',
            data,
            symbol: mark.symbol ?? SYMBOL[mark.shape],
            symbolSize: mark.size,
            ...(mark.shape === 'cross' || mark.symbol !== undefined ? { symbolKeepAspect: true } : {}),
            color: mark.colour,
            itemStyle: {
              opacity: mark.opacity,
              ...(mark.outline && !mark.hollow ? { borderColor: bg, borderWidth: 1 } : { borderWidth: 0 }),
              ...paint(mark.colour),
            },
            emphasis: { scale: 1.3 },
            clip: true,
            ...own,
            ...label,
          } as SeriesOption,
        ]),
      )
    }
    case 'image':
      return layer([imageSeries(mark.pixels, mark.x, mark.y, { opacity: mark.opacity })])
    case 'paths':
      return layer(
        mark.paths.map((p) =>
          curve(
            '__paths',
            p.map((q) => q[0]),
            p.map((q) => q[1]),
            { ...mark, dash: 'solid' },
          ),
        ),
      )
    case 'rule':
      return placed(
        layer([
          {
            type: 'line',
            // Named by its key, so the legend's entry toggles it (several rules of one key share the entry).
            name: mark.key ?? '__rule',
            data: [],
            ...(mark.key === undefined
              ? {}
              : { color: mark.colour, lineStyle: { color: mark.colour, type: mark.dash } }),
            markLine: {
              silent: true,
              symbol: 'none',
              label: { show: false },
              lineStyle: { color: mark.colour, type: mark.dash, width: mark.width },
              data: [mark.x === undefined ? { yAxis: mark.y ?? 0 } : { xAxis: mark.x }],
            },
          } as SeriesOption,
        ]),
      )
    case 'rects': {
      const rows = mark.x0.map((x0, i) => [
        x0,
        mark.x1[i] ?? Number.NaN,
        mark.y0[i] ?? Number.NaN,
        mark.y1[i] ?? Number.NaN,
        i,
      ])
      const keep = rows.filter(
        (r) => r.every(Number.isFinite) && (mark.colours?.[r[4] as number] ?? mark.colour) !== 'none',
      )
      return placed(
        layer([
          custom(
            mark.key ?? '__rects',
            keep,
            (_p, api) => {
              const a = at(api, api.value(0), api.value(2))
              const b = at(api, api.value(1), api.value(3))
              const x = Math.min(a[0], b[0])
              const y = Math.min(a[1], b[1]) + mark.gap
              const shape = {
                x,
                y,
                width: Math.max(0, Math.abs(b[0] - a[0]) - mark.gap),
                height: Math.max(0, Math.abs(b[1] - a[1]) - mark.gap),
              }
              const fill = mark.colours?.[api.value(4)] ?? mark.colour
              return { type: 'rect', shape, style: { fill, opacity: mark.opacity } }
            },
            {
              color: mark.colour,
              silent: false,
              // A mark's own tooltip text per rectangle (a heatmap's cells), or the rectangle's corners.
              tooltip:
                mark.tooltip === undefined
                  ? { show: true }
                  : {
                      show: true,
                      formatter: (p: { readonly value?: readonly number[] }) =>
                        escapeXml(mark.tooltip?.[p.value?.[4] ?? -1] ?? '').replaceAll('\n', '<br/>'),
                    },
              encode: { x: [0, 1], y: [2, 3], tooltip: [0, 1, 2, 3] },
            },
          ),
        ]),
      )
    }
    case 'text': {
      const rows = mark.x
        .map((x, i) => [x, mark.y[i] ?? Number.NaN, i])
        .filter((r) => r.every(Number.isFinite) && (mark.text[r[2] as number] ?? '') !== '')
      return placed(
        layer([
          custom(
            '__text',
            rows,
            (p, api) => {
              const [x, y] = at(api, api.value(0), api.value(1))
              const c = p.coordSys
              // Text whose point lies outside the panel is left out, as the scene leaves it out.
              if (!(x >= c.x - 1e-6 && x <= c.x + c.width + 1e-6 && y >= c.y - 1e-6 && y <= c.y + c.height + 1e-6))
                return null
              const i = api.value(2)
              return {
                type: 'text',
                x: x + mark.offset[0],
                y: y + mark.offset[1],
                style: {
                  text: mark.text[i] ?? '',
                  fill: mark.colours?.[i] ?? mark.colour,
                  fontSize: mark.size,
                  fontWeight: mark.weight,
                  fontFamily: tokens(mode).font,
                  align: mark.anchor === 'start' ? 'left' : mark.anchor === 'end' ? 'right' : 'center',
                  verticalAlign: mark.baseline,
                },
              }
            },
            { clip: false },
          ),
        ]),
      )
    }
    case 'errorbars': {
      const rows = mark.at
        .map((a, i) => [a, mark.lower[i] ?? Number.NaN, mark.upper[i] ?? Number.NaN])
        .filter((r) => r.every(Number.isFinite))
      return placed(
        layer([
          custom(mark.key ?? '__errorbars', rows, (_p, api) => {
            const [p, lo, hi] = [api.value(0), api.value(1), api.value(2)]
            const a = mark.horizontal ? at(api, lo, p) : at(api, p, lo)
            const b = mark.horizontal ? at(api, hi, p) : at(api, p, hi)
            const c = mark.cap
            const caps =
              c <= 0
                ? []
                : mark.horizontal
                  ? [
                      [a[0], a[1] - c, a[0], a[1] + c],
                      [b[0], b[1] - c, b[0], b[1] + c],
                    ]
                  : [
                      [a[0] - c, a[1], a[0] + c, a[1]],
                      [b[0] - c, b[1], b[0] + c, b[1]],
                    ]
            return {
              type: 'group',
              children: [[a[0], a[1], b[0], b[1]], ...caps].map(([x1, y1, x2, y2]) => ({
                type: 'line',
                shape: { x1, y1, x2, y2 },
                style: { stroke: mark.colour, lineWidth: mark.width },
              })),
            }
          }),
        ]),
      )
    }
    case 'arrows': {
      const rows = mark.x0
        .map((x0, i) => [x0, mark.y0[i] ?? Number.NaN, mark.x1[i] ?? Number.NaN, mark.y1[i] ?? Number.NaN, i])
        .filter((r) => r.every(Number.isFinite))
      return layer([
        custom(mark.key ?? '__arrows', rows, (_p, api) => {
          const a = at(api, api.value(0), api.value(1))
          const b = at(api, api.value(2), api.value(3))
          const colour = mark.colours?.[api.value(4)] ?? mark.colour
          const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1
          const ux = (b[0] - a[0]) / d
          const uy = (b[1] - a[1]) / d
          const w = mark.head * 0.45
          const bx = b[0] - ux * mark.head
          const by = b[1] - uy * mark.head
          return {
            type: 'group',
            children: [
              {
                type: 'line',
                shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] },
                style: { stroke: colour, lineWidth: mark.width },
              },
              {
                type: 'polygon',
                shape: { points: [b, [bx - uy * w, by + ux * w], [bx + uy * w, by - ux * w]] },
                style: { fill: colour },
              },
            ],
          }
        }),
      ])
    }
    case 'span':
      return layer([
        custom(mark.key ?? '__span', [[0]], (p, api) => {
          const c = p.coordSys
          const x0 = mark.x === undefined ? c.x : at(api, mark.x[0], 0)[0]
          const x1 = mark.x === undefined ? c.x + c.width : at(api, mark.x[1], 0)[0]
          const y0 = mark.y === undefined ? c.y : at(api, 0, mark.y[0])[1]
          const y1 = mark.y === undefined ? c.y + c.height : at(api, 0, mark.y[1])[1]
          const shape = {
            x: Math.min(x0, x1),
            y: Math.min(y0, y1),
            width: Math.abs(x1 - x0),
            height: Math.abs(y1 - y0),
          }
          return { type: 'rect', shape, style: { fill: mark.colour, opacity: mark.opacity } }
        }),
      ])
  }
}

function axisSpec(a: ResolvedAxis): AxisSpec {
  return {
    scale: a.kind === 'log' ? 'log' : 'linear',
    limits: a.domain,
    show: a.showLabels,
    ...(a.label === undefined ? {} : { label: a.label }),
    ...(a.step === undefined || a.kind !== 'linear' ? {} : { ticks: { interval: a.step } }),
  }
}

// An axis as the spec resolved it: its ticks and labels given as values (any kind of scale), its direction and grid.
function pinned(axis: Readonly<Record<string, unknown>>, a: ResolvedAxis): Record<string, unknown> {
  const label = axis['axisLabel'] as Record<string, unknown> | undefined
  const tick = axis['axisTick'] as Record<string, unknown> | undefined
  const split = axis['splitLine'] as Record<string, unknown> | undefined
  const out: Record<string, unknown> = {
    ...axis,
    ...(a.reverse ? { inverse: true } : {}),
    splitLine: { ...split, show: a.grid },
    axisLabel: {
      ...label,
      ...(a.rotate === undefined ? {} : { rotate: a.rotate }),
      ...(a.tickFont?.size === undefined ? {} : { fontSize: a.tickFont.size }),
      ...(a.tickFont?.family === undefined ? {} : { fontFamily: a.tickFont.family }),
      ...(a.tickFont?.weight === undefined ? {} : { fontWeight: a.tickFont.weight }),
    },
  }
  if (a.kind === 'band')
    return {
      ...out,
      axisTick: { ...tick, alignWithLabel: true },
      ...(a.every === undefined ? {} : { axisLabel: { ...(out['axisLabel'] as object), interval: a.every - 1 } }),
    }
  // ECharts draws a log axis' own decades, and labels its two ends too: those that are not the spec's ticks stay blank.
  if (a.kind === 'log') return { ...out, axisLabel: { ...(out['axisLabel'] as object), formatter: lookup(a, true) } }
  return {
    ...out,
    type: 'value',
    axisTick: { ...tick, customValues: [...a.ticks] },
    axisLabel: {
      ...(out['axisLabel'] as object),
      customValues: [...a.ticks],
      showMinLabel: true,
      showMaxLabel: true,
      formatter: lookup(a),
    },
  }
}

// The label of a tick value, as the spec wrote it (blank, when strict, for a value that is not one of its ticks).
function lookup(a: ResolvedAxis, strict = false): (v: number) => string {
  return (v) => {
    const i = a.ticks.findIndex((t) => Math.abs(t - v) <= 1e-9 * Math.max(1, Math.abs(t)))
    return i < 0 ? (strict ? '' : formatNumber(v)) : (a.tickLabels[i] ?? '')
  }
}

// Legend icons in a 14 by 10 box: a bar for a line (the empty sub-paths at the corners hold the box, so the bar is not
// stretched to fill it), dashes for a dashed line, a pale square for a band, a square for bars, the marker for points.
function iconOf(e: LegendEntry): string {
  switch (e.icon) {
    case 'line':
      return e.dash === undefined
        ? 'path://M0 0L14 0L14 0ZM0 3L14 3L14 7L0 7ZM0 10L14 10L14 10Z'
        : e.dash === 'dashed'
          ? 'path://M0 0L14 0L14 0ZM0 4L5 4L5 6L0 6ZM9 4L14 4L14 6L9 6ZM0 10L14 10L14 10Z'
          : 'path://M0 0L14 0L14 0ZM0 4L2 4L2 6L0 6ZM4 4L6 4L6 6L4 6ZM8 4L10 4L10 6L8 6ZM12 4L14 4L14 6L12 6ZM0 10L14 10L14 10Z'
    case 'band':
    case 'rect':
      return 'rect'
    case 'points':
      return e.shape === undefined || e.shape === 'circle' ? 'circle' : SYMBOL[e.shape]
  }
}

/** Options of {@link specToECharts}. */
export interface EChartsSpecOptions {
  /** Tooltip trigger (default the spec's, else `item`). */
  readonly tooltip?: 'axis' | 'item' | false
}

/**
 * A figure spec (or a resolved one) as one ECharts option: a grid and axes per panel, placed and ticked as the spec
 * decided (a secondary axis on the right where used), the marks drawn in the spec's colours, panel titles, colour bars
 * and text cells where the spec put them, one legend for the figure with an icon by mark kind, and hover linked across
 * the panels that share an x scale.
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
  const titles: Record<string, unknown>[] = []
  const graphic: Record<string, unknown>[] = []
  const byScale = new Map<string, number[]>()
  for (const panel of r.panels) {
    const layers = panel.marks.map((m) => layerOf(m, panel, r))
    // Band scales are category axes: the first layer carries their categories.
    const cats = {
      ...(panel.x.kind === 'band' ? { xCategories: panel.x.categories ?? [] } : {}),
      ...(panel.y.kind === 'band' ? { yCategories: panel.y.categories ?? [] } : {}),
    }
    const all = Object.keys(cats).length > 0 ? [layer([], {}, cats), ...layers] : layers
    const parts = panelParts(
      all,
      {
        mode,
        fontSize: r.fontSize,
        x: axisSpec(panel.x),
        y: axisSpec(panel.y),
        ...(panel.y2 === undefined ? {} : { y2: axisSpec(panel.y2) }),
      },
      panel.rect,
      grids.length,
      yAxes.length,
      series.length,
    )
    byScale.set(panel.x.scale, [...(byScale.get(panel.x.scale) ?? []), grids.length])
    // The rectangle is the spec's: panelParts pins the grid (`outerBoundsMode: 'none'`), so ECharts does not move it.
    grids.push({ ...parts.grid })
    xAxes.push(pinned(parts.xAxis, panel.x))
    parts.yAxis.forEach((a, i) => {
      yAxes.push(pinned(a, i === 0 || panel.y2 === undefined ? panel.y : panel.y2))
    })
    series.push(...parts.series)
    if (panel.title !== undefined)
      titles.push({
        text: panel.title,
        left: panel.rect.x,
        top: Math.max(0, panel.rect.y - r.fontSize - 8),
        textStyle: { fontSize: r.fontSize + 1, fontWeight: 600, color: t.fg },
      })
  }
  // Colour bars: a gradient, its end values and its label, where the spec placed them.
  const small = { fontSize: r.fontSize - 1, fontFamily: t.font, fill: t.muted }
  for (const bar of r.colourBars) {
    const n = Math.max(1, bar.colours.length - 1)
    graphic.push({
      type: 'rect',
      shape: { ...bar.rect },
      style: {
        fill: {
          type: 'linear',
          x: 0,
          y: 1,
          x2: 0,
          y2: 0,
          colorStops: bar.colours.map((color, i) => ({ offset: i / n, color })),
        },
      },
      silent: true,
    })
    // A selection on the bar: the parts outside it veiled in the background, a handle at each end.
    const chosen = barSelection(bar)
    if (chosen !== undefined) {
      const { x, y, width, height } = bar.rect
      const veil = { fill: t.bg, opacity: 0.75 }
      graphic.push(
        { type: 'rect', shape: { x, y, width, height: chosen.top - y }, style: veil, silent: true },
        {
          type: 'rect',
          shape: { x, y: chosen.bottom, width, height: y + height - chosen.bottom },
          style: veil,
          silent: true,
        },
        ...[chosen.top, chosen.bottom].map((at) => ({
          type: 'rect',
          shape: { x: x - 3, y: at - 1, width: width + 6, height: 2 },
          style: { fill: t.fg },
          silent: true,
        })),
      )
    }
    const right = bar.rect.x + bar.rect.width + 6
    graphic.push(
      {
        type: 'text',
        x: right,
        y: bar.rect.y,
        style: { ...small, text: formatNumber(bar.max, { digits: 3 }), verticalAlign: 'top' },
        silent: true,
      },
      {
        type: 'text',
        x: right,
        y: bar.rect.y + bar.rect.height,
        style: { ...small, text: formatNumber(bar.min, { digits: 3 }), verticalAlign: 'bottom' },
        silent: true,
      },
    )
    if (bar.label !== undefined)
      graphic.push({
        type: 'text',
        x: bar.rect.x,
        y: bar.rect.y - 6,
        style: { ...small, text: bar.label, verticalAlign: 'bottom' },
        silent: true,
      })
  }
  for (const c of r.texts) {
    const x = c.align === 'start' ? c.rect.x : c.align === 'end' ? c.rect.x + c.rect.width : c.rect.x + c.rect.width / 2
    graphic.push({
      type: 'text',
      x,
      y: c.rect.y + c.rect.height / 2,
      style: {
        text: c.tex ? `$${c.text}$` : c.text,
        fill: t.fg,
        fontSize: c.size,
        fontFamily: t.font,
        align: c.align === 'start' ? 'left' : c.align === 'end' ? 'right' : 'center',
        verticalAlign: 'middle',
        lineHeight: Math.round(c.size * 1.35),
      },
      silent: true,
    })
  }
  // Scenes: drawn by the SVG writer into an image in their boxes, under a title like a panel's.
  for (const c of r.scenes) {
    graphic.push({
      type: 'image',
      x: c.box.x,
      y: c.box.y,
      style: {
        image: svgDataUrl(sceneToSvg(c.scene, { mode, width: c.box.width, height: c.box.height })),
        x: 0,
        y: 0,
        width: c.box.width,
        height: c.box.height,
      },
      silent: true,
    })
    if (c.title !== undefined)
      titles.push({
        text: c.title,
        left: c.box.x,
        top: Math.max(0, c.box.y - r.fontSize - 8),
        textStyle: { fontSize: r.fontSize + 1, fontWeight: 600, color: t.fg },
      })
  }
  const tooltip = options.tooltip ?? r.interaction.tooltip
  const frame = chartFrame(
    { ...fig, mode },
    { ...(r.title === undefined ? {} : { title: r.title }), legend: false, tooltip },
  )
  const frameTitle = frame['title']
  const linked = [...byScale.values()].filter((g) => g.length > 1)
  const legend = r.legend
  const box = legend.box
  const line = r.fontSize + 8
  const place =
    legend.position === 'top' || box === undefined
      ? { right: fig.padding.right, top: legend.top }
      : legend.position === 'bottom'
        ? { left: 'center', top: box.y + box.height / 2 - 7 }
        : {
            orient: 'vertical',
            left: box.x + (legend.position === 'inside' ? 8 : 0) - 5,
            top: box.y + (legend.position === 'inside' ? 4 : 0) + (line - 10) / 2 - 5,
            itemGap: line - 10,
          }
  const card =
    legend.position === 'inside' && box !== undefined
      ? [
          {
            type: 'rect',
            shape: { ...box, r: 3 },
            style: { fill: t.bg, opacity: 0.85, stroke: t.grid },
            silent: true,
            z: 0,
          },
        ]
      : []
  const option: Record<string, unknown> = {
    ...frame,
    ...(titles.length > 0 || frameTitle !== undefined
      ? { title: [...(frameTitle === undefined ? [] : [frameTitle]), ...titles] }
      : {}),
    legend: {
      ...(frame['legend'] as Record<string, unknown>),
      show: legend.show,
      data: legend.entries.map((e) => ({
        name: e.label,
        icon: iconOf(e),
        itemStyle: { color: e.colour, opacity: e.icon === 'band' ? 0.4 : e.icon === 'rect' ? 0.85 : 1, borderWidth: 0 },
      })),
      ...place,
      itemWidth: 14,
      itemHeight: 10,
      z: 10,
    },
    grid: grids,
    xAxis: xAxes,
    yAxis: yAxes,
    series,
    ...(graphic.length + card.length > 0 ? { graphic: { elements: [...card, ...graphic] } } : {}),
    ...(linked.length > 0 ? { axisPointer: { link: linked.map((g) => ({ xAxisIndex: g })) } } : {}),
    ...(r.interaction.zoom
      ? {
          dataZoom: [
            { type: 'inside', xAxisIndex: grids.map((_, i) => i), filterMode: 'none' },
            { type: 'inside', yAxisIndex: yAxes.map((_, i) => i), filterMode: 'none' },
          ],
        }
      : {}),
  }
  return builtIn(option, mode, fig) as EChartsOption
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
