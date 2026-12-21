/**
 * The cartesian plot every chart builder shares: a `Layer` is ECharts series with the data extent they cover (and
 * optionally a colour bar or category labels), so layers from any builder combine, and `cartesian` draws layers on one
 * pair of axes, with ranges from the limit policies and the data aspect, log axes, legend, tooltip and colour bars.
 * `panelParts` and `chartFrame` are the pieces subplots reuse.
 *
 * @index function Open first: the cartesian plot and `Layer` every chart builder shares.
 */

import type { EChartsOption, SeriesOption } from 'echarts'
import { boxForAspect, type DataAspect, fitDataAspect, type Range } from '../figure/aspect.ts'
import { type Figure, figure as makeFigure, plotArea, type Rect } from '../figure/figure.ts'
import { type Limits, legibleRange, padRange, resolveLimits, unionRange } from '../figure/limits.ts'
import { builtIn } from '../theme/_built.ts'
import { axisStyle, baseOption } from '../theme/echarts.ts'
import { formatNumber, formatPercent, formatPower } from '../theme/format.ts'
import { type ColourMode, defaultMode, tokens } from '../theme/tokens.ts'
import { headerLayout, legendRows, textWidth } from './_header.ts'
import { atMode } from './_mode.ts'
import { positiveExtent } from './_positive.ts'
import { echartsNice, logDecadeTicks, stepTicks, tickCount } from './_ticks.ts'
import { type ColourSelect, SELECT_KEY } from './selection.ts'

/** The data extent of a layer, used by the axes' limit policies. `tight` asks for no padding (images, fields). */
export interface Extent {
  readonly x?: Range
  readonly y?: Range
  /** The extent on the secondary (right-hand) y axis. */
  readonly y2?: Range
  readonly tight?: boolean
  /** The axis on which the layer stands on a zero baseline (bars, histograms, densities): its range keeps zero. */
  readonly baseline?: 'x' | 'y'
}

/**
 * A layer of a cartesian plot: ECharts series (without axis indices; the plot assigns them) with the data extent they
 * cover, and optionally a colour bar (a continuous visual map), category labels for either axis, and whether the series
 * use the secondary y axis. Every chart builder returns layers, so layers from different builders combine in one plot.
 */
export interface Layer {
  readonly kind: 'layer'
  readonly series: readonly SeriesOption[]
  readonly extent: Extent
  /** A colour bar: a continuous visual map for the layer's series at index `target` (default 0). */
  readonly colourBar?: ColourBar
  readonly xCategories?: readonly string[]
  readonly yCategories?: readonly string[]
  /** A colour per x category label (an `undefined` keeps the axis colour): matrices that tint their column labels. */
  readonly xLabelColours?: readonly (string | undefined)[]
  /** A colour per y category label, in the order of `yCategories`. */
  readonly yLabelColours?: readonly (string | undefined)[]
  readonly secondary?: boolean
}

/** A colour bar shown beside a plot. */
export interface ColourBar {
  readonly min: number
  readonly max: number
  readonly colours: readonly string[]
  readonly label?: string
  /** Type size of the bar's text in pixels (default the figure's type size less one). */
  readonly fontSize?: number
  /**
   * The room the bar takes right of the plot in pixels, its label included. By default it follows the label's length
   * and the type size (at least 64 px), so a long label is not clipped.
   */
  readonly width?: number
  /** The index, within the layer's series, of the series the bar describes (default 0). */
  readonly target?: number
  /** Discrete levels (a piecewise bar) instead of a continuous ramp. */
  readonly levels?: readonly number[]
  /**
   * How the layer answers a range selection on the bar (dragging a continuous bar's handles, clicking a piecewise bar's
   * pieces). Without it the bar is a plain legend: no handles, no selectable pieces.
   */
  readonly select?: ColourSelect
}

/**
 * Make a layer.
 *
 * @param series - The ECharts series.
 * @param extent - The data extent.
 * @param extra - Colour bar, categories and the secondary axis flag.
 * @returns The layer.
 * @index function Make a chart layer.
 * @example
 * ```ts
 * import { layer } from 'omai-render/charts'
 * layer([{ type: 'line', data: [[0, 1], [1, 2]] }], { x: [0, 1], y: [1, 2] }).series.length // => 1
 * ```
 */
export function layer(
  series: readonly SeriesOption[],
  extent: Extent = {},
  extra: Omit<Partial<Layer>, 'kind' | 'series' | 'extent'> = {},
): Layer {
  return { kind: 'layer', series, extent, ...extra }
}

/** The scale of an axis. */
export type AxisScale = 'linear' | 'log' | 'category' | 'time'

/** How an axis is labelled and ranged. */
export interface AxisSpec {
  readonly label?: string
  readonly scale?: AxisScale
  /** A limit policy or a fixed `[low, high]` (default: auto). */
  readonly limits?: Limits
  /** Show tick labels and the axis line (default true; split lines stay). */
  readonly show?: boolean
  readonly splitLine?: boolean
  readonly inverse?: boolean
  readonly format?: 'number' | 'percent' | 'power' | ((value: number) => string)
  /**
   * How the tick labels are set. `interval`: on a category axis how many labels to skip between shown ones (0 shows
   * every label, `'auto'` lets the chart hide overlaps), on a value axis the step between ticks. `rotate`: degrees
   * (positive anticlockwise). `fontSize`: the labels' size in pixels (default the figure's type size less one).
   * `fontFamily` and `fontWeight`: a CSS font family (a monospace one for token labels, say) and weight.
   */
  readonly ticks?: {
    readonly interval?: number | 'auto'
    readonly rotate?: number
    readonly fontSize?: number
    readonly fontFamily?: string
    readonly fontWeight?: 'normal' | 'bold' | number
  }
}

/** Options shared by every cartesian chart. */
export interface PlotOptions {
  readonly mode?: ColourMode
  /** The figure the chart fills (default `figure({ mode })`). */
  readonly figure?: Figure
  readonly title?: string
  readonly x?: AxisSpec
  readonly y?: AxisSpec
  /** The secondary (right-hand) y axis, used by layers marked `secondary`. */
  readonly y2?: AxisSpec
  /** The data aspect (default auto); `equal` widens a range so units are square in the plotting area. */
  readonly aspect?: DataAspect
  /**
   * How a data `aspect` is met: `datalim` (default) widens the short axis range about its centre and keeps the plotting
   * box; `box` keeps the ranges and shrinks the plotting box, centred in the plotting area, so no blank margin is left
   * inside the axes (matplotlib's `adjustable`).
   */
  readonly adjustable?: 'datalim' | 'box'
  /** Show a legend of the named series (default: when more than one series is named). */
  readonly legend?: boolean
  /** Tooltip trigger (default `item`). */
  readonly tooltip?: 'axis' | 'item' | false
  /** The ranges shown before, for `expand` limit policies. */
  readonly previous?: { readonly x?: Range; readonly y?: Range }
  /** Wheel and drag zoom inside the plot (default false). */
  readonly zoom?: boolean
}

/** One placed panel: the ECharts components of a set of layers on one grid. */
export interface PanelParts {
  /** The plotting box in pixels (the grid): the given rectangle, or the shrunken box when `adjustable` is `box`. */
  readonly rect: Rect
  readonly grid: Readonly<Record<string, unknown>>
  readonly xAxis: Readonly<Record<string, unknown>>
  readonly yAxis: readonly Readonly<Record<string, unknown>>[]
  readonly series: readonly SeriesOption[]
  readonly visualMap: readonly Readonly<Record<string, unknown>>[]
  readonly ranges: { readonly x?: Range; readonly y?: Range }
  readonly legendNames: readonly string[]
}

function formatter(spec: AxisSpec | undefined, scale: AxisScale): (value: number) => string {
  const f = spec?.format
  if (typeof f === 'function') return f
  if (f === 'percent') return (v) => formatPercent(v, 0)
  if (f === 'power' || (f === undefined && scale === 'log')) return formatPower
  return (v) => formatNumber(v)
}

// How many ticks a linear axis asks ECharts for (about one per 70 px across, 50 px up), and the labels at the ends
// shown only where the ends fall on ECharts' ticks (a padded range ends between ticks).
function linearTicks(
  r: Range,
  pixels: number,
  dim: 'x' | 'y',
  fontSize: number,
): { readonly splitNumber: number; readonly showMinLabel: boolean; readonly showMaxLabel: boolean } {
  const splitNumber = tickCount(pixels, dim, fontSize)
  const step = echartsNice((r[1] - r[0]) / splitNumber)
  const onTick = (v: number): boolean => Math.abs(v / step - Math.round(v / step)) < 1e-6
  return { splitNumber, showMinLabel: onTick(r[0]), showMaxLabel: onTick(r[1]) }
}

// The end labels of a log axis: shown where the end is a decade, or far enough from the nearest decade inside the range
// for the two labels not to collide.
function logEnds(
  r: Range,
  pixels: number,
  dim: 'x' | 'y',
  fontSize: number,
): { readonly showMinLabel: boolean; readonly showMaxLabel: boolean } {
  const [lo, hi] = [Math.log10(r[0]), Math.log10(r[1])]
  const perDecade = pixels / Math.max(1e-12, hi - lo)
  const room = dim === 'x' ? fontSize * 4 : fontSize * 2
  const first = Math.ceil(lo - 1e-9)
  const last = Math.floor(hi + 1e-9)
  const shows = (end: number, decade: number): boolean => {
    const apart = Math.abs(end - decade)
    return first > last || apart < 1e-9 || apart * perDecade >= room
  }
  return { showMinLabel: shows(lo, first), showMaxLabel: shows(hi, last) }
}

/**
 * The range of a log axis under a limit policy: padding and `nice` (whole decades) work on the logarithms, and a fitted
 * range (auto or expand) ends on 1, 2 or 5 times a power of ten. Only positive values can be shown: an extent whose
 * low end is zero or below is fitted to its high end, and one with nothing positive gives the default range.
 *
 * @param limits - The policy, or a fixed range.
 * @param extent - The data's extent (best the extent of its positive values, as `cartesian` passes it).
 * @param previous - The range shown before (for `expand`).
 * @returns The range.
 * @example
 * ```ts
 * import { logRange } from 'omai-render/charts'
 * logRange({ kind: 'auto', pad: 0.05 }, [0.25, 1.6]) // => [0.2, 2]
 * logRange({ kind: 'auto', nice: true }, [0.25, 1.6]) // => [0.1, 10]
 * ```
 */
export function logRange(limits: Limits, extent: Range | undefined, previous?: Range): Range {
  // Only the positive part of the extent can be shown: a low end at zero or below is unknown, so the range is fitted
  // to the high end (callers that hold the data pass the extent of its positive values).
  const positive: Range | undefined =
    extent === undefined || !(extent[1] > 0) ? undefined : extent[0] > 0 ? extent : [extent[1], extent[1]]
  const toLog = (r: Range | undefined): Range | undefined =>
    r === undefined ? undefined : [Math.log10(Math.max(r[0], 1e-300)), Math.log10(Math.max(r[1], 1e-300))]
  const policy: Limits = Array.isArray(limits) ? (toLog(limits as Range) ?? [0, 1]) : limits
  // Nice rounding on a log axis means whole decades, not the linear 1-2-5 rule.
  const decades = !Array.isArray(policy) && 'nice' in policy && policy.nice === true
  const plain: Limits =
    decades && !Array.isArray(policy) && (policy.kind === 'auto' || policy.kind === 'expand')
      ? { ...policy, nice: false, pad: policy.pad ?? 0 }
      : policy
  const r = resolveLimits(plain, toLog(positive), toLog(previous))
  if (decades) return [10 ** Math.floor(r[0] + 1e-9), 10 ** Math.ceil(r[1] - 1e-9)]
  // A fitted range ends on 1, 2 or 5 times a power of ten, so its end labels read 0.2 and 2 rather than 0.249 and 1.668.
  const fitted = 'kind' in policy && (policy.kind === 'auto' || policy.kind === 'expand')
  return fitted ? [niceDown(10 ** r[0]), niceUp(10 ** r[1])] : [10 ** r[0], 10 ** r[1]]
}

function niceDown(v: number): number {
  const e = Math.floor(Math.log10(v) + 1e-9)
  const f = v / 10 ** e
  return (f >= 5 - 1e-9 ? 5 : f >= 2 - 1e-9 ? 2 : 1) * 10 ** e
}

function niceUp(v: number): number {
  const e = Math.floor(Math.log10(v) - 1e-9)
  const f = v / 10 ** e
  return (f <= 1 + 1e-9 ? 1 : f <= 2 + 1e-9 ? 2 : f <= 5 + 1e-9 ? 5 : 10) * 10 ** e
}

/**
 * The ECharts components of a set of layers placed in a rectangle: one grid, its axes (ranges from the limit policies
 * and the data aspect), its series with axis indices, and its colour bars. Used by {@link cartesian} and by
 * `subplots` in compose.ts.
 *
 * @param layersIn - The layers; one built without a `mode` is drawn in this call's mode.
 * @param options - Axes, aspect and colour mode.
 * @param area - The plotting area in pixels (the plotting box is this, or shrunk inside it under `adjustable: 'box'`).
 * @param index - The grid's index (and its x axis's).
 * @param yIndex - The index of its first y axis.
 * @param seriesIndex - The global index of its first series (for colour bars).
 * @returns The parts.
 * @example
 * ```ts
 * import { layer, panelParts } from 'omai-render/charts'
 * const p = panelParts([layer([{ type: 'line', data: [[0, 0], [2, 4]] }], { x: [0, 2], y: [0, 4], tight: true })], {}, { x: 50, y: 20, width: 300, height: 200 }, 0, 0, 0)
 * p.ranges.x // => [0, 2]
 * ```
 */
export function panelParts(
  layersIn: readonly Layer[],
  options: Omit<PlotOptions, 'figure' | 'title' | 'legend' | 'tooltip' | 'zoom'> & {
    /** The figure's type size in pixels (default 11). */
    readonly fontSize?: number
  },
  area: Rect,
  index: number,
  yIndex: number,
  seriesIndex: number,
): PanelParts {
  const mode = options.mode ?? defaultMode
  // Layers built without a mode are drawn in this one (a layer built with a mode keeps it).
  const layers = layersIn.map((l) => atMode(l, mode))
  const t = tokens(mode)
  const fontSize = options.fontSize ?? 11
  const style = axisStyle(mode, fontSize)
  const tight = layers.length > 0 && layers.every((l) => l.extent.tight === true)
  const pad = tight ? 0 : 0.04
  const xCats = layers.find((l) => l.xCategories !== undefined)?.xCategories
  const yCats = layers.find((l) => l.yCategories !== undefined)?.yCategories
  const xScale: AxisScale = xCats !== undefined ? 'category' : (options.x?.scale ?? 'linear')
  const yScale: AxisScale = yCats !== undefined ? 'category' : (options.y?.scale ?? 'linear')
  const primary = layers.filter((l) => l.secondary !== true)
  const xExtent = unionRange(layers.map((l) => l.extent.x))
  const yExtent = unionRange(primary.map((l) => l.extent.y))
  const y2Extent = unionRange(layers.filter((l) => l.secondary === true).map((l) => l.extent.y2 ?? l.extent.y))
  const range = (
    scale: AxisScale,
    spec: AxisSpec | undefined,
    extent: Range | undefined,
    prev?: Range,
    dim?: 'x' | 'y',
  ): Range | undefined => {
    if (scale === 'category') return undefined
    const zero = dim !== undefined && layers.some((l) => l.extent.baseline === dim)
    const given = spec?.limits
    // A fixed range of one point (a path with one penalty) is widened, not refused.
    const limits =
      given !== undefined && Array.isArray(given) && !((given[1] as number) > (given[0] as number))
        ? padRange(given as Range)
        : (given ?? { kind: 'auto' as const, pad, includeZero: zero && scale === 'linear' })
    return scale === 'log' ? logRange(limits, extent, prev) : legibleRange(resolveLimits(limits, extent, prev))
  }
  // A log axis shows the positive values only: its range comes from them, not from an extent that reaches zero.
  const xFit = xScale === 'log' ? positiveExtent(layers, 'x') : xExtent
  const yFit = yScale === 'log' ? positiveExtent(primary, 'y') : yExtent
  let xr = range(xScale, options.x, xFit, options.previous?.x, 'x')
  let yr = range(yScale, options.y, yFit, options.previous?.y, 'y')
  let rect: Rect = area
  if (xr !== undefined && yr !== undefined && xScale === 'linear' && yScale === 'linear') {
    if (options.adjustable === 'box') {
      // The ranges stay; the plotting box shrinks to the aspect and sits in the middle of the area.
      const box = boxForAspect(xr, yr, area, options.aspect ?? 'auto')
      rect = {
        x: area.x + (area.width - box.width) / 2,
        y: area.y + (area.height - box.height) / 2,
        width: box.width,
        height: box.height,
      }
    } else {
      const fitted = fitDataAspect(xr, yr, area, options.aspect ?? 'auto')
      xr = fitted.x
      yr = fitted.y
    }
  }
  const labelColours = {
    x: layers.find((l) => l.xLabelColours !== undefined)?.xLabelColours,
    y: layers.find((l) => l.yLabelColours !== undefined)?.yLabelColours,
  }
  const axis = (
    dim: 'x' | 'y',
    scale: AxisScale,
    spec: AxisSpec | undefined,
    r: Range | undefined,
    cats: readonly string[] | undefined,
    gridIndex: number,
    position?: 'right',
  ): Record<string, unknown> => {
    const show = spec?.show ?? true
    const ticks =
      r !== undefined && scale === 'linear'
        ? linearTicks(r, dim === 'x' ? rect.width : rect.height, dim, fontSize)
        : undefined
    const tick = spec?.ticks
    const pixels = dim === 'x' ? rect.width : rect.height
    const ends = r !== undefined && scale === 'log' ? logEnds(r, pixels, dim, fontSize) : undefined
    const step = scale === 'linear' && typeof tick?.interval === 'number' ? tick.interval : undefined
    const at =
      r === undefined
        ? undefined
        : step !== undefined
          ? stepTicks(r, step)
          : scale === 'log' && typeof tick?.interval !== 'number'
            ? logDecadeTicks(r, pixels, dim, fontSize)
            : undefined
    const colours = dim === 'x' ? labelColours.x : labelColours.y
    return {
      ...style,
      type: scale === 'linear' ? 'value' : scale === 'category' ? 'category' : scale,
      gridIndex,
      ...(position === undefined ? {} : { position }),
      ...(spec?.label === undefined || !show ? {} : { name: spec.label }),
      ...(cats === undefined ? {} : { data: [...cats] }),
      ...(r === undefined ? {} : { min: r[0], max: r[1] }),
      ...(ticks === undefined ? {} : { splitNumber: ticks.splitNumber }),
      ...(typeof tick?.interval === 'number' && scale !== 'category' ? { interval: tick.interval } : {}),
      ...(at === undefined ? {} : { axisTick: { ...style.axisTick, customValues: at } }),
      ...(spec?.inverse === true ? { inverse: true } : {}),
      ...(scale === 'log' ? { logBase: 10 } : {}),
      nameGap: dim === 'x' ? style.nameGap : Math.round(style.nameGap * 1.5),
      axisLine: { ...style.axisLine, show, onZero: false },
      axisLabel: {
        ...style.axisLabel,
        show,
        ...(ticks === undefined ? {} : { showMinLabel: ticks.showMinLabel, showMaxLabel: ticks.showMaxLabel }),
        ...(ends ?? {}),
        ...(at === undefined ? {} : { customValues: at, showMinLabel: true, showMaxLabel: true }),
        ...(scale === 'category' || scale === 'time' ? {} : { formatter: formatter(spec, scale) }),
        ...(tick?.fontSize === undefined ? {} : { fontSize: tick.fontSize }),
        ...(tick?.fontFamily === undefined ? {} : { fontFamily: tick.fontFamily }),
        ...(tick?.fontWeight === undefined ? {} : { fontWeight: tick.fontWeight }),
        ...(tick?.rotate === undefined ? {} : { rotate: tick.rotate }),
        ...(typeof tick?.interval === 'number' && scale === 'category' ? { interval: tick.interval } : {}),
        ...(scale === 'category' && colours?.some((c) => c !== undefined) === true
          ? { color: (_value: unknown, i: number): string => colours[i] ?? t.muted }
          : {}),
      },
      splitLine: { ...style.splitLine, show: spec?.splitLine ?? (scale !== 'category' && position === undefined) },
      ...(scale === 'category' ? { boundaryGap: true } : {}),
    }
  }
  const yAxes: Record<string, unknown>[] = [axis('y', yScale, options.y, yr, yCats, index)]
  const hasSecondary = layers.some((l) => l.secondary === true)
  if (hasSecondary) {
    const y2Scale = options.y2?.scale ?? 'linear'
    const y2Fit =
      y2Scale === 'log'
        ? positiveExtent(
            layers.filter((l) => l.secondary === true),
            'y',
            (l) => l.extent.y2 ?? l.extent.y,
          )
        : y2Extent
    yAxes.push(axis('y', y2Scale, options.y2, range(y2Scale, options.y2, y2Fit), undefined, index, 'right'))
  }
  const series: SeriesOption[] = []
  const visualMap: Record<string, unknown>[] = []
  const legendNames: string[] = []
  for (const l of layers) {
    const first = seriesIndex + series.length
    const bar = l.colourBar
    const select = bar?.select
    for (const [i, s] of l.series.entries()) {
      const yAxisIndex = l.secondary === true && hasSecondary ? yIndex + 1 : yIndex
      // The series a colour bar's selection recolours is found by id.
      const id = select !== undefined && i === select.series ? { id: selectableId(first + i) } : {}
      const placed = { ...s, ...id, xAxisIndex: index, yAxisIndex } as SeriesOption
      series.push(placed)
      const name = (s as { name?: unknown }).name
      if (typeof name === 'string' && !name.startsWith('__') && !legendNames.includes(name)) legendNames.push(name)
    }
    if (bar !== undefined) {
      const common = {
        ...(select === undefined
          ? {}
          : {
              id: `__colourbar-${first + (bar.target ?? 0)}`,
              [SELECT_KEY]: { series: selectableId(first + select.series), recolour: select.recolour },
            }),
        seriesIndex: first + (bar.target ?? 0),
        orient: 'vertical',
        left: rect.x + rect.width + 12,
        top: rect.y,
        itemWidth: 10,
        itemHeight: Math.max(40, rect.height - 24),
        // A label of several lines needs room between them: the default line height is the type size itself, which
        // puts a second line of the label against the value under it.
        textStyle: {
          color: t.muted,
          fontSize: bar?.fontSize ?? fontSize - 1,
          fontFamily: t.font,
          lineHeight: Math.round((bar?.fontSize ?? fontSize - 1) * 1.3),
        },
        ...(bar.label === undefined ? {} : { textGap: 6 }),
        formatter: (v: number | string) => (typeof v === 'number' ? formatNumber(v, { digits: 3 }) : v),
      }
      visualMap.push(
        bar.levels === undefined
          ? {
              ...common,
              type: 'continuous',
              min: bar.min,
              max: bar.max,
              // Calculable where the layer answers a selection: the handles carry the ends' values, and dragging them
              // dims the values outside. A plain legend writes its ends' values instead.
              ...(select === undefined
                ? { text: [endLabel(bar.max, bar.label), formatNumber(bar.min, { digits: 3 })] }
                : bar.label === undefined
                  ? {}
                  : { text: [bar.label, ''] }),
              calculable: select !== undefined,
              inRange: { color: [...bar.colours] },
            }
          : {
              ...common,
              type: 'piecewise',
              pieces: bar.levels.slice(0, -1).map((lo, i) => ({
                min: lo,
                max: bar.levels?.[i + 1] ?? lo,
                color: bar.colours[i] ?? bar.colours[bar.colours.length - 1],
              })),
              // One piece per band, stacked to fill the bar's height at most (not each as tall as the bar).
              itemHeight: Math.max(
                8,
                Math.min(24, Math.floor((rect.height - 24) / Math.max(1, bar.levels.length - 1)) - 2),
              ),
              itemGap: 2,
              // Hidden bands show in the grid's colour, visible on either theme.
              inactiveColor: t.grid,
              selectedMode: select === undefined ? false : 'multiple',
            },
      )
    }
  }
  return {
    rect,
    grid: {
      left: rect.x,
      top: rect.y,
      width: rect.width,
      height: rect.height,
      containLabel: false,
      // The plotting box is the rectangle given: ECharts 6 would otherwise move it inwards to fit its labels
      // (`outerBoundsMode: 'auto'`), so overlays, projections and the figure spec would miss it by a few pixels.
      outerBoundsMode: 'none',
      show: false,
      borderColor: t.grid,
    },
    xAxis: axis('x', xScale, options.x, xr, xCats, index),
    yAxis: yAxes,
    series,
    visualMap,
    ranges: { ...(xr === undefined ? {} : { x: xr }), ...(yr === undefined ? {} : { y: yr }) },
    legendNames,
  }
}

function selectableId(index: number): string {
  return `__selectable-${index}`
}

function endLabel(max: number, label: string | undefined): string {
  const v = formatNumber(max, { digits: 3 })
  return label === undefined ? v : `${label}\n${v}`
}

/**
 * The frame of a chart option: the base option for the mode, a title, a legend and a tooltip. Used by
 * {@link cartesian} and `subplots`.
 *
 * @param fig - The figure.
 * @param options - Title, legend names and tooltip trigger.
 * @returns The option's top-level fields.
 * @example
 * ```ts
 * import { chartFrame } from 'omai-render/charts'
 * import { figure } from 'omai-render/figure'
 * chartFrame(figure(), { title: 'Loss' }).title // => { text: 'Loss', left: 8, top: 4, textStyle: { fontSize: 13, fontWeight: 600, color: '#fafafa' } }
 * ```
 */
export function chartFrame(
  fig: Figure,
  options: {
    readonly title?: string
    readonly legendNames?: readonly string[]
    readonly legend?: boolean
    readonly tooltip?: 'axis' | 'item' | false
  },
): Record<string, unknown> {
  const base = baseOption(fig.mode, fig.fontSize)
  const t = tokens(fig.mode)
  const names = options.legendNames ?? []
  const showLegend = options.legend ?? names.length > 1
  const tooltip = options.tooltip ?? 'item'
  const title = options.title ?? fig.title
  const header = showLegend ? headerLayout(fig, title, names) : { top: 0 }
  return {
    ...base,
    ...(title === undefined
      ? {}
      : {
          title: {
            text: title,
            left: 8,
            top: 4,
            textStyle: { fontSize: fig.fontSize + 2, fontWeight: 600, color: t.fg },
          },
        }),
    legend: {
      ...base.legend,
      show: showLegend && names.length > 0,
      data: [...names],
      right: fig.padding.right,
      ...(header.legendTop === undefined ? {} : { top: header.legendTop }),
    },
    tooltip:
      tooltip === false
        ? { show: false }
        : {
            ...base.tooltip,
            trigger: tooltip,
            ...(tooltip === 'axis' ? { axisPointer: { type: 'line', snap: false } } : {}),
            valueFormatter: (v: unknown) => (typeof v === 'number' ? formatNumber(v) : String(v)),
          },
  }
}

/**
 * The room a colour bar takes right of the plot, in pixels: the widest bar's own `width`, or by default its label's
 * length at the type size (at least 64 px, which fits the end values), so a long label is not clipped. Zero without a
 * colour bar. Used by {@link cartesian} and `subplotRects` to leave the room.
 *
 * @param layers - The layers.
 * @param fontSize - The figure's type size in pixels.
 * @returns The width reserved, in pixels.
 * @example
 * ```ts
 * import { colourBarWidth, layer } from 'omai-render/charts'
 * const bar = { min: 0, max: 1, colours: ['#000', '#fff'] }
 * colourBarWidth([layer([], {}, { colourBar: bar })], 11) // => 64
 * colourBarWidth([layer([], {}, { colourBar: { ...bar, width: 90 } })], 11) // => 90
 * colourBarWidth([], 11) // => 0
 * ```
 */
export function colourBarWidth(layers: readonly Layer[], fontSize: number): number {
  let width = 0
  for (const l of layers) {
    const bar = l.colourBar
    if (bar === undefined) continue
    const size = bar.fontSize ?? fontSize - 1
    const chars = Math.max(5, ...(bar.label ?? '').split('\n').map((line) => line.length))
    // The bar's gap from the plot, its swatch, the text gap, the text (about 0.6 of the type size per character), a margin.
    const need = bar.width ?? Math.max(64, Math.ceil(12 + 10 + 6 + chars * size * 0.6 + 6))
    width = Math.max(width, need)
  }
  return width
}

// The width of a tick label as ECharts measures it where it has no canvas (in Node, for an exported or server-rendered
// SVG): a character outside ASCII, such as the superscripts of `10⁻¹⁰`, counts a whole em. A browser measures them
// narrower, so this is an upper bound there too.
function tickLabelWidth(text: string, size: number): number {
  let width = 0
  for (const c of text) width += (c.codePointAt(0) ?? 0) > 127 ? size : textWidth(c, size)
  return width
}

// The values a value or log axis labels over a range: the multiples of ECharts' tick step, or every decade of a log
// axis with the ends it shows (a superset of what ECharts draws, which may skip decades).
function tickValues(
  scale: AxisScale,
  spec: AxisSpec | undefined,
  r: Range,
  pixels: number,
  dim: 'x' | 'y',
  fontSize: number,
): readonly number[] {
  if (scale === 'log') {
    const decades = stepTicks([Math.log10(r[0]), Math.log10(r[1])], 1) ?? []
    const ends = logEnds(r, pixels, dim, fontSize)
    return [...decades.map((e) => 10 ** e), ...(ends.showMinLabel ? [r[0]] : []), ...(ends.showMaxLabel ? [r[1]] : [])]
  }
  const interval = spec?.ticks?.interval
  const step = typeof interval === 'number' ? interval : echartsNice((r[1] - r[0]) / tickCount(pixels, dim, fontSize))
  return stepTicks(r, step) ?? [r[0], r[1]]
}

/**
 * The room in pixels an axis needs outside the plotting box (left of it for the y axis, below it for the x axis), so
 * that its title stays inside the figure. A title is drawn its name gap from the axis line, and ECharts moves a y title
 * further out past the tick labels, a line of type clear of them (`nameMoveOverlap`): so a y axis needs its widest tick
 * label 8 pixels from the line (ECharts' label margin), then the gap and the title. Labels are counted on value and log
 * axes; zero for an axis that is hidden or, on the x axis, has no title.
 *
 * @param spec - The axis.
 * @param scale - Its scale.
 * @param r - Its range.
 * @param pixels - The plotting box's length along the axis.
 * @param fontSize - The figure's type size.
 * @param dim - Which axis.
 * @returns The room, in whole pixels.
 */
function axisRoom(
  spec: AxisSpec | undefined,
  scale: AxisScale,
  r: Range | undefined,
  pixels: number,
  fontSize: number,
  dim: 'x' | 'y',
): number {
  if (spec?.show === false) return 0
  const named = spec?.label !== undefined
  const gap = axisStyle(defaultMode, fontSize).nameGap
  if (dim === 'x') return named ? gap + fontSize + 2 : 0
  const title = named ? Math.round(gap * 1.5) + fontSize + 2 : 0
  if (r === undefined || (scale !== 'linear' && scale !== 'log')) return title
  const format = formatter(spec, scale)
  const size = spec?.ticks?.fontSize ?? fontSize - 1
  const widest = Math.max(
    0,
    ...tickValues(scale, spec, r, pixels, 'y', fontSize).map((v) => tickLabelWidth(format(v), size)),
  )
  return Math.max(title, Math.ceil(8 + widest + (named ? 2 * fontSize : 0) + 2))
}

// What `cartesian` and `plotRectOf` share: the figure (its top padding grown for a legend that wraps or that goes below
// the title, its left padding for the y axis's tick labels and title) and the parts.
function layout(
  layers: readonly Layer[],
  options: PlotOptions,
): { readonly fig: Figure; readonly mode: ColourMode; readonly parts: PanelParts } {
  const given = options.figure ?? makeFigure({ mode: options.mode ?? defaultMode })
  const mode = options.mode ?? given.mode
  const hasY2 = layers.some((l) => l.secondary === true)
  const rectOf = (f: Figure): Rect => {
    const area = plotArea(f)
    return { ...area, width: area.width - colourBarWidth(layers, f.fontSize) - (hasY2 ? 40 : 0) }
  }
  let fig = given
  let parts = panelParts(layers, { ...options, mode, fontSize: fig.fontSize }, rectOf(fig), 0, 0, 0)
  // The plot area gives way to a legend that does not fit on one line. With a title, a legend that does not fit beside
  // it has rows of its own below; without one, a long legend wraps, a line of type for each extra row.
  if (options.legend ?? parts.legendNames.length > 1) {
    let top = fig.padding.top
    const title = options.title ?? fig.title
    if (title === undefined) {
      top += (legendRows(fig, parts.legendNames) - 1) * (fig.fontSize + 9)
    } else top = Math.max(top, headerLayout(fig, title, parts.legendNames).top)
    if (top > fig.padding.top) {
      fig = { ...fig, padding: { ...fig.padding, top } }
      parts = panelParts(layers, { ...options, mode, fontSize: fig.fontSize }, rectOf(fig), 0, 0, 0)
    }
  }
  // A padding too small for an axis title, or wide tick labels (the powers of ten of a log axis) that push the y title
  // out, put the title past the figure's edge, where an exported SVG cuts it off: the padding grows to hold it.
  const xScale = layers.some((l) => l.xCategories !== undefined) ? 'category' : (options.x?.scale ?? 'linear')
  const yScale = layers.some((l) => l.yCategories !== undefined) ? 'category' : (options.y?.scale ?? 'linear')
  const left = axisRoom(options.y, yScale, parts.ranges.y, parts.rect.height, fig.fontSize, 'y')
  const bottom = axisRoom(options.x, xScale, parts.ranges.x, parts.rect.width, fig.fontSize, 'x')
  if (left > fig.padding.left || bottom > fig.padding.bottom) {
    const padding = {
      ...fig.padding,
      left: Math.max(fig.padding.left, left),
      bottom: Math.max(fig.padding.bottom, bottom),
    }
    fig = { ...fig, padding }
    parts = panelParts(layers, { ...options, mode, fontSize: fig.fontSize }, rectOf(fig), 0, 0, 0)
  }
  return { fig, mode, parts }
}

/**
 * Where the plotting box of a {@link cartesian} chart lands in the figure, in pixels (origin top left): the same
 * geometry `cartesian` draws with, including the room for a colour bar or a second axis, a wrapped legend, and the
 * shrunken box of `adjustable: 'box'`. With the axis ranges it lets a caller place its own marks over the chart
 * (a pixel is `rect.x + (value - range[0]) / (range[1] - range[0]) * rect.width` on a linear x axis).
 *
 * @param layers - The layers, as given to `cartesian`.
 * @param options - The options, as given to `cartesian`.
 * @returns The plotting box and the axis ranges it shows.
 * @index function The pixel rectangle and ranges of a cartesian plot: `plotRectOf(layers, options)`.
 * @example
 * ```ts
 * import { lines, plotRectOf } from 'omai-render/charts'
 * import { figure } from 'omai-render/figure'
 * const where = plotRectOf([lines([{ x: [0, 1], y: [0, 1] }])], { figure: figure() })
 * where.rect // => { x: 56, y: 28, width: 564, height: 328 }
 * ```
 */
export function plotRectOf(
  layers: readonly Layer[],
  options: PlotOptions = {},
): { readonly rect: Rect; readonly ranges: PanelParts['ranges'] } {
  const { parts } = layout(layers, options)
  return { rect: parts.rect, ranges: parts.ranges }
}

/**
 * Draw layers on one pair of axes: the figure's plotting area, axes from the limit policies and the data aspect,
 * legend, tooltip and colour bars. Every single-panel chart builder is `cartesian` of its layers, so layers from
 * different builders combine freely (`cartesian([band(...), lines(...), points(...)])`).
 *
 * @param layers - The layers, drawn in order.
 * @param options - Figure, title, axes, aspect, legend, tooltip and zoom.
 * @returns The ECharts option.
 * @index function Draw layers on one pair of axes: `cartesian([lines(curves), points(sets)])`.
 * @example
 * ```ts
 * import { cartesian, lines } from 'omai-render/charts'
 * const option = cartesian([lines([{ x: [0, 1, 2], y: [0, 1, 4] }])], { x: { label: 'x', limits: [0, 2] } })
 * option.xAxis[0].min // => 0
 * ```
 */
export function cartesian(layers: readonly Layer[], options: PlotOptions = {}): EChartsOption {
  const { fig, mode, parts } = layout(layers, options)
  const option: Record<string, unknown> = {
    ...chartFrame(
      { ...fig, mode },
      {
        ...(options.title === undefined ? {} : { title: options.title }),
        legendNames: parts.legendNames,
        ...(options.legend === undefined ? {} : { legend: options.legend }),
        ...(options.tooltip === undefined ? {} : { tooltip: options.tooltip }),
      },
    ),
    grid: [parts.grid],
    xAxis: [parts.xAxis],
    yAxis: [...parts.yAxis],
    series: [...parts.series],
    ...(parts.visualMap.length > 0 ? { visualMap: [...parts.visualMap] } : {}),
    ...(options.zoom === true
      ? {
          dataZoom: [
            { type: 'inside', xAxisIndex: [0], filterMode: 'none' },
            { type: 'inside', yAxisIndex: [0], filterMode: 'none' },
          ],
        }
      : {}),
  }
  return builtIn(option, mode, fig) as EChartsOption
}
