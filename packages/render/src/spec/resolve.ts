/**
 * Resolving a figure spec: everything a backend needs decided once, for the whole figure and in no backend's terms.
 * Colours are assigned across all panels from one cycle (marks with the same key share one), scales get their domains
 * (fitted to the marks that use them, padded unless a tight field covers them, or fixed) and their ticks, panels get
 * their rectangles on the grid with room for the header and colour bars, inner tick labels of shared scales are hidden,
 * fields are painted, and the legend lists the keyed marks with an icon by mark kind. `scaleDomains` is the cheap part
 * (domains alone) that `holdStill` reads over a run.
 */

import { contourLines } from 'omai-engine/numerics/geometry'
import type { Paint, Pixels } from 'omai-engine/scene'
import { numbers } from '../charts/_data.ts'
import { headerLayout } from '../charts/_header.ts'
import { echartsNice, stepTicks, tickCount } from '../charts/_ticks.ts'
import { argmaxMargins, regionImage } from '../charts/fields.ts'
import { fieldImage } from '../charts/matrices.ts'
import { logRange } from '../charts/plot.ts'
import type { Range } from '../figure/aspect.ts'
import { type Figure, plotArea, type Rect } from '../figure/figure.ts'
import { gridSpec, layoutGrid } from '../figure/grid.ts'
import { extentOf, legibleRange, resolveLimits, unionRange } from '../figure/limits.ts'
import { formatNumber, formatPower, logTicks } from '../theme/format.ts'
import { categoricalColour } from '../theme/palettes.ts'
import { type ColourMode, resolvePaint } from '../theme/tokens.ts'
import type { ColourScale, FieldMark, FigureSpec, Mark, PanelSpec, PositionScale, ScaleSpec } from './spec.ts'

/** A resolved axis: its scale's name and kind, its domain, its ticks with their labels, and whether they show. */
export interface ResolvedAxis {
  readonly scale: string
  readonly kind: 'linear' | 'log'
  readonly domain: Range
  readonly ticks: readonly number[]
  /** The step between linear ticks. */
  readonly step?: number
  readonly tickLabels: readonly string[]
  /** Whether the tick labels and the axis line show (false on the inner panels of a shared scale). */
  readonly showLabels: boolean
  readonly label?: string
}

/** A mark with its colour decided and its numbers read, in data coordinates. */
export type ResolvedMark =
  | {
      readonly kind: 'line'
      readonly x: readonly number[]
      readonly y: readonly number[]
      readonly colour: string
      readonly width: number
      readonly dash: 'solid' | 'dashed' | 'dotted'
      readonly opacity: number
      readonly key?: string
    }
  | {
      readonly kind: 'band'
      readonly x: readonly number[]
      readonly lower: readonly number[]
      readonly upper: readonly number[]
      readonly colour: string
      readonly opacity: number
      readonly key?: string
    }
  | {
      readonly kind: 'points'
      readonly x: readonly number[]
      readonly y: readonly number[]
      readonly colour: string
      readonly size: number
      readonly opacity: number
      readonly key?: string
    }
  | { readonly kind: 'image'; readonly x: Range; readonly y: Range; readonly pixels: Pixels; readonly opacity: number }
  | {
      readonly kind: 'paths'
      readonly paths: readonly (readonly (readonly [number, number])[])[]
      readonly colour: string
      readonly width: number
      readonly opacity: number
    }
  | {
      readonly kind: 'rule'
      readonly x?: number
      readonly y?: number
      readonly colour: string
      readonly dash: 'solid' | 'dashed' | 'dotted'
      readonly width: number
    }

/** A colour bar beside a panel: the ramp, its value range and where it sits. */
export interface ResolvedColourBar {
  readonly min: number
  readonly max: number
  readonly colours: readonly string[]
  readonly label?: string
  readonly rect: Rect
}

/** A resolved panel: where it sits, its two axes, its marks and its colour bar. */
export interface ResolvedPanel {
  readonly id: string
  /** The plotting box in pixels (origin top left). */
  readonly rect: Rect
  readonly x: ResolvedAxis
  readonly y: ResolvedAxis
  readonly title?: string
  readonly marks: readonly ResolvedMark[]
  readonly colourBar?: ResolvedColourBar
}

/** One legend entry: its label, colour and the icon of its kind of mark. */
export interface LegendEntry {
  readonly label: string
  readonly colour: string
  readonly icon: 'line' | 'band' | 'points'
}

/** A figure spec resolved: sizes, theme, header, legend and panels, in no backend's terms. */
export interface ResolvedFigure {
  readonly width: number
  readonly height: number
  readonly mode: ColourMode
  readonly fontSize: number
  /** The figure the spec was made for, with its top padding grown for the header. */
  readonly figure: Figure
  readonly title?: string
  readonly legend: { readonly show: boolean; readonly entries: readonly LegendEntry[]; readonly top: number }
  readonly panels: readonly ResolvedPanel[]
}

const PAD = 0.04
const ICON_RANK: Readonly<Record<LegendEntry['icon'], number>> = { line: 0, points: 1, band: 2 }

// The extent a mark covers on one axis, and whether it is tight (a field). Rules cover nothing.
function markExtent(mark: Mark, axis: 'x' | 'y'): { readonly range?: Range; readonly tight: boolean } {
  switch (mark.kind) {
    case 'line': {
      const y = numbers(mark.y)
      if (axis === 'y') return { ...optional(extentOf(y)), tight: false }
      const x = mark.x === undefined ? extentOf([0, y.length - 1]) : extentOf(numbers(mark.x))
      return { ...optional(x), tight: false }
    }
    case 'band': {
      const r =
        axis === 'x'
          ? extentOf(numbers(mark.x))
          : unionRange([extentOf(numbers(mark.lower)), extentOf(numbers(mark.upper))])
      return { ...optional(r), tight: false }
    }
    case 'points':
      return { ...optional(extentOf(numbers(axis === 'x' ? mark.x : mark.y))), tight: false }
    case 'field':
      return { range: axis === 'x' ? mark.x : mark.y, tight: true }
    case 'rule':
      return { tight: false }
  }
}

function optional(range: Range | undefined): { readonly range?: Range } {
  return range === undefined ? {} : { range }
}

function scaleOf(spec: FigureSpec, name: string): PositionScale {
  const s = spec.scales[name]
  return s !== undefined && (s.kind === 'linear' || s.kind === 'log') ? s : { kind: 'linear' }
}

interface Use {
  readonly panel: PanelSpec
  readonly axis: 'x' | 'y'
}

// Every use of a position scale: the panel and the axis.
function usesOf(spec: FigureSpec): Map<string, Use[]> {
  const uses = new Map<string, Use[]>()
  for (const panel of spec.panels)
    for (const axis of ['x', 'y'] as const) {
      const name = panel[axis] ?? axis
      uses.set(name, [...(uses.get(name) ?? []), { panel, axis }])
    }
  return uses
}

// The positive values a mark has on an axis (what a log scale can show).
function positiveValues(mark: Mark, axis: 'x' | 'y'): number[] {
  let values: number[]
  switch (mark.kind) {
    case 'line':
      values = axis === 'y' ? numbers(mark.y) : mark.x === undefined ? [1] : numbers(mark.x)
      break
    case 'band':
      values = axis === 'x' ? numbers(mark.x) : [...numbers(mark.lower), ...numbers(mark.upper)]
      break
    case 'points':
      values = numbers(axis === 'x' ? mark.x : mark.y)
      break
    case 'field':
      values = [...(axis === 'x' ? mark.x : mark.y)]
      break
    case 'rule':
      values = []
  }
  return values.filter((v) => v > 0 && Number.isFinite(v))
}

/**
 * The scales a spec uses without declaring them: a position scale a panel names is linear, the colour scale of a field
 * with values is sequential.
 *
 * @param spec - The figure spec.
 * @returns The undeclared scales by name.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { fieldMark, figureSpec, implicitScales } from 'omai-render/spec'
 * const field = fieldMark({ x: [0, 1], y: [0, 1], values: [[0]] })
 * const scales = implicitScales(figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [field] }] }))
 * [scales.x, scales.colour] // => [{ kind: 'linear' }, { kind: 'sequential' }]
 * ```
 */
export function implicitScales(spec: FigureSpec): Record<string, ScaleSpec> {
  const out: Record<string, ScaleSpec> = {}
  for (const p of spec.panels) {
    for (const axis of ['x', 'y'] as const) {
      const name = p[axis] ?? axis
      if (spec.scales[name] === undefined) out[name] = { kind: 'linear' }
    }
    for (const m of p.marks) {
      const name = m.kind === 'field' && m.values !== undefined ? (m.colourScale ?? 'colour') : undefined
      if (name !== undefined && spec.scales[name] === undefined) out[name] = { kind: 'sequential' }
    }
  }
  return out
}

/**
 * The domain of every scale of a spec, or of several specs taken together: a domain the spec fixes; else the union of
 * what the marks on the scale reach, padded by 4% unless a tight mark (a field) covers every other mark, with zero in
 * it when the scale asks; a log scale over the positive values; a sequential colour scale over the values of its
 * fields. Rules do not count. Over several specs (the figures of a run) the extents are joined before padding, so a
 * step with one point does not widen the whole run's domain.
 *
 * @param specs - The figure spec, or several specs drawn on the same scales.
 * @returns The domain of each scale by name.
 * @index function The domain of each scale of a figure spec, over one or several steps.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { fieldMark, figureSpec, pointMark, scaleDomains } from 'omai-render/spec'
 * const spec = figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [
 *   fieldMark({ x: [-4, 4], y: [-4, 4], values: [[0, 1], [1, 0]] }),
 *   pointMark({ x: [-1, 1], y: [0, 2] }),
 * ] }] })
 * scaleDomains(spec).x // => [-4, 4]
 * ```
 */
export function scaleDomains(specs: FigureSpec | readonly FigureSpec[]): Record<string, Range> {
  const all: readonly FigureSpec[] = Array.isArray(specs) ? specs : [specs as FigureSpec]
  const first = all[0]
  const out: Record<string, Range> = {}
  if (first === undefined) return out
  const fixed = (name: string): Range | undefined =>
    all
      .map((s) => s.scales[name])
      .map((s) => (s === undefined || s.kind === 'categorical' ? undefined : s.domain))
      .find((d) => d !== undefined)
  const names = new Set(all.flatMap((s) => [...usesOf(s).keys()]))
  for (const name of names) {
    const scale = scaleOf(first, name)
    const known = fixed(name)
    if (known !== undefined) {
      out[name] = known
      continue
    }
    const uses = all.flatMap((s) => usesOf(s).get(name) ?? [])
    if (scale.kind === 'log') {
      const positive = uses.flatMap((u) => u.panel.marks.flatMap((m) => positiveValues(m, u.axis)))
      out[name] = logRange({ kind: 'auto', pad: PAD }, extentOf(positive))
      continue
    }
    const extents = uses.flatMap((u) => u.panel.marks.map((m) => markExtent(m, u.axis)))
    const reach = unionRange(extents.map((e) => e.range))
    const cover = unionRange(extents.filter((e) => e.tight).map((e) => e.range))
    // A tight mark that covers every other mark sets the domain: no padding round a field with points on it.
    const tight = reach !== undefined && cover !== undefined && cover[0] <= reach[0] && cover[1] >= reach[1]
    out[name] = legibleRange(
      resolveLimits(
        { kind: 'auto', pad: tight ? 0 : PAD, includeZero: scale.kind === 'linear' && scale.zero === true },
        reach,
      ),
    )
  }
  const colourScales = new Map(all.flatMap((s) => Object.entries({ ...implicitScales(s), ...s.scales })))
  for (const [name, scale] of colourScales) {
    if (scale.kind !== 'sequential') continue
    const known = fixed(name)
    if (known !== undefined) {
      out[name] = known
      continue
    }
    const values = all.flatMap((s) =>
      s.panels.flatMap((p) =>
        p.marks.flatMap((m) =>
          m.kind === 'field' && m.values !== undefined && (m.colourScale ?? 'colour') === name
            ? [extentOf(numbers(m.values))]
            : [],
        ),
      ),
    )
    out[name] = unionRange(values) ?? [0, 1]
  }
  return out
}

// Ticks of a domain drawn over a length of pixels: multiples of ECharts' step on a linear scale, decades on a log one.
function ticksOf(
  kind: 'linear' | 'log',
  domain: Range,
  pixels: number,
  dim: 'x' | 'y',
  fontSize: number,
): { readonly ticks: readonly number[]; readonly step?: number; readonly labels: readonly string[] } {
  if (kind === 'log') {
    const inside = (v: number): boolean => v >= domain[0] * (1 - 1e-9) && v <= domain[1] * (1 + 1e-9)
    const ticks = logTicks(domain[0], domain[1]).major.filter(inside)
    return { ticks, labels: ticks.map(formatPower) }
  }
  const step = echartsNice((domain[1] - domain[0]) / tickCount(pixels, dim, fontSize))
  const ticks = stepTicks(domain, step) ?? []
  return { ticks, step, labels: ticks.map((v) => formatNumber(v)) }
}

// The colours of a figure: categorical scales' classes, and a mark's own colour, its key's, or the cycle's next.
interface Palette {
  readonly ofKey: (key: string | undefined, own: string | undefined) => string
  readonly classes: Map<string, readonly string[]>
}

function paletteOf(spec: FigureSpec, mode: ColourMode): Palette {
  let next = 0
  const take = (): string => categoricalColour(next++)
  const paint = (c: string): string => resolvePaint(c as Paint, mode)
  // Categorical scales take their colours first, in domain order, so classes keep their colours whatever else is drawn.
  const classes = new Map<string, readonly string[]>()
  for (const [name, scale] of Object.entries(spec.scales))
    if (scale.kind === 'categorical')
      classes.set(
        name,
        scale.domain.map((_, i) => {
          const given = scale.colours?.[i]
          return given === undefined ? take() : paint(given)
        }),
      )
  const keys = new Map<string, string>()
  return {
    classes,
    ofKey: (key, own) => {
      if (own !== undefined) {
        const c = paint(own)
        if (key !== undefined && !keys.has(key)) keys.set(key, c)
        return c
      }
      if (key === undefined) return take()
      const known = keys.get(key)
      if (known !== undefined) return known
      const c = take()
      keys.set(key, c)
      return c
    },
  }
}

function categorical(spec: FigureSpec, name: string): Extract<ColourScale, { kind: 'categorical' }> | undefined {
  const s = spec.scales[name]
  return s?.kind === 'categorical' ? s : undefined
}

type Bar = Omit<ResolvedColourBar, 'rect'>

// Fields painted so far, by mark: what they resolved to and the colours and domain they were painted with.
const PAINTED = new WeakMap<
  FieldMark,
  { readonly signature: string; readonly marks: ResolvedMark[]; readonly bar?: Bar }
>()

function resolveMarks(
  spec: FigureSpec,
  panel: PanelSpec,
  palette: Palette,
  domains: Readonly<Record<string, Range>>,
  mode: ColourMode,
  legend: Map<string, LegendEntry>,
): { readonly marks: ResolvedMark[]; readonly bar?: Bar } {
  const marks: ResolvedMark[] = []
  let bar: Bar | undefined
  const enter = (label: string | undefined, colour: string, icon: LegendEntry['icon']): void => {
    if (label === undefined) return
    const known = legend.get(label)
    if (known === undefined || ICON_RANK[icon] < ICON_RANK[known.icon]) legend.set(label, { label, colour, icon })
  }
  const keyed = (key: string | undefined): { readonly key?: string } => (key === undefined ? {} : { key })
  for (const m of panel.marks) {
    switch (m.kind) {
      case 'line': {
        const y = numbers(m.y)
        const colour = palette.ofKey(m.key, m.colour)
        const x = m.x === undefined ? y.map((_, i) => i) : numbers(m.x)
        const style = { width: m.width ?? 2, dash: m.dash ?? 'solid', opacity: m.opacity ?? 1 } as const
        marks.push({ kind: 'line', x, y, colour, ...style, ...keyed(m.key) })
        enter(m.key, colour, 'line')
        break
      }
      case 'band': {
        const colour = palette.ofKey(m.key, m.colour)
        const [x, lower, upper] = [numbers(m.x), numbers(m.lower), numbers(m.upper)]
        marks.push({ kind: 'band', x, lower, upper, colour, opacity: m.opacity ?? 0.2, ...keyed(m.key) })
        enter(m.key, colour, 'band')
        break
      }
      case 'points': {
        const x = numbers(m.x)
        const y = numbers(m.y)
        const size = m.size ?? 7
        const opacity = m.opacity ?? 1
        const scaleName = m.colourScale ?? 'colour'
        const scale = m.classes === undefined ? undefined : categorical(spec, scaleName)
        if (m.classes === undefined || scale === undefined) {
          const colour = palette.ofKey(m.key, m.colour)
          marks.push({ kind: 'points', x, y, colour, size, opacity, ...keyed(m.key) })
          enter(m.key, colour, 'points')
          break
        }
        // One group of points per class, in the class's colour, with a legend entry by the class's name.
        const colours = palette.classes.get(scaleName) ?? []
        const classes = m.classes
        scale.domain.forEach((c, i) => {
          const keep = classes.flatMap((v, k) => (v === c ? [k] : []))
          if (keep.length === 0) return
          const colour = colours[i] ?? categoricalColour(i)
          const label = scale.names?.[String(c)] ?? String(c)
          const xs = keep.map((k) => x[k] ?? Number.NaN)
          const ys = keep.map((k) => y[k] ?? Number.NaN)
          marks.push({ kind: 'points', x: xs, y: ys, colour, size, opacity, key: label })
          enter(label, colour, 'points')
        })
        break
      }
      case 'field': {
        const scaleName = m.colourScale ?? 'colour'
        const scale = spec.scales[scaleName]
        const opacity = m.opacity ?? 1
        // A field painted before with the same colours (the same mark object, as a figure redrawn for a hover or by a
        // clock that keeps its fields) is taken from the cache: painting is most of what resolving a field costs.
        const signature = JSON.stringify([mode, opacity, palette.classes.get(scaleName), domains[scaleName], scale])
        const painted = PAINTED.get(m)
        if (painted !== undefined && painted.signature === signature) {
          marks.push(...painted.marks)
          if (painted.bar !== undefined) bar = painted.bar
          break
        }
        const before = marks.length
        if (m.classes !== undefined) {
          const colours = palette.classes.get(scaleName) ?? m.classes.map((_, i) => categoricalColour(i))
          const image = regionImage(m.classes, { x: [...m.x], y: [...m.y], colours, mode })
          marks.push({ kind: 'image', x: image.x, y: image.y, pixels: image.pixels, opacity })
          if ((m.boundaries ?? true) && m.classes.length > 1) {
            const all = argmaxMargins(m.classes)
            const margins = m.classes.length === 2 ? all.slice(0, 1) : all
            const paths = margins.flatMap((g) => contourLines(g, 0, { x: image.xs, y: image.ys }))
            marks.push({ kind: 'paths', paths, colour: resolvePaint('fg', mode), width: 1.2, opacity: 0.8 })
          }
        } else if (m.values !== undefined) {
          const sequential = scale?.kind === 'sequential' ? scale : undefined
          const image = fieldImage(m.values, {
            x: [...m.x],
            y: [...m.y],
            mode,
            range: domains[scaleName] ?? [0, 1],
            ...(sequential?.ramp === undefined ? {} : { ramp: sequential.ramp }),
          })
          marks.push({ kind: 'image', x: image.x, y: image.y, pixels: image.pixels, opacity })
          bar = {
            min: image.colourBar.min,
            max: image.colourBar.max,
            colours: image.colourBar.colours,
            ...(sequential?.label === undefined ? {} : { label: sequential.label }),
          }
        }
        PAINTED.set(m, { signature, marks: marks.slice(before), ...(bar === undefined ? {} : { bar }) })
        break
      }
      case 'rule':
        marks.push({
          kind: 'rule',
          ...(m.x === undefined ? {} : { x: m.x }),
          ...(m.y === undefined ? {} : { y: m.y }),
          colour: resolvePaint((m.colour ?? 'muted') as Paint, mode),
          dash: m.dash ?? 'dashed',
          width: m.width ?? 1,
        })
        break
    }
  }
  return bar === undefined ? { marks } : { marks, bar }
}

// The room a colour bar takes right of its panel: its gap, swatch, text and a margin, as `colourBarWidth` reckons it.
function barRoom(label: string | undefined, fontSize: number): number {
  const chars = Math.max(5, ...(label ?? '').split('\n').map((line) => line.length))
  return Math.max(64, Math.ceil(12 + 10 + 6 + chars * (fontSize - 1) * 0.6 + 6))
}

/**
 * Resolve a figure spec: colours from one cycle across the figure (a key keeps its colour everywhere, categorical
 * scales first), scale domains and ticks (a shared scale has one domain and one set of ticks; its inner panels hide
 * their tick labels), panel rectangles on the grid below the header and beside their colour bars, fields painted, and
 * the legend's entries with an icon by mark kind (a line beats points, points beat a band).
 *
 * @param spec - The figure spec.
 * @returns The resolved figure, which any backend draws.
 * @index function Decide a figure spec's colours, scales, ticks, layout and legend for any backend.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark, resolveFigure } from 'omai-render/spec'
 * const r = resolveFigure(figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [
 *   lineMark({ y: [1, 2], key: 'a' }), lineMark({ y: [2, 3], key: 'b' }), lineMark({ y: [0, 1], key: 'c' }),
 * ] }] }))
 * r.legend.entries.map((e) => e.colour) // => ['#1f77b4', '#ff7f0e', '#2ca02c']
 * ```
 */
export function resolveFigure(spec: FigureSpec): ResolvedFigure {
  const fig = spec.figure
  const mode = fig.mode
  const fontSize = fig.fontSize
  const domains = scaleDomains(spec)
  const palette = paletteOf(spec, mode)
  const legend = new Map<string, LegendEntry>()
  const resolved = spec.panels.map((p) => ({ panel: p, ...resolveMarks(spec, p, palette, domains, mode, legend) }))
  const entries = [...legend.values()]
  const show = (spec.legend ?? entries.length > 0) && entries.length > 0
  const title = spec.title ?? fig.title
  const header = show
    ? headerLayout(
        fig,
        title,
        entries.map((e) => e.label),
      )
    : { top: 0 }
  const figure: Figure = { ...fig, padding: { ...fig.padding, top: Math.max(fig.padding.top, header.top) } }
  // The grid: as many rows and columns as the panels reach, gaps small where a scale is shared and labels hide.
  const rows = spec.rows ?? Math.max(1, ...spec.panels.map((p) => (p.row ?? 0) + (p.rowSpan ?? 1)))
  const cols = spec.cols ?? Math.max(1, ...spec.panels.map((p) => (p.col ?? 0) + (p.colSpan ?? 1)))
  const uses = usesOf(spec)
  const shared = (axis: 'x' | 'y'): boolean =>
    spec.panels.length > 1 && spec.panels.every((p) => (uses.get(p[axis] ?? axis)?.length ?? 0) > 1)
  const titled = spec.panels.some((p) => p.title !== undefined)
  const grid = gridSpec(rows, cols, {
    wspace: spec.wspace ?? (shared('y') ? 20 : 56),
    hspace: spec.hspace ?? (shared('x') ? (titled ? fontSize + 16 : 16) : 52),
    cells: spec.panels.map((p) => ({
      id: p.id,
      row: p.row ?? 0,
      col: p.col ?? 0,
      ...(p.rowSpan === undefined ? {} : { rowSpan: p.rowSpan }),
      ...(p.colSpan === undefined ? {} : { colSpan: p.colSpan }),
    })),
  })
  const cells = layoutGrid(grid, plotArea(figure))
  // A colour bar takes its room from every panel that ends in its column, so the column stays aligned.
  const lastCol = (p: PanelSpec): number => (p.col ?? 0) + (p.colSpan ?? 1) - 1
  const room = new Map<number, number>()
  for (const r of resolved)
    if (r.bar !== undefined)
      room.set(lastCol(r.panel), Math.max(room.get(lastCol(r.panel)) ?? 0, barRoom(r.bar.label, fontSize)))
  const rectOf = (p: PanelSpec): Rect => {
    const cell = cells[p.id] ?? plotArea(figure)
    return { ...cell, width: Math.max(0, cell.width - (room.get(lastCol(p)) ?? 0)) }
  }
  // A shared scale's ticks are made for its smallest panel, so every panel shows the same ticks.
  const pixels = new Map<string, number>()
  for (const p of spec.panels)
    for (const axis of ['x', 'y'] as const) {
      const id = `${axis}:${p[axis] ?? axis}`
      const rect = rectOf(p)
      const length = axis === 'x' ? rect.width : rect.height
      pixels.set(id, Math.min(pixels.get(id) ?? Number.POSITIVE_INFINITY, length))
    }
  // Inner panels of a shared scale hide their labels: x labels show on the lowest panels, y labels on the leftmost.
  const showLabels = (p: PanelSpec, axis: 'x' | 'y'): boolean => {
    const users = uses.get(p[axis] ?? axis) ?? []
    if (users.length < 2) return true
    if (axis === 'x') {
      const bottom = Math.max(...users.map((u) => (u.panel.row ?? 0) + (u.panel.rowSpan ?? 1)))
      return (p.row ?? 0) + (p.rowSpan ?? 1) === bottom
    }
    return (p.col ?? 0) === Math.min(...users.map((u) => u.panel.col ?? 0))
  }
  const axisOf = (p: PanelSpec, axis: 'x' | 'y'): ResolvedAxis => {
    const name = p[axis] ?? axis
    const scale = scaleOf(spec, name)
    const domain = domains[name] ?? [0, 1]
    const t = ticksOf(scale.kind, domain, pixels.get(`${axis}:${name}`) ?? 300, axis, fontSize)
    return {
      scale: name,
      kind: scale.kind,
      domain,
      ticks: t.ticks,
      ...(t.step === undefined ? {} : { step: t.step }),
      tickLabels: t.labels,
      showLabels: showLabels(p, axis),
      ...(scale.label === undefined ? {} : { label: scale.label }),
    }
  }
  const panels = resolved.map((r): ResolvedPanel => {
    const rect = rectOf(r.panel)
    const barRect: Rect = { x: rect.x + rect.width + 12, y: rect.y, width: 10, height: Math.max(40, rect.height - 24) }
    return {
      id: r.panel.id,
      rect,
      x: axisOf(r.panel, 'x'),
      y: axisOf(r.panel, 'y'),
      ...(r.panel.title === undefined ? {} : { title: r.panel.title }),
      marks: r.marks,
      ...(r.bar === undefined ? {} : { colourBar: { ...r.bar, rect: barRect } }),
    }
  })
  return {
    width: fig.width,
    height: fig.height,
    mode,
    fontSize,
    figure,
    ...(title === undefined ? {} : { title }),
    legend: { show, entries, top: header.legendTop ?? 4 },
    panels,
  }
}
