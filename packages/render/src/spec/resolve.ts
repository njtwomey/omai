/**
 * Resolving a figure spec: everything a backend needs decided once, for the whole figure and in no backend's terms.
 * Colours are assigned across all panels from one cycle (marks with the same key share one; categorical scales take
 * theirs first), scales get their domains (fitted to the marks that use them, padded unless a tight field covers them,
 * kept at zero under bars and areas, or fixed) and their ticks, panels get their rectangles on the grid with room for
 * the header, the legend, colour bars and secondary axes, inner tick labels of shared scales are hidden, a data aspect
 * is met, bars are placed side by side or stacked, fields and contours become images and paths, and the legend lists
 * the keyed marks with an icon by mark kind. `scaleDomains` is the cheap part (domains alone) that `holdStill` reads
 * over a run.
 */

import { contourLevels, contourLines } from 'omai-engine/numerics/geometry'
import type { Paint, Pixels, Scene } from 'omai-engine/scene'
import { linspace, toFlat } from 'omai-engine/tensor'
import { grid2d, gridRows, numbers } from '../charts/_data.ts'
import { headerLayout, legendRows, textWidth } from '../charts/_header.ts'
import { argmaxMargins, regionImage } from '../charts/fields.ts'
import { fieldImage, rampStops } from '../charts/matrices.ts'
import { logRange } from '../charts/plot.ts'
import { boxForAspect, fitDataAspect, type Range } from '../figure/aspect.ts'
import { type Figure, plotArea, type Rect } from '../figure/figure.ts'
import { type CellSpec, gridSpec, layoutGrid } from '../figure/grid.ts'
import { extentOf, legibleRange, padRange, resolveLimits, unionRange } from '../figure/limits.ts'
import { formatNumber } from '../theme/format.ts'
import { categoricalColour, interpolateColours, mixColours, relativeLuminance } from '../theme/palettes.ts'
import { type ColourMode, resolvePaint } from '../theme/tokens.ts'
import {
  barWidth,
  type Categories,
  categoriesOf,
  colourUse,
  type Levels,
  levelsOf,
  namedPositions,
  reachOf,
  scaleName,
  sizeUse,
  valueDomain,
  vectorScale,
} from './_read.ts'
import { indices, type PositionKind, positionsOf, ticksOf } from './_scales.ts'
import type {
  ColourScale,
  FieldMark,
  FigureSpec,
  LegendSpec,
  Mark,
  MarkerScale,
  MarkShape,
  PanelSpec,
  PointMark,
  PositionScale,
  ScaleSpec,
} from './spec.ts'

type Dash = 'solid' | 'dashed' | 'dotted'

/** A resolved axis: its scale's name and kind, its domain, its ticks with their labels, and whether they show. */
export interface ResolvedAxis {
  readonly scale: string
  readonly kind: PositionKind
  /** The domain in numbers: a band scale of n categories runs from -0.5 to n - 0.5. */
  readonly domain: Range
  readonly reverse: boolean
  readonly ticks: readonly number[]
  /** The step between linear ticks. */
  readonly step?: number
  readonly tickLabels: readonly string[]
  /** Whether the tick labels and the axis line show (false on the inner panels of a shared scale). */
  readonly showLabels: boolean
  /** Whether grid lines are drawn at the ticks. */
  readonly grid: boolean
  /** Tick labels turned by this many degrees, anticlockwise. */
  readonly rotate?: number
  /** The tick labels' font, where the scale sets it. */
  readonly tickFont?: { readonly size?: number; readonly family?: string; readonly weight?: 'normal' | 'bold' | number }
  /** On a band scale, one category label in this many shows (the first, then every so many). */
  readonly every?: number
  readonly label?: string
  /** The categories of a band scale. */
  readonly categories?: readonly string[]
}

/** Where a mark is drawn (against the panel's secondary y axis when set), and its data's ids and tooltip text. */
interface Placed {
  readonly secondary?: boolean
  /** An id per datum, for linked hover and selection. */
  readonly ids?: readonly (string | number)[]
  /** A line of tooltip text per datum. */
  readonly tooltip?: readonly string[]
}

/** A mark with its colour decided and its numbers read, in data coordinates (positions as numbers). */
export type ResolvedMark =
  | (Placed & {
      readonly kind: 'line'
      readonly x: readonly number[]
      readonly y: readonly number[]
      readonly colour: string
      readonly width: number
      readonly dash: Dash
      readonly opacity: number
      readonly key?: string
    })
  | (Placed & {
      readonly kind: 'band'
      readonly x: readonly number[]
      readonly lower: readonly number[]
      readonly upper: readonly number[]
      readonly colour: string
      readonly opacity: number
      readonly key?: string
    })
  | (Placed & {
      readonly kind: 'points'
      readonly x: readonly number[]
      readonly y: readonly number[]
      readonly colour: string
      /** A colour per point (points coloured by value). */
      readonly colours?: readonly string[]
      readonly size: number
      /** A size per point in pixels (points sized by value). */
      readonly sizes?: readonly number[]
      readonly shape: MarkShape
      /** A shape per point (points shaped by class). */
      readonly shapes?: readonly MarkShape[]
      /** A marker of its own: an SVG path fitted to the size (instead of the shape). */
      readonly symbol?: string
      /** An angle per point in degrees clockwise. */
      readonly rotations?: readonly number[]
      readonly hollow: boolean
      readonly opacity: number
      readonly outline: boolean
      readonly key?: string
      /** A label per point and how it is set (resolved: position, size, colour, weight, family, offset). */
      readonly labels?: readonly string[]
      readonly label?: ResolvedPointLabel
    })
  | { readonly kind: 'image'; readonly x: Range; readonly y: Range; readonly pixels: Pixels; readonly opacity: number }
  | {
      readonly kind: 'paths'
      readonly paths: readonly (readonly (readonly [number, number])[])[]
      readonly colour: string
      readonly width: number
      readonly opacity: number
    }
  | (Placed & {
      readonly kind: 'rule'
      readonly x?: number
      readonly y?: number
      readonly colour: string
      readonly dash: Dash
      readonly width: number
      readonly key?: string
    })
  | (Placed & {
      readonly kind: 'rects'
      readonly x0: readonly number[]
      readonly x1: readonly number[]
      readonly y0: readonly number[]
      readonly y1: readonly number[]
      readonly colour: string
      /** A colour per rectangle (cells coloured by value). */
      readonly colours?: readonly string[]
      readonly opacity: number
      /** The gap left between adjoining rectangles, in pixels. */
      readonly gap: number
      readonly key?: string
    })
  | (Placed & {
      readonly kind: 'text'
      readonly x: readonly number[]
      readonly y: readonly number[]
      readonly text: readonly string[]
      readonly colour: string
      readonly colours?: readonly string[]
      readonly size: number
      readonly anchor: 'start' | 'middle' | 'end'
      readonly baseline: 'top' | 'middle' | 'bottom'
      readonly offset: readonly [number, number]
      readonly weight: 'normal' | 'bold'
    })
  | (Placed & {
      readonly kind: 'errorbars'
      readonly at: readonly number[]
      readonly lower: readonly number[]
      readonly upper: readonly number[]
      readonly horizontal: boolean
      /** Half the cap's length in pixels. */
      readonly cap: number
      readonly colour: string
      readonly width: number
      readonly key?: string
    })
  | {
      readonly kind: 'arrows'
      readonly x0: readonly number[]
      readonly y0: readonly number[]
      readonly x1: readonly number[]
      readonly y1: readonly number[]
      readonly colour: string
      readonly colours?: readonly string[]
      readonly width: number
      /** The head's length in pixels. */
      readonly head: number
      readonly key?: string
    }
  | {
      readonly kind: 'span'
      readonly x?: Range
      readonly y?: Range
      readonly colour: string
      readonly opacity: number
      readonly key?: string
    }

/** A colour bar: the ramp of a colour scale, its value range and where it sits (beside a panel, or the figure's). */
export interface ResolvedColourBar {
  readonly scale: string
  readonly min: number
  readonly max: number
  readonly colours: readonly string[]
  readonly label?: string
  readonly rect: Rect
  /** The panel it sits beside, or none for a bar of the whole figure. */
  readonly panel?: string
  /** The range of values selected on it (a field of its scale with `selected`), drawn over the bar. */
  readonly selected?: Range
}

/**
 * Where a colour bar's selection sits on it, in pixels: the top and bottom of the selected part (high values at the
 * top), clamped to the bar; undefined when nothing is selected.
 *
 * @param bar - A resolved colour bar.
 * @returns The selected part's top and bottom.
 * @example
 * ```ts
 * import { barSelection } from 'omai-render/spec'
 * const rect = { x: 0, y: 0, width: 10, height: 100 }
 * barSelection({ scale: 'c', min: 0, max: 10, colours: [], rect, selected: [2, 5] }) // => { top: 50, bottom: 80 }
 * ```
 */
export function barSelection(bar: ResolvedColourBar): { readonly top: number; readonly bottom: number } | undefined {
  const s = bar.selected
  if (s === undefined) return undefined
  const span = bar.max - bar.min || 1
  const at = (v: number): number => bar.rect.y + bar.rect.height * (1 - Math.min(1, Math.max(0, (v - bar.min) / span)))
  return { top: at(Math.max(s[0], s[1])), bottom: at(Math.min(s[0], s[1])) }
}

/** A resolved panel: where it sits, its axes (a secondary y on the right when used) and its marks. */
export interface ResolvedPanel {
  readonly id: string
  /** The plotting box in pixels (origin top left). */
  readonly rect: Rect
  readonly x: ResolvedAxis
  readonly y: ResolvedAxis
  readonly y2?: ResolvedAxis
  readonly title?: string
  readonly marks: readonly ResolvedMark[]
}

/** How a point mark's labels are set, resolved: every field decided. */
export interface ResolvedPointLabel {
  readonly position: 'right' | 'top' | 'left' | 'bottom' | 'inside'
  readonly size: number
  readonly colour: string
  readonly weight: 'normal' | 'bold'
  readonly family?: string
  readonly offset: readonly [number, number]
}

/** One legend entry: its label, colour and the icon of its kind of mark. */
export interface LegendEntry {
  readonly label: string
  readonly colour: string
  readonly icon: 'line' | 'band' | 'points' | 'rect'
  readonly dash?: Dash
  readonly shape?: MarkShape
}

/**
 * The legend: its entries, where it goes, and its box: for `top`, `top` is the line it sits on (right-aligned); for
 * `right`, `bottom` and `inside`, `box` is where its entries go, one per line (`right`, `inside`) or along a line.
 */
export interface ResolvedLegend {
  readonly show: boolean
  readonly entries: readonly LegendEntry[]
  readonly position: 'top' | 'right' | 'bottom' | 'inside'
  readonly top: number
  readonly box?: Rect
}

/** A text cell placed on the grid. */
export interface ResolvedText {
  readonly id: string
  readonly rect: Rect
  readonly text: string
  readonly tex: boolean
  readonly align: 'start' | 'middle' | 'end'
  readonly size: number
}

/** A scene cell placed on the grid: its cell, the box the scene is drawn in, and the scene's scale into it. */
export interface ResolvedSceneCell {
  readonly id: string
  readonly rect: Rect
  /** Where the scene is drawn: its own aspect, centred in the cell (or its own size at the cell's top left). */
  readonly box: Rect
  /** Pixels per scene unit. */
  readonly scale: number
  readonly scene: Scene
  readonly title?: string
}

/** A figure spec resolved: sizes, theme, header, legend, colour bars, text cells and panels, in no backend's terms. */
export interface ResolvedFigure {
  readonly width: number
  readonly height: number
  readonly mode: ColourMode
  readonly fontSize: number
  /** The figure the spec was made for, with its padding grown for the header and the legend. */
  readonly figure: Figure
  readonly title?: string
  readonly legend: ResolvedLegend
  readonly panels: readonly ResolvedPanel[]
  readonly colourBars: readonly ResolvedColourBar[]
  readonly texts: readonly ResolvedText[]
  /** The scenes on the grid. */
  readonly scenes: readonly ResolvedSceneCell[]
  /** What the live backend answers to. */
  readonly interaction: { readonly tooltip: 'axis' | 'item' | false; readonly zoom: boolean }
}

const PAD = 0.04
const ICON_RANK: Readonly<Record<LegendEntry['icon'], number>> = { line: 0, points: 1, rect: 2, band: 3 }
const SHAPES: readonly MarkShape[] = ['circle', 'square', 'triangle', 'diamond', 'cross']
const BAR_GAP = 0.3
const BAR_MAX = 48

function isPosition(s: ScaleSpec | undefined): s is PositionScale {
  return s !== undefined && (s.kind === 'linear' || s.kind === 'log' || s.kind === 'time' || s.kind === 'band')
}

// The scale names each panel's axes use, with the panel and the marks on each.
interface Use {
  readonly panel: PanelSpec
  readonly axis: 'x' | 'y'
  readonly marks: readonly Mark[]
}

function usesOf(spec: FigureSpec): Map<string, Use[]> {
  const uses = new Map<string, Use[]>()
  const add = (name: string, use: Use): void => {
    uses.set(name, [...(uses.get(name) ?? []), use])
  }
  for (const panel of spec.panels) {
    add(scaleName(panel, 'x'), { panel, axis: 'x', marks: panel.marks })
    add(scaleName(panel, 'y'), { panel, axis: 'y', marks: panel.marks.filter((m) => m.secondary !== true) })
    const second = panel.marks.filter((m) => m.secondary === true)
    if (second.length > 0 || panel.y2 !== undefined) add(panel.y2 ?? 'y2', { panel, axis: 'y', marks: second })
  }
  return uses
}

// Classes in order: numbers ascending, names in order of first use.
function classOrder(values: readonly (string | number)[]): (string | number)[] {
  const out: (string | number)[] = []
  for (const v of values) if (!out.includes(v)) out.push(v)
  return out.every((v) => typeof v === 'number') ? out.sort((a, b) => (a as number) - (b as number)) : out
}

/**
 * The scales a spec uses without declaring them: a position scale a panel names is linear (a band scale when its marks
 * give category names), a colour scale that marks colour by value is sequential, one they colour by class is
 * categorical over the classes met, and size and shape scales are made for the marks that use them.
 *
 * @param spec - The figure spec.
 * @returns The undeclared scales by name.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { barMark, fieldMark, figureSpec, implicitScales } from 'omai-render/spec'
 * const field = fieldMark({ x: [0, 1], y: [0, 1], values: [[0]] })
 * const bars = barMark({ at: ['a', 'b'], value: [1, 2] })
 * const scales = implicitScales(figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [field, bars] }] }))
 * [scales.x, scales.y, scales.colour] // => [{ kind: 'band' }, { kind: 'linear' }, { kind: 'sequential' }]
 * ```
 */
export function implicitScales(spec: FigureSpec): Record<string, ScaleSpec> {
  const out: Record<string, ScaleSpec> = {}
  const named = namedPositions(spec)
  const missing = (name: string): boolean => spec.scales[name] === undefined && out[name] === undefined
  const classes = new Map<string, (string | number)[]>()
  const shapes = new Map<string, (string | number)[]>()
  for (const [name] of usesOf(spec))
    if (missing(name)) out[name] = named.has(name) ? { kind: 'band' } : { kind: 'linear' }
  for (const p of spec.panels)
    for (const m of p.marks) {
      const colour = colourUse(m)
      if (colour !== undefined && missing(colour.scale)) out[colour.scale] = { kind: 'sequential' }
      const size = sizeUse(m)
      if (size !== undefined && missing(size.scale)) out[size.scale] = { kind: 'size' }
      if (m.kind === 'points' && m.classes !== undefined) {
        const name = m.colourScale ?? 'colour'
        if (spec.scales[name] === undefined) classes.set(name, [...(classes.get(name) ?? []), ...m.classes])
      }
      if (m.kind === 'points' && m.shapes !== undefined) {
        const name = m.shapeScale ?? 'shape'
        if (spec.scales[name] === undefined) shapes.set(name, [...(shapes.get(name) ?? []), ...m.shapes])
      }
    }
  for (const [name, list] of classes)
    if (out[name] === undefined) out[name] = { kind: 'categorical', domain: classOrder(list) }
  for (const [name, list] of shapes)
    if (out[name] === undefined) out[name] = { kind: 'shape', domain: classOrder(list) }
  return out
}

function allScales(spec: FigureSpec): Record<string, ScaleSpec> {
  return { ...implicitScales(spec), ...spec.scales }
}

/**
 * The domain of every scale of a spec, or of several specs taken together: a domain the spec fixes; else the union of
 * what the marks on the scale reach (and the values it must include), padded by 4% unless a tight mark (a field)
 * covers every other mark, kept at zero under bars and areas and when the scale asks, or under the scale's limit
 * policy; a log scale over the positive values; a band scale from -0.5 to n - 0.5 for its n categories; a colour scale
 * over the values of its marks (symmetric about its centre when diverging); a size scale over its sizes. Rules and
 * spans do not count. Over several specs (the figures of a run) the extents are joined before padding, so a step with
 * one point does not widen the whole run's domain.
 *
 * @param specs - The figure spec, or several specs drawn on the same scales.
 * @returns The domain of each scale by name.
 * @index function The domain of each scale of a figure spec, over one or several steps.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { barMark, fieldMark, figureSpec, pointMark, scaleDomains } from 'omai-render/spec'
 * const spec = figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [
 *   fieldMark({ x: [-4, 4], y: [-4, 4], values: [[0, 1], [1, 0]] }),
 *   pointMark({ x: [-1, 1], y: [0, 2] }),
 * ] }] })
 * scaleDomains(spec).x // => [-4, 4]
 * const bars = figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [barMark({ at: ['a', 'b'], value: [2, 5] })] }] })
 * [scaleDomains(bars).x, scaleDomains(bars).y] // => [[-0.5, 1.5], [0, 5.2]]
 * ```
 */
export function scaleDomains(specs: FigureSpec | readonly FigureSpec[]): Record<string, Range> {
  const all: readonly FigureSpec[] = Array.isArray(specs) ? specs : [specs as FigureSpec]
  const first = all[0]
  const out: Record<string, Range> = {}
  if (first === undefined) return out
  const scales = all.map(allScales)
  const scaleOf = (name: string): ScaleSpec | undefined => scales.map((s) => s[name]).find((s) => s !== undefined)
  const fixed = (name: string): Range | undefined =>
    scales
      .map((s) => s[name])
      .map((s) =>
        s === undefined || !('domain' in s) || s.kind === 'band' || s.kind === 'categorical' || s.kind === 'shape'
          ? undefined
          : (s.domain as Range | undefined),
      )
      .find((d) => d !== undefined)
  const cats = all.map((s, i) => categoriesOf(s, scales[i] ?? {}))
  const reaches = new Map<string, { values: number[]; tight: Range[]; zero: boolean }>()
  all.forEach((spec, i) => {
    const c = cats[i] ?? new Map()
    for (const [name, uses] of usesOf(spec)) {
      const acc = reaches.get(name) ?? { values: [], tight: [], zero: false }
      reaches.set(name, acc)
      for (const u of uses) {
        const levels = levelsOf(u.panel, c)
        for (const m of u.marks) {
          const r = reachOf(m, u.axis, u.panel, c, levels)
          for (const v of r.values) acc.values.push(v)
          const e = r.tight ? extentOf(r.values) : undefined
          if (e !== undefined) acc.tight.push(e)
          if (r.zero) acc.zero = true
        }
      }
    }
  })
  for (const [name, acc] of reaches) {
    const scale = scaleOf(name)
    const s: PositionScale = isPosition(scale) ? scale : { kind: 'linear' }
    if (s.kind === 'band') {
      const n = Math.max(1, ...cats.map((c) => c.get(name)?.length ?? 0))
      out[name] = [-0.5, n - 0.5]
      continue
    }
    const known = fixed(name)
    if (known !== undefined) {
      out[name] = known[1] > known[0] ? known : padRange(known)
      continue
    }
    const include = s.include ?? []
    if (s.kind === 'log') {
      const positive = [...acc.values, ...include].filter((v) => v > 0 && Number.isFinite(v))
      out[name] = logRange(s.limits ?? { kind: 'auto', pad: PAD }, extentOf(positive))
      continue
    }
    const reach = extentOf([...acc.values, ...include])
    const cover = unionRange(acc.tight)
    // A tight mark that covers every other mark sets the domain: no padding round a field with points on it.
    const tight = reach !== undefined && cover !== undefined && cover[0] <= reach[0] && cover[1] >= reach[1]
    const zero = (s.kind === 'linear' && s.zero === true) || acc.zero
    out[name] = legibleRange(
      resolveLimits(s.limits ?? { kind: 'auto', pad: tight ? 0 : PAD, includeZero: zero }, reach),
    )
  }
  const names = new Set(scales.flatMap((s) => Object.keys(s)))
  for (const name of names) {
    const scale = scaleOf(name)
    if (scale === undefined || (scale.kind !== 'sequential' && scale.kind !== 'diverging' && scale.kind !== 'size'))
      continue
    const known = fixed(name)
    if (known !== undefined) {
      out[name] = known
      continue
    }
    const values: number[] = []
    for (const spec of all)
      for (const p of spec.panels)
        for (const m of p.marks) {
          const use = scale.kind === 'size' ? sizeUse(m) : colourUse(m)
          if (use === undefined || use.scale !== name) continue
          const vs = typeof use.values === 'function' ? use.values() : use.values
          const e = extentOf(vs)
          if (e !== undefined) values.push(e[0], e[1])
        }
    const include = scale.kind === 'sequential' ? (scale.include ?? []) : []
    const centre = scale.kind === 'diverging' ? (scale.centre ?? 0) : undefined
    out[name] = valueDomain(values, include, centre) ?? [0, 1]
  }
  return out
}

// The colours of a figure: categorical scales' classes, and a mark's own colour, its key's, or the cycle's next.
interface Palette {
  readonly ofKey: (key: string | undefined, own: string | undefined) => string
  readonly classes: Map<string, readonly string[]>
  readonly paint: (c: string) => string
}

function paletteOf(scales: Readonly<Record<string, ScaleSpec>>, mode: ColourMode): Palette {
  let next = 0
  const take = (): string => categoricalColour(next++, mode)
  const paint = (c: string): string => resolvePaint(c as Paint, mode)
  // Categorical scales take their colours first, in domain order, so classes keep their colours whatever else is drawn.
  const classes = new Map<string, readonly string[]>()
  for (const [name, scale] of Object.entries(scales))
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
    paint,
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

// The colour of every mark that has one, and the legend, decided in the order the marks come: series marks take the
// cycle's next colour (or their key's); guides (rules, spans, error bars, text, contours) keep a theme colour unless
// keyed or given one.
interface Plan {
  readonly colour: Map<Mark, string>
  readonly legend: Map<string, LegendEntry>
}

function planColours(spec: FigureSpec, scales: Readonly<Record<string, ScaleSpec>>, palette: Palette): Plan {
  const colour = new Map<Mark, string>()
  const legend = new Map<string, LegendEntry>()
  const enter = (label: string | undefined, entry: Omit<LegendEntry, 'label'>): void => {
    if (label === undefined) return
    const known = legend.get(label)
    if (known === undefined || ICON_RANK[entry.icon] < ICON_RANK[known.icon]) legend.set(label, { label, ...entry })
  }
  const guide = (m: Mark, token: string): string =>
    m.key === undefined && m.colour === undefined ? palette.paint(token) : palette.ofKey(m.key, m.colour)
  for (const p of spec.panels)
    for (const m of p.marks) {
      switch (m.kind) {
        case 'line': {
          const c = palette.ofKey(m.key, m.colour)
          colour.set(m, c)
          enter(m.key, {
            colour: c,
            icon: 'line',
            ...(m.dash === undefined || m.dash === 'solid' ? {} : { dash: m.dash }),
          })
          break
        }
        case 'area':
        case 'band': {
          const c = palette.ofKey(m.key, m.colour)
          colour.set(m, c)
          enter(m.key, { colour: c, icon: m.kind === 'area' && m.line !== false ? 'line' : 'band' })
          break
        }
        case 'points': {
          const scale = m.classes === undefined ? undefined : scales[m.colourScale ?? 'colour']
          if (scale?.kind === 'categorical' && m.classes !== undefined) {
            const colours = palette.classes.get(m.colourScale ?? 'colour') ?? []
            const shapeScale = m.shapes === undefined ? undefined : scales[m.shapeScale ?? 'shape']
            scale.domain.forEach((c, i) => {
              const k = m.classes?.indexOf(c) ?? -1
              if (k < 0) return
              const label = scale.names?.[String(c)] ?? String(c)
              const shape = shapeOf(shapeScale, m.shapes?.[k], m.shape)
              enter(label, { colour: colours[i] ?? categoricalColour(i), icon: 'points', shape })
            })
            break
          }
          if (m.values !== undefined) break
          const c = palette.ofKey(m.key, m.colour)
          colour.set(m, c)
          enter(m.key, { colour: c, icon: 'points', shape: m.shape ?? 'circle' })
          break
        }
        case 'bars':
        case 'rects': {
          if (m.kind === 'rects' && m.values !== undefined) break
          const c = palette.ofKey(m.key, m.colour)
          colour.set(m, c)
          enter(m.key, { colour: c, icon: 'rect' })
          break
        }
        case 'vectors': {
          if (m.colourScale !== undefined) break
          const c = palette.ofKey(m.key, m.colour)
          colour.set(m, c)
          enter(m.key, { colour: c, icon: 'line' })
          break
        }
        case 'errorbars':
        case 'contours':
        case 'rule': {
          if (m.kind === 'contours' && m.colourScale !== undefined) break
          const c = guide(m, m.kind === 'rule' ? 'muted' : 'fg')
          colour.set(m, c)
          enter(m.key, { colour: c, icon: 'line' })
          break
        }
        case 'span': {
          const c = guide(m, 'muted')
          colour.set(m, c)
          enter(m.key, { colour: c, icon: 'band' })
          break
        }
        case 'text':
          colour.set(m, guide(m, 'fgSecondary'))
          break
        case 'field':
          break
      }
    }
  return { colour, legend }
}

function shapeOf(
  scale: ScaleSpec | undefined,
  value: string | number | undefined,
  fixed: MarkShape | undefined,
): MarkShape {
  if (scale?.kind !== 'shape' || value === undefined) return fixed ?? 'circle'
  const i = scale.domain.indexOf(value)
  return i < 0 ? (fixed ?? 'circle') : (scale.shapes?.[i] ?? SHAPES[i % SHAPES.length] ?? 'circle')
}

// A value-to-colour map of a sequential or diverging scale, its stops and its domain.
interface Ramp {
  readonly stops: readonly string[]
  readonly domain: Range
  readonly at: (v: number) => string | undefined
}

function rampOf(scale: ScaleSpec | undefined, domain: Range | undefined, mode: ColourMode): Ramp | undefined {
  if (scale === undefined || (scale.kind !== 'sequential' && scale.kind !== 'diverging')) return undefined
  const stops = rampStops(scale.ramp, mode, scale.kind === 'diverging')
  const d = domain ?? [0, 1]
  const span = d[1] - d[0] || 1
  return {
    stops,
    domain: d,
    at: (v) =>
      Number.isFinite(v) ? interpolateColours(stops, Math.min(1, Math.max(0, (v - d[0]) / span))) : undefined,
  }
}

type Bar = Omit<ResolvedColourBar, 'rect' | 'panel'>

// Fields painted so far, by mark: what they resolved to and the colours and domain they were painted with.
const PAINTED = new WeakMap<FieldMark, { readonly signature: string; readonly marks: ResolvedMark[] }>()

// What placing a panel's marks needs.
interface Context {
  readonly spec: FigureSpec
  readonly scales: Readonly<Record<string, ScaleSpec>>
  readonly domains: Readonly<Record<string, Range>>
  readonly cats: Categories
  readonly plan: Plan
  readonly palette: Palette
  readonly mode: ColourMode
  readonly fontSize: number
}

// How a point mark's labels are set: the spec's style with the theme's defaults.
function pointLabel(style: PointMark['label'], ctx: Context): ResolvedPointLabel {
  const w = style?.weight
  return {
    position: style?.position ?? 'right',
    size: style?.size ?? ctx.fontSize - 1,
    colour: ctx.palette.paint(style?.colour ?? 'fgSecondary'),
    weight: w === 'bold' || (typeof w === 'number' && w >= 600) ? 'bold' : 'normal',
    ...(style?.family === undefined ? {} : { family: style.family }),
    offset: style?.offset ?? [0, 0],
  }
}

// Steps through points: the value changes at the start, middle or end of each interval.
function stepped(
  x: readonly number[],
  y: readonly number[],
  step: 'start' | 'middle' | 'end',
): { x: number[]; y: number[] } {
  const sx: number[] = []
  const sy: number[] = []
  x.forEach((xi, i) => {
    const yi = y[i] ?? Number.NaN
    if (i === 0) {
      sx.push(xi)
      sy.push(yi)
      return
    }
    const xp = x[i - 1] ?? Number.NaN
    const yp = y[i - 1] ?? Number.NaN
    if (step === 'start') sx.push(xp, xi)
    else if (step === 'end') sx.push(xi, xi)
    else sx.push((xp + xi) / 2, (xp + xi) / 2, xi)
    if (step === 'start') sy.push(yi, yi)
    else if (step === 'end') sy.push(yp, yi)
    else sy.push(yp, yi, yi)
  })
  return { x: sx, y: sy }
}

// The marks of a panel placed: positions read as numbers, colours from the plan and the scales, stacks and groups of
// bars placed side by side (their width capped in pixels), fields painted, contours traced, arrows scaled.
function placeMarks(panel: PanelSpec, rect: Rect, ctx: Context): ResolvedMark[] {
  const out: ResolvedMark[] = []
  const levels: Levels = levelsOf(panel, ctx.cats)
  const pos = (m: Mark, axis: 'x' | 'y', values: Parameters<typeof positionsOf>[0]): number[] =>
    positionsOf(values, ctx.cats.get(scaleName(panel, axis, m)))
  const fg = resolvePaint('fg', ctx.mode)
  const sec = (m: Mark): Placed => (m.secondary === true ? { secondary: true } : {})
  const keyed = (key: string | undefined): { readonly key?: string } => (key === undefined ? {} : { key })
  const colourOf = (m: Mark): string => ctx.plan.colour.get(m) ?? fg
  // The ids and tooltip text of a mark's data (of the data kept, for a mark split by class).
  const datum = (m: Mark, keep?: readonly number[]): Pick<Placed, 'ids' | 'tooltip'> => {
    const pick = <T>(xs: readonly T[] | undefined): T[] | undefined =>
      xs === undefined ? undefined : keep === undefined ? [...xs] : keep.map((k) => xs[k] as T)
    const ids = pick(m.ids)
    const tooltip = pick(m.tooltip)
    return { ...(ids === undefined ? {} : { ids }), ...(tooltip === undefined ? {} : { tooltip }) }
  }
  // Bars on one position scale and orientation share their bands: a slot per stack, or per unstacked mark.
  const groups = new Map<string, (string | Mark)[]>()
  for (const m of panel.marks)
    if (m.kind === 'bars') {
      const id = (m.horizontal === true ? 'h:' : 'v:') + scaleName(panel, m.horizontal === true ? 'y' : 'x', m)
      const slots = groups.get(id) ?? []
      const slot = m.stack ?? m
      if (!slots.includes(slot)) slots.push(slot)
      groups.set(id, slots)
    }
  for (const m of panel.marks) {
    switch (m.kind) {
      case 'line': {
        const ys = numbers(m.y)
        const xs = m.x === undefined ? indices(ys.length) : pos(m, 'x', m.x)
        // On a log scale a line skips the points the scale cannot show (zero or below) and joins their neighbours; a
        // value that is not a number still breaks it, as on any scale.
        const logX = ctx.scales[scaleName(panel, 'x', m)]?.kind === 'log'
        const logY = ctx.scales[scaleName(panel, 'y', m)]?.kind === 'log'
        const shown = (v: number, log: boolean): boolean => !log || Number.isNaN(v) || v > 0
        const keep = indices(xs.length).filter(
          (i) => shown(xs[i] ?? Number.NaN, logX) && shown(ys[i] ?? Number.NaN, logY),
        )
        const x = keep.length === xs.length ? xs : keep.map((i) => xs[i] ?? Number.NaN)
        const y = keep.length === xs.length ? ys : keep.map((i) => ys[i] ?? Number.NaN)
        const xy = m.step === undefined ? { x, y } : stepped(x, y, m.step)
        const colour = colourOf(m)
        const width = m.width ?? 2
        out.push({
          kind: 'line',
          ...xy,
          colour,
          width,
          dash: m.dash ?? 'solid',
          opacity: m.opacity ?? 1,
          ...keyed(m.key),
          ...sec(m),
          ...(m.step === undefined ? datum(m) : {}),
        })
        if (m.markers === true)
          out.push({
            kind: 'points',
            x,
            y,
            colour,
            size: 5,
            shape: 'circle',
            opacity: m.opacity ?? 1,
            outline: false,
            hollow: false,
            ...sec(m),
          })
        break
      }
      case 'area': {
        const l = levels.get(m)
        const top = [...(l?.top ?? [])]
        const base = [...(l?.base ?? [])]
        const x = m.x === undefined ? indices(top.length) : pos(m, 'x', m.x)
        const upper = m.step === undefined ? { x, y: top } : stepped(x, top, m.step)
        const lower = m.step === undefined ? { x, y: base } : stepped(x, base, m.step)
        const colour = colourOf(m)
        out.push({
          kind: 'band',
          x: upper.x,
          lower: lower.y,
          upper: upper.y,
          colour,
          opacity: m.opacity ?? 0.2,
          ...keyed(m.key),
          ...sec(m),
        })
        if (m.line !== false)
          out.push({
            kind: 'line',
            ...upper,
            colour,
            width: 1.5,
            dash: 'solid',
            opacity: 1,
            ...keyed(m.key),
            ...sec(m),
          })
        break
      }
      case 'band':
        out.push({
          kind: 'band',
          x: pos(m, 'x', m.x),
          lower: numbers(m.lower),
          upper: numbers(m.upper),
          colour: colourOf(m),
          opacity: m.opacity ?? 0.2,
          ...keyed(m.key),
          ...sec(m),
        })
        break
      case 'points': {
        const x = pos(m, 'x', m.x)
        const y = pos(m, 'y', m.y)
        const base = {
          size: m.size ?? 7,
          opacity: m.opacity ?? 1,
          outline: m.outline ?? true,
          hollow: m.hollow ?? false,
          ...(m.symbol === undefined ? {} : { symbol: m.symbol }),
          ...sec(m),
        }
        // Angles and labels per point (of the points kept, for a mark split by class).
        const angles =
          m.rotate === undefined
            ? undefined
            : typeof m.rotate === 'number'
              ? x.map(() => m.rotate as number)
              : numbers(m.rotate)
        const style = m.labels === undefined ? undefined : pointLabel(m.label, ctx)
        const extras = (keep?: readonly number[]): { rotations?: number[]; labels?: string[] } => {
          const pick = <T>(xs: readonly T[] | undefined): T[] | undefined =>
            xs === undefined ? undefined : keep === undefined ? [...xs] : keep.map((k) => xs[k] as T)
          const rotations = pick(angles)
          const labels = pick(m.labels)
          return {
            ...(rotations === undefined ? {} : { rotations }),
            ...(labels === undefined || style === undefined ? {} : { labels, label: style }),
          }
        }
        const sizeScale = m.sizes === undefined ? undefined : ctx.scales[m.sizeScale ?? 'size']
        const sizes =
          m.sizes === undefined ? undefined : sizesOf(numbers(m.sizes), sizeScale, ctx.domains[m.sizeScale ?? 'size'])
        const shapeScale = m.shapes === undefined ? undefined : ctx.scales[m.shapeScale ?? 'shape']
        const shapes = m.shapes?.map((s) => shapeOf(shapeScale, s, m.shape))
        const shape = m.shape ?? 'circle'
        const cname = m.colourScale ?? 'colour'
        const scale = ctx.scales[cname]
        if (m.classes !== undefined && scale?.kind === 'categorical') {
          // One group of points per class, in the class's colour, with a legend entry by the class's name.
          const colours = ctx.palette.classes.get(cname) ?? []
          const classes = m.classes
          scale.domain.forEach((c, i) => {
            const keep = classes.flatMap((v, k) => (v === c ? [k] : []))
            if (keep.length === 0) return
            const s = sizes === undefined ? undefined : keep.map((k) => sizes[k] ?? 0)
            const sh = shapes === undefined ? undefined : keep.map((k) => shapes[k] ?? shape)
            out.push({
              kind: 'points',
              x: keep.map((k) => x[k] ?? Number.NaN),
              y: keep.map((k) => y[k] ?? Number.NaN),
              colour: colours[i] ?? categoricalColour(i),
              ...base,
              shape: sh?.[0] ?? shape,
              ...(s === undefined ? {} : { sizes: s }),
              ...(sh === undefined ? {} : { shapes: sh }),
              key: scale.names?.[String(c)] ?? String(c),
              ...datum(m, keep),
              ...extras(keep),
            })
          })
          break
        }
        const ramp = m.values === undefined ? undefined : rampOf(scale, ctx.domains[cname], ctx.mode)
        const colours =
          ramp === undefined || m.values === undefined ? undefined : numbers(m.values).map((v) => ramp.at(v) ?? 'none')
        out.push({
          kind: 'points',
          x,
          y,
          colour: colourOf(m),
          ...base,
          shape,
          ...(colours === undefined ? {} : { colours }),
          ...(sizes === undefined ? {} : { sizes }),
          ...(shapes === undefined ? {} : { shapes }),
          ...keyed(m.key),
          ...datum(m),
          ...extras(),
        })
        break
      }
      case 'bars': {
        const h = m.horizontal === true
        const axis = h ? 'y' : 'x'
        const name = scaleName(panel, axis, m)
        const scale = ctx.scales[name]
        const band = scale?.kind === 'band'
        const at = pos(m, axis, m.at)
        const domain = ctx.domains[name] ?? [0, 1]
        const perUnit = (h ? rect.height : rect.width) / (domain[1] - domain[0] || 1)
        const slots = groups.get((h ? 'h:' : 'v:') + name) ?? [m]
        const slot = Math.max(0, slots.indexOf(m.stack ?? m))
        const n = slots.length
        const room = band ? 1 - (scale.padding ?? 0.2) : barWidth(m, at)
        let w = room / (n + (n - 1) * BAR_GAP)
        if (band) w = Math.min(w, BAR_MAX / perUnit)
        const total = n * w + (n - 1) * BAR_GAP * w
        const shift = n === 1 ? 0 : -total / 2 + slot * w * (1 + BAR_GAP) + w / 2
        const l = levels.get(m)
        const base = l?.base ?? []
        const top = l?.top ?? []
        const centre = at.map((a) => a + shift)
        const lo = centre.map((c) => c - w / 2)
        const hi = centre.map((c) => c + w / 2)
        const colour = colourOf(m)
        const along = { x0: [...base], x1: [...top] }
        const across = { x0: lo, x1: hi }
        out.push({
          kind: 'rects',
          x0: h ? along.x0 : across.x0,
          x1: h ? along.x1 : across.x1,
          y0: h ? across.x0 : along.x0,
          y1: h ? across.x1 : along.x1,
          colour,
          opacity: m.opacity ?? 1,
          gap: 0,
          ...keyed(m.key),
          ...sec(m),
          ...datum(m),
        })
        if (m.errors !== undefined)
          out.push({
            kind: 'errorbars',
            at: centre,
            lower: numbers(m.errors.lower),
            upper: numbers(m.errors.upper),
            horizontal: h,
            cap: 4,
            colour: fg,
            width: 1.2,
            ...sec(m),
          })
        if (m.labels === true) {
          const values = numbers(m.value)
          const text = values.map((v) => (Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : ''))
          const neg = values.map((v) => v < 0)
          // One text mark per direction, so a label sits outside the end of its bar whichever way the bar goes.
          for (const down of [false, true]) {
            const keep = values.flatMap((_, k) => (neg[k] === down ? [k] : []))
            if (keep.length === 0) continue
            const ends = keep.map((k) => top[k] ?? Number.NaN)
            const mids = keep.map((k) => centre[k] ?? Number.NaN)
            out.push({
              kind: 'text',
              x: h ? ends : mids,
              y: h ? mids : ends,
              text: keep.map((k) => text[k] ?? ''),
              colour: resolvePaint('fgSecondary' as Paint, ctx.mode),
              size: m.labelSize ?? ctx.fontSize - 1,
              anchor: h ? (down ? 'end' : 'start') : 'middle',
              baseline: h ? 'middle' : down ? 'top' : 'bottom',
              offset: h ? [down ? -4 : 4, 0] : [0, down ? 3 : -3],
              weight: 'normal',
              ...sec(m),
            })
          }
        }
        break
      }
      case 'rects': {
        const cname = m.colourScale ?? 'colour'
        const ramp = m.values === undefined ? undefined : rampOf(ctx.scales[cname], ctx.domains[cname], ctx.mode)
        const colours =
          ramp === undefined || m.values === undefined ? undefined : numbers(m.values).map((v) => ramp.at(v) ?? 'none')
        const [x0, x1, y0, y1] = [numbers(m.x0), numbers(m.x1), numbers(m.y0), numbers(m.y1)]
        const colour = colourOf(m)
        const opacity = m.opacity ?? 0.85
        out.push({
          kind: 'rects',
          x0,
          x1,
          y0,
          y1,
          colour,
          ...(colours === undefined ? {} : { colours }),
          opacity,
          gap: m.gap ?? 0,
          ...keyed(m.key),
          ...sec(m),
          ...datum(m),
        })
        if (m.labels !== undefined) {
          // Each label in the middle of its rectangle, dark on a light fill and light on a dark one.
          const bg = resolvePaint('bg', ctx.mode)
          const ink = (fill: string): string =>
            fill === 'none' || relativeLuminance(mixColours(bg, fill, opacity)) > 0.4 ? '#1a1a1a' : '#ffffff'
          out.push({
            kind: 'text',
            x: x0.map((a, i) => (a + (x1[i] ?? Number.NaN)) / 2),
            y: y0.map((a, i) => (a + (y1[i] ?? Number.NaN)) / 2),
            text: m.labels,
            colour: fg,
            colours: x0.map((_, i) => ink(colours?.[i] ?? colour)),
            size: ctx.fontSize,
            anchor: 'middle',
            baseline: 'middle',
            offset: [0, 0],
            weight: 'normal',
            ...sec(m),
          })
        }
        break
      }
      case 'errorbars':
        out.push({
          kind: 'errorbars',
          at: pos(m, m.horizontal === true ? 'y' : 'x', m.at),
          lower: numbers(m.lower),
          upper: numbers(m.upper),
          horizontal: m.horizontal === true,
          cap: m.cap ?? 4,
          colour: colourOf(m),
          width: m.width ?? 1.25,
          ...keyed(m.key),
          ...sec(m),
          ...datum(m),
        })
        break
      case 'text':
        out.push({
          kind: 'text',
          x: pos(m, 'x', m.x),
          y: pos(m, 'y', m.y),
          text: m.text,
          colour: colourOf(m),
          ...(m.colours === undefined ? {} : { colours: m.colours.map((c) => ctx.palette.paint(c)) }),
          size: m.size ?? ctx.fontSize - 1,
          anchor: m.anchor ?? 'middle',
          baseline: m.baseline ?? 'middle',
          offset: m.offset ?? [0, 0],
          weight: m.weight ?? 'normal',
          ...sec(m),
        })
        break
      case 'field':
        out.push(...paintField(m, ctx))
        break
      case 'contours': {
        const g = grid2d(m.values, 'contourMark')
        const rows = gridRows(g)
        const cols = g.cols
        const levelsList = typeof m.levels === 'object' ? [...m.levels] : toFlat(contourLevels(rows, m.levels ?? 8))
        const xs = toFlat(linspace(m.x[0], m.x[1], cols))
        const ys = toFlat(linspace(m.y[0], m.y[1], rows.length))
        const cname = m.colourScale ?? 'colour'
        const ramp = m.colourScale === undefined ? undefined : rampOf(ctx.scales[cname], ctx.domains[cname], ctx.mode)
        for (const level of levelsList) {
          const paths = contourLines(rows, level, { x: xs, y: ys })
          if (paths.length === 0) continue
          out.push({
            kind: 'paths',
            paths,
            colour: ramp?.at(level) ?? colourOf(m),
            width: m.width ?? 1,
            opacity: m.opacity ?? 1,
          })
        }
        break
      }
      case 'vectors': {
        const s = vectorScale(m)
        const x = numbers(m.x)
        const y = numbers(m.y)
        const u = numbers(m.u)
        const v = numbers(m.v)
        const keep = x.flatMap((_, i) => {
          const mag = Math.hypot(u[i] ?? Number.NaN, v[i] ?? Number.NaN)
          return Number.isFinite(mag) && mag > 0 && Number.isFinite(x[i]) && Number.isFinite(y[i]) ? [i] : []
        })
        const cname = m.colourScale ?? 'colour'
        const ramp = m.colourScale === undefined ? undefined : rampOf(ctx.scales[cname], ctx.domains[cname], ctx.mode)
        out.push({
          kind: 'arrows',
          x0: keep.map((i) => x[i] as number),
          y0: keep.map((i) => y[i] as number),
          x1: keep.map((i) => (x[i] as number) + s * (u[i] as number)),
          y1: keep.map((i) => (y[i] as number) + s * (v[i] as number)),
          colour: colourOf(m),
          ...(ramp === undefined
            ? {}
            : { colours: keep.map((i) => ramp.at(Math.hypot(u[i] as number, v[i] as number)) ?? 'none') }),
          width: m.width ?? 1.4,
          head: m.head ?? 6,
          ...keyed(m.key),
        })
        break
      }
      case 'rule':
        out.push({
          kind: 'rule',
          ...(m.x === undefined ? {} : { x: m.x }),
          ...(m.y === undefined ? {} : { y: m.y }),
          colour: colourOf(m),
          dash: m.dash ?? 'dashed',
          width: m.width ?? 1,
          ...keyed(m.key),
          ...sec(m),
        })
        break
      case 'span':
        out.push({
          kind: 'span',
          ...(m.x === undefined ? {} : { x: m.x }),
          ...(m.y === undefined ? {} : { y: m.y }),
          colour: colourOf(m),
          opacity: m.opacity ?? 0.12,
          ...keyed(m.key),
        })
        break
    }
  }
  return out
}

// Marker sizes by area between the size scale's pixel range.
function sizesOf(values: readonly number[], scale: ScaleSpec | undefined, domain: Range | undefined): number[] {
  const [smin, smax] = scale?.kind === 'size' && scale.range !== undefined ? scale.range : [4, 28]
  const [lo, hi] = domain ?? extentOf(values) ?? [0, 1]
  return values.map((v) => {
    const f = hi > lo ? Math.min(1, Math.max(0, (v - lo) / (hi - lo))) : 0.5
    return Number.isFinite(v) ? Math.sqrt(smin ** 2 + f * (smax ** 2 - smin ** 2)) : 0
  })
}

function paintField(m: FieldMark, ctx: Context): ResolvedMark[] {
  const cname = m.colourScale ?? 'colour'
  const scale = ctx.scales[cname]
  const opacity = m.opacity ?? 1
  // A field painted before with the same colours (the same mark object, as a figure redrawn for a hover or by a clock
  // that keeps its fields) is taken from the cache: painting is most of what resolving a field costs.
  const signature = JSON.stringify([ctx.mode, opacity, ctx.palette.classes.get(cname), ctx.domains[cname], scale])
  const painted = PAINTED.get(m)
  if (painted !== undefined && painted.signature === signature) return painted.marks
  const marks: ResolvedMark[] = []
  if (m.classes !== undefined) {
    const colours = ctx.palette.classes.get(cname) ?? m.classes.map((_, i) => categoricalColour(i, ctx.mode))
    const image = regionImage(m.classes, { x: [...m.x], y: [...m.y], colours, mode: ctx.mode })
    marks.push({ kind: 'image', x: image.x, y: image.y, pixels: image.pixels, opacity })
    if ((m.boundaries ?? true) && m.classes.length > 1) {
      const all = argmaxMargins(m.classes)
      const margins = m.classes.length === 2 ? all.slice(0, 1) : all
      const paths = margins.flatMap((g) => contourLines(g, 0, { x: image.xs, y: image.ys }))
      marks.push({ kind: 'paths', paths, colour: resolvePaint('fg', ctx.mode), width: 1.2, opacity: 0.8 })
    }
  } else if (m.values !== undefined) {
    const ramp = rampOf(scale, ctx.domains[cname], ctx.mode)
    const selected = m.selected
    const image = fieldImage(
      m.values,
      {
        x: [...m.x],
        y: [...m.y],
        mode: ctx.mode,
        range: ctx.domains[cname] ?? [0, 1],
        ...(ramp === undefined ? {} : { ramp: ramp.stops }),
        ...(m.smooth === undefined ? {} : { smooth: m.smooth }),
        ...(m.levels === undefined ? {} : { levels: m.levels }),
      },
      selected === undefined ? undefined : (v) => (v >= selected[0] && v <= selected[1] ? 1 : 0),
    )
    marks.push({ kind: 'image', x: image.x, y: image.y, pixels: image.pixels, opacity })
  }
  PAINTED.set(m, { signature, marks })
  return marks
}

// The tick font a scale sets, if any.
function tickFontOf(scale: PositionScale): Pick<ResolvedAxis, 'tickFont'> {
  const t = scale.ticks
  if (t?.size === undefined && t?.family === undefined && t?.weight === undefined) return {}
  return {
    tickFont: {
      ...(t.size === undefined ? {} : { size: t.size }),
      ...(t.family === undefined ? {} : { family: t.family }),
      ...(t.weight === undefined ? {} : { weight: t.weight }),
    },
  }
}

// How many category labels a band scale shows one of: as asked, or (`auto`) as few as keep them apart along the axis.
function everyOf(
  scale: PositionScale,
  labels: readonly string[],
  pixels: number,
  axis: 'x' | 'y',
): Pick<ResolvedAxis, 'every'> {
  const every = scale.ticks?.every
  if (scale.kind !== 'band' || every === undefined) return {}
  // An explicit 1 is kept: every label shown, not left to the backend to thin out.
  if (every !== 'auto') return every >= 1 ? { every: Math.max(1, Math.round(every)) } : {}
  const size = scale.ticks?.size ?? 11
  const turned = scale.ticks?.rotate !== undefined && scale.ticks.rotate !== 0
  const need = axis === 'y' || turned ? size * 1.4 : Math.max(...labels.map((l) => textWidth(l, size)), 0) + 8
  const room = pixels / Math.max(1, labels.length)
  const n = Math.ceil(need / Math.max(1e-9, room))
  return n > 1 ? { every: n } : {}
}

// The room a colour bar takes right of its panel: its gap, swatch, text and a margin, as `colourBarWidth` reckons it.
function barRoom(label: string | undefined, fontSize: number): number {
  const chars = Math.max(5, ...(label ?? '').split('\n').map((line) => line.length))
  return Math.max(64, Math.ceil(12 + 10 + 6 + chars * (fontSize - 1) * 0.6 + 6))
}

// The room a secondary y axis takes right of its panel: its tick labels and its name.
function axisRoom(label: string | undefined, fontSize: number): number {
  return 8 + Math.ceil(fontSize * 3.2) + (label === undefined ? 0 : Math.round(fontSize * 1.6))
}

function legendOf(spec: FigureSpec): LegendSpec {
  return typeof spec.legend === 'boolean' ? { show: spec.legend } : (spec.legend ?? {})
}

/**
 * Resolve a figure spec: colours from one cycle across the figure (a key keeps its colour everywhere, categorical
 * scales first), scale domains and ticks (a shared scale has one domain and one set of ticks; its inner panels hide
 * their tick labels), the legend (with an icon by mark kind: a line beats points, points beat a bar, a bar beats a band)
 * and its room, colour bars (one per colour scale, beside its panel or the figure's when panels share it) and their
 * room, panel rectangles on the grid (with ratios, text cells and room for secondary axes), the data aspect, and every
 * mark placed: bars side by side or stacked, fields painted, contours traced.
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
  const scales = allScales(spec)
  const cats = categoriesOf(spec, scales)
  const domains: Record<string, Range> = { ...scaleDomains(spec) }
  const palette = paletteOf(scales, mode)
  const plan = planColours(spec, scales, palette)
  // The legend: shown when asked, or when anything is keyed, and where.
  const entries = [...plan.legend.values()]
  const want = legendOf(spec)
  const show = (want.show ?? entries.length > 0) && entries.length > 0
  const position = want.position ?? 'top'
  const labels = entries.map((e) => e.label)
  const title = spec.title ?? fig.title
  const entryWidth = Math.max(0, ...labels.map((l) => 14 + 5 + textWidth(l, fontSize)))
  let padding = fig.padding
  let legendTop = 4
  // Where the header (the title, and the legend when it is on top) ends.
  let headerBottom = 0
  if (show && position === 'top') {
    if (title === undefined) {
      padding = { ...padding, top: padding.top + (legendRows(fig, labels) - 1) * (fontSize + 9) }
      headerBottom = legendTop + legendRows(fig, labels) * (fontSize + 9)
    } else {
      const header = headerLayout(fig, title, labels)
      padding = { ...padding, top: Math.max(padding.top, header.top) }
      legendTop = header.legendTop ?? 4
      headerBottom = header.top
    }
  } else if (title !== undefined) {
    // A title alone: it starts at 8 and is set two pixels larger than the type, a line each.
    headerBottom = 8 + title.split('\n').length * (fontSize + 6)
  }
  // Panel titles on the top row sit between the header and their panels.
  const topTitled = [...spec.panels, ...(spec.scenes ?? [])].some((p) => (p.row ?? 0) === 0 && p.title !== undefined)
  if (topTitled && headerBottom > 0) padding = { ...padding, top: Math.max(padding.top, headerBottom + fontSize + 10) }
  const bottomRoom = show && position === 'bottom' ? legendRows(fig, labels) * (fontSize + 9) + 6 : 0
  padding = { ...padding, bottom: padding.bottom + bottomRoom }
  const figure: Figure = { ...fig, padding }
  // Colour bars: one per colour scale that marks colour by, beside its panel, or right of the grid when panels share it.
  const users = new Map<string, string[]>()
  for (const p of spec.panels)
    for (const m of p.marks) {
      const use = colourUse(m)
      if (use === undefined) continue
      const list = users.get(use.scale) ?? []
      if (!list.includes(p.id)) list.push(p.id)
      users.set(use.scale, list)
    }
  const bars: (Bar & { readonly place: 'panel' | 'figure'; readonly panels: readonly string[] })[] = []
  for (const [name, panels] of users) {
    const scale = scales[name] as ColourScale | MarkerScale | undefined
    if (scale === undefined || (scale.kind !== 'sequential' && scale.kind !== 'diverging')) continue
    const where = scale.bar ?? (panels.length > 1 ? 'figure' : 'panel')
    if (where === 'none') continue
    const ramp = rampOf(scale, domains[name], mode)
    const d = domains[name] ?? [0, 1]
    bars.push({
      scale: name,
      min: d[0],
      max: d[1],
      colours: ramp?.stops ?? [],
      ...(scale.label === undefined ? {} : { label: scale.label }),
      place: where,
      panels,
    })
  }
  const figureBars = bars.filter((b) => b.place === 'figure')
  const figureRoom = figureBars.reduce((a, b) => a + barRoom(b.label, fontSize), 0)
  const legendRoom = show && position === 'right' ? entryWidth + 24 : 0
  const area = plotArea(figure)
  const inner: Rect = { ...area, width: Math.max(0, area.width - figureRoom - legendRoom) }
  // The grid: as many rows and columns as the cells reach, gaps small where a scale is shared and labels hide.
  const texts = spec.texts ?? []
  const sceneCells = spec.scenes ?? []
  const places = [...spec.panels, ...texts, ...sceneCells]
  const rows = spec.rows ?? Math.max(1, ...places.map((p) => (p.row ?? 0) + (p.rowSpan ?? 1)))
  const cols = spec.cols ?? Math.max(1, ...places.map((p) => (p.col ?? 0) + (p.colSpan ?? 1)))
  const uses = usesOf(spec)
  const sharedAll = (axis: 'x' | 'y'): boolean =>
    spec.panels.length > 1 && spec.panels.every((p) => (uses.get(scaleName(p, axis))?.length ?? 0) > 1)
  const titled = spec.panels.some((p) => p.title !== undefined)
  const cell = (p: (typeof places)[number], kind: 'axes' | 'text'): CellSpec => ({
    id: p.id,
    row: p.row ?? 0,
    col: p.col ?? 0,
    kind,
    ...(p.rowSpan === undefined ? {} : { rowSpan: p.rowSpan }),
    ...(p.colSpan === undefined ? {} : { colSpan: p.colSpan }),
  })
  const grid = gridSpec(rows, cols, {
    wspace: spec.wspace ?? (sharedAll('y') ? 20 : 56),
    hspace: spec.hspace ?? (sharedAll('x') ? (titled ? fontSize + 16 : 16) : 52),
    ...(spec.widths === undefined ? {} : { widthRatios: spec.widths }),
    ...(spec.heights === undefined ? {} : { heightRatios: spec.heights }),
    cells: [
      ...spec.panels.map((p) => cell(p, 'axes')),
      ...texts.map((t) => cell(t, 'text')),
      ...sceneCells.map((s) => cell(s, 'text')),
    ],
  })
  const cells = layoutGrid(grid, inner)
  // Room right of a panel, taken from every panel that ends in its column so the column stays aligned: its secondary
  // axis, then its colour bars.
  const lastCol = (p: PanelSpec): number => (p.col ?? 0) + (p.colSpan ?? 1) - 1
  const y2Room = (p: PanelSpec): number => {
    const used = p.y2 !== undefined || p.marks.some((m) => m.secondary === true)
    if (!used) return 0
    const s = scales[p.y2 ?? 'y2']
    return axisRoom(isPosition(s) ? s.label : undefined, fontSize)
  }
  const ownBars = (p: PanelSpec): typeof bars => bars.filter((b) => b.place === 'panel' && b.panels.includes(p.id))
  const room = new Map<number, number>()
  for (const p of spec.panels) {
    const need = y2Room(p) + ownBars(p).reduce((a, b) => a + barRoom(b.label, fontSize), 0)
    room.set(lastCol(p), Math.max(room.get(lastCol(p)) ?? 0, need))
  }
  // Room left of a panel for the names of a band y axis that are wider than the padding or the gap before it, taken
  // from every panel that starts in its column. Only the left-most panels of a scale show its names.
  const firstCol = (p: PanelSpec): number => p.col ?? 0
  const leftMost = new Map<string, number>()
  for (const p of spec.panels) {
    const n = scaleName(p, 'y')
    leftMost.set(n, Math.min(leftMost.get(n) ?? Number.POSITIVE_INFINITY, firstCol(p)))
  }
  const left = new Map<number, number>()
  for (const p of spec.panels) {
    const n = scaleName(p, 'y')
    const s = scales[n]
    if (s?.kind !== 'band' || firstCol(p) !== leftMost.get(n)) continue
    if (s.show === false || (s.ticks?.rotate ?? 0) !== 0) continue
    const names = cats.get(n) ?? []
    const widest = Math.max(0, ...names.map((l) => textWidth(l, s.ticks?.size ?? fontSize - 1)))
    const need = 8 + widest + (s.label === undefined ? 0 : Math.round(fontSize * 1.6)) + 10
    const before = firstCol(p) === 0 ? figure.padding.left : grid.wspace
    left.set(firstCol(p), Math.max(left.get(firstCol(p)) ?? 0, need - before))
  }
  const rects = new Map<string, Rect>()
  for (const p of spec.panels) {
    const c = cells[p.id] ?? inner
    const l = Math.max(0, left.get(firstCol(p)) ?? 0)
    rects.set(p.id, { ...c, x: c.x + l, width: Math.max(0, c.width - l - (room.get(lastCol(p)) ?? 0)) })
  }
  // The data aspect: a domain widened about its centre (datalim), or the panel shrunk and centred (box).
  for (const p of spec.panels) {
    if (p.aspect === undefined || p.aspect === 'auto') continue
    const xn = scaleName(p, 'x')
    const yn = scaleName(p, 'y')
    const xs = scales[xn]
    const ys = scales[yn]
    if (xs?.kind !== 'linear' || ys?.kind !== 'linear') continue
    const xr = domains[xn] ?? [0, 1]
    const yr = domains[yn] ?? [0, 1]
    const rect = rects.get(p.id) ?? inner
    if (p.adjustable === 'box') {
      const box = boxForAspect(xr, yr, rect, p.aspect)
      rects.set(p.id, {
        x: rect.x + (rect.width - box.width) / 2,
        y: rect.y + (rect.height - box.height) / 2,
        width: box.width,
        height: box.height,
      })
    } else {
      const fitted = fitDataAspect(xr, yr, rect, p.aspect)
      domains[xn] = fitted.x
      domains[yn] = fitted.y
    }
  }
  const rectOf = (p: PanelSpec): Rect => rects.get(p.id) ?? inner
  // A shared scale's ticks are made for its smallest panel, so every panel shows the same ticks.
  const pixels = new Map<string, number>()
  for (const [name, list] of uses)
    for (const u of list) {
      const r = rectOf(u.panel)
      const length = u.axis === 'x' ? r.width : r.height
      pixels.set(name, Math.min(pixels.get(name) ?? Number.POSITIVE_INFINITY, length))
    }
  // Inner panels of a shared scale hide their labels: x labels show on the lowest panels, y labels on the leftmost.
  const showLabels = (p: PanelSpec, axis: 'x' | 'y', name: string): boolean => {
    const list = (uses.get(name) ?? []).filter((u) => u.axis === axis)
    if (list.length < 2) return true
    if (axis === 'x') {
      const bottom = Math.max(...list.map((u) => (u.panel.row ?? 0) + (u.panel.rowSpan ?? 1)))
      return (p.row ?? 0) + (p.rowSpan ?? 1) === bottom
    }
    return (p.col ?? 0) === Math.min(...list.map((u) => u.panel.col ?? 0))
  }
  const axisOf = (p: PanelSpec, axis: 'x' | 'y', name: string, inner?: boolean): ResolvedAxis => {
    const given = scales[name]
    const scale: PositionScale = isPosition(given) ? given : { kind: 'linear' }
    const domain = domains[name] ?? [0, 1]
    const categories = scale.kind === 'band' ? (cats.get(name) ?? []) : undefined
    const t = ticksOf({
      kind: scale.kind,
      domain,
      pixels: pixels.get(name) ?? 300,
      dim: axis,
      fontSize,
      ...(scale.format === undefined ? {} : { format: scale.format }),
      ...(scale.ticks?.step === undefined ? {} : { step: scale.ticks.step }),
      ...(scale.ticks?.values === undefined ? {} : { values: scale.ticks.values }),
      ...(categories === undefined ? {} : { categories }),
    })
    return {
      scale: name,
      kind: scale.kind,
      domain,
      reverse: scale.reverse === true,
      ticks: t.ticks,
      ...(t.step === undefined ? {} : { step: t.step }),
      tickLabels: t.labels,
      showLabels: scale.show !== false && (inner === true || showLabels(p, axis, name)),
      grid: scale.grid ?? scale.kind !== 'band',
      ...(scale.ticks?.rotate === undefined ? {} : { rotate: scale.ticks.rotate }),
      ...tickFontOf(scale),
      ...everyOf(scale, t.labels, pixels.get(name) ?? 300, axis),
      ...(scale.label === undefined ? {} : { label: scale.label }),
      ...(categories === undefined ? {} : { categories }),
    }
  }
  const ctx: Context = { spec, scales, domains, cats, plan, palette, mode, fontSize }
  const panels = spec.panels.map((p): ResolvedPanel => {
    const rect = rectOf(p)
    const second = p.y2 !== undefined || p.marks.some((m) => m.secondary === true)
    return {
      id: p.id,
      rect,
      x: axisOf(p, 'x', scaleName(p, 'x')),
      y: axisOf(p, 'y', scaleName(p, 'y')),
      ...(second ? { y2: { ...axisOf(p, 'y', p.y2 ?? 'y2', true), grid: false } } : {}),
      ...(p.title === undefined ? {} : { title: p.title }),
      marks: placeMarks(p, rect, ctx),
    }
  })
  // The bars' places: beside the last panel that uses a panel bar, after its secondary axis; right of the grid for the
  // figure's, one after another.
  const colourBars: ResolvedColourBar[] = []
  const used = new Map<string, number>()
  // The selection a bar shows: the range selected on a field of its scale.
  const chosen = new Map<string, Range>()
  for (const p of spec.panels)
    for (const m of p.marks)
      if (m.kind === 'field' && m.selected !== undefined) chosen.set(m.colourScale ?? 'colour', m.selected)
  const choice = (scale: string): { selected?: Range } => {
    const s = chosen.get(scale)
    return s === undefined ? {} : { selected: s }
  }
  for (const b of bars) {
    const { place, panels: ids, ...bar } = b
    if (place === 'panel') {
      const p = spec.panels.find((q) => q.id === ids[0])
      if (p === undefined) continue
      const r = rectOf(p)
      const offset = used.get(p.id) ?? y2Room(p)
      used.set(p.id, offset + barRoom(b.label, fontSize))
      colourBars.push({
        ...bar,
        ...choice(bar.scale),
        panel: p.id,
        rect: { x: r.x + r.width + offset + 12, y: r.y, width: 10, height: Math.max(40, r.height - 24) },
      })
    }
  }
  let at = inner.x + inner.width
  for (const b of figureBars) {
    const { place: _place, panels: _panels, ...bar } = b
    colourBars.push({
      ...bar,
      ...choice(bar.scale),
      rect: { x: at + 12, y: inner.y, width: 10, height: Math.max(40, inner.height - 24) },
    })
    at += barRoom(b.label, fontSize)
  }
  // The legend's box: right of everything, under the panels, or in a panel's top right corner.
  const lineHeight = fontSize + 8
  let box: Rect | undefined
  if (show && position === 'right')
    box = { x: at + 12, y: inner.y, width: entryWidth, height: entries.length * lineHeight }
  if (show && position === 'bottom')
    box = { x: area.x, y: fig.height - bottomRoom - 2, width: area.width, height: bottomRoom }
  if (show && position === 'inside') {
    const p = spec.panels.find((q) => q.id === want.panel) ?? spec.panels[0]
    const r = p === undefined ? inner : rectOf(p)
    const w = entryWidth + 16
    const h = entries.length * lineHeight + 8
    box = { x: r.x + r.width - w - 8, y: r.y + 8, width: w, height: h }
  }
  const resolvedTexts = texts.map(
    (t): ResolvedText => ({
      id: t.id,
      rect: cells[t.id] ?? inner,
      text: t.text,
      tex: t.tex === true,
      align: t.align ?? 'middle',
      size: t.size ?? fontSize + 1,
    }),
  )
  // Scenes keep their aspect, centred in their cells (or their own size at the top left).
  const resolvedScenes = sceneCells.map((s): ResolvedSceneCell => {
    const rect = cells[s.id] ?? inner
    const w = Math.max(1e-9, s.scene.width)
    const h = Math.max(1e-9, s.scene.height)
    const scale = s.fit === 'none' ? 1 : Math.min(rect.width / w, rect.height / h)
    const box =
      s.fit === 'none'
        ? { x: rect.x, y: rect.y, width: w, height: h }
        : {
            x: rect.x + (rect.width - w * scale) / 2,
            y: rect.y + (rect.height - h * scale) / 2,
            width: w * scale,
            height: h * scale,
          }
    return { id: s.id, rect, box, scale, scene: s.scene, ...(s.title === undefined ? {} : { title: s.title }) }
  })
  return {
    width: fig.width,
    height: fig.height,
    mode,
    fontSize,
    figure,
    ...(title === undefined ? {} : { title }),
    legend: { show, entries, position, top: legendTop, ...(box === undefined ? {} : { box }) },
    panels,
    colourBars,
    texts: resolvedTexts,
    scenes: resolvedScenes,
    interaction: { tooltip: spec.interaction?.tooltip ?? 'item', zoom: spec.interaction?.zoom === true },
  }
}
