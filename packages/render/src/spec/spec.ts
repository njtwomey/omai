/**
 * The figure spec: render's own description of a figure as plain data, independent of any drawing library. A figure is
 * panels (and text and scene cells) on a grid; a panel draws marks (lines, areas, bands, points, bars, rectangles, error bars,
 * text, fields, contours, vectors, rules and spans) against named scales; scales are owned by the figure, so panels that
 * name the same scale share it (one range, one set of ticks), and colours, the legend, colour bars and padding are
 * decided once for the whole figure. Backends (`specToECharts`, `specToScene`) draw a spec; the clock (`clock.ts`)
 * makes one spec per step of a run.
 *
 * @index structure Open first: the figure spec, its marks and scales, built with `figureSpec`.
 */

import type { Scene } from 'omai-engine/scene'
import type { TensorLike } from 'omai-engine/tensor'
import type { RampSpec } from '../charts/matrices.ts'
import type { DataAspect, Range } from '../figure/aspect.ts'
import type { Figure } from '../figure/figure.ts'
import type { Limits } from '../figure/limits.ts'

/** Numbers for a mark: a tensor or a list. */
export type Values = TensorLike | readonly number[]

/** Positions along a scale: numbers, or category names on a `band` scale (a band scale also takes indices). */
export type Positions = Values | readonly string[]

/** How tick labels are written: a number, a percentage, a power of ten, or any function of the value. */
export type TickFormat = 'number' | 'percent' | 'power' | ((value: number) => string)

/** What every position scale may say about its axis. */
export interface AxisOptions {
  readonly label?: string
  /** Run the axis the other way (high values left or at the bottom). */
  readonly reverse?: boolean
  /** Show the tick labels and the axis line (default true). Grid lines stay. */
  readonly show?: boolean
  /** Grid lines at the ticks (default true; false on a band scale). */
  readonly grid?: boolean
  readonly format?: TickFormat
  /**
   * Ticks: every `step` (a linear scale), at given `values`, and labels turned by `rotate` degrees (anticlockwise),
   * set at `size` pixels (default the figure's type size less one), in a CSS `family` (the live backend; the scene
   * backend draws the theme's) and `weight`; on a band scale `every` shows one category label in so many (`auto`:
   * as few as keep the labels apart).
   */
  readonly ticks?: {
    readonly step?: number
    readonly values?: readonly number[]
    readonly rotate?: number
    readonly size?: number
    readonly family?: string
    readonly weight?: 'normal' | 'bold' | number
    readonly every?: number | 'auto'
  }
}

/**
 * A position scale. `linear` and `log` fit the marks that use them (rules and spans excepted) unless given a
 * `domain` or a limit policy (`limits`: auto, expand, follow); `include` lists values the domain must reach and
 * `zero` keeps zero in range. `time` is linear over milliseconds since the epoch (UTC), with calendar ticks. `band`
 * places categories at 0, 1, 2, ... with a band of width 1 each, `padding` of it left between bars.
 */
export type PositionScale =
  | (AxisOptions & {
      readonly kind: 'linear'
      readonly domain?: Range
      readonly limits?: Limits
      readonly zero?: boolean
      readonly include?: readonly number[]
    })
  | (AxisOptions & {
      readonly kind: 'log'
      readonly domain?: Range
      readonly limits?: Limits
      readonly include?: readonly number[]
    })
  | (AxisOptions & {
      readonly kind: 'time'
      readonly domain?: Range
      readonly limits?: Limits
      readonly include?: readonly number[]
    })
  | (AxisOptions & {
      readonly kind: 'band'
      /** The categories in order (default the category names the marks give, in order of first use). */
      readonly domain?: readonly string[]
      /** The fraction of each band left empty round its bars (default 0.2). */
      readonly padding?: number
    })

/** Where a colour scale's bar goes: beside its panel, right of the whole grid, or nowhere (default: beside its panel, or the figure's when several panels use it). */
export type BarPlacement = 'panel' | 'figure' | 'none'

/** A marker shape. */
export type MarkShape = 'circle' | 'square' | 'triangle' | 'diamond' | 'cross'

/**
 * A scale of a non-position channel. `categorical`: classes to colours, drawn from the figure's colour cycle unless
 * given. `sequential`: values to a ramp, with a colour bar. `diverging`: values to a diverging ramp, its domain
 * symmetric about `centre` (default 0). `size`: values to marker sizes, by area, between `range` pixels. `shape`:
 * classes to marker shapes.
 */
export type ColourScale =
  | {
      readonly kind: 'categorical'
      readonly domain: readonly (string | number)[]
      /** Colours by class, in domain order (default the figure's next colours). */
      readonly colours?: readonly string[]
      /** Legend names by class (default the class itself). */
      readonly names?: Readonly<Record<string, string>>
    }
  | {
      readonly kind: 'sequential'
      readonly domain?: Range
      readonly ramp?: RampSpec
      readonly label?: string
      readonly include?: readonly number[]
      readonly bar?: BarPlacement
    }
  | {
      readonly kind: 'diverging'
      readonly domain?: Range
      readonly centre?: number
      readonly ramp?: RampSpec
      readonly label?: string
      readonly bar?: BarPlacement
    }

/** A scale of marker sizes or shapes. */
export type MarkerScale =
  | { readonly kind: 'size'; readonly domain?: Range; readonly range?: Range; readonly label?: string }
  | { readonly kind: 'shape'; readonly domain: readonly (string | number)[]; readonly shapes?: readonly MarkShape[] }

/** Any scale of a figure. */
export type ScaleSpec = PositionScale | ColourScale | MarkerScale

/** What every mark may carry: its legend entry and colour identity, a fixed colour, and the secondary y scale. */
export interface MarkBase {
  /**
   * The series the mark belongs to: marks with the same key share one colour and one legend entry, across panels.
   * A mark without a key gets a colour of its own and no legend entry.
   */
  readonly key?: string
  /** A fixed colour (a theme token or a CSS colour) instead of the figure's choice. */
  readonly colour?: string
  /** Draw against the panel's secondary y scale (`y2`), on the right. */
  readonly secondary?: boolean
  /**
   * An id per datum (a point of a line or a point mark, a bar, a rectangle, an interval): linked figures name data by
   * it, so hovering or selecting a datum here marks the datum or scene node of the same id in every figure on a store.
   */
  readonly ids?: readonly (string | number)[]
  /** A line of tooltip text per datum, shown when the pointer is on it (default the datum's values). */
  readonly tooltip?: readonly string[]
}

/** A curve through points, with gaps where y is not finite. */
export interface LineMark extends MarkBase {
  readonly kind: 'line'
  /** x values (default 0, 1, 2, ...). */
  readonly x?: Positions
  readonly y: Values
  readonly width?: number
  readonly dash?: 'solid' | 'dashed' | 'dotted'
  readonly opacity?: number
  /** Draw as steps, changing value at the start, middle or end of each interval. */
  readonly step?: 'start' | 'middle' | 'end'
  /** A dot at every point (default false). */
  readonly markers?: boolean
}

/**
 * The area under a curve, down to a base (default 0) or, with `stack`, on top of the areas before it in the same
 * stack; its upper edge is stroked.
 */
export interface AreaMark extends MarkBase {
  readonly kind: 'area'
  readonly x?: Positions
  readonly y: Values
  readonly base?: number | Values
  readonly stack?: string
  /** Fill opacity (default 0.2). */
  readonly opacity?: number
  /** Stroke the upper edge (default true). */
  readonly line?: boolean
  readonly step?: 'start' | 'middle' | 'end'
}

/** A filled band between two curves over the same x. */
export interface BandMark extends MarkBase {
  readonly kind: 'band'
  readonly x: Positions
  readonly lower: Values
  readonly upper: Values
  /** Fill opacity (default 0.2). */
  readonly opacity?: number
}

/**
 * Points, coloured by the mark's colour, by class (`classes` on a categorical scale) or by value (`values` on a
 * sequential or diverging scale), sized by `sizes` on a size scale and shaped by `shapes` on a shape scale.
 */
export interface PointMark extends MarkBase {
  readonly kind: 'points'
  readonly x: Positions
  readonly y: Positions
  /** A class per point, coloured by the categorical scale `colourScale`. */
  readonly classes?: readonly (string | number)[]
  /** A value per point, coloured by the sequential or diverging scale `colourScale`. */
  readonly values?: Values
  /** The colour scale of `classes` or `values` (default `colour`). */
  readonly colourScale?: string
  /** A value per point, sized by the size scale `sizeScale` (default `size`). */
  readonly sizes?: Values
  readonly sizeScale?: string
  /** A class per point, shaped by the shape scale `shapeScale` (default `shape`). */
  readonly shapes?: readonly (string | number)[]
  readonly shapeScale?: string
  /** One shape for every point (default a circle). */
  readonly shape?: MarkShape
  /**
   * A marker of its own instead of a shape: an SVG path (`path://M…`, the form ECharts takes; `SYMBOLS` of
   * `omai-render/charts` has a plane), filled and fitted to the marker's size keeping its aspect.
   */
  readonly symbol?: string
  /** Turn the markers, in degrees clockwise (a heading: a marker pointing up at 0): one angle, or one per point. */
  readonly rotate?: number | Values
  /** Draw the markers as outlines in their colour, unfilled: rings, hollow squares (default false). */
  readonly hollow?: boolean
  /** Marker size in pixels (default 7). */
  readonly size?: number
  readonly opacity?: number
  /** Outline each marker in the background colour (default true), so overlapping points stay apart. */
  readonly outline?: boolean
  /**
   * Text per point, set beside its own marker (clear of each marker's size, so labels of bubbles of different sizes
   * keep the same gap), or on it (`inside`).
   */
  readonly labels?: readonly string[]
  /** How the labels are set: where against the marker (default `right`), size, colour, weight, font and a nudge. */
  readonly label?: PointLabelStyle
}

/** How the labels of a point mark are set (see {@link PointMark}). */
export interface PointLabelStyle {
  /** Where a label sits against its marker (default `right`); `inside` centres it on the point. */
  readonly position?: 'right' | 'top' | 'left' | 'bottom' | 'inside'
  /** Size in pixels (default the figure's type size less one). */
  readonly size?: number
  /** A colour (a theme token or a CSS colour; default the secondary text colour). */
  readonly colour?: string
  readonly weight?: 'normal' | 'bold' | number
  /** A CSS font family (the live backend; the scene backend draws the theme's). */
  readonly family?: string
  /** Move each label `[right, down]` pixels from where its position puts it (default none). */
  readonly offset?: readonly [number, number]
}

/**
 * Bars at positions (categories on a band scale, or numbers), from a base (default 0) to their values. Bar marks in a
 * panel on the same band scale sit side by side; those with the same `stack` pile up (positive and negative values
 * apart). `horizontal` puts the positions on the y scale.
 */
export interface BarMark extends MarkBase {
  readonly kind: 'bars'
  readonly at: Positions
  readonly value: Values
  readonly base?: number | Values
  readonly stack?: string
  readonly horizontal?: boolean
  /** The bar's width in position units (default the band less its padding; 0.8 of the least gap on a number scale). */
  readonly width?: number
  /** Write each bar's value at its end (default false). */
  readonly labels?: boolean
  /** The value labels' size in pixels (default the figure's type size less one). */
  readonly labelSize?: number
  /** Error bars on the bars: the low and high end of each. */
  readonly errors?: { readonly lower: Values; readonly upper: Values }
  /** Fill opacity (default 1). */
  readonly opacity?: number
}

/**
 * Rectangles in data coordinates, from `x0` to `x1` and `y0` to `y1`: histogram bins, cells of a grid, boxes. With
 * `values` each is coloured by the sequential or diverging scale `colourScale` (a heatmap of cells).
 */
export interface RectMark extends MarkBase {
  readonly kind: 'rects'
  readonly x0: Values
  readonly x1: Values
  readonly y0: Values
  readonly y1: Values
  readonly values?: Values
  readonly colourScale?: string
  /** Fill opacity (default 0.85). */
  readonly opacity?: number
  /** A gap in pixels between adjoining rectangles (default 0). */
  readonly gap?: number
  /** Text written in the middle of each rectangle, dark or light against its fill (a matrix's values). */
  readonly labels?: readonly string[]
}

/**
 * Error bars: for each point a bar from `lower` to `upper` with caps, vertical at `x` (or horizontal at `y` when
 * `horizontal`).
 */
export interface ErrorBarMark extends MarkBase {
  readonly kind: 'errorbars'
  /** The positions: x for vertical bars, y for horizontal ones. */
  readonly at: Positions
  readonly lower: Values
  readonly upper: Values
  readonly horizontal?: boolean
  /** Half the cap's length in pixels (default 4; 0 for none). */
  readonly cap?: number
  readonly width?: number
}

/** Text at points, one string per point, placed by its anchor and baseline and moved by `offset` pixels. */
export interface TextMark extends MarkBase {
  readonly kind: 'text'
  readonly x: Positions
  readonly y: Positions
  readonly text: readonly string[]
  readonly anchor?: 'start' | 'middle' | 'end'
  readonly baseline?: 'top' | 'middle' | 'bottom'
  /** `[right, down]` in pixels (default none). */
  readonly offset?: readonly [number, number]
  readonly size?: number
  readonly weight?: 'normal' | 'bold'
  /** A colour per string (default the mark's colour, else the secondary text colour). */
  readonly colours?: readonly string[]
  /** Whether the text sets the domain (default true). */
  readonly fit?: boolean
}

/**
 * A field over a rectangle of the plane: either `values` (a grid `[rows, cols]`, row 0 at the bottom) coloured by a
 * sequential or diverging scale, or `classes` (one probability grid per class) coloured by a categorical scale and
 * faded where the winning class is unsure, with the boundaries between classes drawn. A field is tight: it sets the
 * domain it covers and is not padded.
 */
export interface FieldMark extends MarkBase {
  readonly kind: 'field'
  /** The x range the grid covers. */
  readonly x: Range
  /** The y range the grid covers. */
  readonly y: Range
  readonly values?: TensorLike
  readonly classes?: readonly TensorLike[]
  /** The colour scale (default `colour`). */
  readonly colourScale?: string
  /** Draw the boundaries between classes (default true). */
  readonly boundaries?: boolean
  readonly opacity?: number
  /**
   * How values are painted: interpolated (`bicubic`, the default, or `bilinear`, corner-aligned so grid nodes keep
   * their values), as blocky `cells`, or posterised into filled `contours` bands at `levels`.
   */
  readonly smooth?: 'bicubic' | 'bilinear' | 'cells' | 'contours'
  /** Contour levels for `smooth: 'contours'`: a count (default 8 nice levels) or the levels. */
  readonly levels?: number | readonly number[]
  /** A selected range of values: the values outside it are dimmed towards the background (a colour-bar selection). */
  readonly selected?: Range
}

/**
 * Contour lines of a grid of values (`[rows, cols]`, row 0 at the bottom) over a rectangle: at `levels` (a count of
 * nice levels, default 8, or the levels), coloured by level on the sequential or diverging scale `colourScale`, or in
 * the mark's colour when it has one. Tight, as a field.
 */
export interface ContourMark extends MarkBase {
  readonly kind: 'contours'
  readonly x: Range
  readonly y: Range
  readonly values: TensorLike
  readonly levels?: number | readonly number[]
  readonly colourScale?: string
  readonly width?: number
  /** Line opacity (default 1). */
  readonly opacity?: number
}

/**
 * Arrows from points `(x, y)` along `(u, v)`: a vector field. `scale` is the data length of a unit vector (default:
 * the longest arrow is about the spacing of the points); with `colourScale` arrows are coloured by their magnitude.
 */
export interface VectorMark extends MarkBase {
  readonly kind: 'vectors'
  readonly x: Values
  readonly y: Values
  readonly u: Values
  readonly v: Values
  readonly scale?: number
  readonly colourScale?: string
  readonly width?: number
  /** Arrow head length in pixels (default 6). */
  readonly head?: number
}

/** A line across the whole panel at an x (vertical) or a y (horizontal): a playhead, a threshold. It sets no domain. */
export interface RuleMark extends MarkBase {
  readonly kind: 'rule'
  readonly x?: number
  readonly y?: number
  readonly dash?: 'solid' | 'dashed' | 'dotted'
  readonly width?: number
}

/** A shaded range across the whole panel, of x (a vertical strip) or of y (a horizontal one). It sets no domain. */
export interface SpanMark extends MarkBase {
  readonly kind: 'span'
  readonly x?: Range
  readonly y?: Range
  /** Fill opacity (default 0.12). */
  readonly opacity?: number
}

/** Any mark. */
export type Mark =
  | LineMark
  | AreaMark
  | BandMark
  | PointMark
  | BarMark
  | RectMark
  | ErrorBarMark
  | TextMark
  | FieldMark
  | ContourMark
  | VectorMark
  | RuleMark
  | SpanMark

/** Where a cell sits on the figure's grid. */
export interface CellPlace {
  readonly id: string
  /** The grid cell (default row 0, column 0, one cell). */
  readonly row?: number
  readonly col?: number
  readonly rowSpan?: number
  readonly colSpan?: number
}

/** A panel: a cell of the figure's grid with marks drawn against named scales. */
export interface PanelSpec extends CellPlace {
  /** The x scale's name (default `x`): panels that name the same scale share its range and ticks. */
  readonly x?: string
  /** The y scale's name (default `y`). */
  readonly y?: string
  /** The secondary y scale's name, on the right, for marks marked `secondary`. */
  readonly y2?: string
  readonly title?: string
  readonly marks: readonly Mark[]
  /** The data aspect: `equal` makes a unit as long on x as on y; a number is y units per x unit on screen. */
  readonly aspect?: DataAspect
  /** How the aspect is met: widen a domain (`datalim`, default) or shrink the panel (`box`). */
  readonly adjustable?: 'datalim' | 'box'
}

/** A cell of text (or TeX) on the figure's grid: a caption, a heading, an equation. */
export interface TextCellSpec extends CellPlace {
  readonly text: string
  /** Typeset the text as TeX (the scene backend; the ECharts backend writes it as text). */
  readonly tex?: boolean
  readonly align?: 'start' | 'middle' | 'end'
  readonly size?: number
}

/**
 * A scene on the figure's grid: a graph, a tree, a gridworld, a diagram (any engine `Scene`), drawn in its cell at its
 * own aspect, centred (or at its own size, top left, with `fit: 'none'`). A chart and a scene so compose in one figure,
 * share its legend, colours and size, and play on one clock. Nodes with an `id` take part in linked hover and
 * selection: a datum of the same id in any figure on the store marks the node, and the node marks the datum.
 */
export interface SceneCellSpec extends CellPlace {
  readonly scene: Scene
  readonly title?: string
  /** `contain` (default): the scene's aspect, as large as fits, centred; `none`: its own size at the top left. */
  readonly fit?: 'contain' | 'none'
}

/**
 * The legend of keyed marks: shown or not, and where: above the panels (`top`, default), right of them (`right`),
 * below them (`bottom`), or inside a panel's top right corner (`inside`, the first panel unless `panel` names one).
 */
export interface LegendSpec {
  readonly show?: boolean
  readonly position?: 'top' | 'right' | 'bottom' | 'inside'
  readonly panel?: string
}

/** A figure: its size and theme (a `Figure`), a title, a grid of panels, the scales they use and the legend. */
export interface FigureSpec {
  readonly kind: 'figure-spec'
  /** The figure's size, padding, type size and colour mode. */
  readonly figure: Figure
  readonly title?: string
  /** The grid (default one cell, or as many rows and columns as the panels reach). */
  readonly rows?: number
  readonly cols?: number
  /** Relative widths of the columns and heights of the rows (default equal). */
  readonly widths?: readonly number[]
  readonly heights?: readonly number[]
  /** Gaps between panels in pixels (default 24 across, 32 down). */
  readonly wspace?: number
  readonly hspace?: number
  /** Scales by name; a name a panel uses and this does not give is a linear scale fitted to its marks. */
  readonly scales: Readonly<Record<string, ScaleSpec>>
  readonly panels: readonly PanelSpec[]
  /** Cells of text on the grid. */
  readonly texts?: readonly TextCellSpec[]
  /** Scenes on the grid (graphs, trees, worlds, diagrams). */
  readonly scenes?: readonly SceneCellSpec[]
  /** The legend of keyed marks (default shown, above, when there is at least one key). */
  readonly legend?: boolean | LegendSpec
  /** What the live backend answers: the tooltip's trigger (default `item`) and wheel and drag zoom (default off). */
  readonly interaction?: { readonly tooltip?: 'axis' | 'item' | false; readonly zoom?: boolean }
}

/** Options of {@link figureSpec}: everything but `kind`, with the scales optional. */
export type FigureSpecOptions = Omit<FigureSpec, 'kind' | 'scales'> & {
  readonly scales?: Readonly<Record<string, ScaleSpec>>
}

/**
 * Make a figure spec.
 *
 * @param options - The figure, title, grid, scales, panels and legend.
 * @returns The spec.
 * @index function Make a figure spec of panels, marks and scales: `figureSpec({ figure, panels })`.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark } from 'omai-render/spec'
 * const spec = figureSpec({ figure: figure(), panels: [{ id: 'loss', marks: [lineMark({ y: [3, 2, 1] })] }] })
 * spec.panels.length // => 1
 * ```
 */
export function figureSpec(options: FigureSpecOptions): FigureSpec {
  return { kind: 'figure-spec', ...options, scales: options.scales ?? {} }
}

/**
 * A line mark.
 *
 * @param mark - The curve and its style.
 * @returns The mark.
 * @example
 * ```ts
 * import { lineMark } from 'omai-render/spec'
 * lineMark({ y: [1, 2], key: 'loss' }).kind // => 'line'
 * ```
 */
export function lineMark(mark: Omit<LineMark, 'kind'>): LineMark {
  return { kind: 'line', ...mark }
}

/**
 * An area mark.
 *
 * @param mark - The curve, its base or stack, and its style.
 * @returns The mark.
 * @example
 * ```ts
 * import { areaMark } from 'omai-render/spec'
 * areaMark({ y: [1, 2], stack: 'total' }).kind // => 'area'
 * ```
 */
export function areaMark(mark: Omit<AreaMark, 'kind'>): AreaMark {
  return { kind: 'area', ...mark }
}

/**
 * A band mark.
 *
 * @param mark - The band and its style.
 * @returns The mark.
 * @example
 * ```ts
 * import { bandMark } from 'omai-render/spec'
 * bandMark({ x: [0, 1], lower: [0, 0], upper: [1, 1] }).kind // => 'band'
 * ```
 */
export function bandMark(mark: Omit<BandMark, 'kind'>): BandMark {
  return { kind: 'band', ...mark }
}

/**
 * A point mark.
 *
 * @param mark - The points and their style.
 * @returns The mark.
 * @example
 * ```ts
 * import { pointMark } from 'omai-render/spec'
 * pointMark({ x: [0, 1], y: [1, 0], classes: [0, 1] }).kind // => 'points'
 * ```
 */
export function pointMark(mark: Omit<PointMark, 'kind'>): PointMark {
  return { kind: 'points', ...mark }
}

/**
 * A bar mark.
 *
 * @param mark - The positions, values and style of the bars.
 * @returns The mark.
 * @example
 * ```ts
 * import { barMark } from 'omai-render/spec'
 * barMark({ at: ['a', 'b'], value: [3, 5], key: '2024' }).kind // => 'bars'
 * ```
 */
export function barMark(mark: Omit<BarMark, 'kind'>): BarMark {
  return { kind: 'bars', ...mark }
}

/**
 * A rectangle mark.
 *
 * @param mark - The corners and style of the rectangles.
 * @returns The mark.
 * @example
 * ```ts
 * import { rectMark } from 'omai-render/spec'
 * rectMark({ x0: [0], x1: [1], y0: [0], y1: [2] }).kind // => 'rects'
 * ```
 */
export function rectMark(mark: Omit<RectMark, 'kind'>): RectMark {
  return { kind: 'rects', ...mark }
}

/**
 * An error bar mark.
 *
 * @param mark - The positions, ends and style of the bars.
 * @returns The mark.
 * @example
 * ```ts
 * import { errorBarMark } from 'omai-render/spec'
 * errorBarMark({ at: [1, 2], lower: [0, 1], upper: [2, 3] }).kind // => 'errorbars'
 * ```
 */
export function errorBarMark(mark: Omit<ErrorBarMark, 'kind'>): ErrorBarMark {
  return { kind: 'errorbars', ...mark }
}

/**
 * A text mark.
 *
 * @param mark - The points, strings and style.
 * @returns The mark.
 * @example
 * ```ts
 * import { textMark } from 'omai-render/spec'
 * textMark({ x: [1], y: [2], text: ['peak'] }).kind // => 'text'
 * ```
 */
export function textMark(mark: Omit<TextMark, 'kind'>): TextMark {
  return { kind: 'text', ...mark }
}

/**
 * A field mark.
 *
 * @param mark - The grid or the class probability grids, the rectangle they cover and the colour scale.
 * @returns The mark.
 * @example
 * ```ts
 * import { fieldMark } from 'omai-render/spec'
 * fieldMark({ x: [0, 1], y: [0, 1], values: [[0, 1], [1, 2]] }).kind // => 'field'
 * ```
 */
export function fieldMark(mark: Omit<FieldMark, 'kind'>): FieldMark {
  return { kind: 'field', ...mark }
}

/**
 * A contour mark.
 *
 * @param mark - The grid, the rectangle it covers, the levels and the colour scale.
 * @returns The mark.
 * @example
 * ```ts
 * import { contourMark } from 'omai-render/spec'
 * contourMark({ x: [0, 1], y: [0, 1], values: [[0, 1], [1, 2]], levels: 3 }).kind // => 'contours'
 * ```
 */
export function contourMark(mark: Omit<ContourMark, 'kind'>): ContourMark {
  return { kind: 'contours', ...mark }
}

/**
 * A vector mark.
 *
 * @param mark - The points, their vectors and the style of the arrows.
 * @returns The mark.
 * @example
 * ```ts
 * import { vectorMark } from 'omai-render/spec'
 * vectorMark({ x: [0, 1], y: [0, 0], u: [1, 0], v: [0, 1] }).kind // => 'vectors'
 * ```
 */
export function vectorMark(mark: Omit<VectorMark, 'kind'>): VectorMark {
  return { kind: 'vectors', ...mark }
}

/**
 * A rule mark: a line across the panel.
 *
 * @param mark - Where (`x` or `y`) and its style.
 * @returns The mark.
 * @example
 * ```ts
 * import { ruleMark } from 'omai-render/spec'
 * ruleMark({ x: 40 }).x // => 40
 * ```
 */
export function ruleMark(mark: Omit<RuleMark, 'kind'>): RuleMark {
  return { kind: 'rule', ...mark }
}

/**
 * A span mark: a shaded range across the panel.
 *
 * @param mark - The range of x or of y, and its style.
 * @returns The mark.
 * @example
 * ```ts
 * import { spanMark } from 'omai-render/spec'
 * spanMark({ x: [2, 4] }).x // => [2, 4]
 * ```
 */
export function spanMark(mark: Omit<SpanMark, 'kind'>): SpanMark {
  return { kind: 'span', ...mark }
}
