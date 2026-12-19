/**
 * The figure spec: render's own description of a figure as plain data, independent of any drawing library. A figure is
 * panels on a grid; a panel draws marks (lines, bands, points, fields, rules) against named scales; scales are owned by
 * the figure, so panels that name the same scale share it (one range, one set of ticks), and colours, the legend and
 * padding are decided once for the whole figure. Backends (`specToECharts`, `specToScene`) draw a spec; the clock
 * (`clock.ts`) makes one spec per step of a run.
 *
 * @index structure Open first: the figure spec, its marks and scales, built with `figureSpec`.
 */

import type { TensorLike } from 'omai-engine/tensor'
import type { RampSpec } from '../charts/matrices.ts'
import type { Range } from '../figure/aspect.ts'
import type { Figure } from '../figure/figure.ts'

/** Numbers for a mark: a tensor or a list. */
export type Values = TensorLike | readonly number[]

/**
 * A position scale: `linear` or `log`. Without a `domain` it fits the marks that use it (rules excepted), padded unless
 * a tight mark (a field) covers them, and with `zero` it keeps zero in range.
 */
export type PositionScale =
  | {
      readonly kind: 'linear'
      readonly domain?: Range
      readonly label?: string
      readonly zero?: boolean
    }
  | { readonly kind: 'log'; readonly domain?: Range; readonly label?: string }

/**
 * A colour scale: `categorical` (classes to colours, drawn from the figure's colour cycle unless given) or
 * `sequential` (values to a ramp, shown as a colour bar).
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
  | { readonly kind: 'sequential'; readonly domain?: Range; readonly ramp?: RampSpec; readonly label?: string }

/** Any scale of a figure. */
export type ScaleSpec = PositionScale | ColourScale

/** What every mark may carry: its legend entry and colour identity, and a fixed colour. */
export interface MarkBase {
  /**
   * The series the mark belongs to: marks with the same key share one colour and one legend entry, across panels.
   * A mark without a key gets a colour of its own and no legend entry.
   */
  readonly key?: string
  /** A fixed colour (a theme token or a CSS colour) instead of the figure's choice. */
  readonly colour?: string
}

/** A curve through points, with gaps where y is not finite. */
export interface LineMark extends MarkBase {
  readonly kind: 'line'
  /** x values (default 0, 1, 2, ...). */
  readonly x?: Values
  readonly y: Values
  readonly width?: number
  readonly dash?: 'solid' | 'dashed' | 'dotted'
  readonly opacity?: number
}

/** A filled band between two curves over the same x. */
export interface BandMark extends MarkBase {
  readonly kind: 'band'
  readonly x: Values
  readonly lower: Values
  readonly upper: Values
  /** Fill opacity (default 0.2). */
  readonly opacity?: number
}

/** Points, coloured by the mark's colour or, with `classes`, by a categorical scale. */
export interface PointMark extends MarkBase {
  readonly kind: 'points'
  readonly x: Values
  readonly y: Values
  /** A class per point, coloured by the categorical scale `colourScale`. */
  readonly classes?: readonly (string | number)[]
  /** The categorical scale of `classes` (default `colour`). */
  readonly colourScale?: string
  /** Marker size in pixels (default 7). */
  readonly size?: number
  readonly opacity?: number
}

/**
 * A field over a rectangle of the plane: either `values` (a grid `[rows, cols]`, row 0 at the bottom) coloured by a
 * sequential scale, or `classes` (one probability grid per class) coloured by a categorical scale and faded where the
 * winning class is unsure, with the boundaries between classes drawn. A field is tight: it sets the domain it covers
 * and is not padded.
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
}

/** A line across the whole panel at an x (vertical) or a y (horizontal): a playhead, a threshold. It sets no domain. */
export interface RuleMark extends MarkBase {
  readonly kind: 'rule'
  readonly x?: number
  readonly y?: number
  readonly dash?: 'solid' | 'dashed' | 'dotted'
  readonly width?: number
}

/** Any mark. */
export type Mark = LineMark | BandMark | PointMark | FieldMark | RuleMark

/** A panel: a cell of the figure's grid with marks drawn against named scales. */
export interface PanelSpec {
  readonly id: string
  /** The grid cell (default row 0, column 0, one cell). */
  readonly row?: number
  readonly col?: number
  readonly rowSpan?: number
  readonly colSpan?: number
  /** The x scale's name (default `x`): panels that name the same scale share its range and ticks. */
  readonly x?: string
  /** The y scale's name (default `y`). */
  readonly y?: string
  readonly title?: string
  readonly marks: readonly Mark[]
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
  /** Gaps between panels in pixels (default 24 across, 32 down). */
  readonly wspace?: number
  readonly hspace?: number
  /** Scales by name; a name a panel uses and this does not give is a linear scale fitted to its marks. */
  readonly scales: Readonly<Record<string, ScaleSpec>>
  readonly panels: readonly PanelSpec[]
  /** Show the legend of keyed marks (default when there is at least one key). */
  readonly legend?: boolean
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
