import type { EChartsOption } from 'echarts'
import { logRange } from '../charts/plot.ts'
import { type Figure, type FigureOptions, figure as makeFigure } from '../figure/figure.ts'
import { type GridSpec, gridSpec } from '../figure/grid.ts'
import { extentOf } from '../figure/limits.ts'
import { type FigureClock, framesClock } from '../spec/clock.ts'
import { formatNumber } from '../theme/format.ts'
import { type ColourMode, defaultMode } from '../theme/tokens.ts'

/** Options every view takes: the colour mode and the figure it fills. */
export interface ViewOptions {
  readonly mode?: ColourMode
  /** The figure (default the view's own size and aspect). */
  readonly figure?: Figure
}

/**
 * A view that plays: a number of frames, a label per frame (for the player's stamp), and the chart option of each.
 * Steps of an iterative method (k-means iterations, EM steps, an embedding's optimisation) are views of this kind. A
 * player reads it as a figure clock (`viewClock`), the one contract of "the figure at step t".
 */
export interface ViewFrames {
  readonly count: number
  readonly label: (frame: number) => string
  readonly option: (frame: number) => EChartsOption
}

/**
 * The frames of a view as a figure clock: frame i at step i, its chart option the figure, its label the player's.
 *
 * @param frames - The view's frames.
 * @returns The clock.
 */
export function viewClock(frames: ViewFrames): FigureClock<EChartsOption> {
  return framesClock(frames.count, (i) => frames.option(i), frames.label)
}

/** The figure of a view: the one given, else the view's default size, in the given mode. */
export function viewFigure(options: ViewOptions, defaults: FigureOptions): Figure {
  const mode = options.mode ?? options.figure?.mode ?? defaultMode
  return options.figure === undefined ? makeFigure({ ...defaults, mode }) : { ...options.figure, mode }
}

/** The colour mode of a view's options. */
export function viewMode(options: ViewOptions): ColourMode {
  return options.mode ?? options.figure?.mode ?? defaultMode
}

/** The low and high of finite values (`[0, 1]` when there are none): `extentOf` with a fallback. */
export function spanOf(values: Iterable<number>): [number, number] {
  const r = extentOf(values)
  return r === undefined ? [0, 1] : [r[0], r[1]]
}

/** Axis limits for values: whole decades on a log axis (`logRange`'s nice rounding), the data's span otherwise. */
export function limitsOf(values: readonly number[], log: boolean): [number, number] {
  const [lo, hi] = log ? logRange({ kind: 'auto', nice: true }, extentOf(values)) : spanOf(values)
  return [lo, hi]
}

/** Short number text for labels and readouts (3 significant digits). */
export function short(value: number): string {
  return formatNumber(value, { digits: 3 })
}

/**
 * The option fragment that gives a chart its description for assistive technology: ECharts' `aria` component with a
 * stated label, so a figure is announced as what it shows and not only as an image.
 *
 * @param description - What the figure shows, in a sentence.
 * @returns The fragment to spread into the option.
 * @example
 * ```ts
 * import { ariaOf } from 'omai-render/views'
 * ariaOf('A vector field').aria.label.description // => 'A vector field'
 * ```
 */
export function ariaOf(description: string): {
  readonly aria: { readonly enabled: true; readonly label: { readonly description: string } }
} {
  return { aria: { enabled: true, label: { description } } }
}

/**
 * A grid of `n` equal panels in `cols` columns, filled row by row (ids `q0`, `q1`, ...): the layout of the small
 * multiples of the chain and calibration views.
 *
 * @param n - The number of panels.
 * @param cols - The columns.
 * @param hspace - The vertical gap between rows in pixels (default 40; more where each panel carries an x label).
 * @returns The grid.
 * @example
 * ```ts
 * import { panelGrid } from 'omai-render/views'
 * panelGrid(5, 2).cells.map((c) => c.id) // => ['q0', 'q1', 'q2', 'q3', 'q4']
 * ```
 */
export function panelGrid(n: number, cols: number, hspace = 40): GridSpec {
  const rows = Math.ceil(n / cols)
  return gridSpec(rows, cols, {
    hspace,
    wspace: 52,
    cells: Array.from({ length: n }, (_, i) => ({ id: `q${i}`, row: Math.floor(i / cols), col: i % cols })),
  })
}

/** The columns of small multiples for `n` panels: two from four panels on, else one. */
export function panelColumns(n: number): number {
  return n > 3 ? 2 : 1
}

/**
 * The grid of a pair plot of `k` quantities: the lower triangle with the diagonal (ids `p{row}_{col}`), or all `k` by
 * `k` cells with `full`, for views that use the upper triangle too (`pairView`, `posteriorPairsView`).
 *
 * @param k - The number of quantities.
 * @param full - Whether to include the upper triangle (default false).
 * @returns The grid.
 * @example
 * ```ts
 * import { pairGrid } from 'omai-render/views'
 * [pairGrid(3).cells.length, pairGrid(3, true).cells.length] // => [6, 9]
 * ```
 */
export function pairGrid(k: number, full = false): GridSpec {
  return gridSpec(k, k, {
    hspace: full ? 6 : 12,
    wspace: full ? 6 : 12,
    cells: Array.from({ length: k * k }, (_, i) => ({
      id: `p${Math.floor(i / k)}_${i % k}`,
      row: Math.floor(i / k),
      col: i % k,
    })).filter((c) => full || c.col <= c.row),
  })
}

/**
 * The axis labels of a panel of a pair plot: the quantity's name under the bottom row and beside the first column
 * (below its first row, whose panel is a density).
 *
 * @param names - The names of the quantities.
 * @param row - The panel's row.
 * @param col - The panel's column.
 * @returns The panel's axis options (empty inside the plot).
 * @example
 * ```ts
 * import { pairEdge } from 'omai-render/views'
 * [pairEdge(['a', 'b'], 1, 0), pairEdge(['a', 'b'], 0, 0)] // => [{ x: { label: 'a' }, y: { label: 'b' } }, {}]
 * ```
 */
export function pairEdge(
  names: readonly string[],
  row: number,
  col: number,
): { readonly x?: { readonly label: string }; readonly y?: { readonly label: string } } {
  return {
    ...(row === names.length - 1 ? { x: { label: names[col] ?? '' } } : {}),
    ...(col === 0 && row > 0 ? { y: { label: names[row] ?? '' } } : {}),
  }
}

/**
 * At most `cap` of the values, spread evenly over them, the first and the last included: a scatter of thousands is a blob.
 *
 * @param values - The values.
 * @param cap - The most to keep.
 * @returns The thinned values (all of them when there are no more than `cap`).
 * @example
 * ```ts
 * import { thinEvenly } from 'omai-render/views'
 * [thinEvenly([1, 2, 3, 4, 5, 6, 7], 3), thinEvenly([1, 2], 3)] // => [[1, 4, 7], [1, 2]]
 * ```
 */
export function thinEvenly(values: readonly number[], cap: number): number[] {
  return values.length <= cap
    ? [...values]
    : Array.from({ length: cap }, (_, i) => values[Math.floor((i * (values.length - 1)) / (cap - 1))] as number)
}
