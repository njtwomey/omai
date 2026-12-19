/**
 * A matrix as labelled cells with marks on it: a cell highlighted, a row or a column outlined, a boundary drawn
 * between two rows or two columns (the edge of a fold, the split between users and items, the observed ratings of a
 * ratings matrix). Drawn through the figure spec: the cells a cell mark on two band scales, the marks line marks on the
 * cells' edges. Used by the tensor panel of a session when it is given labels or marks.
 */

import type { EChartsOption } from 'echarts'
import { arange, toFlat } from 'omai-engine/tensor'
import { cellMark } from '../spec/derived.ts'
import { specToECharts } from '../spec/echarts.ts'
import { axisScale, plotSpec } from '../spec/plot.ts'
import { type FigureSpec, type LineMark, lineMark, type PositionScale } from '../spec/spec.ts'
import { ariaOf, type ViewOptions, viewFigure } from './_view.ts'

/**
 * A mark on a matrix: a `cell` `[row, col]` outlined, a whole `row` or `col` outlined, or a boundary drawn above row
 * `rowEdge` (between rows `rowEdge - 1` and `rowEdge`) or left of column `colEdge`.
 */
export type MatrixMark =
  | { readonly cell: readonly [number, number] }
  | { readonly row: number }
  | { readonly col: number }
  | { readonly rowEdge: number }
  | { readonly colEdge: number }

/** Options of {@link matrixMarksView}. */
export interface MatrixMarksOptions extends ViewOptions {
  readonly rowLabels?: readonly string[]
  readonly colLabels?: readonly string[]
  readonly marks?: readonly MatrixMark[]
  /** Write each cell's value in it (default when there are at most 400 cells). */
  readonly annotate?: boolean
}

/**
 * The marks over a matrix of `rows` by `cols` cells as line marks of the figure spec, in band positions with row 0 at
 * the top (a reversed band scale): a cell, row or column outlined in the accent colour on its edges, a boundary between
 * two rows or two columns dashed in the foreground colour. Marks outside the matrix are dropped.
 *
 * @param marks - The marks.
 * @param rows - The number of rows.
 * @param cols - The number of columns.
 * @returns The line marks.
 * @example
 * ```ts
 * import { matrixMarkLines } from 'omai-render/views'
 * const [box, edge] = matrixMarkLines([{ cell: [0, 1] }, { rowEdge: 1 }], 3, 3)
 * [box?.x, box?.y, edge?.dash] // => [[0.5, 1.5, 1.5, 0.5, 0.5], [-0.5, -0.5, 0.5, 0.5, -0.5], 'dashed']
 * ```
 */
export function matrixMarkLines(marks: readonly MatrixMark[], rows: number, cols: number): LineMark[] {
  const box = (r0: number, r1: number, c0: number, c1: number): LineMark =>
    lineMark({
      x: [c0 - 0.5, c1 + 0.5, c1 + 0.5, c0 - 0.5, c0 - 0.5],
      y: [r0 - 0.5, r0 - 0.5, r1 + 0.5, r1 + 0.5, r0 - 0.5],
      colour: 'accent',
      width: 2.6,
    })
  const edge = (x: readonly number[], y: readonly number[]): LineMark =>
    lineMark({ x, y, colour: 'fg', width: 2.4, dash: 'dashed' })
  return marks.flatMap((m): LineMark[] => {
    if ('cell' in m)
      return m.cell[0] >= 0 && m.cell[0] < rows && m.cell[1] >= 0 && m.cell[1] < cols
        ? [box(m.cell[0], m.cell[0], m.cell[1], m.cell[1])]
        : []
    if ('row' in m) return m.row >= 0 && m.row < rows ? [box(m.row, m.row, 0, cols - 1)] : []
    if ('col' in m) return m.col >= 0 && m.col < cols ? [box(0, rows - 1, m.col, m.col)] : []
    if ('rowEdge' in m)
      return m.rowEdge > 0 && m.rowEdge < rows ? [edge([-0.5, cols - 0.5], [m.rowEdge - 0.5, m.rowEdge - 0.5])] : []
    return m.colEdge > 0 && m.colEdge < cols ? [edge([m.colEdge - 0.5, m.colEdge - 0.5], [-0.5, rows - 0.5])] : []
  })
}

/**
 * A matrix as labelled cells coloured by value (viridis, with its colour bar), row 0 at the top, with the marks over it,
 * as a figure spec: what {@link matrixMarksView} draws, for a player, a clock or a headless export.
 *
 * @param values - The matrix `[rows, cols]`, row 0 at the top.
 * @param options - Row and column labels, marks, annotation, mode and figure.
 * @returns The figure spec.
 * @example
 * ```ts
 * import { matrixMarksSpec } from 'omai-render/views'
 * const spec = matrixMarksSpec([[1, 2], [3, 4]], { rowLabels: ['u1', 'u2'], marks: [{ cell: [1, 0] }] })
 * [spec.panels[0]?.marks.length, spec.scales['y']?.kind] // => [2, 'band']
 * ```
 */
export function matrixMarksSpec(values: readonly (readonly number[])[], options: MatrixMarksOptions = {}): FigureSpec {
  const fig = viewFigure(options, { aspect: 1.4 })
  const rows = values.length
  const cols = values[0]?.length ?? 0
  const names = (n: number): string[] => toFlat(arange(n)).map(String)
  const annotate = options.annotate ?? rows * cols <= 400
  return plotSpec(
    [cellMark(values as number[][], { labels: annotate, gap: 0 }), ...matrixMarkLines(options.marks ?? [], rows, cols)],
    { mode: fig.mode, figure: fig, legend: false, tooltip: 'item' },
    {
      x: {
        ...axisScale({ scale: 'category' }),
        domain: [...(options.colLabels ?? names(cols))],
        // Every column named when the columns have names, not every other one.
        ...(options.colLabels === undefined ? {} : { ticks: { every: 1 } }),
      } as PositionScale,
      y: {
        ...axisScale({ scale: 'category', inverse: true }),
        domain: [...(options.rowLabels ?? names(rows))],
      } as PositionScale,
      colour: { kind: 'sequential' },
    },
  )
}

/**
 * A matrix as labelled cells coloured by value, with the marks over it: {@link matrixMarksSpec} drawn by the ECharts
 * backend.
 *
 * @param values - The matrix `[rows, cols]`, row 0 at the top.
 * @param options - Row and column labels, marks, annotation, mode and figure.
 * @returns The ECharts option.
 * @index function Labelled matrix coloured by value with marks over it.
 * @example
 * ```ts
 * import { matrixMarksView } from 'omai-render/views'
 * const option = matrixMarksView([[1, 2], [3, 4]], { rowLabels: ['u1', 'u2'], marks: [{ cell: [1, 0] }] })
 * option.aria.label.description // => 'Matrix of 2 rows by 2 columns, cells coloured by value, with 1 marks'
 * ```
 */
export function matrixMarksView(
  values: readonly (readonly number[])[],
  options: MatrixMarksOptions = {},
): EChartsOption {
  const rows = values.length
  const cols = values[0]?.length ?? 0
  const marks = options.marks ?? []
  return {
    ...specToECharts(matrixMarksSpec(values, options)),
    ...ariaOf(
      `Matrix of ${rows} rows by ${cols} columns, cells coloured by value${marks.length === 0 ? '' : `, with ${marks.length} marks`}`,
    ),
  } as EChartsOption
}
