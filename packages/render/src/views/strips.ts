/**
 * The view of a `Strip` record: tokens along x, a row of cells beneath them for each track (probabilities, an attention
 * row, gates) coloured by value, rows of tags written under the tokens, the chosen path as a line through its cells, and
 * the marked positions outlined. Drawn through the figure spec: a cell mark, a text mark for the tags, a line mark for
 * the path and line marks on the cells' edges for the marks.
 */

import type { EChartsOption } from 'echarts'
import type { Strip } from 'omai-engine/exposition'
import { arange, toFlat } from 'omai-engine/tensor'
import { textWidth } from '../charts/_header.ts'
import { type Figure, plotArea } from '../figure/figure.ts'
import { cellMark } from '../spec/derived.ts'
import { specToECharts } from '../spec/echarts.ts'
import { axisScale, plotSpec } from '../spec/plot.ts'
import { type FigureSpec, lineMark, type Mark, type PositionScale, rectMark, textMark } from '../spec/spec.ts'
import { formatNumber } from '../theme/format.ts'
import { categoricalColour } from '../theme/palettes.ts'
import { ariaOf, spanOf, type ViewOptions, viewFigure } from './_view.ts'
import { matrixMarkLines } from './matrix-marks.ts'
/** Options of {@link stripView}. */
export interface StripViewOptions extends ViewOptions {
  /** Write each cell's value in it (default when there are at most 400 cells). */
  readonly annotate?: boolean
}

/**
 * The figure aspect (width over height) that fits a strip: wide for many tokens, more rows taller.
 *
 * @param record - The record.
 * @returns The aspect.
 * @example
 * ```ts
 * import { stripRecord } from 'omai-engine/exposition'
 * import { stripAspect } from 'omai-render/views'
 * stripAspect(stripRecord({ tokens: ['a', 'b'], tracks: [{ name: 'p', values: [0, 1] }] })) // => 1.6
 * ```
 */
export function stripAspect(record: Strip): number {
  const rows = record.tracks.length + (record.tags?.length ?? 0)
  return Math.min(4, Math.max(1.6, (0.55 * (record.tokens.length + 2)) / (rows + 1.5)))
}

// About how wide one cell of the strip is drawn: the plotting area less the room of the track names, over the tokens.
function cellWidth(fig: Figure, n: number): number {
  return (plotArea(fig).width - 48) / Math.max(1, n)
}

// A cell's value in as many significant digits (three at most) as its cell holds with a little room either side: in a
// long strip of narrow cells 0.00841 is written 0.0084 or 0.008, where three digits would run into the next cell's text.
function fitting(width: number, size: number): (value: number) => string {
  return (value) =>
    [3, 2, 1].map((digits) => formatNumber(value, { digits })).find((text) => textWidth(text, size) <= width - 8) ?? ''
}

/**
 * A strip as a figure spec: tokens on a band scale along x, a row of cells per track (blues, over the record's range or
 * [0, 1] when the values lie in it), rows of tags written in colours that equal tags share, the chosen path through its
 * cells and the marked positions outlined in the danger colour.
 *
 * @param record - The record.
 * @param options - Annotation, mode and figure.
 * @returns The figure spec.
 * @example
 * ```ts
 * import { stripRecord } from 'omai-engine/exposition'
 * import { stripSpec } from 'omai-render/views'
 * const r = stripRecord({
 *   tokens: ['the', 'cat'],
 *   tracks: [{ name: 'noun', values: [0.1, 0.9] }, { name: 'det', values: [0.8, 0.1] }],
 *   path: [1, 0],
 *   marks: [1],
 * })
 * stripSpec(r).panels[0]?.marks.map((m) => m.kind) // => ['rects', 'line', 'line']
 * stripSpec({ ...r, tags: [{ name: 'tag', labels: ['D', 'N'] }] }).panels[0]?.marks.map((m) => m.kind)
 * // => ['rects', 'rects', 'text', 'line', 'line']
 * ```
 */
export function stripSpec(record: Strip, options: StripViewOptions = {}): FigureSpec {
  const fig = viewFigure(options, { aspect: stripAspect(record) })
  const mode = fig.mode
  const tags = record.tags ?? []
  const names = [...record.tracks.map((k) => k.name), ...tags.map((k) => k.name)]
  const n = record.tokens.length
  const rows = names.length
  const positions = toFlat(arange(n))
  const [lo, hi] = spanOf(record.tracks.flatMap((k) => k.values))
  const range = record.range ?? (lo >= 0 && hi <= 1 ? [0, 1] : [lo, hi])
  // Tag rows carry no value: their cells are left empty and the tags are written in them.
  const blank = positions.map(() => Number.NaN)
  const z = [...record.tracks.map((k) => [...k.values]), ...tags.map(() => blank)]
  const annotate = options.annotate ?? record.tracks.length * n <= 400
  const marks: Mark[] = [cellMark(z, { labels: annotate ? fitting(cellWidth(fig, n), fig.fontSize) : false, gap: 0 })]
  if (tags.length > 0) {
    const labels = tags.flatMap((tag) => tag.labels)
    // The tag rows on the surface colour, set apart from the cells.
    marks.unshift(
      rectMark({
        x0: [-0.5],
        x1: [n - 0.5],
        y0: [record.tracks.length - 0.5],
        y1: [rows - 0.5],
        colour: 'surface',
        opacity: 1,
      }),
    )
    marks.push(
      textMark({
        x: tags.flatMap((tag) => tag.labels.map((_, i) => i)),
        y: tags.flatMap((tag, k) => tag.labels.map(() => record.tracks.length + k)),
        text: labels,
        colours: labels.map((text) => categoricalColour(Math.abs(hash(text)) % 10, mode)),
        weight: 'bold',
        size: 11,
      }),
    )
  }
  if (record.path !== undefined)
    marks.push(
      lineMark({
        x: record.path.map((_, i) => i),
        y: [...record.path],
        colour: 'fg',
        width: 2,
        opacity: 0.85,
        markers: true,
      }),
    )
  // A marked position is its column outlined, in the danger colour.
  const outlined = matrixMarkLines(
    (record.marks ?? []).map((col) => ({ col })),
    rows,
    n,
  ).map((m) => ({ ...m, colour: 'danger', width: 2 }))
  return plotSpec(
    [...marks, ...outlined],
    { mode, figure: fig, legend: false, tooltip: 'item' },
    {
      x: { ...axisScale({ scale: 'category' }), domain: [...record.tokens] } as PositionScale,
      y: { ...axisScale({ scale: 'category', inverse: true }), domain: names } as PositionScale,
      colour: { kind: 'sequential', ramp: 'blues', domain: [range[0], range[1]], bar: 'none' },
    },
  )
}

/**
 * A strip as a figure: {@link stripSpec} drawn by the ECharts backend.
 *
 * @param record - The record.
 * @param options - Annotation, mode and figure.
 * @returns The ECharts option.
 * @index function Token strip with tracks, tags and the chosen path.
 * @example
 * ```ts
 * import { stripRecord } from 'omai-engine/exposition'
 * import { stripView } from 'omai-render/views'
 * const r = stripRecord({ tokens: ['the', 'cat'], tracks: [{ name: 'noun', values: [0.1, 0.9] }], marks: [1] })
 * stripView(r).aria.label.description // => 'Strip of 2 tokens (the cat) with 1 tracks of values: noun; positions 1 are marked'
 * ```
 */
export function stripView(record: Strip, options: StripViewOptions = {}): EChartsOption {
  const marked = record.marks ?? []
  return {
    ...specToECharts(stripSpec(record, options)),
    animation: false,
    ...ariaOf(
      `Strip of ${record.tokens.length} tokens (${record.tokens.join(' ')}) with ${record.tracks.length} tracks of ${record.valueName ?? 'values'}: ${record.tracks.map((k) => k.name).join(', ')}${marked.length === 0 ? '' : `; positions ${marked.join(', ')} are marked`}`,
    ),
  } as EChartsOption
}

// A small stable hash of a tag, so equal tags share a colour.
function hash(s: string): number {
  let h = 0
  for (let i = 0; i < s.length; i++) h = (Math.imul(h, 31) + s.charCodeAt(i)) | 0
  return h
}
