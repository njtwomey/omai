/**
 * Capital letters of 66 real font instances (23 families across six design classes, at several weights, widths and
 * postures) as outlines in dense correspondence: sample k of a glyph's contour sits at the same place of the letter in
 * every font (a stem foot, a serif tip, the apex of an A), so the outlines can be averaged, interpolated and modelled
 * (after Campbell and Kautz, 2014, Learning a Manifold of Fonts), or drawn as one closed path. Fonts from Google Fonts
 * under the SIL Open Font License 1.1 or the Apache License 2.0 (each font's licence is in its `FontInfo`); the
 * outlines are vendored in `_fonts.data.ts`.
 */

import { OmaiError } from '../../base/index.ts'
import { type ClassificationData, xyClasses } from '../../data/index.ts'
import { normaliseOutline, resampleClosed, stitchStrokes } from '../../graphics/index.ts'
import type { Point2 } from '../../numerics/geometry/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike, toFlat } from '../../tensor/index.ts'
import { CAP_HEIGHT, FONTS, GLYPHS, SOURCE, VECTORS, WIDTH } from './_fonts.data.ts'

/** The six design classes, in the order of a font dataset's class labels 0 to 5. */
export const FONT_CLASSES: readonly ['sans', 'humanist', 'serif', 'didone', 'slab', 'mono'] = [
  'sans',
  'humanist',
  'serif',
  'didone',
  'slab',
  'mono',
]

/** A design class: sans (grotesque and geometric), humanist sans, serif, didone, slab serif or monospaced. */
export type FontClass = (typeof FONT_CLASSES)[number]

/** One font instance: a family at one weight, width and posture, with its design class and licence. */
export interface FontInfo {
  readonly family: string
  readonly style: string
  readonly cls: FontClass
  /** CSS weight, 100 to 900. */
  readonly weight: number
  /** Width as a percentage of normal. */
  readonly width: number
  readonly italic: boolean
  /** SPDX identifier of the font's licence (OFL-1.1 or Apache-2.0). */
  readonly licence: string
}

/** Where one character sits in a font's vector: its samples per contour (outer first, then counters) and offset. */
export interface GlyphLayout {
  readonly char: string
  readonly contours: readonly number[]
  /** Index of the first value (x of sample 0 of contour 0); x and y alternate. */
  readonly offset: number
}

let decoded: Int16Array | null = null

// Every font's vector, decoded once from base64 into little-endian int16 values.
function table(): Int16Array {
  if (decoded !== null) return decoded
  const binary = atob(VECTORS)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  const view = new DataView(bytes.buffer)
  const values = new Int16Array(bytes.length / 2)
  for (let i = 0; i < values.length; i++) values[i] = view.getInt16(2 * i, true)
  decoded = values
  return values
}

/**
 * The 66 font instances, in the order of a font dataset's rows.
 *
 * @returns The fonts: family, style, design class, weight, width, posture and licence.
 * @example
 * ```ts
 * import { fontInstances } from 'omai-engine/datasets/outlines'
 * const f = fontInstances()
 * [f.length, `${f[0]?.family} ${f[0]?.style}`] // => [66, 'Roboto Light']
 * ```
 */
export function fontInstances(): FontInfo[] {
  return FONTS.map((f) => ({ ...f, cls: f.cls as FontClass }))
}

/**
 * The characters with outlines, and where each sits in a font's vector. Only the 23 capitals
 * "ABCDEFGHIJLMNOPRSTUVXYZ" are available (K, Q and W vary in their contours between designs).
 *
 * @returns The layouts, one per character.
 * @example
 * ```ts
 * import { fontGlyphs } from 'omai-engine/datasets/outlines'
 * fontGlyphs().map((g) => g.char).join('') // => 'ABCDEFGHIJLMNOPRSTUVXYZ'
 * ```
 */
export function fontGlyphs(): GlyphLayout[] {
  return GLYPHS.map(({ char, contours, offset }) => ({ char, contours, offset }))
}

/**
 * Fonts as a classification dataset: one row per font, the features the x and y of every sample of every contour of
 * the chosen characters (font units, cap height 700), the label the design class.
 *
 * @param options - The characters (default all 23 capitals).
 * @returns The dataset.
 * @throws OmaiError with code `value` for a character without outlines.
 * @example
 * ```ts
 * import { fonts } from 'omai-engine/datasets/outlines'
 * const d = fonts({ chars: 'O' })
 * [d.x.shape, d.classes.length] // => [[66, 132], 6]
 * ```
 */
export function fonts(options: { readonly chars?: string } = {}): ClassificationData {
  const glyphs = fontGlyphs()
  const byChar = new Map(glyphs.map((g) => [g.char, g]))
  const chars = [...(options.chars ?? glyphs.map((g) => g.char).join(''))]
  const columns: number[] = []
  const names: string[] = []
  for (const c of chars) {
    const g = byChar.get(c)
    if (g === undefined)
      throw new OmaiError('value', `fonts: no outlines for '${c}'; available: ${[...byChar.keys()].join('')}`)
    const samples = g.contours.reduce((a, b) => a + b, 0)
    for (let k = 0; k < 2 * samples; k++) columns.push(g.offset + k)
    for (const [contour, m] of g.contours.entries())
      for (let j = 0; j < m; j++) names.push(`${c}${contour}.${j}.x`, `${c}${contour}.${j}.y`)
  }
  const values = table()
  const rows = FONTS.length
  const d = columns.length
  const x = new Float64Array(rows * d)
  for (let r = 0; r < rows; r++) for (let j = 0; j < d; j++) x[r * d + j] = values[r * WIDTH + (columns[j] ?? 0)] ?? 0
  const labels = Int32Array.from(fontInstances(), (f) => FONT_CLASSES.indexOf(f.cls))
  return xyClasses(fromStorage(x, [rows, d], 'float64'), fromStorage(labels, [rows], 'int32'), {
    name: 'fonts',
    description: `Outlines of ${chars.join('')} in ${rows} font instances, sampled in dense correspondence.`,
    source: `Google Fonts (${SOURCE}), outlines put in correspondence by the AI Field Notes font builder`,
    citation: 'Campbell and Kautz (2014), Learning a Manifold of Fonts, ACM Transactions on Graphics 33(4)',
    licence: 'SIL OFL 1.1 and Apache 2.0 (per font)',
    featureNames: names,
    classes: [...FONT_CLASSES],
  })
}

/**
 * One glyph's contours in one font, in font units (y up, cap height 700): the outer contour first, then the counters.
 *
 * @param font - The font's index (see {@link fontInstances}).
 * @param char - The character.
 * @returns The contours' points.
 * @throws OmaiError with code `value` for an unknown font or character.
 * @example
 * ```ts
 * import { glyphContours } from 'omai-engine/datasets/outlines'
 * glyphContours(0, 'O').map((c) => c.length) // => [42, 24]
 * ```
 */
export function glyphContours(font: number, char: string): Point2[][] {
  if (!(Number.isInteger(font) && font >= 0 && font < FONTS.length))
    throw new OmaiError('value', `glyphContours: no font ${font}`)
  return pointsAt(table(), font * WIDTH, glyphOf(char, 'glyphContours'))
}

/** The layout of a character in a font's vector. */
function glyphOf(char: string, who: string): (typeof GLYPHS)[number] {
  const g = GLYPHS.find((x) => x.char === char)
  if (g === undefined) throw new OmaiError('value', `${who}: no outlines for '${char}'`)
  return g
}

/** The values of a font vector from a tensor, checking its length. */
function vectorOf(vector: TensorLike, who: string): number[] {
  const values = toFlat(asTensor(vector))
  if (values.length !== WIDTH)
    throw new OmaiError('shape', `${who}: a font vector has ${WIDTH} values, got ${values.length}`)
  return values
}

/** The contours of one glyph, read from `values` where a font's vector starts at `base`. */
function pointsAt(values: ArrayLike<number>, base: number, g: (typeof GLYPHS)[number]): Point2[][] {
  let at = base + g.offset
  return g.contours.map((m) => {
    const pts: Point2[] = []
    for (let j = 0; j < m; j++) pts.push([values[at + 2 * j] ?? 0, values[at + 2 * j + 1] ?? 0])
    at += 2 * m
    return pts
  })
}

/**
 * Every font's vector as a matrix: one row per font (in the order of {@link fontInstances}), each the x and y of every
 * sample of every contour of every glyph in font units (cap height 700) followed by one advance width per glyph. The
 * rows are what a model of fonts is fitted to; a new row, such as the mean of two fonts or the output of a model, is
 * read back with {@link glyphContoursOf} and {@link advance}.
 *
 * @returns A float64 tensor `[66, 4479]`.
 * @example
 * ```ts
 * import { fontVectors } from 'omai-engine/datasets/outlines'
 * fontVectors().shape // => [66, 4479]
 * ```
 */
export function fontVectors(): Tensor {
  return fromStorage(Float64Array.from(table()), [FONTS.length, WIDTH], 'float64')
}

/**
 * One glyph's contours read from a font vector, in font units (y up): the outer contour first, then the counters. The
 * vector can be a row of {@link fontVectors} or any vector of the same layout (an average of fonts, a sample of a
 * model).
 *
 * @param vector - A font vector of 4479 values.
 * @param char - The character.
 * @returns The contours' points.
 * @throws OmaiError with code `shape` for a vector of the wrong length and `value` for a character without outlines.
 * @example
 * ```ts
 * import { fontVectors, glyphContoursOf } from 'omai-engine/datasets/outlines'
 * import { sliceAxis } from 'omai-engine/tensor'
 * glyphContoursOf(sliceAxis(fontVectors(), 0, 0, 1), 'O').map((c) => c.length) // => [42, 24]
 * ```
 */
export function glyphContoursOf(vector: TensorLike, char: string): Point2[][] {
  return pointsAt(vectorOf(vector, 'glyphContoursOf'), 0, glyphOf(char, 'glyphContoursOf'))
}

/**
 * The advance width of a character in a font vector: how far the pen moves right after setting it, in font units.
 * Monospaced fonts have the same advance for every letter.
 *
 * @param vector - A font vector of 4479 values.
 * @param char - The character.
 * @returns The advance width.
 * @throws OmaiError with code `shape` for a vector of the wrong length and `value` for a character without outlines.
 * @example
 * ```ts
 * import { advance, fontVectors } from 'omai-engine/datasets/outlines'
 * import { sliceAxis } from 'omai-engine/tensor'
 * const row = sliceAxis(fontVectors(), 0, 0, 1)
 * advance(row, 'M') > advance(row, 'I') // => true
 * ```
 */
export function advance(vector: TensorLike, char: string): number {
  const values = vectorOf(vector, 'advance')
  glyphOf(char, 'advance')
  return values[WIDTH - GLYPHS.length + GLYPHS.findIndex((g) => g.char === char)] ?? 0
}

/**
 * One glyph in one font as a single closed path of `n` points (its contours stitched together), uniform in arc
 * length, centred and of unit radius.
 *
 * @param font - The font's index.
 * @param char - The character.
 * @param n - How many points.
 * @returns The outline.
 * @example
 * ```ts
 * import { glyphOutline } from 'omai-engine/datasets/outlines'
 * glyphOutline(5, 'A', 256).length // => 256
 * ```
 */
export function glyphOutline(font: number, char: string, n: number): Point2[] {
  const strokes = glyphContours(font, char).map((points) => ({ points, closed: true }))
  return normaliseOutline(resampleClosed(stitchStrokes(strokes), n), false)
}

/** The cap height of the outlines, in font units. */
export const FONT_CAP_HEIGHT: number = CAP_HEIGHT
