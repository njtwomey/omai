/**
 * Text as pen strokes, for rasterisers that draw no text (the engine's software rasteriser, which makes GIF frames in
 * Node): every text and TeX node of a scene becomes paths in a single-stroke font. The digits are the engine's pen paths
 * (`digitPenPaths` of `omai-engine/datasets`); letters, signs and punctuation are drawn here on the same idea, a
 * polyline or two per glyph on a grid six units high (x-height 4, descenders 2 more). TeX is written as its source
 * without the markup. The browser draws text itself and needs none of this.
 */

import type { Vec2 } from 'omai-engine/base'
import { digitPenPaths } from 'omai-engine/datasets'
import type { GroupNode, Paint, PathNode, Scene, SceneNode, TextNode } from 'omai-engine/scene'

/** A glyph: its advance in grid units and its strokes, on a grid with the cap height 0 to 6 (y down, baseline at 6). */
interface Glyph {
  readonly advance: number
  readonly strokes: readonly (readonly Vec2[])[]
}

// The glyphs other than digits, as polylines: points "x,y" apart by spaces, polylines apart by ";". Width 4 unless
// given (narrow and wide glyphs) in the second field.
const DRAWN: Readonly<Record<string, string | readonly [string, number]>> = {
  A: '0,6 2,0 4,6;0.7,4 3.3,4',
  B: '0,6 0,0 3,0 4,0.8 4,2.2 3,3 0,3;3,3 4,3.8 4,5.2 3,6 0,6',
  C: '4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5',
  D: '0,0 0,6 2.5,6 4,4.5 4,1.5 2.5,0 0,0',
  E: '4,0 0,0 0,6 4,6;0,3 3,3',
  F: '4,0 0,0 0,6;0,3 3,3',
  G: '4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,3 2,3',
  H: '0,0 0,6;4,0 4,6;0,3 4,3',
  I: ['0,0 2,0;1,0 1,6;0,6 2,6', 2],
  J: '4,0 4,5 3,6 1,6 0,5',
  K: '0,0 0,6;4,0 0,4;1.3,3 4,6',
  L: '0,0 0,6 4,6',
  M: ['0,6 0,0 2.5,3.5 5,0 5,6', 5],
  N: '0,6 0,0 4,6 4,0',
  O: '1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0',
  P: '0,6 0,0 3,0 4,1 4,2 3,3 0,3',
  Q: '1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0;2.5,4.5 4,6.4',
  R: '0,6 0,0 3,0 4,1 4,2 3,3 0,3;2,3 4,6',
  S: '4,1 3,0 1,0 0,1 0,2 1,3 3,3 4,4 4,5 3,6 1,6 0,5',
  T: '0,0 4,0;2,0 2,6',
  U: '0,0 0,5 1,6 3,6 4,5 4,0',
  V: '0,0 2,6 4,0',
  W: ['0,0 1.2,6 2.5,2 3.8,6 5,0', 5],
  X: '0,0 4,6;4,0 0,6',
  Y: '0,0 2,3 4,0;2,3 2,6',
  Z: '0,0 4,0 0,6 4,6',
  a: '4,2 4,6;4,3 3,2 1,2 0,3 0,5 1,6 3,6 4,5',
  b: '0,0 0,6;0,3 1,2 3,2 4,3 4,5 3,6 1,6 0,5',
  c: '4,3 3,2 1,2 0,3 0,5 1,6 3,6 4,5',
  d: '4,0 4,6;4,3 3,2 1,2 0,3 0,5 1,6 3,6 4,5',
  e: '0,4 4,4 4,3 3,2 1,2 0,3 0,5 1,6 3,6 4,5.4',
  f: ['3,0.3 2.5,0 1.8,0 1,0.8 1,6;0,2 2.6,2', 3],
  g: '4,2 4,7 3,8 1,8 0,7.4;4,3 3,2 1,2 0,3 0,5 1,6 3,6 4,5',
  h: '0,0 0,6;0,3 1,2 3,2 4,3 4,6',
  i: ['0.5,2 0.5,6;0.5,0.5 0.5,0.9', 1],
  j: ['1.5,2 1.5,7 1,8 0,8;1.5,0.5 1.5,0.9', 2],
  k: '0,0 0,6;3.5,2 0,4.6;1.3,3.7 4,6',
  l: ['0.5,0 0.5,6', 1],
  m: ['0,6 0,2;0,3 1,2 2,2.5 2.5,3 2.5,6;2.5,3 3.5,2 4.5,2.4 5,3 5,6', 5],
  n: '0,2 0,6;0,3 1,2 3,2 4,3 4,6',
  o: '1,2 3,2 4,3 4,5 3,6 1,6 0,5 0,3 1,2',
  p: '0,2 0,8;0,3 1,2 3,2 4,3 4,5 3,6 1,6 0,5',
  q: '4,2 4,8;4,3 3,2 1,2 0,3 0,5 1,6 3,6 4,5',
  r: ['0,2 0,6;0,3.4 1.4,2 2.6,2 3,2.3', 3],
  s: '4,2.6 3,2 1,2 0,2.8 1,4 3,4 4,4.8 4,5.3 3,6 1,6 0,5.4',
  t: ['1,0.6 1,5.2 1.8,6 2.8,6;0,2 2.6,2', 3],
  u: '0,2 0,5 1,6 3,6 4,5;4,2 4,6',
  v: '0,2 2,6 4,2',
  w: ['0,2 1.2,6 2.5,3 3.8,6 5,2', 5],
  x: '0,2 4,6;4,2 0,6',
  y: '0,2 2,6;4,2 1.6,8 0.6,8',
  z: '0,2 4,2 0,6 4,6',
  '.': ['0.4,5.6 0.4,6', 1],
  ',': ['0.6,5.4 0.6,6 0.1,7', 1],
  ':': ['0.4,2.3 0.4,2.7;0.4,5.6 0.4,6', 1],
  ';': ['0.6,2.3 0.6,2.7;0.6,5.4 0.6,6 0.1,7', 1],
  '-': ['0,3.6 2.6,3.6', 2.6],
  '\u{2212}': '0,3.6 4,3.6',
  '\u{2013}': '0,3.6 4,3.6',
  '+': '2,1.6 2,5.6;0,3.6 4,3.6',
  '=': '0,2.6 4,2.6;0,4.6 4,4.6',
  '\u{d7}': '0.6,2 3.4,5;3.4,2 0.6,5',
  '/': ['3,0 0,6.6', 3],
  '\\': ['0,0 3,6.6', 3],
  '(': ['2,0 1,1 0.6,3 1,5 2,6', 2],
  ')': ['0,0 1,1 1.4,3 1,5 0,6', 2],
  '[': ['2,0 0.5,0 0.5,6.4 2,6.4', 2],
  ']': ['0,0 1.5,0 1.5,6.4 0,6.4', 2],
  '{': ['2,0 1,0.5 1,2.5 0.3,3 1,3.5 1,5.5 2,6', 2],
  '}': ['0,0 1,0.5 1,2.5 1.7,3 1,3.5 1,5.5 0,6', 2],
  '%': '4,0 0,6;0.6,0 1.1,0.6 0.6,1.2 0.1,0.6 0.6,0;3.4,4.8 3.9,5.4 3.4,6 2.9,5.4 3.4,4.8',
  '!': ['0.5,0 0.5,4.4;0.5,5.6 0.5,6', 1],
  '?': '0,1 1,0 3,0 4,1 4,2 2,3.2 2,4.4;2,5.6 2,6',
  "'": ['0.5,0 0.5,1.6', 1],
  '`': ['0,0 0.8,1.2', 1],
  '"': ['0.4,0 0.4,1.6;1.6,0 1.6,1.6', 2],
  _: '0,6.6 4,6.6',
  '<': '4,1 0,3.5 4,6',
  '>': '0,1 4,3.5 0,6',
  '|': ['0.5,0 0.5,7.5', 1],
  '#': '1,1 1,6;3,1 3,6;0,2.6 4,2.6;0,4.6 4,4.6',
  '*': '2,1 2,4;0.7,1.8 3.3,3.2;3.3,1.8 0.7,3.2',
  '^': '0.6,2 2,0 3.4,2',
  '~': '0,3.6 1,2.9 3,4.3 4,3.6',
  '&': '4,6 1,2 1,1 2,0 3,1 3,2 0,4 0,5 1,6 2.5,6 4,4',
  '@': ['3.5,4 3.5,2 2,2 1.5,3 1.5,4 3.5,4 4.5,3 4.5,1 3.5,0 1,0 0,1 0,5 1,6 4.5,6', 4.5],
  $: '4,1 3,0 1,0 0,1 0,2 1,3 3,3 4,4 4,5 3,6 1,6 0,5;2,-0.6 2,6.6',
  '\u{b0}': ['1,0 2,0.6 1,1.2 0,0.6 1,0', 2],
  '\u{b1}': '2,1.2 2,4.2;0,2.7 4,2.7;0,5.6 4,5.6',
  '\u{b7}': ['0.5,3.4 0.5,3.8', 1],
  '\u{3b1}': '4,2 3.2,4.6 4,6;3.6,3.6 3,2 1,2 0,3 0,5 1,6 2.4,6 3.4,4.4',
  '\u{3b2}': '0,8 0,1 1,0 3,0 3.6,0.8 3.4,2 2,2.8 3.6,3.6 4,4.6 3,6 1,6 0,5',
  '\u{3c3}': '4.5,2 1,2 0,3 0,5 1,6 3,6 4,5 4,3 3,2',
  '\u{3bc}': '0,2 0,8;0,5 1,6 3,6 4,5;4,2 4,6',
  '\u{3b8}': '1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0;0,3 4,3',
  '\u{3bb}': '0,0 1,0 4,6;2,2.6 0,6',
  '\u{3c0}': '0,2 4.4,2;1,2 1,6;3.4,2 3.4,6',
}

function parse(source: string): (readonly Vec2[])[] {
  return source.split(';').map((line) =>
    line
      .trim()
      .split(/\s+/)
      .map((p): Vec2 => {
        const [x, y] = p.split(',').map(Number)
        return [x ?? 0, y ?? 0]
      }),
  )
}

// The digits: the engine's pen paths, from the unit square (y 0.1 to 0.9) onto the cap height, 3.6 units wide.
const DIGITS: Readonly<Record<string, Glyph>> = Object.fromEntries(
  digitPenPaths.map((path, d) => [
    String(d),
    { advance: 3.6, strokes: [path.map(([x, y]): Vec2 => [x * 3.6, ((y - 0.1) / 0.8) * 6])] },
  ]),
)

const GLYPHS: Readonly<Record<string, Glyph>> = {
  ...Object.fromEntries(
    Object.entries(DRAWN).map(([c, g]) => {
      const [source, advance] = typeof g === 'string' ? [g, 4] : g
      return [c, { advance, strokes: parse(source) }]
    }),
  ),
  ...DIGITS,
}

/** Grid units between glyphs, and the advance of a space or a glyph the font does not have. */
const GAP = 1.2
const SPACE = 3

// The cap height is this fraction of the font size.
const CAP = 0.7

const GREEK: Readonly<Record<string, string>> = {
  alpha: '\u{3b1}',
  beta: '\u{3b2}',
  sigma: '\u{3c3}',
  mu: '\u{3bc}',
  theta: '\u{3b8}',
  lambda: '\u{3bb}',
  pi: '\u{3c0}',
}
const SIGNS: Readonly<Record<string, string>> = { times: '\u{d7}', cdot: '\u{b7}', pm: '\u{b1}' }

// TeX source without its markup: \frac{a}{b} as a/b, a few Greek letters and signs as themselves, other commands as
// their names, and braces, ^, _ and $ dropped.
function plainTex(tex: string): string {
  return tex
    .replace(/\\frac\{([^}]*)\}\{([^}]*)\}/g, '$1/$2')
    .replace(/\\(mathrm|text|mathbf|operatorname|mathcal|boldsymbol)\{([^}]*)\}/g, '$2')
    .replace(/\\([a-zA-Z]+)/g, (_, n: string) => GREEK[n] ?? SIGNS[n] ?? n)
    .replace(/[{}^_$]/g, '')
}

/**
 * The width of text in the stroke font, in pixels at a font size.
 *
 * @param text - The text.
 * @param size - The font size in pixels.
 * @returns The width.
 * @example
 * ```ts
 * import { strokeTextWidth } from 'omai-render/animation'
 * [strokeTextWidth('', 12), strokeTextWidth('L', 12)] // => [0, 5.6]
 * ```
 */
export function strokeTextWidth(text: string, size: number): number {
  const unit = (size * CAP) / 6
  let units = 0
  for (const c of text) units += (GLYPHS[c]?.advance ?? SPACE) + GAP
  return round(Math.max(0, units - GAP) * unit)
}

/** Where and how a line of text is written as strokes. */
export interface StrokeTextOptions {
  /** The font size in pixels (default 12). */
  readonly size?: number
  readonly anchor?: 'start' | 'middle' | 'end'
  readonly baseline?: 'top' | 'middle' | 'bottom' | 'alphabetic'
  /** The ink (default `fg`). */
  readonly fill?: Paint
  readonly weight?: 'normal' | 'bold'
}

/**
 * A line of text as stroked paths in the single-stroke font, placed as an SVG text node would place it (by anchor and
 * baseline) at `(x, y)`.
 *
 * @param text - The text.
 * @param x - The anchor's x.
 * @param y - The baseline's y (or the top, middle or bottom, by `baseline`).
 * @param options - Size, anchor, baseline, ink and weight.
 * @returns The paths, one per stroke (none for blank text).
 * @index function Text as pen-stroke paths, for rasterisers that draw no text.
 * @example
 * ```ts
 * import { strokeText } from 'omai-render/animation'
 * strokeText('L', 0, 12, { size: 12 })[0].points // => [[0, 3.6], [0, 12], [5.6, 12]]
 * ```
 */
export function strokeText(text: string, x: number, y: number, options: StrokeTextOptions = {}): PathNode[] {
  const size = options.size ?? 12
  const unit = (size * CAP) / 6
  const width = strokeTextWidth(text, size)
  const left = options.anchor === 'middle' ? x - width / 2 : options.anchor === 'end' ? x - width : x
  // The cap's top sits 6 units above the baseline.
  const baseline =
    options.baseline === 'top'
      ? y + 6 * unit
      : options.baseline === 'middle'
        ? y + 3 * unit
        : options.baseline === 'bottom'
          ? y - 2 * unit
          : y
  const top = baseline - 6 * unit
  const stroke = options.fill ?? 'fg'
  const strokeWidth = round(Math.max(0.8, size * (options.weight === 'bold' ? 0.11 : 0.075)))
  const out: PathNode[] = []
  let at = left
  for (const c of text) {
    const g = GLYPHS[c]
    if (g !== undefined)
      for (const s of g.strokes)
        out.push({
          kind: 'path',
          points: s.map(([gx, gy]): [number, number] => [round(at + gx * unit), round(top + gy * unit)]),
          stroke,
          strokeWidth,
        })
    at += ((g?.advance ?? SPACE) + GAP) * unit
  }
  return out
}

function round(v: number): number {
  return Math.round(v * 100) / 100
}

function strokeNode(node: SceneNode): SceneNode {
  if (node.kind === 'group') return { ...node, children: node.children.map(strokeNode) } satisfies GroupNode
  if (node.kind !== 'text' && node.kind !== 'tex') return node
  const t: TextNode =
    node.kind === 'text'
      ? node
      : {
          kind: 'text',
          x: node.x,
          y: node.y,
          text: plainTex(node.tex),
          ...(node.size === undefined ? {} : { size: node.size }),
          ...(node.fill === undefined ? {} : { fill: node.fill }),
          ...(node.anchor === undefined ? {} : { anchor: node.anchor }),
          baseline: 'middle',
        }
  // Inline maths in text is written without its markup.
  const text = t.text.includes('$') ? plainTex(t.text) : t.text
  return {
    kind: 'group',
    ...(node.id === undefined ? {} : { id: node.id }),
    children: strokeText(text, t.x, t.y, {
      ...(t.size === undefined ? {} : { size: t.size }),
      ...(t.anchor === undefined ? {} : { anchor: t.anchor }),
      ...(t.baseline === undefined ? {} : { baseline: t.baseline }),
      ...(t.fill === undefined ? {} : { fill: t.fill }),
      ...(t.weight === undefined ? {} : { weight: t.weight }),
    }),
  }
}

/**
 * A scene with every text and TeX node written as pen strokes (`strokeText`), so a rasteriser that draws no text
 * draws the labels. Everything else is left as it is.
 *
 * @param s - The scene.
 * @returns The scene with its text as paths.
 * @index function A scene with its text as pen strokes, for raster frames made in Node.
 * @example
 * ```ts
 * import { scene, text } from 'omai-engine/scene'
 * import { strokeScene } from 'omai-render/animation'
 * strokeScene(scene(40, 20, [text(2, 14, 'hi')])).children[0].kind // => 'group'
 * ```
 */
export function strokeScene(s: Scene): Scene {
  return { ...s, children: s.children.map(strokeNode) }
}
