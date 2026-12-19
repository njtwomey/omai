/**
 * A page of figures as one scene, headless: figures (specs or scenes) in a grid of columns under a title and over a
 * caption, on the page's background, and the page of several clocks as one clock (`pageClock`), so a whole page is
 * exported at a step, or played from step a to b, without a browser, a cursor or the DOM.
 */

import { scene as makeScene, type Scene, type SceneNode } from 'omai-engine/scene'
import { type ColourMode, defaultMode, tokens } from '../theme/tokens.ts'
import { asScene, type Drawable } from './animate.ts'
import { type ClockOfClocksOptions, clockOfClocks, type FigureClock, mapClock } from './clock.ts'

/**
 * The words of a caption wrapped to lines of at most `columns` characters.
 *
 * @param text - The caption.
 * @param columns - The most characters on a line.
 * @returns The lines; a word longer than a line stands alone on its own.
 * @example
 * ```ts
 * import { wrapText } from 'omai-render/spec'
 * wrapText('one two three four', 9) // => ['one two', 'three', 'four']
 * ```
 */
export function wrapText(text: string, columns: number): string[] {
  const lines: string[] = []
  let line = ''
  for (const word of text.split(/\s+/).filter((w) => w !== '')) {
    if (line !== '' && line.length + 1 + word.length > columns) {
      lines.push(line)
      line = word
    } else line = line === '' ? word : `${line} ${word}`
  }
  if (line !== '') lines.push(line)
  return lines
}

/** How a page is laid out: its title and caption, the columns of figures, the gap and the colour mode. */
export interface PageOptions {
  readonly title?: string
  readonly caption?: string
  /** Figures per row (default 2, or 1 for a single figure). */
  readonly columns?: number
  /** Pixels between figures and round the page (default 16). */
  readonly gap?: number
  /** The colour mode of the page's background and text (default the first spec's, else light). */
  readonly mode?: ColourMode
}

/**
 * Figures as one page: specs drawn by the scene backend and scenes as they are, in rows of `columns` (each row as
 * tall as its tallest figure, each column as wide as its widest), under the title and over the caption, on the page's
 * background. The same figures give the same scene.
 *
 * @param figures - The figures, in reading order.
 * @param options - Title, caption, columns, gap and colour mode.
 * @returns The page as a scene.
 * @index function Figures and scenes as one page scene, with a title and caption, headless.
 * @example
 * ```ts
 * import { scene } from 'omai-engine/scene'
 * import { pageScene } from 'omai-render/spec'
 * const page = pageScene([scene(100, 50, []), scene(80, 60, [])], { title: 'Two figures' })
 * [page.width, page.height] // => [228, 136]
 * ```
 */
export function pageScene(figures: readonly Drawable[], options: PageOptions = {}): Scene {
  const scenes = figures.map(asScene)
  const first = figures.find((f) => f.kind === 'figure-spec')
  const mode = options.mode ?? (first !== undefined && first.kind === 'figure-spec' ? first.figure.mode : defaultMode)
  const t = tokens(mode)
  const gap = options.gap ?? 16
  const columns = Math.max(1, Math.round(options.columns ?? (scenes.length > 1 ? 2 : 1)))
  const widths: number[] = []
  const heights: number[] = []
  scenes.forEach((s, i) => {
    const c = i % columns
    const r = Math.floor(i / columns)
    widths[c] = Math.max(widths[c] ?? 0, s.width)
    heights[r] = Math.max(heights[r] ?? 0, s.height)
  })
  const sum = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0)
  const width = gap + sum(widths) + gap * widths.length
  const head = options.title === undefined ? 0 : 44
  const body = sum(heights) + gap * Math.max(0, heights.length - 1)
  const lines = options.caption === undefined ? [] : wrapText(options.caption, Math.max(20, Math.floor(width / 7)))
  const foot = lines.length === 0 ? 0 : 14 + lines.length * 17
  const height = head + gap + body + gap + foot
  const nodes: SceneNode[] = [{ kind: 'rect', x: 0, y: 0, width, height, fill: t.bg as `#${string}` }]
  if (options.title !== undefined)
    nodes.push({
      kind: 'text',
      x: gap,
      y: 29,
      text: options.title,
      size: 18,
      weight: 'bold',
      fill: t.fg as `#${string}`,
    })
  scenes.forEach((s, i) => {
    const c = i % columns
    const r = Math.floor(i / columns)
    const x = gap + sum(widths.slice(0, c)) + gap * c
    const y = head + gap + sum(heights.slice(0, r)) + gap * r
    nodes.push({ kind: 'group', translate: [x, y], children: s.children })
  })
  lines.forEach((l, i) => {
    nodes.push({
      kind: 'text',
      x: gap,
      y: head + gap + body + gap + 8 + i * 17,
      text: l,
      size: 13,
      fill: t.muted as `#${string}`,
    })
  })
  return makeScene(width, height, nodes, options.title === undefined ? {} : { title: options.title })
}

/**
 * The figures of a page as one clock of page scenes: each clock at the page's step (on one axis, with rates when
 * their step counts differ, see `clockOfClocks`), laid out by {@link pageScene}. What a page export walks: the page at
 * step t is `pageClock(...).at(t)`, with no player, cursor or DOM involved.
 *
 * @param clocks - The figures' clocks, in reading order.
 * @param options - The page's layout, and the rate of each clock by its index.
 * @returns The clock of the page.
 * @index function Several figure clocks as one clock of page scenes, for headless page export.
 * @example
 * ```ts
 * import { scene } from 'omai-engine/scene'
 * import { framesClock, pageClock } from 'omai-render/spec'
 * const a = framesClock(3, (i) => scene(40 + i, 30, []))
 * const page = pageClock([a, a], { columns: 2, gap: 10 })
 * [page.end(), page.at(2).width] // => [2, 114]
 * ```
 */
export function pageClock(
  clocks: readonly FigureClock<Drawable>[],
  options: PageOptions & ClockOfClocksOptions<string> = {},
): FigureClock<Scene> {
  const named = Object.fromEntries(clocks.map((c, i) => [String(i), c]))
  const joint = clockOfClocks(named, options.rates === undefined ? {} : { rates: options.rates })
  return mapClock(joint, (figures) =>
    pageScene(
      clocks.map((_, i) => figures[String(i)] as Drawable),
      options,
    ),
  )
}
