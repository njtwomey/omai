/**
 * The top of a chart: where its legend goes relative to its title, and the room the two take above the plot. ECharts
 * places them without regard to each other, so their widths are estimated here from the text.
 */

import type { Figure } from '../figure/figure.ts'
import { plainText } from '../maths/inline.ts'

/** The width of a string in pixels at a type size, estimated from the widths of a sans-serif face. */
export function textWidth(text: string, size: number): number {
  let em = 0
  for (const c of plainText(text))
    em += /[ iIjl.,:;'`|!]/.test(c)
      ? 0.3
      : /[ftr()[\]{}\-/\\"]/.test(c)
        ? 0.38
        : /[mwMW@%]/.test(c)
          ? 0.87
          : /[A-Z]/.test(c)
            ? 0.68
            : 0.56
  return em * size
}

/** The width of a legend on one line: for each entry its swatch (12), a gap (5) and its name, 10 apart. */
export function legendWidth(names: readonly string[], size: number): number {
  return names.reduce((w, n) => w + 17 + textWidth(n, size) + 10, -10)
}

/**
 * The rows a legend wraps into across the figure, filled as ECharts fills them: an entry that does not fit goes on the
 * next. It wraps at the figure's width less the right inset and its own padding (5 each side).
 */
export function legendRows(fig: Pick<Figure, 'width' | 'padding' | 'fontSize'>, names: readonly string[]): number {
  const width = fig.width - fig.padding.right - 10
  let rows = 1
  let used = 0
  for (const name of names) {
    const entry = legendWidth([name], fig.fontSize)
    if (used > 0 && used + 10 + entry > width) {
      rows += 1
      used = entry
    } else used += used > 0 ? 10 + entry : entry
  }
  return rows
}

/** Where the legend goes and how much room the header needs. */
export interface Header {
  /** The legend's `top` when it has rows of its own under the title; absent when it shares the top line. */
  readonly legendTop?: number
  /** The top padding the title and legend need in pixels, 0 when the figure's own padding will do. */
  readonly top: number
}

/**
 * The legend shares the title's line when both fit across the figure, and otherwise goes on rows of its own below it.
 */
export function headerLayout(
  fig: Pick<Figure, 'width' | 'padding' | 'fontSize'>,
  title: string | undefined,
  names: readonly string[],
): Header {
  if (title === undefined || title === '' || names.length === 0) return { top: 0 }
  const size = fig.fontSize
  const lines = title.split('\n')
  const legend = legendWidth(names, size)
  // The title starts at 8 with a padding of 5, and is set bold two pixels larger.
  const titleEnd = 13 + 1.06 * Math.max(...lines.map((line) => textWidth(line, size + 2)))
  if (titleEnd + 12 + legend + 5 + fig.padding.right <= fig.width) return { top: 0 }
  const legendTop = size + 10 + (lines.length - 1) * (size + 4)
  return { legendTop, top: legendTop + legendRows(fig, names) * (size + 10) + 8 }
}
