/**
 * What a figure spec needs to take part in linked figures: the panel and data position under a pixel (for a pointer
 * written to a `LinkStore`), and the spec with the shared pointer marked on every panel that shows its scale. The
 * React figure (`SpecChart` in `omai-render/react`) puts the two together; both are pure, so a test or an export
 * can call them without a browser.
 */

import type { LinkState } from '../figure/linking.ts'
import type { ResolvedAxis, ResolvedFigure } from './resolve.ts'
import { type FigureSpec, ruleMark } from './spec.ts'

/** A pixel read as data: the panel under it, the data position and the names of the panel's scales. */
export interface PanelHit {
  readonly panel: string
  readonly x: number
  readonly y: number
  readonly xScale: string
  readonly yScale: string
}

// The data value at a fraction of the way along an axis.
function valueAt(axis: ResolvedAxis, f: number): number {
  const [a, b] = axis.domain
  return axis.kind === 'log' ? 10 ** (Math.log10(a) + f * (Math.log10(b) - Math.log10(a))) : a + f * (b - a)
}

/**
 * The panel under a pixel of a resolved figure and the data position there (the inverse of the backends' projection).
 *
 * @param figure - The resolved figure.
 * @param px - The pixel's x from the figure's left edge.
 * @param py - The pixel's y from its top edge.
 * @returns The panel, the data position and the scale names, or `undefined` off every panel.
 * @index function The panel and data position under a pixel of a resolved figure spec.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark, panelAt, resolveFigure } from 'omai-render/spec'
 * const scales = { x: { kind: 'linear', domain: [0, 10] }, y: { kind: 'linear', domain: [0, 1] } } as const
 * const r = resolveFigure(figureSpec({ figure: figure(), scales, panels: [{ id: 'p', marks: [lineMark({ y: [0, 1] })] }] }))
 * const rect = r.panels[0].rect
 * panelAt(r, rect.x + rect.width / 2, rect.y + rect.height)
 * // => { panel: 'p', x: 5, y: 0, xScale: 'x', yScale: 'y' }
 * ```
 */
export function panelAt(figure: ResolvedFigure, px: number, py: number): PanelHit | undefined {
  for (const p of figure.panels) {
    const { x, y, width, height } = p.rect
    if (px < x || px > x + width || py < y || py > y + height) continue
    return {
      panel: p.id,
      x: valueAt(p.x, (px - x) / width),
      y: valueAt(p.y, (y + height - py) / height),
      xScale: p.x.scale,
      yScale: p.y.scale,
    }
  }
  return undefined
}

/**
 * A spec with the shared state of linked figures drawn on it: a dotted rule at the pointer's x on every panel whose x
 * scale is the one the pointer is on (hover in one figure shows in every figure on the same scale).
 *
 * @param spec - The figure spec.
 * @param state - The link state.
 * @returns The spec, with the hover rules added (the same spec when nothing is hovered).
 * @index function Mark the linked pointer on the panels of a figure spec that share its scale.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark, withLinks } from 'omai-render/spec'
 * const spec = figureSpec({ figure: figure(), panels: [{ id: 'p', marks: [lineMark({ y: [0, 1] })] }] })
 * withLinks(spec, { selection: [], pointer: { x: 0.5, scale: 'x' } }).panels[0].marks[1]
 * // => { kind: 'rule', x: 0.5, dash: 'dotted', colour: 'fgSecondary' }
 * ```
 */
export function withLinks(spec: FigureSpec, state: LinkState): FigureSpec {
  const at = state.pointer?.x
  const scale = state.pointer?.scale
  if (at === undefined || scale === undefined) return spec
  return {
    ...spec,
    panels: spec.panels.map((p) =>
      (p.x ?? 'x') === scale
        ? { ...p, marks: [...p.marks, ruleMark({ x: at, dash: 'dotted', colour: 'fgSecondary' })] }
        : p,
    ),
  }
}
