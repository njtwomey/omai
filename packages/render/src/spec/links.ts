/**
 * What a figure spec needs to take part in linked figures: the panel and data position under a pixel (for a pointer
 * written to a `LinkStore`), the datum or scene node under it (by id), the tooltip there, and the spec with the shared
 * state drawn on it: the pointer marked on every panel that shows its scale, the zoomed range as the scale's domain,
 * the brush as a span, and the hovered and selected data ringed (points by id, scene nodes by id). `SpecChart` (in
 * `omai-render/react`) puts them together; all are pure, so a test or an export calls them without a browser.
 */

import type { Scene, SceneNode } from 'omai-engine/scene'
import type { Range } from '../figure/aspect.ts'
import type { LinkState } from '../figure/linking.ts'
import { formatNumber } from '../theme/format.ts'
import { fraction, valueAt } from './_scales.ts'
import type { ResolvedColourBar, ResolvedFigure, ResolvedPanel } from './resolve.ts'
import { type FieldMark, type FigureSpec, type PointMark, ruleMark, type ScaleSpec, spanMark } from './spec.ts'

/** A pixel read as data: the panel under it, the data position and the names of the panel's scales. */
export interface PanelHit {
  readonly panel: string
  readonly x: number
  readonly y: number
  readonly xScale: string
  readonly yScale: string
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

// A mark's data point in pixels.
function pixel(p: ResolvedPanel, x: number, y: number): readonly [number, number] {
  return [p.rect.x + fraction(p.x, x) * p.rect.width, p.rect.y + (1 - fraction(p.y, y)) * p.rect.height]
}

// The id of the scene node under a point of the scene (in its units): the topmost node with an id that contains it,
// or whose group has the id.
function nodeAt(nodes: readonly SceneNode[], x: number, y: number, slack: number): string | undefined {
  for (let i = nodes.length - 1; i >= 0; i--) {
    const n = nodes[i] as SceneNode
    if (n.kind === 'group') {
      const [tx, ty] = n.translate ?? [0, 0]
      const s = n.scale ?? 1
      const r = ((n.rotate ?? 0) * Math.PI) / 180
      // The point in the group's own units: undo the translation, the rotation and the scale.
      const dx = (x - tx) / s
      const dy = (y - ty) / s
      const lx = dx * Math.cos(r) + dy * Math.sin(r)
      const ly = -dx * Math.sin(r) + dy * Math.cos(r)
      const inner = nodeAt(n.children, lx, ly, slack / s)
      if (inner !== undefined) return inner
      continue
    }
    if (n.id === undefined) continue
    if (contains(n, x, y, slack)) return n.id
  }
  return undefined
}

function contains(n: SceneNode, x: number, y: number, slack: number): boolean {
  switch (n.kind) {
    case 'rect':
    case 'image':
    case 'layer3d':
      return x >= n.x - slack && x <= n.x + n.width + slack && y >= n.y - slack && y <= n.y + n.height + slack
    case 'circle':
      return Math.hypot(x - n.cx, y - n.cy) <= n.r + slack
    case 'ellipse':
      return ((x - n.cx) / (n.rx + slack)) ** 2 + ((y - n.cy) / (n.ry + slack)) ** 2 <= 1
    case 'line':
      return segmentDistance(x, y, n.x1, n.y1, n.x2, n.y2) <= slack + (n.strokeWidth ?? 1)
    case 'path': {
      const pts = n.points
      if (n.closed === true && inPolygon(pts, x, y)) return true
      for (let k = 1; k < pts.length; k++) {
        const a = pts[k - 1] as readonly [number, number]
        const b = pts[k] as readonly [number, number]
        if (segmentDistance(x, y, a[0], a[1], b[0], b[1]) <= slack + (n.strokeWidth ?? 1)) return true
      }
      return false
    }
    case 'text':
    case 'tex': {
      const size = n.size ?? 12
      const w = (n.kind === 'text' ? n.text.length : n.tex.length) * size * 0.55
      const left = n.anchor === 'middle' ? n.x - w / 2 : n.anchor === 'end' ? n.x - w : n.x
      return x >= left - slack && x <= left + w + slack && y >= n.y - size - slack && y <= n.y + size / 2 + slack
    }
    default:
      return false
  }
}

function segmentDistance(x: number, y: number, x1: number, y1: number, x2: number, y2: number): number {
  const dx = x2 - x1
  const dy = y2 - y1
  const len = dx * dx + dy * dy
  const t = len === 0 ? 0 : Math.max(0, Math.min(1, ((x - x1) * dx + (y - y1) * dy) / len))
  return Math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
}

function inPolygon(pts: readonly (readonly [number, number])[], x: number, y: number): boolean {
  let inside = false
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i] as readonly [number, number]
    const [xj, yj] = pts[j] as readonly [number, number]
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi || 1e-12) + xi) inside = !inside
  }
  return inside
}

/** What is under a pixel of a linked figure: the panel and data position, and the datum or scene node there by id. */
export interface LinkHit {
  readonly panel?: PanelHit
  /** The id of the datum (a point, a bar, a rectangle) or scene node under the pixel. */
  readonly id?: string | number
  /** The scene cell under the pixel. */
  readonly scene?: string
}

/**
 * The panel, datum and scene node under a pixel of a resolved figure: what a linked figure writes to the store as the
 * pointer and the hovered id. A point counts within `radius` pixels, a bar or a rectangle when the pixel is inside it,
 * a scene node by its shape (with `radius` of slack, in pixels).
 *
 * @param figure - The resolved figure.
 * @param px - The pixel's x.
 * @param py - The pixel's y.
 * @param radius - How near a point must be, in pixels (default 8).
 * @returns What is there (empty off everything).
 * @index function The panel, datum id and scene node under a pixel of a figure spec.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, linkHit, pointMark, resolveFigure } from 'omai-render/spec'
 * const scales = { x: { kind: 'linear', domain: [0, 10] }, y: { kind: 'linear', domain: [0, 10] } } as const
 * const r = resolveFigure(figureSpec({ figure: figure(), scales, panels: [{ id: 'p', marks: [pointMark({ x: [5], y: [5], ids: ['a'] })] }] }))
 * const rect = r.panels[0].rect
 * linkHit(r, rect.x + rect.width / 2 + 3, rect.y + rect.height / 2).id // => 'a'
 * ```
 */
export function linkHit(figure: ResolvedFigure, px: number, py: number, radius = 8): LinkHit {
  for (const c of figure.scenes) {
    const { x, y, width, height } = c.box
    if (px < x || px > x + width || py < y || py > y + height) continue
    const id = nodeAt(c.scene.children, (px - x) / c.scale, (py - y) / c.scale, radius / c.scale)
    return { scene: c.id, ...(id === undefined ? {} : { id }) }
  }
  const panel = panelAt(figure, px, py)
  if (panel === undefined) return {}
  const p = figure.panels.find((q) => q.id === panel.panel) as ResolvedPanel
  let best: string | number | undefined
  let bestDistance = radius
  for (const m of p.marks) {
    if (m.kind === 'points' || m.kind === 'line') {
      if (m.ids === undefined) continue
      m.x.forEach((x, i) => {
        const [qx, qy] = pixel(p, x, m.y[i] ?? Number.NaN)
        const d = Math.hypot(qx - px, qy - py)
        if (d <= bestDistance && m.ids?.[i] !== undefined) {
          bestDistance = d
          best = m.ids[i]
        }
      })
    }
    if (m.kind === 'rects' && m.ids !== undefined && best === undefined) {
      for (let i = m.x0.length - 1; i >= 0; i--) {
        const xs = [m.x0[i] ?? Number.NaN, m.x1[i] ?? Number.NaN].sort((a, b) => a - b)
        const ys = [m.y0[i] ?? Number.NaN, m.y1[i] ?? Number.NaN].sort((a, b) => a - b)
        const inX = panel.x >= (xs[0] as number) && panel.x <= (xs[1] as number)
        const inY = panel.y >= (ys[0] as number) && panel.y <= (ys[1] as number)
        if (inX && inY && m.ids[i] !== undefined) {
          best = m.ids[i]
          break
        }
      }
    }
  }
  return { panel, ...(best === undefined ? {} : { id: best }) }
}

/** One row of a tooltip: what it is, its colour and its value. */
export interface TooltipRow {
  readonly label: string
  readonly colour: string
  readonly value: string
}

/** A tooltip: a heading (the x under the pointer, or the scene node) and a row per mark there. */
export interface Tooltip {
  readonly title: string
  readonly rows: readonly TooltipRow[]
}

const fmt = (v: number): string => (Number.isFinite(v) ? formatNumber(v, { digits: 4 }) : '–')

// The index of the value nearest `v` in `xs` (any order), or -1 when none is finite.
function nearest(xs: readonly number[], v: number): number {
  let best = -1
  let gap = Number.POSITIVE_INFINITY
  xs.forEach((x, i) => {
    const d = Math.abs(x - v)
    if (d < gap) {
      gap = d
      best = i
    }
  })
  return best
}

/**
 * The tooltip at a pixel of a resolved figure: for every mark of the panel under it, its value at the pointer: a line,
 * a band or an error bar at the nearest x, a point within 10 pixels, a bar or rectangle the pointer is in, with the
 * mark's own tooltip text for the datum when it has some (`tooltip` of the mark); over a scene, the node's title or id.
 * The same content for any backend, and testable without one.
 *
 * @param figure - The resolved figure.
 * @param px - The pixel's x.
 * @param py - The pixel's y.
 * @returns The tooltip, or `undefined` when there is nothing to say.
 * @index function The tooltip of a figure spec at a pixel: a row per mark there.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark, resolveFigure, tooltipAt } from 'omai-render/spec'
 * const scales = { x: { kind: 'linear', domain: [0, 2] }, y: { kind: 'linear', domain: [0, 10] } } as const
 * const r = resolveFigure(figureSpec({ figure: figure(), scales, panels: [{ id: 'p', marks: [lineMark({ y: [1, 5, 9], key: 'loss' })] }] }))
 * const rect = r.panels[0].rect
 * tooltipAt(r, rect.x + rect.width / 2, rect.y + 10)?.rows[0] // => { label: 'loss', colour: '#1f77b4', value: '5' }
 * ```
 */
export function tooltipAt(figure: ResolvedFigure, px: number, py: number): Tooltip | undefined {
  const hit = linkHit(figure, px, py, 10)
  if (hit.scene !== undefined) {
    if (hit.id === undefined) return undefined
    const c = figure.scenes.find((s) => s.id === hit.scene)
    const node = c === undefined ? undefined : findNode(c.scene.children, String(hit.id))
    return { title: node?.title ?? String(hit.id), rows: [] }
  }
  const panel = hit.panel
  if (panel === undefined) return undefined
  const p = figure.panels.find((q) => q.id === panel.panel) as ResolvedPanel
  const rows: TooltipRow[] = []
  let title = fmt(panel.x)
  for (const m of p.marks) {
    const label = 'key' in m && m.key !== undefined ? m.key : m.kind
    const own = (i: number): string | undefined => ('tooltip' in m ? m.tooltip?.[i] : undefined)
    switch (m.kind) {
      case 'line': {
        const i = nearest(m.x, panel.x)
        if (i < 0) break
        title = p.x.kind === 'band' ? (p.x.categories?.[Math.round(m.x[i] ?? 0)] ?? title) : fmt(m.x[i] ?? Number.NaN)
        rows.push({ label, colour: m.colour, value: own(i) ?? fmt(m.y[i] ?? Number.NaN) })
        break
      }
      case 'band': {
        const i = nearest(m.x, panel.x)
        if (i < 0) break
        rows.push({
          label,
          colour: m.colour,
          value: `${fmt(m.lower[i] ?? Number.NaN)} to ${fmt(m.upper[i] ?? Number.NaN)}`,
        })
        break
      }
      case 'points': {
        let best = -1
        let gap = 10
        m.x.forEach((x, i) => {
          const [qx, qy] = pixel(p, x, m.y[i] ?? Number.NaN)
          const d = Math.hypot(qx - px, qy - py)
          if (d <= gap) {
            gap = d
            best = i
          }
        })
        if (best < 0) break
        rows.push({
          label,
          colour: m.colours?.[best] ?? m.colour,
          value: own(best) ?? `(${fmt(m.x[best] ?? Number.NaN)}, ${fmt(m.y[best] ?? Number.NaN)})`,
        })
        break
      }
      case 'rects':
        for (let i = m.x0.length - 1; i >= 0; i--) {
          const [x0, x1] = [m.x0[i] ?? Number.NaN, m.x1[i] ?? Number.NaN].sort((a, b) => a - b) as [number, number]
          const [y0, y1] = [m.y0[i] ?? Number.NaN, m.y1[i] ?? Number.NaN].sort((a, b) => a - b) as [number, number]
          if (panel.x < x0 || panel.x > x1 || panel.y < y0 || panel.y > y1) continue
          const value =
            Math.abs(m.y1[i] ?? 0) >= Math.abs(m.y0[i] ?? 0) ? (m.y1[i] ?? Number.NaN) : (m.y0[i] ?? Number.NaN)
          rows.push({ label, colour: m.colours?.[i] ?? m.colour, value: own(i) ?? fmt(value) })
          break
        }
        break
      case 'errorbars': {
        const along = m.horizontal ? panel.y : panel.x
        const i = nearest(m.at, along)
        if (i < 0) break
        const [qx, qy] = m.horizontal
          ? pixel(p, m.lower[i] ?? 0, m.at[i] ?? 0)
          : pixel(p, m.at[i] ?? 0, m.lower[i] ?? 0)
        if (Math.abs(m.horizontal ? qy - py : qx - px) > 10) break
        rows.push({
          label,
          colour: m.colour,
          value: own(i) ?? `${fmt(m.lower[i] ?? Number.NaN)} to ${fmt(m.upper[i] ?? Number.NaN)}`,
        })
        break
      }
      default:
        break
    }
  }
  return rows.length === 0 ? undefined : { title, rows }
}

function findNode(nodes: readonly SceneNode[], id: string): SceneNode | undefined {
  for (const n of nodes) {
    if (n.id === id) return n
    if (n.kind === 'group') {
      const inner = findNode(n.children, id)
      if (inner !== undefined) return inner
    }
  }
  return undefined
}

/**
 * A scene with the nodes of the given ids emphasised: shapes stroked in the accent colour and thicker, text in the
 * accent colour. What a linked hover or selection draws on a scene.
 *
 * @param scene - The scene.
 * @param ids - The ids to emphasise.
 * @returns The scene (the same object when no id is there).
 * @index function Emphasise the nodes of a scene by id, for linked hover and selection.
 * @example
 * ```ts
 * import { circle, scene } from 'omai-engine/scene'
 * import { highlightScene } from 'omai-render/spec'
 * highlightScene(scene(10, 10, [circle(5, 5, 2, { id: 'a' })]), ['a']).children[0]
 * // => { kind: 'circle', cx: 5, cy: 5, r: 2, id: 'a', stroke: 'accent', strokeWidth: 2.5 }
 * ```
 */
export function highlightScene(scene: Scene, ids: readonly (string | number)[]): Scene {
  if (ids.length === 0) return scene
  const want = new Set(ids.map(String))
  let changed = false
  const mark = (n: SceneNode): SceneNode => {
    if (n.kind === 'group') {
      const children = n.children.map(mark)
      return children.some((c, i) => c !== n.children[i]) ? { ...n, children } : n
    }
    if (n.id === undefined || !want.has(n.id)) return n
    changed = true
    if (n.kind === 'text' || n.kind === 'tex') return { ...n, fill: 'accent' }
    if (n.kind === 'image' || n.kind === 'layer3d') return n
    return { ...n, stroke: 'accent', strokeWidth: Math.max(2.5, (n.strokeWidth ?? 1) + 1.5) }
  }
  const children = scene.children.map(mark)
  return changed ? { ...scene, children } : scene
}

// The domain a zoom gives a scale, when the scale can take one.
function zoomed(s: ScaleSpec, range: readonly [number, number]): ScaleSpec {
  return s.kind === 'linear' || s.kind === 'log' || s.kind === 'time' ? { ...s, domain: [range[0], range[1]] } : s
}

// A field with a colour-bar selection, kept per field and range: the same object while the range holds, so a field
// is painted again only when its selection changes, not at every hover.
const CHOSEN = new WeakMap<FieldMark, { readonly range: Range; readonly mark: FieldMark }>()
function chosen(m: FieldMark, pick: NonNullable<LinkState['colourRange']>): FieldMark {
  if ((m.colourScale ?? 'colour') !== pick.scale) return m
  const known = CHOSEN.get(m)
  if (known !== undefined && known.range[0] === pick.range[0] && known.range[1] === pick.range[1]) return known.mark
  const mark = { ...m, selected: pick.range }
  CHOSEN.set(m, { range: pick.range, mark })
  return mark
}

/**
 * A spec with the shared state of linked figures drawn on it: a dotted rule at the pointer's x on every panel whose x
 * scale is the one the pointer is on (hover in one figure shows in every figure on the same scale); the zoomed range
 * as the domain of its scale; the brush as a shaded span on the panels of its scales; the hovered datum ringed and the
 * selected ones ringed in the accent colour (points of marks with `ids`); and the hovered and selected scene nodes
 * emphasised (`highlightScene`).
 *
 * @param spec - The figure spec.
 * @param state - The link state.
 * @returns The spec, with the linked state added (the same spec when there is none).
 * @index function Draw the linked pointer, zoom, brush, hover and selection on a figure spec.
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
  const hover = state.hover
  const selection = state.selection
  const brush = state.brush
  const zoom = state.zoom
  const marked = new Set<string | number>([...selection, ...(hover === undefined ? [] : [hover])])
  const range = state.colourRange
  if (at === undefined && marked.size === 0 && brush === undefined && zoom === undefined && range === undefined)
    return spec
  const zoomName = state.zoomScale ?? 'x'
  const scales =
    zoom === undefined || spec.scales[zoomName] === undefined
      ? spec.scales
      : { ...spec.scales, [zoomName]: zoomed(spec.scales[zoomName] as ScaleSpec, zoom) }
  // Rings round the marked points of marks with ids: the hovered one in the ink, the selected ones in the accent.
  const rings = (m: FigureSpec['panels'][number]['marks'][number]): PointMark[] => {
    if ((m.kind !== 'points' && m.kind !== 'line') || m.ids === undefined || marked.size === 0) return []
    const ids = m.ids
    const keep = ids.flatMap((id, i) => (marked.has(id) ? [i] : []))
    if (keep.length === 0 || m.x === undefined) return []
    const xs = m.x as readonly (number | string)[]
    const ys = m.y as readonly (number | string)[]
    const pick = (v: readonly (number | string)[]): number[] | string[] => keep.map((k) => v[k]) as number[] | string[]
    return [
      {
        kind: 'points',
        x: pick(xs),
        y: pick(ys),
        size: (m.kind === 'points' ? (m.size ?? 7) : 5) + 8,
        colour: keep.every((k) => selection.includes(ids[k] as string | number)) ? 'accent' : 'fg',
        opacity: 0.45,
        outline: false,
        ...(m.secondary === true ? { secondary: true } : {}),
      },
    ]
  }
  const bx = brush?.xScale ?? 'x'
  const by = brush?.yScale ?? 'y'
  return {
    ...spec,
    scales,
    panels: spec.panels.map((p) => {
      const extra = [
        ...p.marks.flatMap(rings),
        ...(brush !== undefined && ((p.x ?? 'x') === bx || (p.y ?? 'y') === by)
          ? [
              spanMark({
                ...((p.x ?? 'x') === bx && brush.x !== undefined ? { x: brush.x } : {}),
                ...((p.y ?? 'y') === by && brush.y !== undefined ? { y: brush.y } : {}),
                colour: 'accent',
                opacity: 0.12,
              }),
            ]
          : []),
        ...(at !== undefined && (p.x ?? 'x') === scale
          ? [ruleMark({ x: at, dash: 'dotted', colour: 'fgSecondary' })]
          : []),
      ]
      // The fields of a colour scale with a selection on its bar dim the values outside it.
      const own = range === undefined ? p.marks : p.marks.map((m) => (m.kind === 'field' ? chosen(m, range) : m))
      return extra.length === 0 && own === p.marks ? p : { ...p, marks: [...own, ...extra] }
    }),
    ...(spec.scenes === undefined || marked.size === 0
      ? {}
      : { scenes: spec.scenes.map((c) => ({ ...c, scene: highlightScene(c.scene, [...marked]) })) }),
  }
}

/** What a linked figure's pointer does (see {@link linkHandlers}). */
export interface LinkHandlerOptions {
  /** The x scale whose values are steps of the run: a click on a panel on it seeks there (default none). */
  readonly seekScale?: string
  /** The steps a seek may reach (default any). */
  readonly steps?: { readonly start: number; readonly end: () => number }
  /**
   * The step a click at a value of the seek scale goes to (default the value rounded; `undefined` seeks nowhere): the
   * step of the nearest trial of a sweep whose x is a knob, say.
   */
  readonly seekStep?: (value: number) => number | undefined
  /** A drag on a panel brushes a region (default false). */
  readonly brush?: boolean
  /** The wheel zooms the x scale of the panel under it, about the pointer; a double click resets it (default false). */
  readonly zoom?: boolean
  /**
   * A drag along a colour bar selects a range of its values (`colourRange`, which dims the fields of its scale); a
   * click on the bar clears it (default true).
   */
  readonly colourRange?: boolean
  /** Called with the tooltip at the pointer (`undefined` off the marks) and the pixel. */
  readonly onTooltip?: (tooltip: Tooltip | undefined, px: number, py: number) => void
}

/** The pointer events of a linked figure, in pixels from its top left corner. */
export interface LinkHandlers {
  move(px: number, py: number): void
  leave(): void
  down(px: number, py: number): void
  up(px: number, py: number): void
  click(px: number, py: number): void
  wheel(px: number, py: number, delta: number): void
  reset(): void
}

/**
 * The pointer of a figure spec on a link store: moving writes the data position (`pointer`, with its scale) and the
 * datum or scene node under it (`hover`, by id); leaving clears both; a click seeks the run on `seekScale`, or toggles
 * the datum under it in the selection; a drag brushes a region (`brush`); a drag along a colour bar selects a range
 * of its values and a click on the bar clears it (`colourRange`); the wheel zooms the panel's x scale (`zoom`), and a
 * double click resets it. What every figure on the store reads back is drawn by {@link withLinks}, so
 * a chart, a scene cell and any other figure on the store hover, select, brush and zoom together. No browser needed:
 * the React figure (`SpecChart`) feeds it pointer events.
 *
 * @param link - The store.
 * @param figure - The figure as drawn now (read at each event).
 * @param options - Seeking, brushing, zooming and the tooltip.
 * @returns The handlers.
 * @index function The pointer of a figure spec on a link store: hover, select, seek, brush and zoom.
 * @example
 * ```ts
 * import { figure, linkStore } from 'omai-render/figure'
 * import { figureSpec, linkHandlers, pointMark, resolveFigure } from 'omai-render/spec'
 * const scales = { x: { kind: 'linear', domain: [0, 10] }, y: { kind: 'linear', domain: [0, 10] } } as const
 * const r = resolveFigure(figureSpec({ figure: figure(), scales, panels: [{ id: 'p', marks: [pointMark({ x: [5], y: [5], ids: ['a'] })] }] }))
 * const link = linkStore()
 * const rect = r.panels[0].rect
 * linkHandlers(link, () => r).move(rect.x + rect.width / 2, rect.y + rect.height / 2)
 * link.get().hover // => 'a'
 * ```
 */
export function linkHandlers(
  link: LinkStoreLike,
  figure: () => ResolvedFigure,
  options: LinkHandlerOptions = {},
): LinkHandlers {
  let drag: { readonly panel: PanelHit; moved: boolean } | undefined
  // A drag along a colour bar: the bar's scale and the value it started at.
  let barDrag: { readonly scale: string; readonly from: number; moved: boolean } | undefined
  const bars = options.colourRange ?? true
  const rangeTo = (scale: string, to: number): void => {
    const from = barDrag?.from ?? to
    link.set({ colourRange: { scale, range: [Math.min(from, to), Math.max(from, to)] } })
  }
  const clear = (s: LinkState): LinkState => {
    if (s.pointer === undefined && s.hover === undefined) return s
    const { pointer: _p, hover: _h, ...rest } = s
    return rest as LinkState
  }
  const brushTo = (end: PanelHit): void => {
    const start = drag?.panel
    if (start === undefined) return
    const lo = (a: number, b: number): [number, number] => [Math.min(a, b), Math.max(a, b)]
    link.set({ brush: { x: lo(start.x, end.x), y: lo(start.y, end.y), xScale: start.xScale, yScale: start.yScale } })
  }
  return {
    move: (px, py) => {
      const r = figure()
      if (barDrag !== undefined) {
        const bar = r.colourBars.find((b) => b.scale === barDrag?.scale)
        if (bar !== undefined) {
          barDrag.moved = true
          rangeTo(bar.scale, barValue(bar, py))
        }
        return
      }
      const hit = linkHit(r, px, py)
      options.onTooltip?.(tooltipAt(r, px, py), px, py)
      if (drag !== undefined && hit.panel !== undefined && hit.panel.panel === drag.panel.panel) {
        drag.moved = true
        brushTo(hit.panel)
      }
      if (hit.panel === undefined && hit.id === undefined) {
        link.set(clear)
        return
      }
      link.set((s) => {
        const { pointer: _p, hover: _h, ...rest } = s
        return {
          ...rest,
          ...(hit.panel === undefined ? {} : { pointer: { x: hit.panel.x, y: hit.panel.y, scale: hit.panel.xScale } }),
          ...(hit.id === undefined ? {} : { hover: hit.id }),
        } as LinkState
      })
    },
    leave: () => {
      drag = undefined
      barDrag = undefined
      options.onTooltip?.(undefined, 0, 0)
      link.set(clear)
    },
    down: (px, py) => {
      const bar = bars ? colourBarAt(figure(), px, py) : undefined
      if (bar !== undefined) {
        barDrag = { scale: bar.scale, from: barValue(bar, py), moved: false }
        return
      }
      if (options.brush !== true) return
      const hit = panelAt(figure(), px, py)
      drag = hit === undefined ? undefined : { panel: hit, moved: false }
    },
    up: (px, py) => {
      const b = barDrag
      barDrag = undefined
      // A click on a bar (no drag) clears its selection.
      if (b !== undefined && !b.moved)
        link.set((s) => {
          if (s.colourRange?.scale !== b.scale) return s
          const { colourRange: _r, ...rest } = s
          return rest as LinkState
        })
      if (b !== undefined) return
      const d = drag
      drag = undefined
      if (d === undefined || !d.moved) return
      const hit = panelAt(figure(), px, py)
      if (hit !== undefined && hit.panel === d.panel.panel) {
        drag = d
        brushTo(hit)
        drag = undefined
      }
    },
    click: (px, py) => {
      if (bars && colourBarAt(figure(), px, py) !== undefined) return
      const hit = linkHit(figure(), px, py)
      // A click (not a drag) clears a brush.
      if (options.brush === true && link.get().brush !== undefined) {
        link.set((s) => {
          const { brush: _, ...rest } = s
          return rest as LinkState
        })
      }
      const seek = options.seekScale
      if (seek !== undefined && hit.panel !== undefined && hit.panel.xScale === seek && hit.id === undefined) {
        const lo = options.steps?.start ?? Number.NEGATIVE_INFINITY
        const hi = options.steps?.end() ?? Number.POSITIVE_INFINITY
        const target = options.seekStep === undefined ? Math.round(hit.panel.x) : options.seekStep(hit.panel.x)
        if (target !== undefined && Number.isFinite(target)) link.set({ step: Math.min(Math.max(target, lo), hi) })
        return
      }
      const id = hit.id
      if (id !== undefined)
        link.set((s) => ({
          ...s,
          selection: s.selection.includes(id) ? s.selection.filter((v) => v !== id) : [...s.selection, id],
        }))
    },
    wheel: (px, py, delta) => {
      if (options.zoom !== true) return
      const r = figure()
      const hit = panelAt(r, px, py)
      if (hit === undefined) return
      const p = r.panels.find((q) => q.id === hit.panel)
      if (p === undefined || (p.x.kind !== 'linear' && p.x.kind !== 'time')) return
      // One notch of the wheel zooms by a fifth, about the pointer; the range stays inside nothing.
      const factor = delta > 0 ? 0.8 : 1.25
      const [a, b] = link.get().zoomScale === hit.xScale ? (link.get().zoom ?? p.x.domain) : p.x.domain
      link.set({ zoom: [hit.x - (hit.x - a) * factor, hit.x + (b - hit.x) * factor], zoomScale: hit.xScale })
    },
    reset: () => {
      if (options.zoom !== true) return
      link.set((s) => {
        if (s.zoom === undefined) return s
        const { zoom: _z, zoomScale: _s, ...rest } = s
        return rest as LinkState
      })
    },
  }
}

// The colour bar under a pixel, with a few pixels of slack round it.
function colourBarAt(figure: ResolvedFigure, px: number, py: number): ResolvedColourBar | undefined {
  return figure.colourBars.find(
    (b) =>
      px >= b.rect.x - 4 &&
      px <= b.rect.x + b.rect.width + 4 &&
      py >= b.rect.y - 4 &&
      py <= b.rect.y + b.rect.height + 4,
  )
}

// The value of a colour bar at a height (high values at the top), held to the bar's range.
function barValue(bar: ResolvedColourBar, py: number): number {
  const f = Math.min(1, Math.max(0, (bar.rect.y + bar.rect.height - py) / Math.max(1, bar.rect.height)))
  return bar.min + f * (bar.max - bar.min)
}

/** What {@link linkHandlers} needs of a store: read it and write it. */
export interface LinkStoreLike {
  get(): LinkState
  set(update: Partial<LinkState> | ((state: LinkState) => LinkState)): void
}
