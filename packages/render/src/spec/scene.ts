/**
 * The scene backend of the figure spec: a resolved figure drawn as an omai-engine `Scene` (pixels, paths, text and
 * images), with no drawing library. It is what exports and animations use headless: `sceneToSvg` writes it, the
 * engine's rasteriser turns it into pixels for GIF frames, and a scene can sit inside a larger scene. It draws what the
 * spec decided (ticks, colours, rectangles, legend, colour bars) as the ECharts backend does, clipping marks to their
 * panels and leaving out what is not finite.
 */

import type { Vec2 } from 'omai-engine/base'
import { polygonClip } from 'omai-engine/numerics/geometry'
import type { Paint, Scene, SceneNode } from 'omai-engine/scene'
import { textWidth } from '../charts/_header.ts'
import type { Rect } from '../figure/figure.ts'
import { formatNumber } from '../theme/format.ts'
import { interpolateColours } from '../theme/palettes.ts'
import { type ColourMode, resolvePaint, tokens } from '../theme/tokens.ts'
import { fraction } from './_scales.ts'
import { fitPolygons, pathPolygons } from './_symbol.ts'
import {
  barSelection,
  type LegendEntry,
  type ResolvedAxis,
  type ResolvedFigure,
  type ResolvedMark,
  type ResolvedPanel,
  resolveFigure,
} from './resolve.ts'
import type { FigureSpec, MarkShape } from './spec.ts'

// Where a value lands along each axis of a panel, in pixels (y grows downwards); the y of a secondary mark is read on
// the panel's secondary axis.
function projector(panel: ResolvedPanel): {
  readonly px: (v: number) => number
  readonly py: (v: number, secondary?: boolean) => number
} {
  const r = panel.rect
  return {
    px: (v) => r.x + fraction(panel.x, v) * r.width,
    py: (v, secondary) =>
      r.y + r.height - fraction(secondary === true && panel.y2 !== undefined ? panel.y2 : panel.y, v) * r.height,
  }
}

// A segment clipped to a rectangle (Liang-Barsky), or undefined when it lies outside.
function clipSegment(a: Vec2, b: Vec2, r: Rect): [Vec2, Vec2] | undefined {
  const dx = b[0] - a[0]
  const dy = b[1] - a[1]
  let t0 = 0
  let t1 = 1
  const edges: readonly (readonly [number, number])[] = [
    [-dx, a[0] - r.x],
    [dx, r.x + r.width - a[0]],
    [-dy, a[1] - r.y],
    [dy, r.y + r.height - a[1]],
  ]
  for (const [p, q] of edges) {
    if (p === 0) {
      if (q < 0) return undefined
      continue
    }
    const t = q / p
    if (p < 0) t0 = Math.max(t0, t)
    else t1 = Math.min(t1, t)
    if (t0 > t1) return undefined
  }
  return [
    [a[0] + t0 * dx, a[1] + t0 * dy],
    [a[0] + t1 * dx, a[1] + t1 * dy],
  ]
}

// A polyline cut where it leaves the rectangle and at non-finite points, as the runs that stay inside.
function clipPolyline(points: readonly Vec2[], r: Rect): Vec2[][] {
  const runs: Vec2[][] = []
  let run: Vec2[] = []
  const flush = (): void => {
    if (run.length > 1) runs.push(run)
    run = []
  }
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1] as Vec2
    const b = points[i] as Vec2
    if (![a[0], a[1], b[0], b[1]].every(Number.isFinite)) {
      flush()
      continue
    }
    const s = clipSegment(a, b, r)
    if (s === undefined) {
      flush()
      continue
    }
    const last = run[run.length - 1]
    if (last === undefined || Math.abs(last[0] - s[0][0]) > 1e-9 || Math.abs(last[1] - s[0][1]) > 1e-9) {
      flush()
      run.push(s[0])
    }
    run.push(s[1])
    // A segment that left the rectangle ends the run.
    if (s[1][0] !== b[0] || s[1][1] !== b[1]) flush()
  }
  flush()
  return runs
}

function dashOf(dash: 'solid' | 'dashed' | 'dotted', width: number): readonly number[] | undefined {
  return dash === 'dashed' ? [4 * width + 1, 3 * width + 1] : dash === 'dotted' ? [width, 2 * width + 1] : undefined
}

function inside(p: Vec2, r: Rect): boolean {
  return p[0] >= r.x - 1e-9 && p[0] <= r.x + r.width + 1e-9 && p[1] >= r.y - 1e-9 && p[1] <= r.y + r.height + 1e-9
}

// A marker of a shape and size (its box's side in pixels) centred on a point.
// The polygons of the path symbols drawn so far, by path: a symbol is read once however many points use it.
const SYMBOL_POLYGONS = new Map<string, Vec2[][]>()

// A marker of its own (an SVG path) fitted to a box of the size about the origin, keeping its aspect.
function symbolNode(symbol: string, size: number, style: Record<string, unknown>): SceneNode {
  let polygons = SYMBOL_POLYGONS.get(symbol)
  if (polygons === undefined) {
    polygons = pathPolygons(symbol)
    SYMBOL_POLYGONS.set(symbol, polygons)
  }
  const fitted = fitPolygons(polygons, size)
  const paths = fitted.map((points) => ({ kind: 'path', points, closed: true, ...style }) as SceneNode)
  return paths.length === 1 ? (paths[0] as SceneNode) : { kind: 'group', children: paths }
}

function marker(shape: MarkShape, cx: number, cy: number, size: number, style: Record<string, unknown>): SceneNode {
  const h = size / 2
  const poly = (pts: readonly Vec2[]): SceneNode =>
    ({ kind: 'path', points: pts.map((q) => [cx + q[0], cy + q[1]] as const), closed: true, ...style }) as SceneNode
  switch (shape) {
    case 'circle':
      return { kind: 'circle', cx, cy, r: h, ...style } as SceneNode
    case 'square':
      return { kind: 'rect', x: cx - h, y: cy - h, width: size, height: size, ...style } as SceneNode
    case 'triangle':
      return poly([
        [0, -h],
        [h, h],
        [-h, h],
      ])
    case 'diamond':
      return poly([
        [0, -h],
        [h, 0],
        [0, h],
        [-h, 0],
      ])
    case 'cross': {
      // The filled x of the ECharts symbol `SYMBOLS.cross`, fitted to the box.
      const s = size / 6
      const pts: readonly Vec2[] = [
        [-3, -2],
        [-2, -3],
        [0, -1],
        [2, -3],
        [3, -2],
        [1, 0],
        [3, 2],
        [2, 3],
        [0, 1],
        [-2, 3],
        [-3, 2],
        [-1, 0],
      ]
      return poly(pts.map((q) => [q[0] * s, q[1] * s] as const))
    }
  }
}

// The two edges of an arrow head at a tip, pointing along a direction, as a filled triangle.
function arrowHead(from: Vec2, tip: Vec2, length: number): Vec2[] {
  const dx = tip[0] - from[0]
  const dy = tip[1] - from[1]
  const d = Math.hypot(dx, dy) || 1
  const ux = dx / d
  const uy = dy / d
  const w = length * 0.45
  const bx = tip[0] - ux * length
  const by = tip[1] - uy * length
  return [tip, [bx - uy * w, by + ux * w], [bx + uy * w, by - ux * w]]
}

function markNodes(mark: ResolvedMark, panel: ResolvedPanel, bg: string): SceneNode[] {
  const { px, py } = projector(panel)
  const r = panel.rect
  const second = 'secondary' in mark && mark.secondary === true
  const to = (x: number, y: number): Vec2 => [px(x), py(y, second)]
  switch (mark.kind) {
    case 'line': {
      const pts = mark.x.map((x, i) => to(x, mark.y[i] ?? Number.NaN))
      const dash = dashOf(mark.dash, mark.width)
      return clipPolyline(pts, r).map((run) => ({
        kind: 'path',
        points: run,
        stroke: mark.colour as Paint,
        strokeWidth: mark.width,
        ...(mark.opacity === 1 ? {} : { opacity: mark.opacity }),
        ...(dash === undefined ? {} : { dash }),
      }))
    }
    case 'band': {
      // One polygon per run of finite values: the upper edge, then the lower edge back.
      const out: SceneNode[] = []
      let run: number[] = []
      const box: Vec2[] = [
        [r.x, r.y],
        [r.x + r.width, r.y],
        [r.x + r.width, r.y + r.height],
        [r.x, r.y + r.height],
      ]
      const flush = (): void => {
        if (run.length > 1) {
          const top = run.map((k) => to(mark.x[k] ?? 0, mark.upper[k] ?? 0))
          const bottom = run.map((k) => to(mark.x[k] ?? 0, mark.lower[k] ?? 0)).reverse()
          const clipped = polygonClip([...top, ...bottom], box)
          if (clipped.length > 2)
            out.push({
              kind: 'path',
              points: clipped,
              closed: true,
              fill: mark.colour as Paint,
              fillOpacity: mark.opacity,
            })
        }
        run = []
      }
      mark.x.forEach((x, k) => {
        const ends = [to(x, mark.lower[k] ?? Number.NaN), to(x, mark.upper[k] ?? Number.NaN)]
        if (ends.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]))) run.push(k)
        else flush()
      })
      flush()
      return out
    }
    case 'points': {
      const shown = mark.x.flatMap((x, i): { readonly p: Vec2; readonly i: number; readonly size: number }[] => {
        const p = to(x, mark.y[i] ?? Number.NaN)
        const size = mark.sizes?.[i] ?? mark.size
        if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !inside(p, r) || !(size > 0)) return []
        return [{ p, i, size }]
      })
      const markers = shown.map(({ p, i, size }): SceneNode => {
        const colour = (mark.colours?.[i] ?? mark.colour) as Paint
        // A hollow marker is its outline in the colour; a filled one is outlined in the background.
        const style = {
          ...(mark.hollow
            ? { fill: 'none' as Paint, stroke: colour, strokeWidth: 1.5 }
            : { fill: colour, ...(mark.outline ? { stroke: bg as Paint, strokeWidth: 1 } : {}) }),
          ...(mark.opacity === 1 ? {} : { opacity: mark.opacity }),
        }
        const angle = mark.rotations?.[i] ?? 0
        const shape = mark.shapes?.[i] ?? mark.shape
        if (mark.symbol === undefined && angle === 0) return marker(shape, p[0], p[1], size, style)
        const drawn =
          mark.symbol === undefined ? marker(shape, 0, 0, size, style) : symbolNode(mark.symbol, size, style)
        return { kind: 'group', translate: [p[0], p[1]], ...(angle === 0 ? {} : { rotate: angle }), children: [drawn] }
      })
      // Labels over every marker, each clear of its own marker's size.
      const style = mark.label
      const labels =
        mark.labels === undefined || style === undefined
          ? []
          : shown.flatMap(({ p, i, size }): SceneNode[] => {
              const text = mark.labels?.[i]
              if (text === undefined || text === '') return []
              const gap = style.position === 'inside' ? 0 : size / 2 + 4
              const [dx, dy] = style.offset
              const place = {
                right: { x: p[0] + gap, y: p[1], anchor: 'start', baseline: 'middle' },
                left: { x: p[0] - gap, y: p[1], anchor: 'end', baseline: 'middle' },
                top: { x: p[0], y: p[1] - gap, anchor: 'middle', baseline: 'bottom' },
                bottom: { x: p[0], y: p[1] + gap, anchor: 'middle', baseline: 'top' },
                inside: { x: p[0], y: p[1], anchor: 'middle', baseline: 'middle' },
              } as const
              const at = place[style.position]
              return [
                {
                  kind: 'text',
                  x: at.x + dx,
                  y: at.y + dy,
                  text,
                  size: style.size,
                  fill: style.colour as Paint,
                  anchor: at.anchor,
                  baseline: at.baseline,
                  ...(style.weight === 'bold' ? { weight: 'bold' as const } : {}),
                },
              ]
            })
      return [...markers, ...labels]
    }
    case 'image': {
      const [x0, y1] = to(mark.x[0], mark.y[0])
      const [x1, y0] = to(mark.x[1], mark.y[1])
      return [
        {
          kind: 'image',
          x: Math.min(x0, x1),
          y: Math.min(y0, y1),
          width: Math.abs(x1 - x0),
          height: Math.abs(y1 - y0),
          pixels: mark.pixels,
          smoothing: true,
        },
      ]
    }
    case 'paths':
      return mark.paths.flatMap((path) =>
        clipPolyline(
          path.map((p) => to(p[0], p[1])),
          r,
        ).map(
          (run): SceneNode => ({
            kind: 'path',
            points: run,
            stroke: mark.colour as Paint,
            strokeWidth: mark.width,
            opacity: mark.opacity,
          }),
        ),
      )
    case 'rule': {
      const dash = dashOf(mark.dash, mark.width)
      const style = { stroke: mark.colour as Paint, strokeWidth: mark.width, ...(dash === undefined ? {} : { dash }) }
      if (mark.x !== undefined) {
        const x = px(mark.x)
        if (!(x >= r.x - 1e-9 && x <= r.x + r.width + 1e-9)) return []
        return [{ kind: 'line', x1: x, y1: r.y, x2: x, y2: r.y + r.height, ...style }]
      }
      const y = py(mark.y ?? 0, second)
      if (!(y >= r.y - 1e-9 && y <= r.y + r.height + 1e-9)) return []
      return [{ kind: 'line', x1: r.x, y1: y, x2: r.x + r.width, y2: y, ...style }]
    }
    case 'rects':
      return mark.x0.flatMap((x0, i): SceneNode[] => {
        const a = to(x0, mark.y0[i] ?? Number.NaN)
        const b = to(mark.x1[i] ?? Number.NaN, mark.y1[i] ?? Number.NaN)
        if (![a[0], a[1], b[0], b[1]].every(Number.isFinite)) return []
        // The rectangle in pixels, less its gap, clipped to the panel.
        const left = Math.max(r.x, Math.min(a[0], b[0]))
        const right = Math.min(r.x + r.width, Math.max(a[0], b[0]) - mark.gap)
        const top = Math.max(r.y, Math.min(a[1], b[1]) + mark.gap)
        const bottom = Math.min(r.y + r.height, Math.max(a[1], b[1]))
        if (!(right > left && bottom > top)) return []
        const fill = (mark.colours?.[i] ?? mark.colour) as Paint
        const title = mark.tooltip?.[i]
        // A transparent rectangle is drawn only to carry its hover text (a heatmap's cells).
        if (fill === 'none' || (mark.opacity === 0 && title === undefined)) return []
        const box = { x: left, y: top, width: right - left, height: bottom - top }
        return [{ kind: 'rect', ...box, fill, fillOpacity: mark.opacity, ...(title === undefined ? {} : { title }) }]
      })
    case 'text':
      return mark.x.flatMap((x, i): SceneNode[] => {
        const p = to(x, mark.y[i] ?? Number.NaN)
        const s = mark.text[i]
        if (s === undefined || s === '' || !Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !inside(p, r)) return []
        return [
          {
            kind: 'text',
            x: p[0] + mark.offset[0],
            y: p[1] + mark.offset[1],
            text: s,
            size: mark.size,
            fill: (mark.colours?.[i] ?? mark.colour) as Paint,
            anchor: mark.anchor,
            baseline: mark.baseline,
            ...(mark.weight === 'bold' ? { weight: 'bold' as const } : {}),
          },
        ]
      })
    case 'errorbars':
      return mark.at.flatMap((at, i): SceneNode[] => {
        const lo = mark.lower[i] ?? Number.NaN
        const hi = mark.upper[i] ?? Number.NaN
        const a = mark.horizontal ? to(lo, at) : to(at, lo)
        const b = mark.horizontal ? to(hi, at) : to(at, hi)
        const s = clipSegment(a, b, r)
        if (s === undefined || ![a[0], a[1], b[0], b[1]].every(Number.isFinite)) return []
        const style = { stroke: mark.colour as Paint, strokeWidth: mark.width }
        const out: SceneNode[] = [{ kind: 'line', x1: s[0][0], y1: s[0][1], x2: s[1][0], y2: s[1][1], ...style }]
        if (mark.cap > 0)
          for (const e of [a, b])
            if (inside(e, r))
              out.push(
                mark.horizontal
                  ? { kind: 'line', x1: e[0], y1: e[1] - mark.cap, x2: e[0], y2: e[1] + mark.cap, ...style }
                  : { kind: 'line', x1: e[0] - mark.cap, y1: e[1], x2: e[0] + mark.cap, y2: e[1], ...style },
              )
        return out
      })
    case 'arrows':
      return mark.x0.flatMap((x0, i): SceneNode[] => {
        const a = to(x0, mark.y0[i] ?? Number.NaN)
        const b = to(mark.x1[i] ?? Number.NaN, mark.y1[i] ?? Number.NaN)
        const s = clipSegment(a, b, r)
        if (s === undefined || ![a[0], a[1], b[0], b[1]].every(Number.isFinite)) return []
        const colour = (mark.colours?.[i] ?? mark.colour) as Paint
        const out: SceneNode[] = [
          { kind: 'line', x1: s[0][0], y1: s[0][1], x2: s[1][0], y2: s[1][1], stroke: colour, strokeWidth: mark.width },
        ]
        if (inside(b, r)) out.push({ kind: 'path', points: arrowHead(a, b, mark.head), closed: true, fill: colour })
        return out
      })
    case 'span': {
      const x0 = mark.x === undefined ? r.x : Math.max(r.x, Math.min(px(mark.x[0]), px(mark.x[1])))
      const x1 = mark.x === undefined ? r.x + r.width : Math.min(r.x + r.width, Math.max(px(mark.x[0]), px(mark.x[1])))
      const y0 = mark.y === undefined ? r.y : Math.max(r.y, Math.min(py(mark.y[0]), py(mark.y[1])))
      const y1 =
        mark.y === undefined ? r.y + r.height : Math.min(r.y + r.height, Math.max(py(mark.y[0]), py(mark.y[1])))
      if (!(x1 > x0 && y1 > y0)) return []
      return [
        {
          kind: 'rect',
          x: x0,
          y: y0,
          width: x1 - x0,
          height: y1 - y0,
          fill: mark.colour as Paint,
          fillOpacity: mark.opacity,
        },
      ]
    }
  }
}

function panelNodes(panel: ResolvedPanel, fig: ResolvedFigure): SceneNode[] {
  const t = tokens(fig.mode)
  const r = panel.rect
  const { px, py } = projector(panel)
  const size = fig.fontSize - 1
  const nodes: SceneNode[] = []
  // Grid lines at the ticks, under the marks.
  if (panel.x.grid)
    for (const v of panel.x.ticks)
      nodes.push({ kind: 'line', x1: px(v), y1: r.y, x2: px(v), y2: r.y + r.height, stroke: t.grid as Paint })
  if (panel.y.grid)
    for (const v of panel.y.ticks)
      nodes.push({ kind: 'line', x1: r.x, y1: py(v), x2: r.x + r.width, y2: py(v), stroke: t.grid as Paint })
  for (const m of panel.marks) nodes.push(...markNodes(m, panel, t.bg))
  // Axis lines, tick labels and axis names where the panel shows them.
  const text = (
    x: number,
    y: number,
    s: string,
    anchor: 'start' | 'middle' | 'end',
    baseline: 'top' | 'middle' | 'bottom',
  ): SceneNode => ({ kind: 'text', x, y, text: s, size, fill: t.muted as Paint, anchor, baseline })
  // A tick label in the axis' font, turned about its anchor when the axis asks.
  const tick = (
    a: ResolvedAxis,
    x: number,
    y: number,
    s: string,
    anchor: 'start' | 'middle' | 'end',
    baseline: 'top' | 'middle' | 'bottom',
  ): SceneNode => {
    const f = a.tickFont
    const font = (n: SceneNode): SceneNode =>
      n.kind !== 'text' || f === undefined
        ? n
        : {
            ...n,
            ...(f.size === undefined ? {} : { size: f.size }),
            ...(f.weight === 'bold' || (typeof f.weight === 'number' && f.weight >= 600) ? { weight: 'bold' } : {}),
          }
    return a.rotate === undefined || a.rotate === 0
      ? font(text(x, y, s, anchor, baseline))
      : {
          kind: 'group',
          translate: [x, y],
          rotate: -a.rotate,
          children: [font(text(0, 0, s, a.rotate > 0 ? 'end' : 'start', 'middle'))],
        }
  }
  // The labels a band scale shows (one in `every`), the rest blank.
  const shown = (a: ResolvedAxis, i: number, s: string): string => (a.every === undefined || i % a.every === 0 ? s : '')
  const name = (x: number, y: number, s: string, rotate?: number): SceneNode => {
    const node: SceneNode = {
      kind: 'text',
      x: 0,
      y: 0,
      text: s,
      size: fig.fontSize,
      fill: t.fgSecondary as Paint,
      anchor: 'middle',
      baseline: 'middle',
    }
    return rotate === undefined ? { ...node, x, y } : { kind: 'group', translate: [x, y], rotate, children: [node] }
  }
  if (panel.x.showLabels) {
    nodes.push({
      kind: 'line',
      x1: r.x,
      y1: r.y + r.height,
      x2: r.x + r.width,
      y2: r.y + r.height,
      stroke: t.axis as Paint,
    })
    for (const [i, v] of panel.x.ticks.entries())
      nodes.push(
        tick(panel.x, px(v), r.y + r.height + 8, shown(panel.x, i, panel.x.tickLabels[i] ?? ''), 'middle', 'top'),
      )
    if (panel.x.label !== undefined)
      nodes.push(name(r.x + r.width / 2, r.y + r.height + Math.round(fig.fontSize * 2.5), panel.x.label))
  }
  if (panel.y.showLabels) {
    nodes.push({ kind: 'line', x1: r.x, y1: r.y, x2: r.x, y2: r.y + r.height, stroke: t.axis as Paint })
    for (const [i, v] of panel.y.ticks.entries())
      nodes.push(tick(panel.y, r.x - 8, py(v), shown(panel.y, i, panel.y.tickLabels[i] ?? ''), 'end', 'middle'))
    if (panel.y.label !== undefined)
      nodes.push(name(r.x - Math.round(fig.fontSize * 3.75), r.y + r.height / 2, panel.y.label, -90))
  }
  const y2 = panel.y2
  if (y2 !== undefined) {
    const right = r.x + r.width
    nodes.push({ kind: 'line', x1: right, y1: r.y, x2: right, y2: r.y + r.height, stroke: t.axis as Paint })
    for (const [i, v] of y2.ticks.entries())
      nodes.push(text(right + 8, py(v, true), y2.tickLabels[i] ?? '', 'start', 'middle'))
    if (y2.label !== undefined)
      nodes.push(name(right + Math.round(fig.fontSize * 3.75), r.y + r.height / 2, y2.label, 90))
  }
  if (panel.title !== undefined)
    nodes.push({
      kind: 'text',
      x: r.x,
      y: r.y - 8,
      text: panel.title,
      size: fig.fontSize + 1,
      fill: t.fg as Paint,
      weight: 'bold',
      baseline: 'bottom',
    })
  return nodes
}

function colourBarNodes(fig: ResolvedFigure): SceneNode[] {
  const t = tokens(fig.mode)
  const size = fig.fontSize - 1
  const nodes: SceneNode[] = []
  for (const bar of fig.colourBars) {
    // The ramp as a stack of thin bands, low values at the bottom, with its end values and label.
    const n = 32
    const h = bar.rect.height / n
    for (let k = 0; k < n; k++)
      nodes.push({
        kind: 'rect',
        x: bar.rect.x,
        y: bar.rect.y + bar.rect.height - (k + 1) * h,
        width: bar.rect.width,
        height: h + 0.5,
        fill: interpolateColours(bar.colours, (k + 0.5) / n) as Paint,
      })
    // A selection on the bar: the parts outside it veiled in the background, a handle at each end.
    const chosen = barSelection(bar)
    if (chosen !== undefined) {
      const { x, y, width, height } = bar.rect
      const veil = { fill: t.bg as Paint, fillOpacity: 0.75 }
      nodes.push(
        { kind: 'rect', x, y, width, height: chosen.top - y, ...veil },
        { kind: 'rect', x, y: chosen.bottom, width, height: y + height - chosen.bottom, ...veil },
        ...[chosen.top, chosen.bottom].map(
          (at): SceneNode => ({ kind: 'rect', x: x - 3, y: at - 1, width: width + 6, height: 2, fill: t.fg as Paint }),
        ),
      )
    }
    const at = bar.rect.x + bar.rect.width + 6
    const text = (y: number, s: string, baseline: 'top' | 'bottom', x = at): SceneNode => ({
      kind: 'text',
      x,
      y,
      text: s,
      size,
      fill: t.muted as Paint,
      anchor: 'start',
      baseline,
    })
    nodes.push(text(bar.rect.y, formatNumber(bar.max, { digits: 3 }), 'top'))
    nodes.push(text(bar.rect.y + bar.rect.height, formatNumber(bar.min, { digits: 3 }), 'bottom'))
    if (bar.label !== undefined) nodes.push(text(bar.rect.y - 6, bar.label, 'bottom', bar.rect.x))
  }
  return nodes
}

// A legend entry's icon in a 14 by 10 box whose left middle is (x, y).
function icon(e: LegendEntry, x: number, y: number): SceneNode {
  const colour = e.colour as Paint
  switch (e.icon) {
    case 'points':
      return marker(e.shape ?? 'circle', x + 7, y, 9, { fill: colour })
    case 'band':
      return { kind: 'rect', x, y: y - 5, width: 14, height: 10, fill: colour, fillOpacity: 0.4, radius: 1 }
    case 'rect':
      return { kind: 'rect', x, y: y - 5, width: 14, height: 10, fill: colour, fillOpacity: 0.85, radius: 1 }
    case 'line':
      return e.dash === undefined
        ? { kind: 'rect', x, y: y - 2, width: 14, height: 4, fill: colour, radius: 2 }
        : {
            kind: 'line',
            x1: x,
            y1: y,
            x2: x + 14,
            y2: y,
            stroke: colour,
            strokeWidth: 2,
            dash: dashOf(e.dash, 2) ?? [],
          }
  }
}

function legendNodes(fig: ResolvedFigure): SceneNode[] {
  const legend = fig.legend
  if (!legend.show) return []
  const t = tokens(fig.mode)
  const size = fig.fontSize
  const nodes: SceneNode[] = []
  const label = (x: number, y: number, s: string): SceneNode => ({
    kind: 'text',
    x,
    y,
    text: s,
    size,
    fill: t.fgSecondary as Paint,
    baseline: 'middle',
  })
  const widths = legend.entries.map((e) => 14 + 5 + textWidth(e.label, size))
  const box = legend.box
  if (legend.position === 'top' || legend.position === 'bottom' || box === undefined) {
    // On one line: right-aligned at the top, as ECharts places a legend at `right`; centred below the panels.
    const total = widths.reduce((a, w) => a + w, 0) + 10 * (widths.length - 1)
    let x =
      legend.position === 'bottom' && box !== undefined
        ? box.x + (box.width - total) / 2
        : fig.width - fig.figure.padding.right - total
    const y = legend.position === 'bottom' && box !== undefined ? box.y + box.height / 2 : legend.top + 7
    legend.entries.forEach((e, i) => {
      nodes.push(icon(e, x, y), label(x + 19, y, e.label))
      x += (widths[i] ?? 0) + 10
    })
    return nodes
  }
  // One entry per line in the box; inside a panel, on a pale card.
  const line = size + 8
  if (legend.position === 'inside')
    nodes.push({
      kind: 'rect',
      x: box.x,
      y: box.y,
      width: box.width,
      height: box.height,
      fill: t.bg as Paint,
      fillOpacity: 0.85,
      stroke: t.grid as Paint,
      radius: 3,
    })
  const left = box.x + (legend.position === 'inside' ? 8 : 0)
  const top = box.y + (legend.position === 'inside' ? 4 : 0)
  legend.entries.forEach((e, i) => {
    const y = top + line * i + line / 2
    nodes.push(icon(e, left, y), label(left + 19, y, e.label))
  })
  return nodes
}

function textCellNodes(fig: ResolvedFigure): SceneNode[] {
  const t = tokens(fig.mode)
  return fig.texts.flatMap((c): SceneNode[] => {
    const x = c.align === 'start' ? c.rect.x : c.align === 'end' ? c.rect.x + c.rect.width : c.rect.x + c.rect.width / 2
    const y = c.rect.y + c.rect.height / 2
    if (c.tex) return [{ kind: 'tex', x, y, tex: c.text, size: c.size, fill: t.fg as Paint, anchor: c.align }]
    const lines = c.text.split('\n')
    const step = c.size * 1.35
    return lines.map((s, i) => ({
      kind: 'text',
      x,
      y: y + (i - (lines.length - 1) / 2) * step,
      text: s,
      size: c.size,
      fill: t.fg as Paint,
      anchor: c.align,
      baseline: 'middle',
    }))
  })
}

// A paint of a scene cell as the figure's colour mode makes it, so the cell keeps the figure's mode whatever mode the
// whole scene is later written in (a light figure in a dark export stays light, R6).
const inMode = (p: Paint | undefined, mode: ColourMode): Paint | undefined =>
  p === undefined ? undefined : (resolvePaint(p, mode) as Paint)

// A scene node with its theme tokens resolved for a mode, the renderers' defaults (`fg` for an unpainted shape, line or
// text) made explicit; 3-D layers are left to the renderer.
function nodeInMode(n: SceneNode, mode: ColourMode): SceneNode {
  switch (n.kind) {
    case 'group':
      return { ...n, children: n.children.map((c) => nodeInMode(c, mode)) }
    case 'text':
    case 'tex':
      return { ...n, fill: inMode(n.fill ?? 'fg', mode) as Paint }
    case 'image':
    case 'layer3d':
      return n
    case 'line':
      return {
        ...n,
        stroke: inMode(n.stroke ?? 'fg', mode) as Paint,
        ...(n.fill === undefined ? {} : { fill: inMode(n.fill, mode) as Paint }),
      }
    case 'path':
      if (n.closed !== true)
        return {
          ...n,
          stroke: inMode(n.stroke ?? 'fg', mode) as Paint,
          ...(n.fill === undefined ? {} : { fill: inMode(n.fill, mode) as Paint }),
        }
      break
  }
  const bare = n.fill === undefined && n.stroke === undefined
  return {
    ...n,
    ...(bare ? { fill: inMode('fg', mode) as Paint } : {}),
    ...(n.fill === undefined ? {} : { fill: inMode(n.fill, mode) as Paint }),
    ...(n.stroke === undefined ? {} : { stroke: inMode(n.stroke, mode) as Paint }),
  }
}

// Each scene cell: the scene's nodes, scaled into its box (its background first), and its title above it.
function sceneCellNodes(fig: ResolvedFigure): SceneNode[] {
  const t = tokens(fig.mode)
  return fig.scenes.flatMap((c): SceneNode[] => {
    const s = c.scene
    const back: SceneNode[] =
      s.background === undefined || s.background === 'none'
        ? []
        : [{ kind: 'rect', x: 0, y: 0, width: s.width, height: s.height, fill: s.background }]
    const children = [...back, ...s.children].map((n) => nodeInMode(n, fig.mode))
    const nodes: SceneNode[] = [{ kind: 'group', translate: [c.box.x, c.box.y], scale: c.scale, children }]
    if (c.title !== undefined)
      nodes.push({
        kind: 'text',
        x: c.box.x,
        y: c.box.y - 8,
        text: c.title,
        size: fig.fontSize + 1,
        fill: t.fg as Paint,
        weight: 'bold',
        baseline: 'bottom',
      })
    return nodes
  })
}

/**
 * A figure spec (or a resolved one) drawn as a scene: grid lines, marks clipped to their panels, axes with the spec's
 * ticks (a secondary axis on the right), axis names, panel titles, text cells, scene cells (scaled into their boxes),
 * colour bars, the figure's title and its legend, on the theme's background. The headless backend: write it with `sceneToSvg`, rasterise it for GIF frames, or
 * place it inside another scene.
 *
 * @param spec - The figure spec, or the figure already resolved.
 * @returns The scene, the figure's size.
 * @index function The scene backend: a figure spec as a Scene, headless, for export and animation.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { figureSpec, lineMark, specToScene } from 'omai-render/spec'
 * const s = specToScene(figureSpec({ figure: figure({ width: 320, height: 200 }), panels: [{ id: 'p', marks: [lineMark({ y: [0, 1] })] }] }))
 * [s.width, s.height] // => [320, 200]
 * ```
 */
export function specToScene(spec: FigureSpec | ResolvedFigure): Scene {
  const r = 'kind' in spec ? resolveFigure(spec) : spec
  const t = tokens(r.mode)
  const children: SceneNode[] = [
    ...r.panels.flatMap((p) => panelNodes(p, r)),
    ...textCellNodes(r),
    ...sceneCellNodes(r),
    ...colourBarNodes(r),
    ...legendNodes(r),
    ...(r.title === undefined
      ? []
      : [
          {
            kind: 'text',
            x: 8,
            y: 4,
            text: r.title,
            size: r.fontSize + 2,
            fill: t.fg as Paint,
            weight: 'bold',
            baseline: 'top',
          } as const,
        ]),
  ]
  return { kind: 'scene', width: r.width, height: r.height, background: t.bg as Paint, children }
}
