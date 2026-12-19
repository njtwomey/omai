/**
 * The scene backend of the figure spec: a resolved figure drawn as an omai-engine `Scene` (pixels, paths, text and
 * images), with no drawing library. It is what exports and animations use headless: `sceneToSvg` writes it, the
 * engine's rasteriser turns it into pixels for GIF frames, and a scene can sit inside a larger scene. It draws what the
 * spec decided (ticks, colours, rectangles, legend) as the ECharts backend does, clipping marks to their panels.
 */

import { polygonClip } from 'omai-engine/numerics/geometry'
import type { Paint, Scene, SceneNode } from 'omai-engine/scene'
import { textWidth } from '../charts/_header.ts'
import type { Rect } from '../figure/figure.ts'
import { formatNumber } from '../theme/format.ts'
import { interpolateColours } from '../theme/palettes.ts'
import { tokens } from '../theme/tokens.ts'
import {
  type ResolvedAxis,
  type ResolvedFigure,
  type ResolvedMark,
  type ResolvedPanel,
  resolveFigure,
} from './resolve.ts'
import type { FigureSpec } from './spec.ts'

type Point = readonly [number, number]

// Where a value lands along an axis of a panel, in pixels (y grows downwards).
function projector(panel: ResolvedPanel): { readonly px: (v: number) => number; readonly py: (v: number) => number } {
  const along = (a: ResolvedAxis, v: number): number => {
    const [lo, hi] = a.kind === 'log' ? [Math.log10(a.domain[0]), Math.log10(a.domain[1])] : a.domain
    const u = a.kind === 'log' ? Math.log10(v) : v
    return (u - lo) / (hi - lo || 1)
  }
  const r = panel.rect
  return {
    px: (v) => r.x + along(panel.x, v) * r.width,
    py: (v) => r.y + r.height - along(panel.y, v) * r.height,
  }
}

// A segment clipped to a rectangle (Liang-Barsky), or undefined when it lies outside.
function clipSegment(a: Point, b: Point, r: Rect): [Point, Point] | undefined {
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
function clipPolyline(points: readonly Point[], r: Rect): Point[][] {
  const runs: Point[][] = []
  let run: Point[] = []
  const flush = (): void => {
    if (run.length > 1) runs.push(run)
    run = []
  }
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1] as Point
    const b = points[i] as Point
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

function markNodes(mark: ResolvedMark, panel: ResolvedPanel, bg: string): SceneNode[] {
  const { px, py } = projector(panel)
  const r = panel.rect
  const to = (x: number, y: number): Point => [px(x), py(y)]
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
      const box: Point[] = [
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
        if ([x, mark.lower[k], mark.upper[k]].every((v) => Number.isFinite(v))) run.push(k)
        else flush()
      })
      flush()
      return out
    }
    case 'points':
      return mark.x.flatMap((x, i): SceneNode[] => {
        const p = to(x, mark.y[i] ?? Number.NaN)
        const inside = p[0] >= r.x && p[0] <= r.x + r.width && p[1] >= r.y && p[1] <= r.y + r.height
        if (!inside || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) return []
        return [
          {
            kind: 'circle',
            cx: p[0],
            cy: p[1],
            r: mark.size / 2,
            fill: mark.colour as Paint,
            stroke: bg as Paint,
            strokeWidth: 1,
            ...(mark.opacity === 1 ? {} : { opacity: mark.opacity }),
          },
        ]
      })
    case 'image': {
      const [x0, y1] = to(mark.x[0], mark.y[0])
      const [x1, y0] = to(mark.x[1], mark.y[1])
      return [
        {
          kind: 'image',
          x: x0,
          y: y0,
          width: x1 - x0,
          height: y1 - y0,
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
      const y = py(mark.y ?? 0)
      if (!(y >= r.y - 1e-9 && y <= r.y + r.height + 1e-9)) return []
      return [{ kind: 'line', x1: r.x, y1: y, x2: r.x + r.width, y2: y, ...style }]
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
  for (const v of panel.x.ticks)
    nodes.push({ kind: 'line', x1: px(v), y1: r.y, x2: px(v), y2: r.y + r.height, stroke: t.grid as Paint })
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
  ): SceneNode => ({
    kind: 'text',
    x,
    y,
    text: s,
    size,
    fill: t.muted as Paint,
    anchor,
    baseline,
  })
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
      nodes.push(text(px(v), r.y + r.height + 8, panel.x.tickLabels[i] ?? '', 'middle', 'top'))
    if (panel.x.label !== undefined)
      nodes.push({
        kind: 'text',
        x: r.x + r.width / 2,
        y: r.y + r.height + Math.round(fig.fontSize * 2.5),
        text: panel.x.label,
        size: fig.fontSize,
        fill: t.fgSecondary as Paint,
        anchor: 'middle',
        baseline: 'middle',
      })
  }
  if (panel.y.showLabels) {
    nodes.push({ kind: 'line', x1: r.x, y1: r.y, x2: r.x, y2: r.y + r.height, stroke: t.axis as Paint })
    for (const [i, v] of panel.y.ticks.entries())
      nodes.push(text(r.x - 8, py(v), panel.y.tickLabels[i] ?? '', 'end', 'middle'))
    if (panel.y.label !== undefined)
      nodes.push({
        kind: 'group',
        translate: [r.x - Math.round(fig.fontSize * 3.75), r.y + r.height / 2],
        rotate: -90,
        children: [
          {
            kind: 'text',
            x: 0,
            y: 0,
            text: panel.y.label,
            size: fig.fontSize,
            fill: t.fgSecondary as Paint,
            anchor: 'middle',
            baseline: 'middle',
          },
        ],
      })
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
  const bar = panel.colourBar
  if (bar !== undefined) {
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
    const at = bar.rect.x + bar.rect.width + 6
    nodes.push(text(at, bar.rect.y, formatNumber(bar.max, { digits: 3 }), 'start', 'top'))
    nodes.push(text(at, bar.rect.y + bar.rect.height, formatNumber(bar.min, { digits: 3 }), 'start', 'bottom'))
    if (bar.label !== undefined) nodes.push(text(bar.rect.x, bar.rect.y - 6, bar.label, 'start', 'bottom'))
  }
  return nodes
}

function legendNodes(fig: ResolvedFigure): SceneNode[] {
  if (!fig.legend.show) return []
  const t = tokens(fig.mode)
  const size = fig.fontSize
  const nodes: SceneNode[] = []
  // Right-aligned on one line, as ECharts places a legend at `right`: icon, gap, label, then the next entry.
  const widths = fig.legend.entries.map((e) => 14 + 5 + textWidth(e.label, size))
  let x = fig.width - fig.figure.padding.right - widths.reduce((a, w) => a + w, 0) - 10 * (widths.length - 1)
  const y = fig.legend.top + 7
  fig.legend.entries.forEach((e, i) => {
    const colour = e.colour as Paint
    if (e.icon === 'points') nodes.push({ kind: 'circle', cx: x + 7, cy: y, r: 4.5, fill: colour })
    else if (e.icon === 'band')
      nodes.push({ kind: 'rect', x, y: y - 5, width: 14, height: 10, fill: colour, fillOpacity: 0.4, radius: 1 })
    else nodes.push({ kind: 'rect', x, y: y - 2, width: 14, height: 4, fill: colour, radius: 2 })
    nodes.push({
      kind: 'text',
      x: x + 19,
      y,
      text: e.label,
      size,
      fill: t.fgSecondary as Paint,
      baseline: 'middle',
    })
    x += (widths[i] ?? 0) + 10
  })
  return nodes
}

/**
 * A figure spec (or a resolved one) drawn as a scene: grid lines, marks clipped to their panels, axes with the spec's
 * ticks, axis names, panel titles, colour bars, the figure's title and its legend, on the theme's background. The
 * headless backend: write it with `sceneToSvg`, rasterise it for GIF frames, or place it inside another scene.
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
