/**
 * Reading the marks of a figure spec (internal): which scale each axis of a mark is on, the category names a band scale
 * collects from its marks, the numbers each mark reaches along each axis (what fits a domain, and whether the mark is
 * tight or stands on zero), where stacked bars and areas start and end, the default length of a vector mark's arrows,
 * and the values a colour or size scale sees. `scaleDomains` and `resolveFigure` both read marks through here.
 */

import { grid2d, numbers } from '../charts/_data.ts'
import type { Range } from '../figure/aspect.ts'
import { extentOf } from '../figure/limits.ts'
import { indices, isNames, positionsOf } from './_scales.ts'
import type { BarMark, FigureSpec, Mark, PanelSpec, Positions, ScaleSpec, Values } from './spec.ts'

/** The categories of every band scale of a figure, by scale name. */
export type Categories = ReadonlyMap<string, readonly string[]>

// The scale an axis of a mark is on: the panel's x, or its y (y2 for a secondary mark).
export function scaleName(panel: PanelSpec, axis: 'x' | 'y', mark?: Mark): string {
  if (axis === 'x') return panel.x ?? 'x'
  return mark?.secondary === true ? (panel.y2 ?? 'y2') : (panel.y ?? 'y')
}

// The positions a mark gives along an axis, as given (names or numbers), or undefined where the axis holds values.
function positionsAlong(m: Mark, axis: 'x' | 'y'): Positions | undefined {
  switch (m.kind) {
    case 'line':
    case 'area':
      return axis === 'x' ? m.x : undefined
    case 'band':
      return axis === 'x' ? m.x : undefined
    case 'points':
    case 'text':
      return axis === 'x' ? m.x : m.y
    case 'bars':
    case 'errorbars':
      return (m.horizontal === true) === (axis === 'y') ? m.at : undefined
    default:
      return undefined
  }
}

// The category names every band scale meets, in order of first use, unless the scale lists them.
export function categoriesOf(spec: FigureSpec, scales: Readonly<Record<string, ScaleSpec>>): Map<string, string[]> {
  const out = new Map<string, string[]>()
  for (const [name, s] of Object.entries(scales))
    if (s.kind === 'band' && s.domain !== undefined) out.set(name, [...s.domain])
  const met = new Map<string, string[]>()
  for (const p of spec.panels)
    for (const m of p.marks)
      for (const axis of ['x', 'y'] as const) {
        const at = positionsAlong(m, axis)
        if (at === undefined || !isNames(at)) continue
        const name = scaleName(p, axis, m)
        const list = met.get(name) ?? []
        for (const c of at) if (!list.includes(c)) list.push(c)
        met.set(name, list)
      }
  for (const [name, list] of met) if (!out.has(name)) out.set(name, list)
  return out
}

// The names of the scales whose marks give category names (undeclared ones become band scales).
export function namedPositions(spec: FigureSpec): Set<string> {
  const out = new Set<string>()
  for (const p of spec.panels)
    for (const m of p.marks)
      for (const axis of ['x', 'y'] as const) {
        const at = positionsAlong(m, axis)
        if (at !== undefined && isNames(at)) out.add(scaleName(p, axis, m))
      }
  return out
}

// A number or one per point, as a list of n.
function spread(v: number | Values | undefined, n: number, fallback: number): number[] {
  if (v === undefined || typeof v === 'number') return indices(n).map(() => (v as number | undefined) ?? fallback)
  return numbers(v)
}

/** Where each stacked (or plain) bar or area starts and ends along its value axis, by mark. */
export type Levels = ReadonlyMap<Mark, { readonly base: readonly number[]; readonly top: readonly number[] }>

// The levels of the bars and areas of a panel: a plain one from its base to its value; one in a stack from the stack's
// height at its position so far (positive and negative bars pile apart, as ECharts stacks them).
export function levelsOf(panel: PanelSpec, cats: Categories): Levels {
  const out = new Map<Mark, { base: number[]; top: number[] }>()
  const piles = new Map<string, { up: Map<number, number>; down: Map<number, number> }>()
  for (const m of panel.marks) {
    if (m.kind !== 'bars' && m.kind !== 'area') continue
    const values = numbers(m.kind === 'bars' ? m.value : m.y)
    const n = values.length
    const given = spread(m.base, n, 0)
    if (m.stack === undefined) {
      out.set(m, { base: given, top: m.kind === 'bars' ? values.map((v, k) => (given[k] ?? 0) + v) : values })
      continue
    }
    const axis = m.kind === 'bars' && m.horizontal === true ? 'y' : 'x'
    const at =
      m.kind === 'bars'
        ? positionsOf(m.at, cats.get(scaleName(panel, axis, m)))
        : m.x === undefined
          ? indices(n)
          : positionsOf(m.x, cats.get(scaleName(panel, 'x', m)))
    const pile = piles.get(m.stack) ?? { up: new Map<number, number>(), down: new Map<number, number>() }
    piles.set(m.stack, pile)
    const base: number[] = []
    const top: number[] = []
    values.forEach((v, k) => {
      const p = at[k] ?? k
      const side = m.kind === 'bars' && v < 0 ? pile.down : pile.up
      const from = side.get(p) ?? given[k] ?? 0
      const to = from + (Number.isFinite(v) ? v : 0)
      side.set(p, to)
      base.push(from)
      top.push(Number.isFinite(v) ? to : Number.NaN)
    })
    out.set(m, { base, top })
  }
  return out
}

// The width of the bars of a mark on a number scale: given, or 0.8 of the least gap between positions.
export function barWidth(m: BarMark, at: readonly number[]): number {
  if (m.width !== undefined) return m.width
  const sorted = at.filter(Number.isFinite).sort((a, b) => a - b)
  const gaps = sorted
    .slice(1)
    .map((v, i) => v - (sorted[i] as number))
    .filter((g) => g > 0)
  return 0.8 * (gaps.length === 0 ? 1 : Math.min(...gaps))
}

// The data length of a unit vector of a vector mark: given, or so that the longest arrow is about the spacing of points
// spread evenly over the area they cover.
export function vectorScale(m: Extract<Mark, { kind: 'vectors' }>): number {
  if (m.scale !== undefined) return m.scale
  const x = numbers(m.x)
  const y = numbers(m.y)
  const u = numbers(m.u)
  const v = numbers(m.v)
  const longest = Math.max(0, ...u.map((a, i) => Math.hypot(a, v[i] ?? 0)).filter(Number.isFinite))
  const ex = extentOf(x) ?? [0, 1]
  const ey = extentOf(y) ?? [0, 1]
  const w = ex[1] - ex[0]
  const h = ey[1] - ey[0]
  const spacing =
    w > 0 && h > 0 ? Math.sqrt((w * h) / Math.max(1, x.length)) : Math.max(w, h, 1) / Math.max(1, x.length)
  return longest > 0 ? (0.9 * spacing) / longest : 1
}

/** What a mark reaches along an axis: its numbers, whether it is tight (a field) and whether it stands on zero. */
export interface Reach {
  readonly values: readonly number[]
  readonly tight: boolean
  readonly zero: boolean
}

const NONE: Reach = { values: [], tight: false, zero: false }

// The numbers a mark reaches along an axis (positions as numbers), for fitting a domain.
export function reachOf(m: Mark, axis: 'x' | 'y', panel: PanelSpec, cats: Categories, levels: Levels): Reach {
  const pos = (values: Positions): number[] => positionsOf(values, cats.get(scaleName(panel, axis, m)))
  const plain = (values: readonly number[]): Reach => ({ values, tight: false, zero: false })
  switch (m.kind) {
    case 'line':
      return axis === 'x' ? plain(m.x === undefined ? indices(numbers(m.y).length) : pos(m.x)) : plain(numbers(m.y))
    case 'area': {
      if (axis === 'x') return plain(m.x === undefined ? indices(numbers(m.y).length) : pos(m.x))
      const l = levels.get(m)
      return {
        values: [...(l?.base ?? []), ...(l?.top ?? [])],
        tight: false,
        zero: m.base === undefined || m.base === 0,
      }
    }
    case 'band':
      return axis === 'x' ? plain(pos(m.x)) : plain([...numbers(m.lower), ...numbers(m.upper)])
    case 'points':
      return plain(pos(axis === 'x' ? m.x : m.y))
    case 'text':
      return m.fit === false ? NONE : plain(pos(axis === 'x' ? m.x : m.y))
    case 'bars': {
      const along = (m.horizontal === true) === (axis === 'y')
      if (along) {
        const at = pos(m.at)
        const w = barWidth(m, at)
        return plain(at.flatMap((a) => [a - w / 2, a + w / 2]))
      }
      const l = levels.get(m)
      const errors = m.errors === undefined ? [] : [...numbers(m.errors.lower), ...numbers(m.errors.upper)]
      return {
        values: [...(l?.base ?? []), ...(l?.top ?? []), ...errors],
        tight: false,
        zero: m.base === undefined || m.base === 0,
      }
    }
    case 'errorbars': {
      const along = (m.horizontal === true) === (axis === 'y')
      return along ? plain(pos(m.at)) : plain([...numbers(m.lower), ...numbers(m.upper)])
    }
    case 'rects': {
      const [a, b] = axis === 'x' ? [numbers(m.x0), numbers(m.x1)] : [numbers(m.y0), numbers(m.y1)]
      return { values: [...a, ...b], tight: false, zero: a.length > 0 && a.every((v) => v === 0) }
    }
    case 'field': {
      // A field of cells reaches half a cell beyond its first and last nodes, as its image is painted.
      const [lo, hi] = axis === 'x' ? m.x : m.y
      if (m.values === undefined) return { values: [lo, hi], tight: true, zero: false }
      const g = grid2d(m.values, 'fieldMark')
      const n = axis === 'x' ? g.cols : g.rows
      const blocky = m.smooth === 'cells' || g.rows < 2 || g.cols < 2
      const half = !blocky ? 0 : n > 1 ? (hi - lo) / (n - 1) / 2 : 0.5
      return { values: [lo - half, hi + half], tight: true, zero: false }
    }
    case 'contours':
      return { values: [...(axis === 'x' ? m.x : m.y)], tight: true, zero: false }
    case 'vectors': {
      const s = vectorScale(m)
      const p = numbers(axis === 'x' ? m.x : m.y)
      const d = numbers(axis === 'x' ? m.u : m.v)
      return plain([...p, ...p.map((v, i) => v + s * (d[i] ?? 0))])
    }
    case 'rule':
    case 'span':
      return NONE
  }
}

// The colour scale a mark colours by, if any, and the values it shows on it.
export function colourUse(m: Mark): { readonly scale: string; readonly values: () => readonly number[] } | undefined {
  const scale = 'colourScale' in m && m.colourScale !== undefined ? m.colourScale : 'colour'
  switch (m.kind) {
    case 'field':
      return m.values === undefined ? undefined : { scale, values: () => numbers(m.values as Values) }
    case 'points':
    case 'rects':
      return m.values === undefined ? undefined : { scale, values: () => numbers(m.values as Values) }
    case 'contours':
      return m.colourScale === undefined ? undefined : { scale, values: () => numbers(m.values) }
    case 'vectors':
      if (m.colourScale === undefined) return undefined
      return {
        scale,
        values: () => {
          const v = numbers(m.v)
          return numbers(m.u).map((u, i) => Math.hypot(u, v[i] ?? 0))
        },
      }
    default:
      return undefined
  }
}

// The size scale a point mark sizes by, and its values.
export function sizeUse(m: Mark): { readonly scale: string; readonly values: readonly number[] } | undefined {
  return m.kind === 'points' && m.sizes !== undefined
    ? { scale: m.sizeScale ?? 'size', values: numbers(m.sizes) }
    : undefined
}

// The domain of values seen by a colour scale: their extent, or symmetric about a centre for a diverging scale.
export function valueDomain(values: readonly number[], include: readonly number[], centre?: number): Range | undefined {
  const e = extentOf([...values, ...include])
  if (e === undefined) return undefined
  if (centre === undefined) return e
  const m = Math.max(Math.abs(e[0] - centre), Math.abs(e[1] - centre)) || 1
  return [centre - m, centre + m]
}
