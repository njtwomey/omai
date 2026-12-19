/**
 * Scale arithmetic of the figure spec (internal): where a value lands along an axis of each kind (linear, log, time and
 * band, either way round) and back, the ticks and tick labels of each kind (ECharts' steps on a linear scale, decades on
 * a log one, calendar steps on a time one, one per category on a band one), and positions given as category names read
 * as numbers. Both backends and the link helpers project through these, so they agree.
 */

import { arange, toFlat } from 'omai-engine/tensor'
import { numbers } from '../charts/_data.ts'
import { echartsNice, stepTicks, tickCount } from '../charts/_ticks.ts'
import type { Range } from '../figure/aspect.ts'
import { formatNumber, formatPercent, formatPower, formatTime, logTicks, niceNumber } from '../theme/format.ts'
import type { Positions, TickFormat } from './spec.ts'

/** The kinds of position scale. */
export type PositionKind = 'linear' | 'log' | 'time' | 'band'

/** What projecting along an axis needs. */
export interface AxisLine {
  readonly kind: PositionKind
  readonly domain: Range
  readonly reverse?: boolean
}

// The fraction of the way along an axis at which a value lands (0 at the low end of the domain, or the high end when the
// axis runs the other way). Values outside the domain land outside [0, 1]; a non-positive value on a log axis is NaN.
export function fraction(axis: AxisLine, v: number): number {
  const log = axis.kind === 'log'
  const lo = log ? Math.log10(axis.domain[0]) : axis.domain[0]
  const hi = log ? Math.log10(axis.domain[1]) : axis.domain[1]
  const u = log ? (v > 0 ? Math.log10(v) : Number.NaN) : v
  const f = (u - lo) / (hi - lo || 1)
  return axis.reverse === true ? 1 - f : f
}

// The value at a fraction of the way along an axis (the inverse of `fraction`).
export function valueAt(axis: AxisLine, f: number): number {
  const g = axis.reverse === true ? 1 - f : f
  const [a, b] = axis.domain
  return axis.kind === 'log' ? 10 ** (Math.log10(a) + g * (Math.log10(b) - Math.log10(a))) : a + g * (b - a)
}

// Whether positions are category names.
export function isNames(values: Positions): values is readonly string[] {
  return Array.isArray(values) && values.length > 0 && typeof values[0] === 'string'
}

// Positions as numbers: category names as their index among the categories (NaN when unknown), numbers as they are.
export function positionsOf(values: Positions, categories?: readonly string[]): number[] {
  if (Array.isArray(values) && values.length === 0) return []
  if (isNames(values))
    return values
      .map((name) => (categories === undefined ? -1 : categories.indexOf(name)))
      .map((i) => (i < 0 ? Number.NaN : i))
  return numbers(values as Parameters<typeof numbers>[0])
}

// Positions 0, 1, ..., n - 1 (a curve with no x given).
export function indices(n: number): number[] {
  return toFlat(arange(n))
}

const SECOND = 1000
const MINUTE = 60 * SECOND
const HOUR = 60 * MINUTE
const DAY = 24 * HOUR
const CLOCK_STEPS: readonly number[] = [
  SECOND,
  2 * SECOND,
  5 * SECOND,
  10 * SECOND,
  15 * SECOND,
  30 * SECOND,
  MINUTE,
  2 * MINUTE,
  5 * MINUTE,
  10 * MINUTE,
  15 * MINUTE,
  30 * MINUTE,
  HOUR,
  2 * HOUR,
  3 * HOUR,
  6 * HOUR,
  12 * HOUR,
  DAY,
  2 * DAY,
  7 * DAY,
]
const MONTH_STEPS: readonly number[] = [1, 2, 3, 6]

// Ticks of a time domain (milliseconds since the epoch, UTC) at about `count` calendar steps: seconds to weeks as
// multiples of the step since the epoch, months and years at the start of each.
export function timeTicks(domain: Range, count: number): { readonly ticks: number[]; readonly labels: string[] } {
  const [lo, hi] = domain
  const span = Math.max(1, hi - lo)
  const clock = CLOCK_STEPS.find((s) => span / s <= count)
  if (clock !== undefined) {
    const ticks = stepTicks(domain, clock) ?? []
    const label = (ms: number): string =>
      clock >= DAY ? formatTime(ms, 3 * DAY) : clock >= MINUTE ? formatTime(ms, 2 * MINUTE) : formatTime(ms, 0)
    return { ticks, labels: ticks.map(label) }
  }
  const start = new Date(lo)
  const months = MONTH_STEPS.find((m) => span / (m * 30.44 * DAY) <= count)
  if (months !== undefined) {
    const ticks: number[] = []
    let y = start.getUTCFullYear()
    let m = Math.ceil(start.getUTCMonth() / months) * months
    for (;;) {
      y += Math.floor(m / 12)
      m %= 12
      const t = Date.UTC(y, m, 1)
      if (t > hi) break
      if (t >= lo) ticks.push(t)
      m += months
    }
    const p = (n: number): string => String(n).padStart(2, '0')
    const label = (ms: number): string => {
      const d = new Date(ms)
      return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}`
    }
    return { ticks, labels: ticks.map(label) }
  }
  const years = Math.max(1, niceNumber(span / (365.25 * DAY) / count, false))
  const ticks: number[] = []
  for (let y = Math.ceil(start.getUTCFullYear() / years) * years; ; y += years) {
    const t = Date.UTC(y, 0, 1)
    if (t > hi) break
    if (t >= lo) ticks.push(t)
  }
  return { ticks, labels: ticks.map((t) => String(new Date(t).getUTCFullYear())) }
}

// The writer of a tick label.
export function formatterOf(format: TickFormat | undefined, kind: PositionKind): (v: number) => string {
  if (typeof format === 'function') return format
  if (format === 'percent') return (v) => formatPercent(v, 0)
  if (format === 'power' || (format === undefined && kind === 'log')) return formatPower
  return (v) => formatNumber(v)
}

/** What a scale says about its ticks. */
export interface TickRequest {
  readonly kind: PositionKind
  readonly domain: Range
  readonly pixels: number
  readonly dim: 'x' | 'y'
  readonly fontSize: number
  readonly format?: TickFormat
  readonly step?: number
  readonly values?: readonly number[]
  readonly categories?: readonly string[]
}

// The ticks of an axis and their labels: given values; categories on a band scale; decades on a log scale; calendar
// steps on a time scale; else multiples of a step (given, or ECharts' nice step for the axis's length).
export function ticksOf(r: TickRequest): {
  readonly ticks: readonly number[]
  readonly step?: number
  readonly labels: readonly string[]
} {
  const write = formatterOf(r.format, r.kind)
  const inside = (v: number): boolean =>
    v >= r.domain[0] - 1e-9 * Math.abs(r.domain[0]) && v <= r.domain[1] + 1e-9 * Math.abs(r.domain[1])
  if (r.values !== undefined) {
    const ticks = r.values.filter(inside)
    return { ticks, labels: ticks.map(write) }
  }
  if (r.kind === 'band') {
    const names = r.categories ?? []
    const ticks = names.map((_, i) => i)
    return { ticks, step: 1, labels: names.map((n) => n) }
  }
  if (r.kind === 'log') {
    const ticks = logTicks(r.domain[0], r.domain[1]).major.filter(
      (v) => v >= r.domain[0] * (1 - 1e-9) && v <= r.domain[1] * (1 + 1e-9),
    )
    return { ticks, labels: ticks.map(write) }
  }
  const count = tickCount(r.pixels, r.dim, r.fontSize)
  if (r.kind === 'time' && r.format === undefined) return timeTicks(r.domain, count)
  const step = r.step ?? echartsNice((r.domain[1] - r.domain[0]) / count)
  const ticks = stepTicks(r.domain, step) ?? []
  return { ticks, step, labels: ticks.map(write) }
}
