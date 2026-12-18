// The mathematics of the decomposable forecaster: the columns of a piecewise linear trend, Fourier seasons and
// holidays, the parts they give for a parameter vector and the negative log posterior of the scaled series, all as
// tensor operations, so the solvers differentiate it. The parameters are [offset, slope, slope changes, season
// weights, holiday effects, log of the noise].

import {
  add,
  arange,
  concat,
  cos,
  div,
  exp,
  full,
  item,
  log,
  matmul,
  maximum,
  mean,
  mul,
  reshape,
  scatterAdd,
  sin,
  slice,
  square,
  stack,
  sub,
  sum,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'

/** A season: its length in steps and the number of Fourier pairs that describe it. */
export type Season = {
  readonly period: number
  readonly order: number
}

/** One holiday effect: the steps on which it is on. */
export interface HolidayColumn {
  readonly name: string
  readonly offset: number
  readonly at: ReadonlySet<number>
}

/** What fixes the columns: the length of the history, where the slope may change, the seasons and the holidays. */
export interface Design {
  readonly nobs: number
  /** The step indices at which the slope may change. */
  readonly changepoints: readonly number[]
  readonly seasons: readonly Season[]
  readonly holidays: readonly HolidayColumn[]
  readonly multiplicative: boolean
}

/** The standard deviations of the priors, in units of the scaled series (time running from 0 to 1). */
export interface Priors {
  /** The scale of the Laplace prior of a slope change. */
  readonly change: number
  readonly season: number
  readonly holiday: number
}

const LINE_SCALE = 5
const NOISE_SCALE = 0.5
/** The noise cannot fall below this, or an exact fit would send its log to minus infinity. */
const NOISE_FLOOR = 1e-4

/** How many parameters there are of each kind. */
export interface Layout {
  readonly changes: number
  readonly seasons: number
  readonly holidays: number
  readonly length: number
}

export function layoutOf(design: Design): Layout {
  const changes = design.changepoints.length
  const seasons = design.seasons.reduce((a, s) => a + 2 * s.order, 0)
  const holidays = design.holidays.length
  return { changes, seasons, holidays, length: 3 + changes + seasons + holidays }
}

/** The columns at the steps 0 to `steps - 1`; time is 0 at the first step of the history and 1 at its last. */
export interface Columns {
  /** `[steps, 2 + changes]`: one, the time, and the time since each changepoint (0 before it). */
  readonly line: Value
  /** `[steps, 2 * order]` a season: its cosines, then its sines. */
  readonly seasons: readonly Value[]
  /** `[steps, holidays]` of zeros and ones, when there are holidays. */
  readonly holidays?: Value
}

const span = (design: Design): number => Math.max(1, design.nobs - 1)

export function columnsOf(design: Design, steps: number): Columns {
  const t = reshape(div(arange(steps), span(design)), [steps, 1])
  const ones = full([steps, 1], 1)
  const changes = design.changepoints.length
  const line =
    changes === 0
      ? concat([ones, t], 1)
      : concat(
          [ones, t, maximum(sub(t, reshape(div(tensor([...design.changepoints]), span(design)), [1, changes])), 0)],
          1,
        )
  const seasons = design.seasons.map(({ period, order }) => {
    const rates = reshape(mul(arange(1, order + 1), (2 * Math.PI) / period), [1, order])
    const angles = mul(reshape(arange(steps), [steps, 1]), rates)
    return concat([cos(angles), sin(angles)], 1)
  })
  if (design.holidays.length === 0) return { line, seasons }
  return { line, seasons, holidays: holidayColumns(design.holidays, steps) }
}

/** The `[steps, holidays]` zeros and ones: a holiday is on at the steps it falls on. */
const holidayColumns = (holidays: readonly HolidayColumn[], steps: number): Value =>
  stack(
    holidays.map((h) => {
      const days = [...h.at].filter((d) => d >= 0 && d < steps)
      return scatterAdd([steps], days, full([days.length], 1), 0)
    }),
    1,
  )

/** The parts of the scaled series at the steps of the columns. */
export interface Parts {
  readonly trend: Value
  /** One a season. */
  readonly seasonal: readonly Value[]
  readonly holiday: Value
  readonly fitted: Value
}

export function partsOf(design: Design, columns: Columns, theta: Value): Parts {
  const layout = layoutOf(design)
  const steps = columns.line.shape[0] ?? 0
  const trend = matmul(columns.line, slice(theta, [0], [2 + layout.changes]))
  let at = 2 + layout.changes
  const take = (count: number): Value => {
    const out = slice(theta, [at], [at + count])
    at += count
    return out
  }
  const seasonal = columns.seasons.map((column, k) => matmul(column, take(2 * (design.seasons[k] as Season).order)))
  const holiday = columns.holidays === undefined ? full([steps], 0) : matmul(columns.holidays, take(layout.holidays))
  const other = seasonal.reduce((a, b) => add(a, b), holiday)
  const fitted = design.multiplicative ? mul(trend, add(1, other)) : add(trend, other)
  return { trend, seasonal, holiday, fitted }
}

/** The noise of the parameters, in units of the scaled series. */
const noiseValue = (theta: Value, length: number): Value => add(NOISE_FLOOR, exp(slice(theta, [length - 1], [length])))

/** {@link noiseValue} of a plain parameter vector. */
export const noiseOf = (theta: ArrayLike<number>): number => NOISE_FLOOR + Math.exp(theta[theta.length - 1] ?? 0)

/**
 * The smooth part of the negative log posterior per observation: everything but the Laplace prior of the slope
 * changes.
 */
export function smoothObjective(design: Design, priors: Priors, columns: Columns, y: Value): (theta: Value) => Value {
  const layout = layoutOf(design)
  const n = design.nobs
  const prior = (theta: Value, from: number, count: number, scale: number): Value =>
    div(sum(square(slice(theta, [from], [from + count]))), 2 * scale * scale)
  return (theta) => {
    const sigma = sum(noiseValue(theta, layout.length))
    const squares = sum(square(sub(partsOf(design, columns, theta).fitted, y)))
    let value = add(mul(n, log(sigma)), div(squares, mul(2, square(sigma))))
    value = add(value, div(square(sigma), 2 * NOISE_SCALE ** 2))
    value = add(value, prior(theta, 0, 2, LINE_SCALE))
    if (layout.seasons > 0) value = add(value, prior(theta, 2 + layout.changes, layout.seasons, priors.season))
    if (layout.holidays > 0)
      value = add(value, prior(theta, 2 + layout.changes + layout.seasons, layout.holidays, priors.holiday))
    return div(value, n)
  }
}

/** The log of the noise parameter that minimises the objective for a sum of squared errors over `n` values. */
export function noiseLogOf(squares: number, n: number): number {
  // n log s + squares / (2 s^2) + s^2 / (2 NOISE_SCALE^2) is least where s^4 / NOISE_SCALE^2 + n s^2 = squares.
  const c = 1 / NOISE_SCALE ** 2
  const sigma = Math.sqrt((-n + Math.sqrt(n * n + 4 * c * squares)) / (2 * c))
  return Math.log(Math.max(1e-12, sigma - NOISE_FLOOR))
}

/** The precision of the normal prior of each parameter but the noise; 0 for the changes of slope. */
export function ridgeOf(design: Design, priors: Priors): Value {
  const { changes, seasons, holidays } = layoutOf(design)
  const precision = (scale: number): number => 1 / (scale * scale)
  return concat([
    full([2], precision(LINE_SCALE)),
    zeros([changes]),
    full([seasons], precision(priors.season)),
    full([holidays], precision(priors.holiday)),
  ])
}

/** The L1 weight of each parameter in the per-observation objective: the Laplace prior of the slope changes. */
export function weightsOf(design: Design, priors: Priors): Value {
  const layout = layoutOf(design)
  const weight = 1 / (priors.change * design.nobs)
  return concat([zeros([2]), full([layout.changes], weight), zeros([layout.length - 2 - layout.changes])])
}

/** A start: the least-squares line, no changes, seasons or holidays, and the noise about the line. */
export function startOf(design: Design, y: Value): number[] {
  const t = div(arange(design.nobs), span(design))
  const centred = sub(t, mean(t))
  const slope = item(sum(mul(centred, y))) / Math.max(1e-12, item(sum(square(centred))))
  const offset = item(mean(y)) - slope * item(mean(t))
  const noise = Math.sqrt(item(mean(square(sub(y, add(offset, mul(slope, t)))))))
  return toFlat(
    concat([tensor([offset, slope]), zeros([layoutOf(design).length - 3]), tensor([Math.log(Math.max(0.01, noise))])]),
  )
}

/** The slope may change at `count` places evenly spaced over the first `range` of the history. */
export function changepointsOf(nobs: number, count: number, range: number): number[] {
  const history = Math.max(1, Math.floor(nobs * range))
  const places = Math.min(count, history - 1)
  const out: number[] = []
  for (let j = 1; j <= places; j++) {
    const at = Math.round((j * (history - 1)) / places)
    if (at > 0 && at !== out.at(-1)) out.push(at)
  }
  return out
}
