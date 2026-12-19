/**
 * Features from times: the parts of a date (year, month, day, weekday, hour, ...) and the pairs of sine and cosine that
 * put a periodic value on a circle, so December sits beside January and 23:00 beside midnight. A time is a number, days,
 * seconds or milliseconds since 1970-01-01 UTC; `epochDays` makes one from ISO date text, such as a table's date column.
 * The calendar is the proleptic Gregorian one, computed directly, with no time zones.
 */

import { OmaiError } from '../../base/index.ts'
import { NO_CHANNELS, type NoChannels, type TransformerAnswers } from '../../estimator/bases/observable.ts'
import { observableEstimator } from '../../estimator/bases/observable-direct.ts'
import { checkOptions } from '../../estimator/options.ts'
import { fromView, matrixView } from '../../estimator/validation.ts'
import { dict } from '../../space/index.ts'
import {
  add,
  arctan2,
  concat,
  cos,
  div,
  equal,
  floor,
  full,
  fullLike,
  greater,
  isnan,
  less,
  lessEqual,
  logicalAnd,
  logicalNot,
  logicalOr,
  mod,
  mul,
  notEqual,
  reshape,
  sin,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  unstack,
  type Value,
  where,
} from '../../tensor/index.ts'
import { inputNames } from '../_shared.ts'
import { PARTS_PREDICT, type PartsPredictChannels, PHASE_PREDICT, type PhasePredictChannels } from './channels.ts'
import type { EncoderEstimator } from './encoders.ts'

/** A part of a date and time. */
export type DatePart = 'year' | 'quarter' | 'month' | 'day' | 'dayOfWeek' | 'dayOfYear' | 'hour' | 'minute' | 'second'

/** What a time counts since 1970-01-01 UTC. */
export type TimeUnit = 'day' | 's' | 'ms'

const MS: Readonly<Record<TimeUnit, number>> = { day: 86_400_000, s: 1000, ms: 1 }

/** Times, or parts of them: one number per time, any shape. */
type Times = Tensor<'float64'>

/** The days from 1970-01-01 to calendar dates (Hinnant's `days_from_civil`), each of the three a value per date. */
function daysFromCivil(year: Times, month: Times, day: Times): Times {
  const y = where(lessEqual(month, 2), sub(year, 1), year)
  const era = floor(div(y, 400))
  const yoe = sub(y, mul(era, 400))
  const shifted = where(greater(month, 2), sub(month, 3), add(month, 9))
  const doy = add(floor(div(add(mul(shifted, 153), 2), 5)), sub(day, 1))
  const doe = add(add(mul(yoe, 365), sub(floor(div(yoe, 4)), floor(div(yoe, 100)))), doy)
  return sub(add(mul(era, 146_097), doe), 719_468) as Times
}

/** The calendar dates of days counted from 1970-01-01 (Hinnant's `civil_from_days`). */
function civilFromDays(days: Times): { year: Times; month: Times; day: Times } {
  const z = add(days, 719_468)
  const era = floor(div(z, 146_097))
  const doe = sub(z, mul(era, 146_097))
  const cycle = add(sub(doe, floor(div(doe, 1460))), sub(floor(div(doe, 36_524)), floor(div(doe, 146_096))))
  const yoe = floor(div(cycle, 365))
  const doy = sub(doe, add(mul(yoe, 365), sub(floor(div(yoe, 4)), floor(div(yoe, 100)))))
  const mp = floor(div(add(mul(doy, 5), 2), 153))
  const month = where(less(mp, 10), add(mp, 3), sub(mp, 9)) as Times
  const day = add(sub(doy, floor(div(add(mul(mp, 153), 2), 5))), 1) as Times
  const year = add(add(yoe, mul(era, 400)), where(lessEqual(month, 2), 1, 0)) as Times
  return { year, month, day }
}

const isLeap = (year: Times): Value =>
  logicalAnd(equal(mod(year, 4), 0), logicalOr(notEqual(mod(year, 100), 0), equal(mod(year, 400), 0)))

const daysInMonth = (year: Times, month: Times): Times => {
  const thirty = logicalOr(logicalOr(equal(month, 4), equal(month, 6)), logicalOr(equal(month, 9), equal(month, 11)))
  return where(equal(month, 2), where(isLeap(year), 29, 28), where(thirty, 30, 31)) as Times
}

/**
 * The parts of times in milliseconds and, for a periodic part, where in its cycle each lies, in [0, 1); the year has no
 * cycle (NaN). A missing time (NaN) has NaN parts. What the parts share (the day, the calendar date) is worked out once.
 */
function partsOf(parts: readonly DatePart[], ms: Times): { value: Times; phase: Times }[] {
  const seconds = floor(div(ms, 1000))
  const days = floor(div(seconds, 86_400)) as Times
  const inDay = sub(seconds, mul(days, 86_400))
  let date: ReturnType<typeof civilFromDays> | undefined
  const calendar = (): ReturnType<typeof civilFromDays> => {
    date ??= civilFromDays(days)
    return date
  }
  const cycle = (value: Value, length: number): { value: Times; phase: Times } => ({
    value: value as Times,
    phase: div(value, length) as Times,
  })
  return parts.map((part) => {
    if (part === 'hour') return cycle(floor(div(inDay, 3600)), 24)
    if (part === 'minute') return cycle(mod(floor(div(inDay, 60)), 60), 60)
    if (part === 'second') return cycle(mod(inDay, 60), 60)
    // 1970-01-01 was a Thursday; Monday is 0.
    if (part === 'dayOfWeek') return cycle(mod(add(days, 3), 7), 7)
    const { year, month, day } = calendar()
    if (part === 'year') return { value: year, phase: fullLike(year, Number.NaN) as Times }
    if (part === 'month') return { value: month, phase: div(sub(month, 1), 12) as Times }
    if (part === 'quarter') {
      const quarter = add(floor(div(sub(month, 1), 3)), 1)
      return { value: quarter as Times, phase: div(sub(quarter, 1), 4) as Times }
    }
    if (part === 'day') return { value: day, phase: div(sub(day, 1), daysInMonth(year, month)) as Times }
    const january = fullLike(year, 1) as Times
    const dayOfYear = add(sub(days, daysFromCivil(year, january, january)), 1)
    return {
      value: dayOfYear as Times,
      phase: div(sub(dayOfYear, 1), where(isLeap(year), 366, 365)) as Times,
    }
  })
}

const ISO = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?)?(?:Z|([+-])(\d{2}):?(\d{2}))?$/

/**
 * ISO 8601 dates and times as days since 1970-01-01 UTC (a time of day is the fraction), ready for
 * {@link datePartsEncoder} with `unit: 'day'`: `YYYY-MM-DD`, optionally followed by `hh:mm[:ss[.fff]]` and `Z` or an
 * offset such as `+02:00`. A missing entry (`null` or empty) is NaN.
 *
 * @param dates - The texts, such as the values of a table's date column.
 * @returns The days `[n]`.
 * @throws OmaiError with code `value` for a text that is not a date.
 * @index function Parse ISO dates into days since 1970.
 * @example
 * ```ts
 * import { epochDays } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(epochDays(['1970-01-02', '2011-01-01', '1970-01-01T12:00'])) // => [1, 14975, 0.5]
 * ```
 */
export function epochDays(dates: readonly (string | null)[]): Tensor<'float64'> {
  // Each text as its year, month, day and seconds into the day (the offset taken off); a missing one as NaNs.
  const fields = dates.map((text, row): number[] => {
    if (text === null || text === '') return [Number.NaN, Number.NaN, Number.NaN, Number.NaN]
    const found = ISO.exec(text)
    if (found === null) throw new OmaiError('value', `epochDays: row ${row} is not an ISO date: ${text}`)
    const [year, month, day, hour, minute, second, sign, offsetHours, offsetMinutes] = found.slice(1)
    const offset = (sign === '-' ? -1 : 1) * (Number(offsetHours ?? 0) * 60 + Number(offsetMinutes ?? 0))
    const [hh, mm, ss] = [Number(hour ?? 0), Number(minute ?? 0), Number(second ?? 0)]
    const clock = hh > 23 || mm > 59 || ss >= 61 ? Number.NaN : (hh * 60 + mm - offset) * 60 + ss
    return [Number(year), Number(month), Number(day), clock]
  })
  const [year, month, day, clock] = unstack(reshape(tensor(fields), [dates.length, 4]), 1) as Times[]
  // A date that is not a date: a month or a day the calendar does not have, or a time of day it does not have.
  const invalid = logicalAnd(
    logicalOr(
      logicalOr(less(month as Times, 1), greater(month as Times, 12)),
      logicalOr(less(day as Times, 1), greater(day as Times, daysInMonth(year as Times, month as Times))),
    ),
    logicalNot(isnan(year as Times)),
  )
  const bad = toFlat(logicalOr(invalid, logicalAnd(isnan(clock as Times), logicalNot(isnan(year as Times))))).indexOf(1)
  if (bad >= 0) throw new OmaiError('value', `epochDays: row ${bad} is not an ISO date: ${dates[bad]}`)
  const start = daysFromCivil(year as Times, month as Times, day as Times)
  return add(start, div(clock as Times, 86_400)) as Tensor<'float64'>
}

/** Hyperparameters of {@link datePartsEncoder}. */
export interface DatePartsHyper {
  /** The parts made from every time column, in order (default year, month, day, weekday and hour). */
  readonly parts: readonly DatePart[]
  /** What the times count since 1970-01-01 UTC (default seconds). */
  readonly unit: TimeUnit
  /** Give each periodic part as its sine and cosine around the cycle (default false); the year stays a number. */
  readonly cyclical: boolean
}

/** Parameters of a fitted date-parts encoder. */
export type DatePartsParams = {
  readonly nFeatures: number
  readonly parts: DatePart[]
  readonly unit: TimeUnit
  readonly cyclical: boolean
}

const PARTS: readonly DatePart[] = [
  'year',
  'quarter',
  'month',
  'day',
  'dayOfWeek',
  'dayOfYear',
  'hour',
  'minute',
  'second',
]

/**
 * Turn columns of times into columns of date parts: months from 1, weekdays from Monday as 0, days of the year from 1.
 * With `cyclical`, a periodic part becomes the sine and cosine of its place in the cycle (month `(m - 1) / 12`, day of
 * the month over that month's length, day of the year over that year's). A missing time gives missing parts. Nothing is
 * learned but the number of columns. Use it on the time columns of a table with `columnTransformer`.
 * `withObservables` can report `query/parts`, the parts before they are put on the circle.
 *
 * @param hyper - `parts`, the `unit` of the times (default `'s'`) and `cyclical`.
 * @returns The estimator.
 * @throws OmaiError with code `value` for an unknown part or unit.
 * @concept feature-engineering
 * @index estimator Year, month, weekday and hour from times.
 * @example
 * ```ts
 * import { datePartsEncoder, epochDays } from 'omai-engine/learn/preprocessing'
 * import { reshape, toArray } from 'omai-engine/tensor'
 * const x = reshape(epochDays(['2026-12-17T18:30']), [1, 1])
 * const e = datePartsEncoder({ unit: 'day', parts: ['year', 'month', 'dayOfWeek', 'hour'] }).fit({ x })
 * toArray(e.transform(x)) // => [[2026, 12, 3, 18]]
 * e.featureNamesOut(['seen']) // => ['seen_year', 'seen_month', 'seen_dayOfWeek', 'seen_hour']
 * ```
 */
export function datePartsEncoder(
  hyper: Partial<DatePartsHyper> = {},
): EncoderEstimator<DatePartsHyper, DatePartsParams, PartsPredictChannels, TimeVerbs> {
  checkOptions('date-parts-encoder', hyper, { parts: 'any', unit: ['day', 's', 'ms'], cyclical: 'boolean' })
  type Hyper = DatePartsHyper & Readonly<Record<string, unknown>>
  const chosen = {
    parts: hyper.parts ?? ['year', 'month', 'day', 'dayOfWeek', 'hour'],
    unit: hyper.unit ?? 's',
    cyclical: hyper.cyclical ?? false,
  } as Hyper
  const label = 'datePartsEncoder'
  return observableEstimator<Hyper, DatePartsParams, TimeVerbs, TransformerAnswers, NoChannels, PartsPredictChannels>(
    {
      name: 'date-parts-encoder',
      kind: 'transformer',
      defaults: chosen,
      channels: { fit: NO_CHANNELS, predict: PARTS_PREDICT },
      hyperSpace: () => dict({}),
      fit: (data, h) => {
        const unknown = h.parts.find((part) => !PARTS.includes(part))
        if (unknown !== undefined || h.parts.length === 0)
          throw new OmaiError('value', `${label}: parts are ${PARTS.join(', ')}; not ${unknown ?? 'none'}`)
        if (MS[h.unit] === undefined) throw new OmaiError('value', `${label}: unit is day, s or ms, not ${h.unit}`)
        const m = matrixView(data.x, label, { allowNaN: true })
        return { nFeatures: m.d, parts: [...h.parts], unit: h.unit, cyclical: h.cyclical }
      },
      chain: (p) => {
        const widths = p.parts.map((part) => (p.cyclical && part !== 'year' ? 2 : 1))
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, label, { allowNaN: true, nFeatures: p.nFeatures }))
          // Every part of every time, as `[rows, columns]` for each part, with its place in the cycle beside it.
          const found = step('found', () => {
            const ms = floor(add(mul(fromView(rows()), MS[p.unit]), 0.5)) as Times
            return partsOf(p.parts, ms)
          })
          // The parts of each column together, `[rows, columns x parts]`.
          const values = step('values', () => {
            const stacked = stack(
              found().map((part) => part.value),
              2,
            )
            return reshape(stacked, [rows().n, p.nFeatures * p.parts.length]) as Tensor<'float64'>
          })
          const transformed = step('transformed', () => {
            if (!p.cyclical) return values() as Tensor
            // A periodic part is the sine and cosine of its turn; a number stays one.
            const columns = found().map((part, t) => {
              if (widths[t] === 1) return stack([part.value], 2)
              const angle = mul(part.phase, 2 * Math.PI)
              return stack([sin(angle), cos(angle)], 2)
            })
            const width = widths.reduce((a, b) => a + b, 0)
            return reshape(concat(columns, 2), [rows().n, p.nFeatures * width]) as Tensor
          })
          return {
            answers: { transformed },
            channels: { 'query/parts': step('query/parts', () => ({ values: values() })) },
          }
        }
      },
      verbs: (p, _h, chain) => ({
        nFeaturesIn: p.nFeatures,
        transform: (x) => chain(x).answers.transformed(),
        featureNamesOut: (input) =>
          inputNames(p.nFeatures, input, label).flatMap((name) =>
            p.parts.flatMap((part) =>
              p.cyclical && part !== 'year' ? [`${name}_${part}_sin`, `${name}_${part}_cos`] : [`${name}_${part}`],
            ),
          ),
      }),
    },
    chosen,
  ) as EncoderEstimator<DatePartsHyper, DatePartsParams, PartsPredictChannels, TimeVerbs>
}

/** The verbs of a fitted date-parts encoder. */
export interface TimeVerbs {
  readonly transform: (x: TensorLike) => Tensor
  readonly nFeaturesIn: number
  readonly featureNamesOut: (input?: readonly string[]) => string[]
}

/** The verbs of a fitted cyclical encoder. */
export interface CyclicalVerbs extends TimeVerbs {
  readonly inverseTransform: (x: TensorLike) => Tensor
}

/** Hyperparameters of {@link cyclicalEncoder}. */
export interface CyclicalEncoderHyper {
  /** The period of each column, or one period for all of them; a column with `null` passes through unchanged. */
  readonly periods: number | readonly (number | null)[]
}

/** Parameters of a fitted cyclical encoder. */
export type CyclicalEncoderParams = { readonly periods: (number | null)[] }

/**
 * Put periodic columns on a circle: a value `v` of period `P` becomes `sin(2 pi v / P)` and `cos(2 pi v / P)`, so values a
 * whole period apart agree and the two ends of the cycle are neighbours (24 for an hour, 7 for a weekday, 360 for a
 * bearing). `inverseTransform` gives the value back within one period. `withObservables` can report `query/phase`, the
 * fraction of its cycle each value has passed.
 *
 * @param hyper - `periods`: one for every column, or one per column with `null` for a column left as it is.
 * @returns The estimator.
 * @throws OmaiError with code `value` for a period that is not positive; `shape` when there is not one per column.
 * @concept feature-engineering
 * @index estimator Sine and cosine features of periodic columns.
 * @example
 * ```ts
 * import { cyclicalEncoder } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const e = cyclicalEncoder({ periods: [24, null] }).fit({ x: [[0, 5]] })
 * toArray(e.transform([[6, 5]])).map((r) => r.map((v) => Math.round(v))) // => [[1, 0, 5]]
 * toArray(e.inverseTransform([[0, -1, 5]])) // => [[12, 5]]
 * ```
 */
export function cyclicalEncoder(
  hyper: Partial<CyclicalEncoderHyper> = {},
): EncoderEstimator<CyclicalEncoderHyper, CyclicalEncoderParams, PhasePredictChannels, CyclicalVerbs> {
  checkOptions('cyclical-encoder', hyper, { periods: 'any' })
  type Hyper = CyclicalEncoderHyper & Readonly<Record<string, unknown>>
  const chosen = { periods: hyper.periods ?? 24 } as Hyper
  const label = 'cyclicalEncoder'
  return observableEstimator<
    Hyper,
    CyclicalEncoderParams,
    CyclicalVerbs,
    TransformerAnswers,
    NoChannels,
    PhasePredictChannels
  >(
    {
      name: 'cyclical-encoder',
      kind: 'transformer',
      defaults: chosen,
      channels: { fit: NO_CHANNELS, predict: PHASE_PREDICT },
      hyperSpace: () => dict({}),
      fit: (data, h) => {
        const d = matrixView(data.x, label, { allowNaN: true }).d
        const periods = typeof h.periods === 'number' ? toFlat(full([d], h.periods)) : h.periods
        if (periods.length !== d) throw new OmaiError('shape', `${label}: ${periods.length} periods for ${d} columns`)
        const bad = periods.find((period) => period !== null && !(period > 0 && Number.isFinite(period)))
        if (bad !== undefined) throw new OmaiError('value', `${label}: a period must be positive, not ${bad}`)
        return { periods: [...periods] }
      },
      chain: (p) => {
        const d = p.periods.length
        const periodic = p.periods.flatMap((period, j) => (period === null ? [] : [j]))
        const order = p.periods.flatMap((period, j) => {
          const t = periodic.indexOf(j)
          return period === null ? [j] : [d + 2 * t, d + 2 * t + 1]
        })
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, label, { allowNaN: true, nFeatures: d }))
          // The fraction of its cycle each periodic value has passed, `[rows, periodic columns]`.
          const phase = step('phase', () => {
            const turns = div(take(fromView(rows()), periodic, 1), tensor(periodic.map((j) => p.periods[j] as number)))
            return sub(turns, floor(turns)) as Tensor<'float64'>
          })
          const transformed = step('transformed', () => {
            const angle = mul(phase(), 2 * Math.PI)
            const pairs = reshape(stack([sin(angle), cos(angle)], 2), [rows().n, 2 * periodic.length])
            // The numbers as they came, then the pairs; `order` is where each output column is among them.
            return take(concat([fromView(rows()), pairs], 1), order, 1) as Tensor
          })
          return {
            answers: { transformed },
            channels: { 'query/phase': step('query/phase', () => ({ values: phase() })) },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const d = p.periods.length
        const width = d + p.periods.filter((period) => period !== null).length
        return {
          nFeaturesIn: d,
          transform: (x) => chain(x).answers.transformed(),
          inverseTransform: (x) => {
            const values = fromView(matrixView(x, label, { allowNaN: true, nFeatures: width }))
            // Each column is read back from its place: one number, or the sine and cosine that follow it.
            let at = 0
            const columns = p.periods.map((period) => {
              if (period === null || period === undefined) return take(values, [at++], 1)
              const turns = div(arctan2(take(values, [at], 1), take(values, [at + 1], 1)), 2 * Math.PI)
              at += 2
              return mul(sub(turns, floor(turns)), period)
            })
            return concat(columns, 1) as Tensor
          },
          featureNamesOut: (input) =>
            inputNames(d, input, label).flatMap((name, j) =>
              p.periods[j] === null ? [name] : [`${name}_sin`, `${name}_cos`],
            ),
        }
      },
    },
    chosen,
  ) as EncoderEstimator<CyclicalEncoderHyper, CyclicalEncoderParams, PhasePredictChannels, CyclicalVerbs>
}
