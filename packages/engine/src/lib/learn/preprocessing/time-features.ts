/**
 * Features from times: the parts of a date (year, month, day, weekday, hour, ...) and the pairs of sine and cosine that
 * put a periodic value on a circle, so December sits beside January and 23:00 beside midnight. A time is a number, days,
 * seconds or milliseconds since 1970-01-01 UTC; `epochDays` makes one from ISO date text, such as a table's date column.
 * The calendar is the proleptic Gregorian one, computed directly, with no time zones.
 */

import { OmaiError } from '../../base/index.ts'
import { dict } from '../../space/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../../tensor/index.ts'
import { inputNames } from '../_shared.ts'
import { NO_CHANNELS, type NoChannels, type TransformerAnswers } from '../bases/observable.ts'
import { observableEstimator } from '../bases/observable-direct.ts'
import { fromView, matrixView } from '../validation.ts'
import { PARTS_PREDICT, type PartsPredictChannels, PHASE_PREDICT, type PhasePredictChannels } from './channels.ts'
import type { EncoderEstimator } from './encoders.ts'

/** A part of a date and time. */
export type DatePart = 'year' | 'quarter' | 'month' | 'day' | 'dayOfWeek' | 'dayOfYear' | 'hour' | 'minute' | 'second'

/** What a time counts since 1970-01-01 UTC. */
export type TimeUnit = 'day' | 's' | 'ms'

const MS: Readonly<Record<TimeUnit, number>> = { day: 86_400_000, s: 1000, ms: 1 }

/** The days from 1970-01-01 to a calendar date (Hinnant's `days_from_civil`). */
function daysFromCivil(year: number, month: number, day: number): number {
  const y = month <= 2 ? year - 1 : year
  const era = Math.floor(y / 400)
  const yoe = y - era * 400
  const doy = Math.floor((153 * (month > 2 ? month - 3 : month + 9) + 2) / 5) + day - 1
  const doe = yoe * 365 + Math.floor(yoe / 4) - Math.floor(yoe / 100) + doy
  return era * 146_097 + doe - 719_468
}

/** The calendar date of a day counted from 1970-01-01 (Hinnant's `civil_from_days`). */
function civilFromDays(days: number): { year: number; month: number; day: number } {
  const z = days + 719_468
  const era = Math.floor(z / 146_097)
  const doe = z - era * 146_097
  const yoe = Math.floor((doe - Math.floor(doe / 1460) + Math.floor(doe / 36_524) - Math.floor(doe / 146_096)) / 365)
  const doy = doe - (365 * yoe + Math.floor(yoe / 4) - Math.floor(yoe / 100))
  const mp = Math.floor((5 * doy + 2) / 153)
  const month = mp < 10 ? mp + 3 : mp - 9
  return { year: yoe + era * 400 + (month <= 2 ? 1 : 0), month, day: doy - Math.floor((153 * mp + 2) / 5) + 1 }
}

const isLeap = (year: number): boolean => year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0)

const daysInMonth = (year: number, month: number): number =>
  month === 2 ? (isLeap(year) ? 29 : 28) : [4, 6, 9, 11].includes(month) ? 30 : 31

/** A date part of a time and, for a periodic part, where in its cycle it lies, in [0, 1). */
function partOf(part: DatePart, ms: number): [number, number | undefined] {
  const seconds = Math.floor(ms / 1000)
  const days = Math.floor(seconds / 86_400)
  const inDay = seconds - days * 86_400
  if (part === 'hour') {
    const hour = Math.floor(inDay / 3600)
    return [hour, hour / 24]
  }
  if (part === 'minute') {
    const minute = Math.floor(inDay / 60) % 60
    return [minute, minute / 60]
  }
  if (part === 'second') return [inDay % 60, (inDay % 60) / 60]
  if (part === 'dayOfWeek') {
    // 1970-01-01 was a Thursday; Monday is 0.
    const weekday = (((days + 3) % 7) + 7) % 7
    return [weekday, weekday / 7]
  }
  const { year, month, day } = civilFromDays(days)
  if (part === 'year') return [year, undefined]
  if (part === 'month') return [month, (month - 1) / 12]
  if (part === 'quarter') {
    const quarter = Math.floor((month - 1) / 3) + 1
    return [quarter, (quarter - 1) / 4]
  }
  if (part === 'day') return [day, (day - 1) / daysInMonth(year, month)]
  const dayOfYear = days - daysFromCivil(year, 1, 1) + 1
  return [dayOfYear, (dayOfYear - 1) / (isLeap(year) ? 366 : 365)]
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
  const out = Float64Array.from(dates, (text, row) => {
    if (text === null || text === '') return Number.NaN
    const found = ISO.exec(text)
    const [year, month, day, hour, minute, second, sign, offsetHours, offsetMinutes] = (found ?? []).slice(1)
    const [y, m, d] = [Number(year), Number(month), Number(day)]
    const [hh, mm, ss] = [Number(hour ?? 0), Number(minute ?? 0), Number(second ?? 0)]
    if (found === null || m < 1 || m > 12 || d < 1 || d > daysInMonth(y, m) || hh > 23 || mm > 59 || ss >= 61)
      throw new OmaiError('value', `epochDays: row ${row} is not an ISO date: ${text}`)
    const offset = (sign === '-' ? -1 : 1) * (Number(offsetHours ?? 0) * 60 + Number(offsetMinutes ?? 0))
    return daysFromCivil(y, m, d) + ((hh * 60 + mm - offset) * 60 + ss) / 86_400
  })
  return fromStorage(out, [dates.length], 'float64') as Tensor<'float64'>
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
        const width = widths.reduce((a, b) => a + b, 0)
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, label, { allowNaN: true, nFeatures: p.nFeatures }))
          // Every part of every time, [rows, columns x parts], with its place in the cycle beside it.
          const found = step('found', () => {
            const { n, data } = rows()
            const k = p.nFeatures * p.parts.length
            const values = new Float64Array(n * k).fill(Number.NaN)
            const phases = new Float64Array(n * k).fill(Number.NaN)
            for (let i = 0; i < n; i++)
              for (let j = 0; j < p.nFeatures; j++) {
                const ms = Math.round((data[i * p.nFeatures + j] as number) * MS[p.unit])
                if (Number.isNaN(ms)) continue
                for (const [t, part] of p.parts.entries()) {
                  const [value, phase] = partOf(part, ms)
                  values[i * k + j * p.parts.length + t] = value
                  phases[i * k + j * p.parts.length + t] = phase ?? Number.NaN
                }
              }
            return { values, phases, k }
          })
          const transformed = step('transformed', () => {
            const n = rows().n
            const { values, phases, k } = found()
            if (!p.cyclical) return fromStorage(values.slice(), [n, k], 'float64') as Tensor
            const out = new Float64Array(n * p.nFeatures * width)
            let at = 0
            for (let i = 0; i < n; i++)
              for (let c = 0; c < k; c++) {
                const cell = i * k + c
                if (widths[c % p.parts.length] === 1) out[at++] = values[cell] as number
                else {
                  out[at++] = Math.sin(2 * Math.PI * (phases[cell] as number))
                  out[at++] = Math.cos(2 * Math.PI * (phases[cell] as number))
                }
              }
            return fromStorage(out, [n, p.nFeatures * width], 'float64') as Tensor
          })
          return {
            answers: { transformed },
            channels: {
              'query/parts': step('query/parts', () => ({
                values: fromStorage(found().values.slice(), [rows().n, found().k], 'float64') as Tensor<'float64'>,
              })),
            },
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
        const periods = typeof h.periods === 'number' ? Array.from({ length: d }, () => h.periods as number) : h.periods
        if (periods.length !== d) throw new OmaiError('shape', `${label}: ${periods.length} periods for ${d} columns`)
        const bad = periods.find((period) => period !== null && !(period > 0 && Number.isFinite(period)))
        if (bad !== undefined) throw new OmaiError('value', `${label}: a period must be positive, not ${bad}`)
        return { periods: [...periods] }
      },
      chain: (p) => {
        const d = p.periods.length
        const periodic = p.periods.flatMap((period, j) => (period === null ? [] : [j]))
        const width = d + periodic.length
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, label, { allowNaN: true, nFeatures: d }))
          const phase = step('phase', () => {
            const { n, data } = rows()
            const out = new Float64Array(n * periodic.length)
            for (let i = 0; i < n; i++)
              for (const [t, j] of periodic.entries()) {
                const turns = (data[i * d + j] as number) / (p.periods[j] as number)
                out[i * periodic.length + t] = turns - Math.floor(turns)
              }
            return out
          })
          const transformed = step('transformed', () => {
            const { n, data } = rows()
            const out = new Float64Array(n * width)
            let at = 0
            for (let i = 0; i < n; i++) {
              let t = 0
              for (let j = 0; j < d; j++) {
                if (p.periods[j] === null) out[at++] = data[i * d + j] as number
                else {
                  const angle = 2 * Math.PI * (phase()[i * periodic.length + t++] as number)
                  out[at++] = Math.sin(angle)
                  out[at++] = Math.cos(angle)
                }
              }
            }
            return fromStorage(out, [n, width], 'float64') as Tensor
          })
          return {
            answers: { transformed },
            channels: {
              'query/phase': step('query/phase', () => ({
                values: fromStorage(phase().slice(), [rows().n, periodic.length], 'float64') as Tensor<'float64'>,
              })),
            },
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
            const m = matrixView(x, label, { allowNaN: true, nFeatures: width })
            const out = new Float64Array(m.n * d)
            for (let i = 0; i < m.n; i++) {
              let at = i * width
              for (let j = 0; j < d; j++) {
                const period = p.periods[j]
                if (period === null || period === undefined) out[i * d + j] = m.data[at++] as number
                else {
                  const turns = Math.atan2(m.data[at] as number, m.data[at + 1] as number) / (2 * Math.PI)
                  at += 2
                  out[i * d + j] = (turns - Math.floor(turns)) * period
                }
              }
            }
            return fromView({ data: out, n: m.n, d })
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
