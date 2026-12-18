/**
 * The shape survival analysis starts from: right-censored observations (a time and whether the event was seen or the
 * subject was lost), validated once and read as typed arrays, with the table of distinct event times (subjects at
 * risk, events, censorings) that the Kaplan-Meier and Nelson-Aalen estimators, the log-rank tests and the Cox
 * partial likelihood all run over.
 */

import { OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'

/** Right-censored survival data: `event[i]` is 1 when the event was seen at `time[i]` and 0 when the subject was censored. */
export interface SurvivalSample {
  readonly n: number
  readonly time: Float64Array
  readonly event: Uint8Array
}

/**
 * Validate and read survival times and event indicators.
 *
 * @param time - The times, finite and non-negative.
 * @param event - Event indicators (1 or true: seen, 0 or false: censored); omitted means every event was seen.
 * @param name - The caller, for error messages.
 * @returns The sample.
 * @throws OmaiError with code `value` for a length mismatch, a negative or non-finite time, or an indicator that is not 0 or 1.
 * @example
 * ```ts
 * import { survivalSample } from 'omai-engine/survival'
 * Array.from(survivalSample([2, 3, 5], [1, 0, 1]).event) // => [1, 0, 1]
 * ```
 */
export function survivalSample(time: TensorLike, event?: TensorLike, name = 'survivalSample'): SurvivalSample {
  const t = Float64Array.from(toFlat(asTensor(time)))
  const n = t.length
  if (n === 0) throw new OmaiError('value', `${name}: needs at least one observation`)
  for (let i = 0; i < n; i++) {
    const v = t[i] ?? Number.NaN
    if (!Number.isFinite(v) || v < 0)
      throw new OmaiError('value', `${name}: time ${i} must be finite and >= 0, got ${v}`)
  }
  const e = new Uint8Array(n)
  if (event === undefined) e.fill(1)
  else {
    const raw = toFlat(asTensor(event))
    if (raw.length !== n) throw new OmaiError('shape', `${name}: ${raw.length} event indicators for ${n} times`)
    for (let i = 0; i < n; i++) {
      const v = raw[i]
      if (v !== 0 && v !== 1) throw new OmaiError('value', `${name}: event ${i} must be 0 or 1, got ${String(v)}`)
      e[i] = v
    }
  }
  return { n, time: t, event: e }
}

/**
 * Validate and read the entry times of late-entering (left-truncated) observations: a subject is at risk only over
 * `(entry, time]`, so every entry must be finite, non-negative and before the subject's time.
 *
 * @param entry - The entry time of each subject.
 * @param sample - The sample they belong to.
 * @param name - The caller, for error messages.
 * @returns The entry times.
 * @throws OmaiError with code `shape` for a length mismatch and `value` for a negative, non-finite or too late entry.
 * @example
 * ```ts
 * import { entryTimes, survivalSample } from 'omai-engine/survival'
 * Array.from(entryTimes([0, 1], survivalSample([2, 3]), 'demo')) // => [0, 1]
 * ```
 */
export function entryTimes(entry: TensorLike, sample: SurvivalSample, name = 'entryTimes'): Float64Array {
  const e = Float64Array.from(toFlat(asTensor(entry)))
  if (e.length !== sample.n) throw new OmaiError('shape', `${name}: ${e.length} entry times for ${sample.n} times`)
  for (let i = 0; i < e.length; i++) {
    const v = e[i] ?? Number.NaN
    const t = sample.time[i] ?? 0
    if (!(Number.isFinite(v) && v >= 0 && v < t))
      throw new OmaiError('value', `${name}: entry ${i} must be in [0, time), got ${v} with time ${t}`)
  }
  return e
}

/** The subjects ordered by time, and the table of distinct event times. */
export interface EventTable {
  /** Distinct times at which at least one event was seen, ascending. */
  readonly time: Float64Array
  /** Subjects at risk just before this time: not yet gone, and (with late entry) already entered. */
  readonly atRisk: Float64Array
  /** Events at this time. */
  readonly events: Float64Array
  /** Censorings in `[time, next event time)`: those leaving the risk set before the next event. */
  readonly censored: Float64Array
  /** Censorings before the first event time. */
  readonly censoredBefore: number
}

/**
 * The table of distinct event times: how many were at risk, how many events, how many censored until the next one.
 *
 * @param sample - The sample.
 * @param entry - Entry times of late-entering subjects (from {@link entryTimes}); omitted: all at risk from the start.
 * @returns The table.
 * @index function The table of distinct event times.
 * @example
 * ```ts
 * import { eventTable, survivalSample } from 'omai-engine/survival'
 * const t = eventTable(survivalSample([1, 2, 2, 3, 4], [1, 1, 0, 1, 0]))
 * Array.from(t.atRisk) // => [5, 4, 2]
 * Array.from(t.events) // => [1, 1, 1]
 * Array.from(t.censored) // => [0, 1, 1]
 * ```
 */
export function eventTable(sample: SurvivalSample, entry?: Float64Array): EventTable {
  const entered = entry === undefined ? undefined : Float64Array.from(entry).sort()
  const order = Array.from({ length: sample.n }, (_, i) => i).sort(
    (a, b) => (sample.time[a] ?? 0) - (sample.time[b] ?? 0),
  )
  const time: number[] = []
  const atRisk: number[] = []
  const events: number[] = []
  const censored: number[] = []
  let censoredBefore = 0
  let i = 0
  // Entries strictly before the current time (the times ascend, so this only moves forward).
  let arrived = 0
  while (i < sample.n) {
    const t = sample.time[order[i] ?? 0] ?? 0
    let d = 0
    let c = 0
    let j = i
    while (j < sample.n && (sample.time[order[j] ?? 0] ?? 0) === t) {
      if (sample.event[order[j] ?? 0] === 1) d++
      else c++
      j++
    }
    while (entered !== undefined && arrived < entered.length && (entered[arrived] as number) < t) arrived++
    if (d > 0) {
      time.push(t)
      // Those entered before t, less those already gone (every one of which had entered).
      atRisk.push((entered === undefined ? sample.n : arrived) - i)
      events.push(d)
      censored.push(c)
    } else if (time.length === 0) censoredBefore += c
    else censored[censored.length - 1] = (censored[censored.length - 1] ?? 0) + c
    i = j
  }
  return {
    time: Float64Array.from(time),
    atRisk: Float64Array.from(atRisk),
    events: Float64Array.from(events),
    censored: Float64Array.from(censored),
    censoredBefore,
  }
}
