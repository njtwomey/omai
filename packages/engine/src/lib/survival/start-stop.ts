/**
 * Covariates that change over time, as start-stop rows. A subject is followed over `(entry, time]`; each change of its
 * covariates starts a new row, so that within a row they are constant, and only the last row carries the event.
 * `startStopRows` builds the rows from the follow-up and a list of changes, `coxData` takes them with their `entry`
 * and `id`, and `coxPredictSurvivalChanging` is the survival curve of a subject whose covariates change on the way.
 */

import { OmaiError } from '../base/index.ts'
import {
  asTensor,
  concat,
  exp,
  expandDims,
  matmul,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import type { CoxFit } from './cox.ts'
import { entryTimes, survivalSample } from './data.ts'

/** Each subject's follow-up: what `startStopRows` splits. */
export interface FollowUp {
  /** When each subject's follow-up ends. */
  readonly time: TensorLike
  /** 1 where it ends with the event (omitted: all events). */
  readonly event?: TensorLike
  /** When each subject comes under observation (omitted: time 0). */
  readonly entry?: TensorLike
  /** Covariates that do not change `[subjects, p]`; they become the first columns of every row. */
  readonly x?: TensorLike
}

/** Changes of the covariates: from `time[k]` on, subject `id[k]` has the values `x[k]`. */
export interface CovariateChanges {
  /** The subject, as its index in the follow-up. */
  readonly id: TensorLike
  /** When the values start to hold. */
  readonly time: TensorLike
  /** The values `[changes, q]` (a vector is one covariate). */
  readonly x: TensorLike
}

/** Start-stop rows: subject by subject, in time order. */
export interface StartStopRows {
  /** The subject of each row `[rows]`. */
  readonly id: Tensor
  /** The row covers `(entry, time]` `[rows]`. */
  readonly entry: Tensor
  readonly time: Tensor
  /** 1 in the row that ends with the event `[rows]`. */
  readonly event: Tensor
  /** The covariates in force over the row `[rows, p + q]`: the fixed ones, then the changing ones. */
  readonly x: Tensor
}

/** A matrix of values (a vector is one column). */
function matrix(x: TensorLike): Tensor {
  const t = asTensor(x) as Tensor
  return t.shape.length === 1 ? (expandDims(t, 1) as Tensor) : t
}

/** Throw unless a matrix of values has a row per thing. */
function checkRows(values: Tensor, rows: number, who: string): void {
  if ((values.shape[0] ?? 0) !== rows)
    throw new OmaiError('shape', `${who}: ${values.shape[0] ?? 0} rows of values for ${rows}`)
}

/**
 * Split each subject's follow-up at the changes of its covariates. A row covers `(entry, time]` and holds the values of
 * the latest change at or before its start; a change at or after the end of follow-up is never seen, and when a subject
 * has two changes at one time the later in the list holds.
 *
 * @param subjects - Each subject's `time`, `event`, `entry` and fixed covariates.
 * @param changes - The changes: whose, from when, and the new values.
 * @returns The rows, ready for `coxData(time, event, x, { entry, id })`.
 * @throws OmaiError with code `value` when a subject has no values at its entry or a change names no subject, and
 *   `shape` when the lengths disagree.
 * @index function Start-stop rows from follow-up times and covariate changes.
 * @example
 * ```ts
 * import { startStopRows } from 'omai-engine/survival'
 * // Subject 0 starts a treatment at time 3; subject 1 never does.
 * const rows = startStopRows({ time: [8, 5], event: [1, 0] }, { id: [0, 0, 1], time: [0, 3, 0], x: [0, 1, 0] })
 * Array.from(rows.id.data) // => [0, 0, 1]
 * Array.from(rows.entry.data) // => [0, 3, 0]
 * Array.from(rows.time.data) // => [3, 8, 5]
 * Array.from(rows.event.data) // => [0, 1, 0]
 * ```
 */
export function startStopRows(subjects: FollowUp, changes: CovariateChanges): StartStopRows {
  const sample = survivalSample(subjects.time, subjects.event, 'startStopRows')
  const n = sample.n
  const entry =
    subjects.entry === undefined
      ? (zeros([n]).data as Float64Array)
      : entryTimes(subjects.entry, sample, 'startStopRows')
  if (subjects.x !== undefined) checkRows(matrix(subjects.x), n, 'startStopRows')
  const whose = toFlat(asTensor(changes.id))
  const when = toFlat(asTensor(changes.time))
  if (when.length !== whose.length)
    throw new OmaiError('shape', `startStopRows: ${when.length} change times for ${whose.length} ids`)
  checkRows(matrix(changes.x), whose.length, 'startStopRows')
  const ofSubject = new Map<number, number[]>()
  for (let k = 0; k < whose.length; k++) {
    const subject = whose[k] as number
    if (!(Number.isInteger(subject) && subject >= 0 && subject < n))
      throw new OmaiError('value', `startStopRows: change ${k} is of subject ${subject}, of ${n} subjects`)
    if (!Number.isFinite(when[k])) throw new OmaiError('value', `startStopRows: change ${k} has no finite time`)
    const list = ofSubject.get(subject)
    if (list === undefined) ofSubject.set(subject, [k])
    else list.push(k)
  }
  const id: number[] = []
  const from: number[] = []
  const to: number[] = []
  const event: number[] = []
  /** The change in force over each row. */
  const inForce: number[] = []
  for (let i = 0; i < n; i++) {
    const own = (ofSubject.get(i) ?? []).sort((a, b) => (when[a] as number) - (when[b] as number) || a - b)
    const start = entry[i] as number
    const end = sample.time[i] as number
    let k = 0
    let current: number | undefined
    while (k < own.length && (when[own[k] as number] as number) <= start) current = own[k++]
    if (current === undefined)
      throw new OmaiError('value', `startStopRows: subject ${i} has no covariate value at its entry, time ${start}`)
    let lower = start
    const close = (upper: number, ends: number): void => {
      id.push(i)
      from.push(lower)
      to.push(upper)
      event.push(ends)
      inForce.push(current as number)
      lower = upper
    }
    for (; k < own.length && (when[own[k] as number] as number) < end; k++) {
      const change = own[k] as number
      if ((when[change] as number) > lower) close(when[change] as number, 0)
      current = change
    }
    close(end, sample.event[i] as number)
  }
  const varying = take(matrix(changes.x), inForce, 0)
  const x = subjects.x === undefined ? varying : concat([take(matrix(subjects.x), id, 0), varying], 1)
  return { id: tensor(id), entry: tensor(from), time: tensor(to), event: tensor(event), x }
}

/** A covariate path: from `from[k]` on, until the next one, the covariates are `x[k]`. */
export interface CovariatePath {
  /** When each set of values starts, increasing `[k]`. */
  readonly from: TensorLike
  /** The values `[k, p]` (a vector is one covariate). */
  readonly x: TensorLike
}

/**
 * The survival curve of a subject whose covariates change: `S(t) = exp(-sum_{t_j <= t} dH0(t_j) exp(x(t_j) beta))`
 * over the event times `t_j` after `from[0]`, with `x(t_j)` the values in force just before `t_j`. It is the
 * probability of being event-free at `t` for a subject who is event-free at `from[0]`; the last values hold on after
 * the last change.
 *
 * @param fit - The fit.
 * @param path - When the values change and what they are.
 * @param times - The times.
 * @param stratum - The stratum (default 0).
 * @returns `S(t)` for each time.
 * @throws OmaiError with code `value` for starts that do not increase, and `shape` when a row does not have a value per
 *   coefficient.
 * @index function Survival curve under a Cox model with covariates that change.
 * @example
 * ```ts
 * import { coxData, coxPh, coxPredictSurvival, coxPredictSurvivalChanging } from 'omai-engine/survival'
 * const fit = coxPh(coxData([1, 2, 3, 4], [1, 1, 1, 0], [0.2, 0.9, 0.4, 1.3]))
 * const steady = coxPredictSurvival(fit, [0.5], [3])[0]
 * const along = coxPredictSurvivalChanging(fit, { from: [0], x: [0.5] }, [3])[0]
 * Math.abs(along - steady) < 1e-12 // => true
 * ```
 */
export function coxPredictSurvivalChanging(
  fit: Pick<CoxFit, 'baseline' | 'beta'>,
  path: CovariatePath,
  times: ArrayLike<number>,
  stratum = 0,
): number[] {
  const from = toFlat(asTensor(path.from))
  const k = from.length
  const values = matrix(path.x)
  checkRows(values, k, 'coxPredictSurvivalChanging')
  const p = fit.beta.length
  if ((values.shape[1] ?? 0) !== p)
    throw new OmaiError('shape', `coxPredictSurvivalChanging: ${values.shape[1] ?? 0} values for ${p} coefficients`)
  for (let i = 1; i < k; i++)
    if (!((from[i] as number) > (from[i - 1] as number)))
      throw new OmaiError('value', 'coxPredictSurvivalChanging: the starts must increase')
  const risk = toFlat(exp(matmul(values, tensor(Array.from(fit.beta)))) as Tensor)
  const baseline = fit.baseline.find((b) => b.stratum === stratum)
  if (baseline === undefined) return Array.from(times, () => Number.NaN)
  return Array.from(times, (t) => {
    let hazard = 0
    let before = 0
    let segment = 0
    for (let j = 0; j < baseline.time.length; j++) {
      const at = baseline.time[j] as number
      if (at > t) break
      const total = baseline.cumulativeHazard[j] as number
      const step = total - before
      before = total
      if (!(at > (from[0] as number))) continue
      while (segment + 1 < k && (from[segment + 1] as number) < at) segment++
      hazard += step * (risk[segment] as number)
    }
    return Math.exp(-hazard)
  })
}
