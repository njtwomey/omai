/**
 * Competing risks: when a subject can fail from one of several causes and failing from one removes the others, the
 * share of subjects failed from a cause by time `t` is its cumulative incidence, not one minus a Kaplan-Meier curve that
 * treats the other causes as censoring. `cumulativeIncidence` is the Aalen-Johansen estimate of it for every cause,
 * which with the all-cause survival adds up to one at every time.
 */

import { argsortOf, OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { survivalSample } from './data.ts'

/** The Aalen-Johansen estimate of the cumulative incidence of every cause. */
export interface CumulativeIncidence {
  /** The distinct times at which at least one failure from any cause was seen, ascending. */
  readonly time: readonly number[]
  /** `incidence[c - 1][k]`: the estimate of `F_c(t)` from `time[k]` on. */
  readonly incidence: readonly (readonly number[])[]
  /** The all-cause Kaplan-Meier survival from each time on (`1 - sum_c F_c`). */
  readonly survival: readonly number[]
  /** Subjects at risk just before each time. */
  readonly atRisk: readonly number[]
  /** `events[c - 1][k]`: failures from cause `c` at each time. */
  readonly events: readonly (readonly number[])[]
}

/**
 * The Aalen-Johansen estimator of the cumulative incidence of each cause: `F_c(t) = sum_{t_j <= t} S(t_j-) d_cj / n_j`,
 * with `S` the Kaplan-Meier survival of the time to failure from any cause, `n_j` the number at risk and `d_cj` the
 * failures from cause `c` at `t_j`. Subjects with cause 0 are censored. With one cause it is one minus the Kaplan-Meier
 * curve; with several, the curves of the causes and the survival add up to one.
 *
 * @param time - Observed times.
 * @param cause - The cause that ended each subject's follow-up: 1, 2, ... or 0 for censoring.
 * @param options - `causes`: the number of causes (default the largest cause seen).
 * @returns The incidence of every cause, the survival, and the risk set and failure counts at each time.
 * @throws OmaiError with code `value` for a cause that is not an integer in `0 .. causes`, and `shape` when the lengths differ.
 * @index function Aalen-Johansen cumulative incidence of each cause under competing risks.
 * @example
 * ```ts
 * import { cumulativeIncidence } from 'omai-engine/survival'
 * const ci = cumulativeIncidence([1, 2, 3, 4, 5], [1, 2, 0, 1, 2])
 * ci.incidence[0] // => [0.2, 0.2, 0.5, 0.5]
 * ci.incidence[1] // => [0, 0.2, 0.2, 0.5]
 * ```
 */
export function cumulativeIncidence(
  time: TensorLike,
  cause: TensorLike,
  options: { readonly causes?: number } = {},
): CumulativeIncidence {
  const c = toFlat(asTensor(cause))
  const sample = survivalSample(time, undefined, 'cumulativeIncidence')
  if (c.length !== sample.n)
    throw new OmaiError('shape', `cumulativeIncidence: ${c.length} causes for ${sample.n} times`)
  const causes = options.causes ?? c.reduce((m, v) => Math.max(m, v), 0)
  for (let i = 0; i < c.length; i++) {
    const v = c[i] ?? Number.NaN
    if (!Number.isInteger(v) || v < 0 || v > causes)
      throw new OmaiError('value', `cumulativeIncidence: cause ${i} must be an integer in 0..${causes}, got ${v}`)
  }
  const order = argsortOf(sample.time)
  const times: number[] = []
  const atRisks: number[] = []
  const survival: number[] = []
  const incidence: number[][] = Array.from({ length: causes }, () => [])
  const events: number[][] = Array.from({ length: causes }, () => [])
  const running: number[] = Array.from({ length: causes }, () => 0)
  let s = 1
  let i = 0
  while (i < sample.n) {
    const t = sample.time[order[i] as number] as number
    const atRisk = sample.n - i
    const d: number[] = Array.from({ length: causes }, () => 0)
    let j = i
    while (j < sample.n && sample.time[order[j] as number] === t) {
      const k = c[order[j] as number] as number
      if (k > 0) d[k - 1] = (d[k - 1] ?? 0) + 1
      j++
    }
    const total = d.reduce((a, b) => a + b, 0)
    if (total > 0) {
      times.push(t)
      atRisks.push(atRisk)
      for (let k = 0; k < causes; k++) {
        running[k] = (running[k] ?? 0) + (s * (d[k] ?? 0)) / atRisk
        incidence[k]?.push(running[k] ?? 0)
        events[k]?.push(d[k] ?? 0)
      }
      s *= 1 - total / atRisk
      survival.push(s)
    }
    i = j
  }
  return { time: times, incidence, survival, atRisk: atRisks, events }
}
