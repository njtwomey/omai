/**
 * Uno's concordance index for survival predictions. Harrell's C compares the pairs whose order of failure is known, and
 * so depends on how much censoring there is; Uno's C weights each pair by the inverse square of the censoring
 * distribution at the earlier time, which undoes that dependence, and stops at a truncation time `tau` so the weights
 * stay finite where the Kaplan-Meier estimate of the censoring distribution is poorly determined.
 */

import { argsortOf, fenwick, OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { denseRanks } from './_util.ts'
import { survivalSample } from './data.ts'
import { censoringSurvival } from './prediction.ts'

/** Options of {@link unoConcordance}. */
export interface UnoConcordanceOptions {
  /** The truncation time: only pairs whose earlier time is below it count (default: no truncation). */
  readonly tau?: number
  /**
   * The times and events the censoring distribution is estimated from (default: the sample itself). Giving the
   * training sample is the usual way to score a held-out one.
   */
  readonly trainTime?: TensorLike
  readonly trainEvent?: TensorLike
}

/** The result of {@link unoConcordance}. */
export interface UnoConcordance {
  /** The weighted share of comparable pairs the score ranks correctly, ties counting one half. */
  readonly concordance: number
  /** Comparable pairs: an event before `tau` with a later time, whose censoring weight is finite. */
  readonly comparable: number
  /** The sum of the pair weights `1 / G(T_i-)^2` (the denominator of the index). */
  readonly weight: number
  /** Events before `tau` left out because the censoring distribution has no mass at their time. */
  readonly dropped: number
}

/**
 * Uno's C (Uno et al. 2011): over the pairs `(i, j)` with an event at `T_i < tau` and `T_j > T_i`, the share in which the
 * score ranks `i` as the riskier, each pair weighted by `1 / G(T_i-)^2` with `G` the Kaplan-Meier estimate of the
 * censoring survival (`censoringSurvival`) and ties in the score counting one half. It estimates the concordance a
 * model would have without censoring, over pairs whose first time is below `tau`. The pairs are counted in
 * O(n log n): subjects are swept from the latest time, a Fenwick tree over the ranks of the scores holds those already
 * seen, and each event is counted against them.
 *
 * @param time - Observed times.
 * @param event - Event indicators (omitted: all events).
 * @param risk - The score of every subject (higher: earlier failure).
 * @param options - `tau` and the training sample of the censoring distribution.
 * @returns The index with its comparable pairs and weight.
 * @throws OmaiError with code `value` when no pair is comparable, and `shape` when the lengths disagree.
 * @index function Uno's censoring-weighted concordance index of a risk score.
 * @example
 * ```ts
 * import { unoConcordance } from 'omai-engine/survival'
 * unoConcordance([1, 2, 3, 4], [1, 1, 0, 1], [4, 3, 2, 1]).concordance // => 1
 * unoConcordance([1, 2, 3, 4], [1, 1, 0, 1], [1, 2, 3, 4], { tau: 3 }).comparable // => 5
 * ```
 */
export function unoConcordance(
  time: TensorLike,
  event: TensorLike | undefined,
  risk: TensorLike,
  options: UnoConcordanceOptions = {},
): UnoConcordance {
  const sample = survivalSample(time, event, 'unoConcordance')
  const score = Float64Array.from(toFlat(asTensor(risk)))
  if (score.length !== sample.n)
    throw new OmaiError('shape', `unoConcordance: ${score.length} scores for ${sample.n} times`)
  const training =
    options.trainTime === undefined
      ? sample
      : survivalSample(options.trainTime, options.trainEvent, 'unoConcordance (training sample)')
  const g = censoringSurvival(training)
  const tau = options.tau ?? Number.POSITIVE_INFINITY
  const { rank, distinct } = denseRanks(score)
  const tree = fenwick(distinct)
  let inserted = 0
  let nanInserted = 0
  let numerator = 0
  let weight = 0
  let comparable = 0
  let dropped = 0
  const byTime = argsortOf(sample.time)
  let end = sample.n
  while (end > 0) {
    let start = end - 1
    const t = sample.time[byTime[start] as number] as number
    while (start > 0 && sample.time[byTime[start - 1] as number] === t) start--
    // Everyone inserted so far has a later time than this group, so each of its events is compared with all of them.
    if (t < tau) {
      const gi = g(t)
      for (let k = start; k < end; k++) {
        const i = byTime[k] as number
        if (sample.event[i] !== 1) continue
        if (!(gi > 0)) {
          dropped++
          continue
        }
        const r = rank[i] as number
        const below = r === 0 ? 0 : tree.prefix(r - 1)
        const upTo = r === 0 ? 0 : tree.prefix(r)
        const tied = r === 0 ? inserted : upTo - below + nanInserted
        const w = 1 / (gi * gi)
        numerator += w * (below + tied / 2)
        weight += w * inserted
        comparable += inserted
      }
    }
    for (let k = start; k < end; k++) {
      const r = rank[byTime[k] as number] as number
      if (r === 0) nanInserted++
      else tree.add(r - 1, 1)
      inserted++
    }
    end = start
  }
  if (comparable === 0) throw new OmaiError('value', 'unoConcordance: no comparable pairs')
  return { concordance: numerator / weight, comparable, weight, dropped }
}
