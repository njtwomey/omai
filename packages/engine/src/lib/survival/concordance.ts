/**
 * Harrell's concordance index for survival predictions: among the pairs of subjects whose order of failure is known
 * (the one who failed first was seen to fail), the share the model orders correctly, counting tied predictions as
 * one half. 0.5 is a coin flip and 1 a perfect ranking; it is the AUC of a survival model. With entry times a pair
 * counts only when the other was at risk at the failure (R's `concordance` of a `Surv(start, stop, event)`).
 */

import { argsortOf, fenwick, OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { denseRanks } from './_util.ts'
import { entryTimes, type SurvivalSample, survivalSample } from './data.ts'

/** The result of {@link concordanceIndex}. */
export interface Concordance {
  /** `(concordant + tied / 2) / comparable`. */
  readonly concordance: number
  /** Comparable pairs ordered correctly by the score. */
  readonly concordant: number
  /** Comparable pairs ordered the wrong way. */
  readonly discordant: number
  /** Comparable pairs with equal scores. */
  readonly tied: number
  /** Pairs whose order of failure is known. */
  readonly comparable: number
}

/** Options of {@link concordanceIndex}. */
export interface ConcordanceOptions {
  /**
   * What the score means: `'risk'` (default; a higher score predicts an earlier event, like a Cox linear predictor) or
   * `'time'` (a higher score predicts a later event, like an AFT median).
   */
  readonly score?: 'risk' | 'time'
  /**
   * When each row starts to be at risk, at risk over `(entry, time]`: a failure is then compared only with the rows at
   * risk at that moment. Omitted: every row from the start.
   */
  readonly entry?: TensorLike
}

/**
 * The counts of concordant, discordant and tied comparable pairs, in O(n log n): the subjects are taken by time, latest
 * first, in groups of equal time; a Fenwick tree over the dense ranks of the signed scores holds the subjects already
 * taken, and each event is counted against them. Every subject taken earlier has a later time, so it is comparable with
 * the event; the censored subjects of the event's own group are comparable too (they are inserted before the group's
 * events are counted) and its events are not (they are inserted after). With entry times, a subject whose entry is at or
 * after the group's time is taken out again before the group is counted: it was not yet at risk, nor at any earlier
 * time. The counts are integers, so they equal those of a pass over all pairs; a NaN score ties with everything, as the
 * comparisons of that pass do.
 */
function countPairs(
  sample: SurvivalSample,
  score: readonly number[],
  sign: number,
  entry?: Float64Array,
): { concordant: number; discordant: number; tied: number } {
  const n = sample.n
  const signed = Float64Array.from(score, (v) => sign * v)
  const { rank, distinct } = denseRanks(signed)
  const tree = fenwick(distinct)
  let inserted = 0
  let nanInserted = 0
  const insert = (j: number): void => {
    const r = rank[j] as number
    if (r === 0) nanInserted++
    else tree.add(r - 1, 1)
    inserted++
  }
  const remove = (j: number): void => {
    const r = rank[j] as number
    if (r === 0) nanInserted--
    else tree.add(r - 1, -1)
    inserted--
  }
  // The latest entries first; every row entering at or after a time has a later time, so it is in the tree by then.
  const byEntry = entry === undefined ? undefined : argsortOf(entry)
  let waiting = n - 1
  let concordant = 0
  let discordant = 0
  let tied = 0
  const count = (i: number): void => {
    const r = rank[i] as number
    if (r === 0) {
      tied += inserted
      return
    }
    const below = tree.prefix(r - 1)
    const upTo = tree.prefix(r)
    concordant += below
    tied += upTo - below + nanInserted
    discordant += inserted - nanInserted - upTo
  }
  const byTime = argsortOf(sample.time)
  let end = n
  while (end > 0) {
    let start = end - 1
    const t = sample.time[byTime[start] as number]
    while (start > 0 && sample.time[byTime[start - 1] as number] === t) start--
    for (let k = start; k < end; k++) if (sample.event[byTime[k] as number] !== 1) insert(byTime[k] as number)
    if (entry !== undefined && byEntry !== undefined)
      for (; waiting >= 0 && (entry[byEntry[waiting] as number] as number) >= (t as number); waiting--)
        remove(byEntry[waiting] as number)
    for (let k = start; k < end; k++) if (sample.event[byTime[k] as number] === 1) count(byTime[k] as number)
    for (let k = start; k < end; k++) if (sample.event[byTime[k] as number] === 1) insert(byTime[k] as number)
    end = start
  }
  return { concordant, discordant, tied }
}

/**
 * Harrell's C: over the pairs `(i, j)` with `time_i < time_j` and an event at `i` (or equal times with an event at `i`
 * only, as R's `survival::concordance` counts them), a pair is concordant when the score ranks `i` as the riskier.
 * Pairs of equal times with two events are not comparable.
 *
 * @param time - Observed times.
 * @param event - Event indicators (omitted: all events).
 * @param score - The prediction for every subject.
 * @param options - Whether the score is a risk (default) or a time, and the `entry` times of late-entering rows.
 * @returns The index and the pair counts.
 * @throws OmaiError with code `value` when no pair is comparable.
 * @index function Harrell's C.
 * @example
 * ```ts
 * import { concordanceIndex } from 'omai-engine/survival'
 * concordanceIndex([1, 2, 3, 4], [1, 1, 0, 1], [4, 3, 2, 1]).concordance // => 1
 * concordanceIndex([1, 2, 3, 4], [1, 1, 0, 1], [1, 2, 3, 4]).concordance // => 0
 * ```
 */
export function concordanceIndex(
  time: TensorLike,
  event: TensorLike | undefined,
  score: TensorLike,
  options: ConcordanceOptions = {},
): Concordance {
  const sample = survivalSample(time, event, 'concordanceIndex')
  const s = toFlat(asTensor(score))
  if (s.length !== sample.n) throw new OmaiError('shape', `concordanceIndex: ${s.length} scores for ${sample.n} times`)
  const sign = options.score === 'time' ? -1 : 1
  const entry = options.entry === undefined ? undefined : entryTimes(options.entry, sample, 'concordanceIndex')
  const { concordant, discordant, tied } = countPairs(sample, s, sign, entry)
  const comparable = concordant + discordant + tied
  if (comparable === 0) throw new OmaiError('value', 'concordanceIndex: no comparable pairs')
  return { concordance: (concordant + tied / 2) / comparable, concordant, discordant, tied, comparable }
}
