/**
 * Maximal marginal relevance (Carbonell and Goldstein, 1998): greedy re-ranking that trades an item's relevance
 * against its similarity to what is already chosen. The deterministic counterpart of the determinantal point
 * processes of `dpp.ts` for picking a set that is both good and varied.
 */

import { OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toFlat, toVector } from '../tensor/index.ts'

/** What {@link maximalMarginalRelevance} chooses between and how much. */
export interface MmrOptions {
  /** The number of items to choose (default all candidates). */
  readonly k?: number
  /** The weight of relevance against similarity, in [0, 1] (default 0.5; 1 is a plain sort by relevance). */
  readonly lambda?: number
  /** The items that may be chosen (default all); ties go to the one listed first. */
  readonly candidates?: readonly number[]
}

/** The chosen items in order and the marginal relevance each had when it was chosen. */
export interface MmrSelection {
  readonly order: number[]
  readonly gains: number[]
}

/**
 * Re-rank items by maximal marginal relevance: at each step take the candidate with the largest
 * `λ · relevance[i] − (1 − λ) · max similarity[i][j]` over the items j already chosen (no penalty for the first).
 *
 * @param relevance - The relevance of each of the n items.
 * @param similarity - Their similarities, [n, n].
 * @param options - `k`, `lambda` and `candidates`.
 * @returns The order and the gains.
 * @throws OmaiError with code `shape` unless the similarities are [n, n], and `value` for a λ outside [0, 1].
 * @index function Maximal marginal relevance: greedy re-ranking for relevance and diversity.
 * @example
 * ```ts
 * import { maximalMarginalRelevance } from 'omai-engine/stochastic'
 * const similarity = [[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]]
 * maximalMarginalRelevance([0.9, 0.8, 0.3], similarity).order // => [0, 2, 1]
 * ```
 */
export function maximalMarginalRelevance(
  relevance: TensorLike,
  similarity: TensorLike,
  options: MmrOptions = {},
): MmrSelection {
  const who = 'maximalMarginalRelevance'
  const scores = toVector(relevance, who)
  const n = scores.length
  const s = asTensor(similarity)
  if (!(s.shape.length === 2 && s.shape[0] === n && s.shape[1] === n))
    throw new OmaiError('shape', `${who}: similarity must be [${n}, ${n}], got [${s.shape.join(', ')}]`)
  const lambda = options.lambda ?? 0.5
  if (!(lambda >= 0 && lambda <= 1)) throw new OmaiError('value', `${who}: lambda must be in [0, 1], got ${lambda}`)
  const left = [...(options.candidates ?? Array.from({ length: n }, (_, i) => i))]
  const k = Math.min(options.k ?? left.length, left.length)
  const sim = toFlat(s)
  const nearest = new Map<number, number>()
  const order: number[] = []
  const gains: number[] = []
  while (order.length < k) {
    let best = 0
    let gain = -Infinity
    for (const [position, i] of left.entries()) {
      const g = lambda * (scores[i] ?? 0) - (1 - lambda) * (nearest.get(i) ?? 0)
      if (g > gain) {
        best = position
        gain = g
      }
    }
    const [chosen = 0] = left.splice(best, 1)
    order.push(chosen)
    gains.push(gain)
    for (const i of left) nearest.set(i, Math.max(nearest.get(i) ?? -Infinity, sim[i * n + chosen] ?? 0))
  }
  return { order, gains }
}
