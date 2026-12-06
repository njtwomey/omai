/**
 * Fusing the rankings of several retrievers into one: reciprocal rank fusion (Cormack, Clarke and Buettcher, 2009),
 * which scores each document by the sum over retrievers of 1 / (k + rank), so that lexical and dense scores of
 * incomparable scales combine through their ranks alone.
 */

import { OmaiError } from '../base/index.ts'
import { add, argsort, asTensor, div, mul, type TensorLike, type Value, zerosLike } from '../tensor/index.ts'

/** Options of {@link reciprocalRankFusion}. */
export interface RankFusionOptions {
  /** The damping constant k of 1 / (k + rank) (default 60). */
  readonly k?: number
  /** The weight of each retriever's list (default 1 each). */
  readonly weights?: readonly number[]
}

/**
 * Reciprocal rank fusion: the fused score of a document is the sum over the lists of weight / (k + rank), the rank
 * counted from 1 within the document's row of that list by descending score. Equal scores rank in index order, so the
 * fusion is deterministic. The result is a score matrix: rank by it, descending, as for any retriever.
 *
 * @param lists - Score matrices `[Q, P]` (or vectors `[P]`) of the same shape from different retrievers, higher is better.
 * @param options - k and weights.
 * @returns The fused scores, of the shape of one list.
 * @index function Reciprocal rank fusion of several retrievers' score matrices.
 * @example
 * ```ts
 * import { reciprocalRankFusion } from 'omai-engine/text'
 * import { toArray } from 'omai-engine/tensor'
 * // Document 0 is first in one list and last in the other, document 1 is second in both.
 * toArray(reciprocalRankFusion([[3, 2, 1], [1, 2, 3]], { k: 0 })) // => [1.3333333333333333, 1, 1.3333333333333333]
 * ```
 */
export function reciprocalRankFusion(lists: readonly TensorLike[], options: RankFusionOptions = {}): Value {
  const k = options.k ?? 60
  if (lists.length === 0) throw new OmaiError('value', 'reciprocalRankFusion: needs at least one list of scores')
  if (!(k >= 0) || !Number.isFinite(k))
    throw new OmaiError('value', `reciprocalRankFusion: k must be non-negative, got ${k}`)
  const { weights } = options
  if (weights !== undefined && weights.length !== lists.length)
    throw new OmaiError('shape', 'reciprocalRankFusion: weights need one entry per list')
  const first = asTensor(lists[0] as TensorLike)
  let fused: Value = zerosLike(first)
  lists.forEach((list, i) => {
    const scores = asTensor(list)
    if (scores.shape.length < 1 || scores.shape.join() !== first.shape.join())
      throw new OmaiError('shape', 'reciprocalRankFusion: every list must have the shape of the first, [Q, P] or [P]')
    // The ranks of the entries along the last axis: the inverse of the descending sort order.
    const rank = argsort(argsort(scores, -1, true), -1)
    fused = add(fused, mul(div(1, add(rank, k + 1)), weights?.[i] ?? 1))
  })
  return fused
}
