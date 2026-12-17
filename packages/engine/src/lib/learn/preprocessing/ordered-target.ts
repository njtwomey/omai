/**
 * CatBoost's ordered target statistics (Prokhorenkova et al. 2018): a category's encoding for a training row from the
 * target of the rows that come before it in a random order, so that no row's encoding uses its own target. The plain
 * in-sample mean encoding leaks the target (a category seen once is encoded by its own label); this one does not, and,
 * unlike the out-of-fold encoding, it uses every earlier row, not a fold's worth.
 */

import { maxOf, OmaiError } from '../../base/index.ts'
import { foldIn, type Key, permutation } from '../../random/index.ts'
import {
  add,
  arange,
  argsort,
  bincount,
  cast,
  cumsum,
  div,
  mean,
  mul,
  primalOf,
  promoteFloat,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
} from '../../tensor/index.ts'

const asTensor = (x: TensorLike): Tensor => primalOf(promoteFloat(x)[0] as Value)

/** The ordered statistic of one random order: each row against the rows before it in the order, in its category. */
function oneOrder(codes: Tensor, y: Tensor, categories: number, key: Key, prior: number, weight: number): Tensor {
  const n = y.shape[0] ?? 0
  const cells = cast(codes, 'int32')
  // The rank of each row in the random order, then the rows grouped by category and, within it, in that order.
  const rank = argsort(permutation(key, n))
  const order = argsort(add(mul(codes, n), rank))
  const sortedCodes = cast(take(codes, order), 'int32')
  const sortedY = primalOf(take(y, order))
  // Before the p-th row in this arrangement: its category's rows that came earlier, as a count and a sum, are the running
  // totals less what the categories before it hold.
  const counts = primalOf(bincount(cells, categories))
  const sums = primalOf(bincount(cells, categories, y))
  const firstRow = sub(cumsum(counts), counts)
  const sumBefore = sub(cumsum(sums), sums)
  const earlierCount = sub(arange(n), take(firstRow, sortedCodes))
  const earlierSum = sub(sub(cumsum(sortedY), sortedY), take(sumBefore, sortedCodes))
  const encoded = div(add(earlierSum, prior * weight), add(earlierCount, weight))
  // Back to the rows' own order.
  return primalOf(take(encoded, argsort(order)))
}

/**
 * CatBoost's ordered target statistic of a categorical feature: draw a random order of the rows and encode each row's
 * category by `(S + weight * prior) / (N + weight)`, where `S` and `N` are the sum of the targets and the number of rows
 * of the same category that come earlier in the order. No row's encoding uses its own target. With `permutations` above
 * 1, the encodings of that many independent orders are averaged (still free of the row's own target).
 *
 * @param codes - The category code of each row, non-negative integers.
 * @param y - The targets, one per row (0 and 1 for a binary target).
 * @param options - The random `key`; the `prior` (default the mean of `y`); the prior's `weight`, a positive number of
 *   pseudo-rows (default 1); and `permutations` (default 1).
 * @returns The encoding of each row, `[n]`.
 * @throws OmaiError with code `value` for a code that is not a non-negative integer, a weight that is not positive or a
 *   count of permutations below 1, and `shape` when the codes and targets differ in length.
 * @reference L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush and A. Gulin, CatBoost: unbiased boosting with
 *   categorical features, NeurIPS (2018).
 * @index function CatBoost's ordered target statistics: encode a category from the earlier rows only.
 * @example
 * ```ts
 * import { orderedTargetStatistics } from 'omai-engine/learn/preprocessing'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * const encoded = orderedTargetStatistics([0, 0, 0, 1], [1, 0, 1, 1], { key: key(0), prior: 0.5, weight: 1 })
 * // A category with one row has nothing before it: that row is encoded by the prior, whatever the order.
 * toArray(encoded)[3] // => 0.5
 * ```
 */
export function orderedTargetStatistics(
  codes: TensorLike,
  y: TensorLike,
  options: { readonly key: Key; readonly prior?: number; readonly weight?: number; readonly permutations?: number },
): Tensor {
  const c = asTensor(codes)
  const t = asTensor(y)
  const n = t.shape[0] ?? 0
  if (c.shape.length !== 1 || t.shape.length !== 1 || c.shape[0] !== n)
    throw new OmaiError('shape', 'orderedTargetStatistics: codes and y must be vectors of one length')
  const raw = toFlat(c)
  if (raw.some((v) => !Number.isInteger(v) || v < 0))
    throw new OmaiError('value', 'orderedTargetStatistics: codes must be non-negative integers')
  const weight = options.weight ?? 1
  if (!(weight > 0)) throw new OmaiError('value', `orderedTargetStatistics: weight must be positive, got ${weight}`)
  const permutations = options.permutations ?? 1
  if (!Number.isInteger(permutations) || permutations < 1)
    throw new OmaiError('value', `orderedTargetStatistics: permutations must be at least 1, got ${permutations}`)
  if (n === 0) return t
  const prior = options.prior ?? toFlat(mean(t))[0] ?? 0
  const categories = maxOf(raw) + 1
  let total: Tensor | undefined
  for (let p = 0; p < permutations; p++) {
    const encoded = oneOrder(c, t, categories, foldIn(options.key, p), prior, weight)
    total = total === undefined ? encoded : primalOf(add(total, encoded))
  }
  return primalOf(div(total as Tensor, permutations))
}
