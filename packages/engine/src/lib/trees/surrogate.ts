/**
 * CART's surrogate splits (Breiman, Friedman, Olshen and Stone 1984, section 5.3): when a node's primary split is on a
 * feature that some rows lack, another feature's split that sends the rows the way the primary does decides for them.
 * `surrogateSplits` finds, for each other feature, the threshold and direction that agree most often with the primary
 * split on the rows that have both, keeps those that agree more often than sending every row to the primary split's
 * larger side, and ranks them by their predictive association.
 */

import { OmaiError } from '../base/index.ts'
import type { MatrixView } from '../estimator/validation.ts'
import {
  add,
  argmax,
  argsort,
  cumsum,
  div,
  equal,
  fromStorage,
  less,
  maskedSelect,
  maximum,
  mul,
  primalOf,
  slice,
  sub,
  type Tensor,
  take,
  toFlat,
  where,
} from '../tensor/index.ts'
import type { Surrogate } from './tree.ts'

/** What the search for surrogates reads of a split problem: the features (NaN for missing), the row weights and which features are categorical. */
export interface SurrogateProblem {
  readonly x: MatrixView
  readonly w: Float64Array
  /** Per feature: whether its values are category codes; such features are not used as surrogates. */
  readonly categorical?: readonly boolean[]
}

/** How much better than the larger side a surrogate must do, to count as better in floating point. */
const MARGIN = 1e-12

/**
 * The surrogate splits of a primary split: for each other numeric feature, the threshold and direction whose routing
 * agrees most often (by weight) with the primary split on the rows that have both features; kept only when that beats
 * sending every such row to the primary split's larger side (CART's "go with the majority"), ranked by the predictive
 * association `(agreement - majority) / (1 - majority)` and cut to the best `maxSurrogates`. The thresholds are midpoints
 * between consecutive distinct values of the feature. A row missing the primary feature is placed by the first surrogate
 * whose feature it has, else by the larger side.
 *
 * @param problem - The features, weights and which features are categorical.
 * @param rows - The rows of the node.
 * @param primary - The primary split: its feature and threshold, or the category codes sent left.
 * @param options - `maxSurrogates`, the most to keep (default 5).
 * @returns The surrogates, best first; each is `{ feature, threshold, flip, agreement, association }`.
 * @throws OmaiError with code `value` for a primary feature outside the data or a `maxSurrogates` that is not a count.
 * @reference L. Breiman, J. Friedman, R. Olshen and C. Stone, Classification and Regression Trees (1984), section 5.3.
 * @index function CART surrogate splits: other features that mimic a split, to place missing values.
 * @example
 * ```ts
 * import { surrogateSplits } from 'omai-engine/trees'
 * import { matrixView } from 'omai-engine/estimator'
 * const x = matrixView([[1, 10], [2, 11], [3, 12], [4, 20], [5, 21], [6, 22]], 'demo')
 * const w = Float64Array.of(1, 1, 1, 1, 1, 1)
 * const found = surrogateSplits({ x, w }, [0, 1, 2, 3, 4, 5], { feature: 0, threshold: 3.5 })
 * found.map((s) => [s.feature, s.threshold, s.flip, s.agreement]) // => [[1, 16, false, 1]]
 * ```
 */
export function surrogateSplits(
  problem: SurrogateProblem,
  rows: ArrayLike<number>,
  primary: { readonly feature: number; readonly threshold: number; readonly categories?: readonly number[] },
  options: { readonly maxSurrogates?: number } = {},
): Surrogate[] {
  const { x, w } = problem
  const maxSurrogates = options.maxSurrogates ?? 5
  if (!Number.isInteger(maxSurrogates) || maxSurrogates < 0)
    throw new OmaiError('value', `surrogateSplits: maxSurrogates must be a count, got ${maxSurrogates}`)
  if (!Number.isInteger(primary.feature) || primary.feature < 0 || primary.feature >= x.d)
    throw new OmaiError('value', `surrogateSplits: the primary feature ${primary.feature} is outside 0..${x.d - 1}`)
  const cats = primary.categories ?? []
  const value = (r: number, j: number): number => x.data[r * x.d + j] ?? Number.NaN
  const sendsLeft = (r: number): boolean => {
    const v = value(r, primary.feature)
    return cats.length > 0 ? cats.includes(v) : v <= primary.threshold
  }
  const withPrimary = Array.from(rows).filter((r) => !Number.isNaN(value(r, primary.feature)))
  const found: Surrogate[] = []
  if (maxSurrogates === 0) return found
  for (let j = 0; j < x.d; j++) {
    if (j === primary.feature || problem.categorical?.[j] === true) continue
    const both = withPrimary.filter((r) => !Number.isNaN(value(r, j)))
    const m = both.length
    if (m < 2) continue
    // The rows with both features, gathered from the matrix, then scanned in the order of the candidate feature.
    const column = (f: (r: number) => number): Tensor =>
      primalOf(fromStorage(Float64Array.from(both, f), [m], 'float64'))
    const [v, weight, leftWeight] = [
      column((r) => value(r, j)),
      column((r) => w[r] ?? 0),
      column((r) => (sendsLeft(r) ? (w[r] ?? 0) : 0)),
    ]
    const order = argsort(v)
    const sorted = primalOf(take(v, order))
    const WL = primalOf(cumsum(take(leftWeight, order)))
    const WT = primalOf(cumsum(take(weight, order)))
    const total = toFlat(WT)[m - 1] ?? 0
    const left = toFlat(WL)[m - 1] ?? 0
    if (!(total > 0)) continue
    const right = total - left
    // After the k-th row in order, the first k + 1 go left: the primary's left rows among them and its right rows after.
    const agree = div(add(sub(mul(WL, 2), WT), right), total)
    const below = primalOf(slice(sorted, [0], [m - 1]))
    const above = primalOf(slice(sorted, [1], [m]))
    const boundary = less(below, above)
    const pick = (t: Tensor): Tensor => primalOf(maskedSelect(slice(t, [0], [m - 1]), boundary))
    const a = pick(primalOf(agree))
    if ((a.shape[0] ?? 0) === 0) continue
    const midpoint = div(add(below, above), 2)
    const thresholds = primalOf(maskedSelect(where(equal(midpoint, above), below, midpoint), boundary))
    const score = primalOf(maximum(a, sub(1, a)))
    const k = toFlat(argmax(score))[0] ?? 0
    const agreement = toFlat(score)[k] ?? 0
    const majority = Math.max(left, right) / total
    if (!(agreement > majority + MARGIN)) continue
    found.push({
      feature: j,
      threshold: toFlat(thresholds)[k] ?? Number.NaN,
      flip: (toFlat(a)[k] ?? 0) < 1 - (toFlat(a)[k] ?? 0),
      agreement,
      association: (agreement - majority) / (1 - majority),
    })
  }
  // Best association first; equal ones stay in feature order (the sort is stable).
  return found.sort((p, q) => q.association - p.association).slice(0, maxSurrogates)
}
