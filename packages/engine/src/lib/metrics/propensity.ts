/**
 * Metrics for extreme multilabel classification, where most labels are rare and a score must not let the head labels
 * drown the tail: the propensities of Jain, Prabhu and Varma (the chance that a label which applies is observed) from the
 * label frequencies, and the propensity-scored precision at k, which counts a hit on a label by the inverse of its
 * propensity.
 */

import { type MetricResult, OmaiError } from '../base/index.ts'
import {
  add,
  asTensor,
  cast,
  greater,
  mul,
  pow,
  primalOf,
  reciprocal,
  reshape,
  sum,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
  toFlat,
  topk,
} from '../tensor/index.ts'
import { specOf } from './_spec.ts'
import {
  defineMetric,
  type MetricFunction,
  type MetricOptions,
  metricResult,
  sampleWeights,
  weightedMean,
} from './metric.ts'

const spec = specOf('ranking', 'rankings', 'ranking-metrics', { range: [0, Number.POSITIVE_INFINITY] })

/** The constants of the propensity model of Jain, Prabhu and Varma (2016). */
export interface JainOptions {
  /** The number of training instances N the label counts come from. */
  readonly n: number
  /** The exponent A (default 0.55). */
  readonly a?: number
  /** The offset B (default 1.5). */
  readonly b?: number
}

/**
 * The propensity of each label as modelled by Jain, Prabhu and Varma (2016): `p_l = 1 / (1 + C (N_l + B)^(-A))` with
 * `C = (ln N - 1) (B + 1)^A`, where `N_l` is the number of training instances with label l. A label seen in nearly
 * every instance has a propensity near 1; a rare one has a small propensity, so a hit on it is worth more.
 *
 * @param labelCounts - How many instances carry each label, `[L]`.
 * @param options - The number of instances `n`, and the constants `a` (default 0.55) and `b` (default 1.5).
 * @returns The propensities `[L]`, each in (0, 1].
 * @throws OmaiError with code `value` when `n` is not above e (`ln N - 1` must be positive), or a count is negative.
 * @reference H. Jain, Y. Prabhu and M. Varma, Extreme multi-label loss functions for recommendation, tagging, ranking
 * and other missing label applications, KDD (2016).
 * @index function Propensities of labels from their frequencies (Jain, Prabhu and Varma).
 * @example
 * ```ts
 * import { jainPropensities } from 'omai-engine/metrics'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(jainPropensities([1000, 10, 0], { n: 1000, a: 0.5, b: 0.5 })).map((p) => Number(p.toFixed(4))) // => [0.8138, 0.3093, 0.089]
 * ```
 */
export function jainPropensities(labelCounts: TensorLike, options: JainOptions): Tensor {
  const { n, a = 0.55, b = 1.5 } = options
  if (!(n > Math.E)) throw new OmaiError('value', `jainPropensities: n must be above e, got ${n}`)
  const counts = asTensor(labelCounts)
  if (toFlat(counts).some((c) => !(c >= 0)))
    throw new OmaiError('value', 'jainPropensities: counts must be non-negative')
  const c = (Math.log(n) - 1) * (b + 1) ** a
  const inverse = add(mul(pow(add(counts, b), -a), c), 1)
  return primalOf(reciprocal(inverse))
}

/** The options of {@link propensityScoredPrecisionAtK}. */
export interface PropensityOptions extends MetricOptions {
  /** Only the k highest-scored labels of a row count. */
  readonly k: number
  /** The propensity of each label, `[L]`, each in (0, 1] (for example {@link jainPropensities}). */
  readonly propensities: TensorLike
  /**
   * Divide by the best the data allow: the mean over rows of the same sum for the ideal ranking, which puts the true
   * labels of the smallest propensity first (default true, as the extreme classification benchmarks report it). Without
   * it the value is the sum itself, which can exceed 1.
   */
  readonly normalise?: boolean
}

/**
 * Propensity-scored precision at k (Jain, Prabhu and Varma 2016): for each row the labels in the k highest scores
 * count `y_l / p_l`, so a hit on a rare label is worth more than one on a label every row has, and the sum over the k
 * is divided by k. The mean over rows is divided by the mean of the best possible sum (the ideal ranking of that
 * row), which makes the value one for a perfect ranking; `normalise: false` leaves the raw mean. Ties in the scores
 * go to the lower index, as {@link precisionAtK}'s do.
 *
 * @param yTrue - The label matrix `[Q, L]` (relevance above 0 counts as present; `[L]` for one row).
 * @param yScore - Scores `[Q, L]`.
 * @param options - `k`, the propensities, and `normalise`; `sampleWeight` weights the rows.
 * @returns The metric result; its breakdown holds `raw` (the mean of the sums) and `ideal` (the mean of the best sums).
 * @throws OmaiError with code `value` when k is not in [1, L] or a propensity is outside (0, 1], and `shape` when the
 *   shapes disagree.
 * @reference H. Jain, Y. Prabhu and M. Varma, Extreme multi-label loss functions for recommendation, tagging, ranking
 * and other missing label applications, KDD (2016).
 * @index function Propensity-scored precision at k for extreme multilabel ranking.
 * @example
 * ```ts
 * import { propensityScoredPrecisionAtK } from 'omai-engine/metrics'
 * const scored = propensityScoredPrecisionAtK([[1, 0, 1]], [[0.9, 0.8, 0.1]], { k: 1, propensities: [0.5, 1, 0.25] })
 * scored.estimate.value // => 0.5
 * scored.breakdown // => { raw: 2, ideal: 4 }
 * ```
 */
export const propensityScoredPrecisionAtK: MetricFunction<[TensorLike, TensorLike, PropensityOptions]> = defineMetric(
  spec('propensityScoredPrecisionAtK'),
  (yTrue: TensorLike, yScore: TensorLike, options: PropensityOptions): MetricResult => {
    const name = 'propensityScoredPrecisionAtK'
    const asRows = (x: TensorLike): Tensor => {
      const t = primalOf(asTensor(x))
      return t.shape.length === 1 ? primalOf(reshape(t, [1, t.shape[0] ?? 0])) : t
    }
    return rows(name, asRows(yTrue), asRows(yScore), options)
  },
)

function rows(name: string, y: Tensor, s: Tensor, options: PropensityOptions): MetricResult {
  const [q = 0, l = 0] = y.shape
  if (s.shape[0] !== q || s.shape[1] !== l) throw new OmaiError('shape', `${name}: yTrue and yScore shapes differ`)
  const { k, normalise = true } = options
  if (!Number.isInteger(k) || k < 1 || k > l)
    throw new OmaiError('value', `${name}: k must be an integer in [1, ${l}], got ${k}`)
  const p = asTensor(options.propensities)
  if (p.shape.length !== 1 || p.shape[0] !== l)
    throw new OmaiError('shape', `${name}: one propensity per label is needed`)
  if (toFlat(p).some((v) => !(v > 0 && v <= 1))) throw new OmaiError('value', `${name}: propensities must be in (0, 1]`)
  const weight = sampleWeights(name, q, options.sampleWeight)
  // What a label is worth in a row where it applies, and nothing where it does not.
  const gain = mul(cast(greater(y, 0), 'float64'), reciprocal(p))
  const got = toFlat(sum(takeAlongAxis(gain, topk(s, k).indices, 1), 1))
  const best = toFlat(sum(topk(gain, k).values, 1))
  const raw = weightedMean(got, weight) / k
  const ideal = weightedMean(best, weight) / k
  const value = normalise ? (ideal === 0 ? 0 : raw / ideal) : raw
  return metricResult(name, value, q, { raw, ideal })
}
