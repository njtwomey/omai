/**
 * Each row's term of a metric that is an average over rows (a squared or absolute error, a log loss, a Brier score,
 * whether a label was right, the NDCG of a query), so the worst rows can be ranked.
 */

import { OmaiError } from '../base/index.ts'
import { asTensor, item, mul, stack, sum, type Tensor, type TensorLike, take } from '../tensor/index.ts'
import { labelValues, sortLabels } from './_labels.ts'
import type { Metric, MetricInput, MetricOptions } from './metric.ts'

/** Row `i` of targets or predictions, as an input of one row. */
function rowOf<I>(x: I, i: number): I {
  if (Array.isArray(x)) return x.slice(i, i + 1) as I
  return take(x as TensorLike as Tensor, [i], 0) as I
}

/** The number of rows of targets or predictions. */
const rowsIn = (x: unknown): number => (Array.isArray(x) ? x.length : (asTensor(x as TensorLike).shape[0] ?? 0))

/**
 * What a metric of probabilities reads from all the labels, which one row alone would not show: the classes of the
 * columns, and the positive class.
 */
function classesOf<O extends MetricOptions>(yTrue: unknown, options: O): O {
  const classes = sortLabels(labelValues(yTrue as MetricInput))
  const posLabel = classes.includes(1) ? 1 : classes[classes.length - 1]
  return { labels: classes, posLabel, ...options }
}

/**
 * The term of each row in a metric that averages over rows: the metric of that row alone. Ranking them finds the rows a
 * model does worst on. The average of the terms (weighted by `sampleWeight`) is checked against the metric of all the
 * rows, so a metric that is not such an average (R², a root mean square, a median, an area under a curve) is refused.
 *
 * @param metric - A metric of targets and predictions.
 * @param yTrue - Targets, one row (or label) per sample.
 * @param yPred - Predictions, one row per sample.
 * @param options - The metric's own options.
 * @returns One term per row `[n]`.
 * @throws OmaiError with code `value` when the terms do not average to the metric.
 * @index function The term of each row of an averaged metric, to rank the worst.
 * @example
 * ```ts
 * import { meanSquaredError, rowTerms } from 'omai-engine/metrics'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(rowTerms(meanSquaredError, [1, 2, 3], [1, 4, 2])) // => [0, 4, 1]
 * ```
 */
export function rowTerms<O extends MetricOptions, I>(
  metric: Metric<O, I>,
  yTrue: I,
  yPred: I,
  options: O = {} as O,
): Tensor<'float64'> {
  const name = metric.spec.name
  const n = rowsIn(yTrue)
  if (n === 0 || rowsIn(yPred) !== n) throw new OmaiError('shape', `rowTerms: ${name} needs one prediction per row`)
  const all = metric(yTrue, yPred, options).estimate.value
  const { sampleWeight, ...each } = options
  const one = (metric.spec.inputs === 'probabilities' ? classesOf(yTrue, each as O) : each) as O
  const terms = stack(
    Array.from({ length: n }, (_, i) =>
      asTensor(metric(rowOf(yTrue, i), rowOf(yPred, i), one).estimate.value, 'float64'),
    ),
  ) as Tensor<'float64'>
  const weights = sampleWeight === undefined ? undefined : asTensor(sampleWeight)
  const mean = weights === undefined ? item(sum(terms)) / n : item(sum(mul(terms, weights))) / item(sum(weights))
  if (!(Math.abs(mean - all) <= 1e-9 * Math.max(1, Math.abs(all))))
    throw new OmaiError('value', `rowTerms: ${name} is ${all} and not the average of its rows (${mean})`)
  return terms
}
