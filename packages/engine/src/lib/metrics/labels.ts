/**
 * The labels of a classification metric: what a label is (a number or a string), the labels of an input checked, and
 * the order scikit-learn's `unique_labels` gives them. Every metric of labels reads its inputs through these, and so do
 * the group metrics of `fairness`, so the two agree on what counts as a class.
 */
import { OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { isStringInput, type MetricInput } from './metric.ts'

/** A class label: a number or a string. */
export type Label = number | string

/**
 * The values of a label input: numbers or strings.
 *
 * @param x - The labels: a tensor-like of numbers or an array of strings.
 * @returns The labels as a flat array.
 * @throws OmaiError with code `value` for no labels or a NaN label.
 * @example
 * ```ts
 * import { labelValues } from 'omai-engine/metrics'
 * labelValues([1, 0, 1]) // => [1, 0, 1]
 * labelValues(['a', 'b']) // => ['a', 'b']
 * ```
 */
export function labelValues(x: MetricInput): Label[] {
  const values = isStringInput(x) ? [...x] : toFlat(asTensor(x as TensorLike))
  if (values.length === 0) throw new OmaiError('value', 'a metric of labels needs at least one sample')
  // A NaN is not a label: as a Map key it would equal itself, so a missing label would count as a class and as correct.
  if (values.some((v) => typeof v === 'number' && Number.isNaN(v)))
    throw new OmaiError('value', 'a metric of labels does not accept NaN labels (drop or encode the missing ones)')
  return values
}

/**
 * The distinct labels sorted as scikit-learn's `unique_labels` sorts them: numbers numerically, strings lexicographically.
 *
 * @param labels - The labels, with repeats.
 * @returns Each label once, in order.
 * @example
 * ```ts
 * import { sortLabels } from 'omai-engine/metrics'
 * sortLabels([10, 2, 10, 1]) // => [1, 2, 10]
 * sortLabels(['b', 'a', 'b']) // => ['a', 'b']
 * ```
 */
export function sortLabels(labels: Iterable<Label>): Label[] {
  const unique = [...new Set(labels)]
  return unique.sort((a, b) => {
    if (typeof a === 'number' && typeof b === 'number') return a - b
    return String(a) < String(b) ? -1 : String(a) > String(b) ? 1 : 0
  })
}
