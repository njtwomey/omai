/**
 * The one dtype of labels across the estimators: what a classifier, a clusterer and an outlier detector predict. A
 * classifier answers with the classes it read from `y`, which are numbers as given (they need not be whole), so labels
 * are `float64`; cluster labels (`-1` for noise) and outlier flags (`-1` an outlier, `1` an inlier) take the same
 * dtype, so that any two predictions compare without a cast.
 */

import { asTensor, cast, type Tensor, type TensorLike } from '../tensor/index.ts'

/** The dtype of every label an estimator predicts. */
export const LABEL_DTYPE = 'float64' as const

/**
 * Labels in the dtype every estimator predicts them in ({@link LABEL_DTYPE}): class labels, cluster labels and outlier
 * flags.
 *
 * @param values - The labels, of any numeric dtype.
 * @returns The same labels as a `float64` tensor of the same shape.
 * @example
 * ```ts
 * import { labelTensor } from 'omai-engine/estimator'
 * import { toFlat } from 'omai-engine/tensor'
 * const labels = labelTensor(Int32Array.of(0, 2, -1))
 * labels.dtype // => 'float64'
 * toFlat(labels) // => [0, 2, -1]
 * ```
 */
export function labelTensor(values: TensorLike): Tensor<'float64'> {
  const t = asTensor(values)
  return (t.dtype === LABEL_DTYPE ? t : cast(t, LABEL_DTYPE)) as Tensor<'float64'>
}
