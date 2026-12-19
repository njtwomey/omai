/**
 * The rows a network estimator trains on: how many of them are held out to validate on, and the training rows in the
 * tabular form `fitAlgorithm` takes (a classifier's labels as indices into its classes).
 */

import { type TabularData, xy, xyClasses } from '../../data/index.ts'
import type { EstimatorKind, LearnData } from '../../estimator/estimator.ts'
import { searchsorted } from '../../tensor/index.ts'

/**
 * The rows held out of `n` by a fraction: none without a fraction, at least one when a fraction is asked for.
 *
 * @param n - The number of rows.
 * @param fraction - The fraction to hold out (`validationFraction`), or nothing.
 * @returns The number of rows held out.
 * @example
 * ```ts
 * import { heldOutRows } from 'omai-engine/nn'
 * heldOutRows(100, 0.2) // => 20
 * heldOutRows(3, 0.1) // => 1
 * heldOutRows(100, undefined) // => 0
 * ```
 */
export function heldOutRows(n: number, fraction: number | undefined): number {
  return fraction === undefined || fraction <= 0 ? 0 : Math.max(1, Math.round(n * fraction))
}

/**
 * Rows for `fitAlgorithm`: for a classifier the labels as indices into the sorted labels of the training rows
 * (`classes`, so labels need not be `0 .. k - 1`), else targets (the features themselves without any).
 *
 * @param kind - The estimator's kind.
 * @param d - The data of the fit.
 * @param classes - A classifier's sorted labels.
 * @returns The rows in tabular form.
 * @example
 * ```ts
 * import { trainerRows } from 'omai-engine/nn'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(trainerRows('classifier', { x: [[0], [1], [2]], y: [5, 7, 5] }, [5, 7]).y) // => [0, 1, 0]
 * toFlat(trainerRows('regressor', { x: [[0], [1]], y: [2.5, 3] }).y) // => [2.5, 3]
 * ```
 */
export function trainerRows(kind: EstimatorKind, d: LearnData, classes?: readonly number[]): TabularData {
  return kind === 'classifier' && d.y !== undefined
    ? xyClasses(d.x, classes === undefined ? d.y : searchsorted(classes, d.y))
    : xy(d.x, d.y ?? d.x)
}
