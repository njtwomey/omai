/**
 * The rows a network estimator trains on: how many of them are held out to validate on, and the training rows in the
 * tabular form `fitAlgorithm` takes (a classifier's labels as indices into its classes).
 */

import { OmaiError } from '../../base/errors.ts'
import { allFinite } from '../../base/numbers.ts'
import { type TabularData, xy, xyClasses } from '../../data/index.ts'
import type { EstimatorKind, LearnData } from '../../estimator/estimator.ts'
import { encodeLabels, matrixView } from '../../estimator/validation.ts'
import { asTensor, searchsorted, type TensorLike, toFlat } from '../../tensor/index.ts'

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

/**
 * Check the features of a network's fit as the other estimators do: a matrix `[n, d]` through `matrixView` (no NaN, no
 * infinity, at least one row; the message names the row and column), and an array of any other shape (images,
 * sequences) for finite entries.
 *
 * @param x - The features.
 * @param who - The estimator (for errors).
 * @throws OmaiError with code `value` for a NaN or an infinite entry, `shape` for a matrix with no rows.
 * @example
 * ```ts
 * import { checkTrainerFeatures } from 'omai-engine/nn'
 * checkTrainerFeatures([[0, 1], [1, 0]], 'demo') // => undefined
 * checkTrainerFeatures([[0, Number.NaN]], 'demo') // => throws value
 * ```
 */
export function checkTrainerFeatures(x: TensorLike, who: string): void {
  const t = asTensor(x)
  if (t.shape.length === 2) {
    matrixView(t, who)
    return
  }
  if (!allFinite(toFlat(t))) throw new OmaiError('value', `${who}: the features hold a NaN or an infinite value`)
}

/**
 * The classes of a network's fit, sorted, after the checks every classifier makes: targets of one column are read with
 * `encodeLabels` (finite, one per row), and a classifier needs two classes or more, so that the output layer has one
 * column per class and no column for nothing. Targets of several columns (indicators) are checked for finite entries.
 * A model of another kind, or a fit with no targets, has no classes; its targets, when given, must be finite.
 *
 * @param kind - The estimator's kind.
 * @param data - The data of the fit.
 * @param who - The estimator (for errors).
 * @returns The sorted classes of a classifier with targets, else `undefined`.
 * @throws OmaiError with code `value` for non-finite targets or fewer than two classes.
 * @example
 * ```ts
 * import { trainerClasses } from 'omai-engine/nn'
 * trainerClasses('classifier', { x: [[0], [1], [2]], y: [5, 7, 5] }, 'demo') // => [5, 7]
 * trainerClasses('regressor', { x: [[0], [1]], y: [2.5, 3] }, 'demo') // => undefined
 * trainerClasses('classifier', { x: [[0], [1]], y: [1, 1] }, 'demo') // => throws value
 * trainerClasses('classifier', { x: [[0], [1]], y: [0, Number.NaN] }, 'demo') // => throws value
 * ```
 */
export function trainerClasses(kind: EstimatorKind, data: LearnData, who: string): number[] | undefined {
  if (data.y === undefined) return undefined
  const y = asTensor(data.y)
  const column = y.shape.length === 1 || (y.shape.length === 2 && y.shape[1] === 1)
  if (kind !== 'classifier' || !column) {
    if (!allFinite(toFlat(y))) throw new OmaiError('value', `${who}: targets must be finite`)
    if (kind !== 'classifier') return undefined
    return [...new Set(toFlat(y))].sort((a, b) => a - b)
  }
  const { classes } = encodeLabels(y, who)
  if (classes.length < 2) {
    throw new OmaiError(
      'value',
      `${who}: needs targets of at least two classes, got ${classes.length} (${classes.join(', ')})`,
    )
  }
  return [...classes]
}
