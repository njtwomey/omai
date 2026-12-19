// How a fitted categorical encoder finds a value among a feature's categories, and the codes it reports: shared by the
// encoders of encoders.ts and supervised-encoders.ts.

import { fromView, type MatrixView } from '../../estimator/validation.ts'
import {
  cast,
  equal,
  fromStorage,
  isnan,
  less,
  logicalAnd,
  minimum,
  searchsorted,
  stack,
  type Tensor,
  take,
  tensor,
  unstack,
  where,
} from '../../tensor/index.ts'
import type { FeatureCategories } from './encoders.ts'

function sameCategory(a: number | null, v: number): boolean {
  return a === null ? Number.isNaN(v) : a === v
}

/** Find the category index of a value, or -1 when unseen. */
export function categoryIndex(f: FeatureCategories, v: number): number {
  const cats = f.categories
  if (Number.isNaN(v)) return cats[cats.length - 1] === null ? cats.length - 1 : -1
  let lo = 0
  let hi = cats.length - (cats[cats.length - 1] === null ? 1 : 0)
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if ((cats[mid] ?? 0) < v) lo = mid + 1
    else hi = mid
  }
  return lo < cats.length && sameCategory(cats[lo] ?? null, v) ? lo : -1
}

/** The category of each value of one column among those of its feature, -1 for one not seen `[rows]`. */
function categoryColumn(f: FeatureCategories, column: Tensor<'float64'>): Tensor<'int32'> {
  const cats = f.categories
  const missing = cats[cats.length - 1] === null
  const values = tensor(cats.filter((c): c is number => c !== null))
  const size = values.shape[0] ?? 0
  const absent = isnan(column)
  // A missing value is the last category when there is one. A value is found when the first category not below it is it.
  const nan = missing ? size : -1
  if (size === 0) return cast(where(absent, nan, -1), 'int32') as Tensor<'int32'>
  const at = searchsorted(values, column)
  const found = logicalAnd(less(at, size), equal(take(values, minimum(at, size - 1)), column))
  return cast(where(absent, nan, where(found, at, -1)), 'int32') as Tensor<'int32'>
}

/** The category of each value of the rows among those of its feature, -1 for one not seen `[rows, features]`. */
export function categoryCodeTensor(features: readonly FeatureCategories[], m: MatrixView): Tensor<'int32'> {
  const columns = unstack(fromView(m), 1) as Tensor<'float64'>[]
  return stack(
    features.map((f, j) => categoryColumn(f, columns[j] as Tensor<'float64'>)),
    1,
  ) as Tensor<'int32'>
}

/** {@link categoryCodeTensor} as the storage of its tensor, row by row, for the encoders that read it in place. */
export function categoryCodes(features: readonly FeatureCategories[], m: MatrixView): Int32Array {
  return categoryCodeTensor(features, m).data as Int32Array
}

/** The codes as a tensor `[rows, features]`. */
export function codesTensor(codes: Int32Array, rows: number, features: number): Tensor<'int32'> {
  return fromStorage(codes, [rows, features], 'int32') as Tensor<'int32'>
}
