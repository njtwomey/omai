// How a fitted categorical encoder finds a value among a feature's categories, and the codes it reports: shared by the
// encoders of encoders.ts and supervised-encoders.ts.

import { fromStorage, type Tensor } from '../../tensor/index.ts'
import type { MatrixView } from '../validation.ts'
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

/** The category of each value of the rows among those of its feature, -1 for one not seen `[rows, features]`. */
export function categoryCodes(features: readonly FeatureCategories[], m: MatrixView): Int32Array {
  const d = features.length
  const out = new Int32Array(m.n * d)
  for (let i = 0; i < m.n; i++) {
    for (let j = 0; j < d; j++) out[i * d + j] = categoryIndex(features[j] as FeatureCategories, m.data[i * d + j] ?? 0)
  }
  return out
}

/** The codes as a tensor `[rows, features]`. */
export function codesTensor(codes: Int32Array, rows: number, features: number): Tensor<'int32'> {
  return fromStorage(codes, [rows, features], 'int32') as Tensor<'int32'>
}
