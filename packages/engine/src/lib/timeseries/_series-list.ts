// A set of univariate series of any lengths, as the classifiers and clusterers of time series take them.

import { OmaiError } from '../base/index.ts'
import { asTensor, type TensorLike, toArray } from '../tensor/index.ts'

/** The series of a matrix (one a row) or of a list of series, each refused unless finite and not empty. */
export function seriesList(x: unknown, who: string): number[][] {
  const rows: unknown = Array.isArray(x)
    ? x.map((row) => toArray(asTensor(row as TensorLike)))
    : toArray(asTensor(x as TensorLike))
  if (!(Array.isArray(rows) && rows.length > 0 && rows.every((r) => Array.isArray(r) && r.length > 0)))
    throw new OmaiError('shape', `${who}: series are the rows of a matrix, or a list of series`)
  const series = rows as number[][]
  if (!series.every((r) => r.every((v) => Number.isFinite(v))))
    throw new OmaiError('value', `${who}: the series must be univariate and finite`)
  return series
}

/** The common length of the series, or undefined where they differ. */
export function commonLength(series: readonly (readonly number[])[]): number | undefined {
  const length = series[0]?.length
  return series.every((s) => s.length === length) ? length : undefined
}
