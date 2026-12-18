// A shared helper of the golden tests of embeddings: the sign convention the oracle's `sign_fixed` applies.
import { argmaxOf } from '../lib/base/index.ts'

/**
 * Each column of a matrix flipped so that its entry of largest magnitude is positive, the convention of the oracle's
 * `sign_fixed`: eigenvectors and principal axes are defined only up to sign, so both sides are compared after it.
 *
 * @param rows - A matrix `[n, k]`.
 * @returns The matrix with the signs fixed.
 */
export function signFixedColumns(rows: readonly (readonly number[])[]): number[][] {
  const k = rows[0]?.length ?? 0
  const signs = Array.from({ length: k }, (_, c) => {
    const column = rows.map((r) => r[c] ?? 0)
    const lead = column[argmaxOf(column.map(Math.abs))] ?? 0
    return lead < 0 ? -1 : 1
  })
  return rows.map((r) => r.map((v, c) => v * (signs[c] ?? 1)))
}
