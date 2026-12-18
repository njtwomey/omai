// Private: the inverse of a scatter matrix by its Cholesky factor, shared by the robust fits.

import { OmaiError } from '../base/index.ts'
import { dpotrf, dpotrs } from '../numerics/linalg/index.ts'
import { eye, fromStorage, toFlat, type Value } from '../tensor/index.ts'

/**
 * The inverse of a symmetric positive definite matrix by its Cholesky factor, with the log of its determinant.
 */
export function invert(who: string, v: Value, p: number): { inverse: Value; logDet: number } {
  const { factor, info } = dpotrf(toFlat(v), p)
  if (info !== 0)
    throw new OmaiError(
      'singular',
      `${who}: the scatter matrix became singular (too few observations for ${p} variables?)`,
    )
  let logDet = 0
  for (let i = 0; i < p; i++) logDet += 2 * Math.log(factor[i * p + i] ?? 1)
  return { inverse: fromStorage(dpotrs(factor, toFlat(eye(p)), p, p), [p, p], 'float64'), logDet }
}
