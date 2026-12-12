/**
 * The global minimum-variance portfolio of a covariance estimate and the risk of a portfolio under one: the standard
 * downstream test of how good a covariance matrix is, since estimation error in the matrix is amplified by the inverse.
 */

import { OmaiError } from '../base/index.ts'
import { dpotrf, dpotrs } from '../numerics/linalg/index.ts'
import {
  asTensor,
  fromStorage,
  item,
  matmul,
  ones,
  reshape,
  sqrt,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'

function covarianceOf(who: string, covariance: TensorLike): { value: Value; p: number } {
  const t = asTensor(covariance)
  if (t.shape.length !== 2 || t.shape[0] !== t.shape[1])
    throw new OmaiError('shape', `${who}: the covariance must be a square matrix`)
  return { value: t, p: t.shape[0] ?? 0 }
}

/**
 * The weights of the fully invested portfolio of least variance, w = S^-1 1 / (1^T S^-1 1) (they sum to one, and may be
 * negative: short positions are allowed). It is undefined for a covariance that is singular or nearly so (its Cholesky
 * pivots differ by more than a factor of 1e5), which is the case of a sample covariance with fewer observations than assets.
 *
 * @param covariance - The covariance matrix `[p, p]`.
 * @returns The weights `[p]`, or `null` when the matrix is not positive definite and well conditioned.
 * @throws OmaiError with code `shape` unless the matrix is square.
 * @index function Weights of the global minimum-variance portfolio of a covariance.
 * @example
 * ```ts
 * import { minimumVarianceWeights } from 'omai-engine/covariance'
 * minimumVarianceWeights([[4, 0], [0, 1]]) // => [0.2, 0.8]
 * ```
 */
export function minimumVarianceWeights(covariance: TensorLike): Value | null {
  const { value, p } = covarianceOf('minimumVarianceWeights', covariance)
  const { factor, info } = dpotrf(toFlat(value), p)
  if (info !== 0) return null
  let lo = Number.POSITIVE_INFINITY
  let hi = 0
  for (let i = 0; i < p; i++) {
    lo = Math.min(lo, factor[i * p + i] ?? 0)
    hi = Math.max(hi, factor[i * p + i] ?? 0)
  }
  if (!(lo > 1e-5 * hi)) return null
  const solved = dpotrs(factor, toFlat(ones([p])), p)
  let total = 0
  for (const v of solved) total += v
  return fromStorage(
    Float64Array.from(solved, (v) => v / total),
    [p],
    'float64',
  )
}

/**
 * The standard deviation sqrt(w^T S w) of a portfolio with weights w under a covariance S.
 *
 * @param weights - The weights `[p]`.
 * @param covariance - The covariance matrix `[p, p]`.
 * @returns The risk.
 * @throws OmaiError with code `shape` when the weights and the matrix disagree in size.
 * @index function Standard deviation of a weighted portfolio under a covariance.
 * @example
 * ```ts
 * import { portfolioRisk } from 'omai-engine/covariance'
 * portfolioRisk([0.5, 0.5], [[4, 0], [0, 1]]) // => 1.118034
 * ```
 */
export function portfolioRisk(weights: TensorLike, covariance: TensorLike): number {
  const { value, p } = covarianceOf('portfolioRisk', covariance)
  const w = asTensor(weights)
  if (w.shape.length !== 1 || w.shape[0] !== p) throw new OmaiError('shape', `portfolioRisk: expected ${p} weights`)
  const column = reshape(w, [p, 1])
  return item(sqrt(reshape(matmul(reshape(w, [1, p]), matmul(value, column)), [])))
}
