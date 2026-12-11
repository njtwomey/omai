import { describe, expect, it } from 'vitest'
import { linalg } from '../numerics/index.ts'
import { key, normal } from '../random/index.ts'
import { matmul, toArray, toFlat } from '../tensor/index.ts'
import { covarianceEstimator } from './shrinkage.ts'

// covarianceEstimator takes the precision matrix from a Cholesky factor when the covariance is positive definite and well
// conditioned (200 by 200: 5 ms against 200 ms for the pseudo-inverse) and from the SVD otherwise.
describe('the precision of a fitted covariance', () => {
  it('is the inverse of a well conditioned covariance, equal to the pseudo-inverse to rounding', () => {
    const x = normal(key(3), [60, 8])
    const fit = covarianceEstimator({ method: 'empirical' }).fit({ x })
    const reference = toFlat(linalg.pinv(fit.params.covariance))
    const precision = fit.params.precision.flat()
    for (let i = 0; i < reference.length; i++) expect(precision[i]).toBeCloseTo(reference[i] ?? 0, 9)
    const product = toArray(linalg.pinv(fit.params.precision)) as number[][]
    for (let i = 0; i < 8; i++) expect(product[i]?.[i]).toBeCloseTo(fit.params.covariance[i]?.[i] ?? 0, 9)
  })

  it('is the pseudo-inverse when there are fewer observations than variables', () => {
    const x = normal(key(4), [5, 8])
    const { covariance, precision } = covarianceEstimator({ method: 'empirical' }).fit({ x }).params
    // The Moore-Penrose condition S P S = S holds for the pseudo-inverse and fails for any other generalised inverse choice.
    const sps = toArray(matmul(matmul(covariance, precision), covariance)) as number[][]
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) expect(sps[i]?.[j]).toBeCloseTo(covariance[i]?.[j] ?? 0, 8)
  })
})
