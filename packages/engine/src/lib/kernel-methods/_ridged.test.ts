// The inverse of a ridged Gram matrix: by the Cholesky factor when the matrix is positive definite, by LU when it is not.
import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { inv } from '../numerics/linalg/index.ts'
import { add, eye, item, mul, swapaxes, tensor, toFlat, type Value } from '../tensor/index.ts'
import { invRidged } from './_ridged.ts'
import { kernelCca } from './kernel-multivariate.ts'
import { looScore } from './kernel-selection.ts'

describe('invRidged', () => {
  it('inverts K + alpha I of a positive semi-definite Gram matrix to the inverse of LU, exactly symmetric', () => {
    const k = [
      [2, 1, 0.5],
      [1, 2, 0.25],
      [0.5, 0.25, 1],
    ]
    const a = add(k, mul(eye(3), 0.3))
    const got = invRidged(a)
    const reference = toFlat(inv(a))
    toFlat(got).forEach((x, i) => {
      expect(Math.abs(x - (reference[i] ?? 0))).toBeLessThan(1e-14)
    })
    expect(toFlat(got)).toEqual(toFlat(swapaxes(got, 0, 1)))
  })

  it('falls back to LU for a symmetric matrix that is not positive definite (the sigmoid kernel)', () => {
    // Eigenvalues 3 and -1: the Cholesky factor does not exist, and the inverse is [[-1, 2], [2, -1]] / 3.
    const a = [
      [1, 2],
      [2, 1],
    ]
    expect(toFlat(invRidged(a))).toEqual(toFlat(inv(a)))
    toFlat(invRidged(a)).forEach((x, i) => {
      expect(x).toBeCloseTo([-1 / 3, 2 / 3, 2 / 3, -1 / 3][i] ?? 0, 14)
    })
  })

  it('still throws a value error for a singular matrix', () => {
    expect(() =>
      invRidged([
        [1, 1],
        [1, 1],
      ]),
    ).toThrow(OmaiError)
  })

  it('is what the leave-one-out score reads: an indefinite Gram matrix gives the closed form, and the gradient is finite', () => {
    // A = K + 0.5 I = [[1.5, 2], [2, 1.5]], A^-1 y = [2.5, -4.5] / -1.75 and (A^-1)_ii = -1.5 / 1.75: the residuals 2.5 / 1.5 and -4.5 / 1.5.
    const k = [
      [1, 2],
      [2, 1],
    ]
    expect(item(looScore(k, [3, 1], 0.5))).toBeCloseTo((6.25 + 20.25) / 2 / 2.25, 13)
    // The gradient in the ridge, through the LU inverse, against a central difference.
    const g = grad((alpha: Value) => looScore(k, [3, 1], alpha))(tensor(0.5))
    const h = 1e-6
    const difference = (item(looScore(k, [3, 1], 0.5 + h)) - item(looScore(k, [3, 1], 0.5 - h))) / (2 * h)
    expect(item(g)).toBeCloseTo(difference, 6)
  })

  it('serves kernel CCA: the correlations of two related blocks are finite and at most one', () => {
    const x = [[0], [1], [2], [3], [4]]
    const y = [[1], [3], [2], [5], [4]]
    const { correlations } = kernelCca(x, y, { regularisation: 0.1 })
    expect(correlations[0] ?? Number.NaN).toBeGreaterThan(0)
    expect(correlations[0] ?? Number.NaN).toBeLessThanOrEqual(1 + 1e-12)
  })
})
