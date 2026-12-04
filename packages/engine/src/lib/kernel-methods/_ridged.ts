// The inverse of a ridged Gram matrix K + alpha I, shared by the kernel-methods estimators and criteria that need the whole inverse
// (kernel ridge and its leave-one-out and GCV scores, kernel CCA, the multiple-kernel objective).
import { OmaiError } from '../base/index.ts'
import { inv } from '../numerics/linalg/index.ts'
import type { TensorLike, Value } from '../tensor/index.ts'

/**
 * The inverse of `K + alpha I`, from its Cholesky factor (a third of the work of the LU inverse, and exactly symmetric) when the
 * matrix is symmetric positive definite, which it is for a positive semi-definite Gram matrix and `alpha > 0`. A matrix that is
 * not (a kernel that is not positive semi-definite, such as the sigmoid) is inverted by LU, as scikit-learn's `KernelRidge` falls
 * back from its Cholesky solve. Differentiable either way, in the matrix and so in a ridge or a kernel parameter that made it.
 */
export function invRidged(ridged: TensorLike): Value {
  try {
    return inv(ridged, { assume: 'spd' })
  } catch (error) {
    if (!(error instanceof OmaiError) || error.code !== 'value') throw error
    return inv(ridged)
  }
}
