// Checks of the tangents and cotangents that cross a boundary of the transforms: the ones a caller passes in and the ones a
// derivative rule returns. A tangent or cotangent has the shape and dtype of the value it belongs to; a rule that returns
// anything else (a scalar for a vector, a float32 array for a float64 input) would otherwise be summed in silently by
// broadcasting and give a wrong or mistyped gradient with no error.

import { OmaiError } from '../base/index.ts'
import { type DType, isFloat, type Shape } from '../tensor/index.ts'

interface Typed {
  readonly shape: Shape
  readonly dtype: DType
}

const showShape = (s: Shape): string => `[${s.join(', ')}]`

/**
 * Throw a precise error when `got` does not have the shape and dtype of `want`. Non-float `want` values are not checked:
 * integer and boolean values carry no tangent or cotangent.
 *
 * @param got - The tangent or cotangent.
 * @param want - The value it belongs to.
 * @param what - A description of `got`, such as "the vjp rule of primitive mul returned a cotangent for input 0".
 */
export function expectSameAval(got: Typed, want: Typed, what: string): void {
  if (!isFloat(want.dtype)) return
  const shapeOk = got.shape.length === want.shape.length && got.shape.every((n, i) => n === want.shape[i])
  if (!shapeOk) {
    throw new OmaiError(
      'shape',
      `${what} with shape ${showShape(got.shape)}, but it must have shape ${showShape(want.shape)}`,
      { got: got.shape, want: want.shape },
    )
  }
  if (got.dtype !== want.dtype) {
    throw new OmaiError('dtype', `${what} with dtype ${got.dtype}, but it must have dtype ${want.dtype}`, {
      got: got.dtype,
      want: want.dtype,
    })
  }
}
