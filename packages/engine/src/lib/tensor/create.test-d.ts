import { describe, expectTypeOf, it } from 'vitest'
import {
  arange,
  eye,
  full,
  geomspace,
  indices,
  linspace,
  logspace,
  meshgrid,
  ones,
  type Tensor,
  tensor,
  tri,
  zeros,
} from './index.ts'

describe('the element type of a new tensor', () => {
  it('is float64 unless the dtype option says otherwise', () => {
    expectTypeOf(tensor([0.5])).toEqualTypeOf<Tensor<'float64'>>()
    expectTypeOf(tensor([1], { dtype: 'int32' })).toEqualTypeOf<Tensor<'int32'>>()
    expectTypeOf(zeros([2], { dtype: 'bool' })).toEqualTypeOf<Tensor<'bool'>>()
    expectTypeOf(indices([2])).toEqualTypeOf<Tensor<'int32'>>()
  })

  it('is never inferred from where the result goes', () => {
    const takesIndices = (_: Tensor<'int32'>): void => {}
    const takesValues = (_: Tensor<'float64'>): void => {}
    // @ts-expect-error: no dtype, so float64
    takesIndices(tensor([0.5]))
    // @ts-expect-error
    takesIndices(zeros([2]))
    // @ts-expect-error
    takesIndices(ones([2]))
    // @ts-expect-error
    takesIndices(full([2], 1))
    // @ts-expect-error
    takesIndices(arange(3))
    // @ts-expect-error
    takesIndices(linspace(0, 1, 3))
    // @ts-expect-error
    takesIndices(logspace(0, 1, 3))
    // @ts-expect-error
    takesIndices(geomspace(1, 10, 3))
    // @ts-expect-error
    takesIndices(eye(2))
    // @ts-expect-error
    takesIndices(tri(2))
    // @ts-expect-error
    takesIndices(meshgrid([0, 1], [0, 1])[0] ?? zeros([1]))
    // @ts-expect-error: the default of indices is int32
    takesValues(indices([2]))
  })
})
