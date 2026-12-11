import { describe, expect, it } from 'vitest'
import { add, mul, square, sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { gradientReversal } from './custom.ts'
import { grad, valueAndGrad } from './index.ts'

describe('gradientReversal', () => {
  it('is the identity on the forward pass', () => {
    expect(toArray(gradientReversal(tensor([1, -2, 3]), 0.7))).toEqual([1, -2, 3])
  })

  it('returns minus lambda times the incoming gradient', () => {
    const loss = (x: Value): Value => sum(square(gradientReversal(x, 0.5)))
    const { value, grad: g } = valueAndGrad(loss)(tensor([1, 2]))
    expect(toArray(value)).toBe(5)
    expect(toArray(g)).toEqual([-1, -2])
  })

  it('defaults to a factor of one and a zero factor stops the gradient', () => {
    expect(toArray(grad((x: Value) => sum(square(gradientReversal(x))))(tensor([3])))).toEqual([-6])
    expect(toFlat(grad((x: Value) => sum(square(gradientReversal(x, 0))))(tensor([3])))[0]).toBeCloseTo(0, 15)
  })

  it('reverses only the path through the layer, so the extractor climbs what the head descends', () => {
    // f(x) = 2x feeds a head that takes a plain path (adds f) and a reversed path (adds 3 f with lambda 2).
    const total = (x: Value): Value => {
      const f = mul(x, 2)
      return sum(add(f, mul(gradientReversal(f, 2), 3)))
    }
    // d/dx = 2 (plain) + 2 * (-2 * 3) = 2 - 12.
    expect(toArray(grad(total)(tensor([1.5])))).toEqual([-10])
  })
})
