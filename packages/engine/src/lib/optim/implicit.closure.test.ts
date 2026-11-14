import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { isOmaiError } from '../base/index.ts'
import { div, mul, sqrt, square, sub, sum, type Tensor, tensor, toFlat, type Value } from '../tensor/index.ts'
import * as O from './index.ts'

// x^2 = w * theta: x* = sqrt(w theta), so d x* / d w = sqrt(theta) / (2 sqrt(w)) = 0.25 at w = 4, theta = 1.
describe('implicit differentiation with a residual that closes over a differentiated value', () => {
  const theta = tensor([1])
  const w = tensor([4])

  it('rejects a residual that captures a value being differentiated, instead of dropping its derivative', () => {
    let caught: unknown
    try {
      grad((v: Value) =>
        sum(
          O.implicitRoot(
            (x, th) => sub(mul(x, x), mul(v, th as Value)),
            (th) => sqrt(mul(w, th)),
          )(theta),
        ),
      )(w)
    } catch (e) {
      caught = e
    }
    expect(isOmaiError(caught, 'not-differentiable')).toBe(true)
    expect((caught as Error).message).toMatch(/implicitRoot/)
    expect((caught as Error).message).toMatch(/closes over/)
  })

  it('rejects the same for implicitFixedPoint and implicitArgmin', () => {
    expect(() =>
      grad((v: Value) =>
        sum(
          O.implicitFixedPoint(
            (x, th) => div(mul(v, th as Value), x),
            (th) => sqrt(mul(w, th)),
          )(theta),
        ),
      )(w),
    ).toThrow(/closes over/)
    expect(() =>
      grad((v: Value) =>
        sum(
          O.implicitArgmin(
            (x, th) => sub(square(x), mul(mul(v, th as Value), x)),
            (th) => div(mul(w, th), 2),
          )(theta),
        ),
      )(w),
    ).toThrow(/closes over/)
  })

  it('differentiates the value when it is passed as a parameter: 0.25, the closed form', () => {
    const root = O.implicitRoot(
      (x, wv, th) => sub(mul(x, x), mul(wv as Value, th as Value)),
      (wv, th) => sqrt(mul(wv as Tensor, th as Tensor)),
    )
    const g = grad((v: Value) => sum(root(v, theta)))(w)
    expect(toFlat(g)[0]).toBeCloseTo(0.25, 12)
  })

  it('still accepts a residual that captures constants', () => {
    const c = tensor([4])
    const root = O.implicitRoot(
      (x, th) => sub(mul(x, x), mul(c, th as Value)),
      (th) => sqrt(mul(c, th as Tensor)),
    )
    // d sqrt(c theta) / d theta = sqrt(c) / (2 sqrt(theta)) = 1
    expect(toFlat(grad((t: Value) => sum(root(t)))(theta))[0]).toBeCloseTo(1, 12)
  })
})
