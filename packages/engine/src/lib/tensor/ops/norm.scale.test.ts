import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, hessian, jacfwd, vmap } from '../../autodiff/index.ts'
import { norm, sqrt, square, std, sum, tensor, toFlat, type Value, zeros } from '../index.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))
function expectClose(got: readonly number[], want: readonly number[], tol = 1e-12): void {
  expect(got.length).toBe(want.length)
  want.forEach((w, i) => {
    expect(Math.abs((got[i] ?? Number.NaN) - w)).toBeLessThanOrEqual(tol * Math.max(1e-300, Math.abs(w)))
  })
}
const R = Math.SQRT1_2

describe('norm and std at the edges of the floating-point range', () => {
  it('the review reproductions: the gradient of the 2-norm at 1e-200 and 1e200, in float64 and float32', () => {
    expectClose(flat(grad((x: Value) => norm(x))(tensor([1e-200, 1e-200]))), [R, R])
    expectClose(flat(grad((x: Value) => norm(x))(tensor([1e200, 1e200]))), [R, R])
    expectClose(flat(grad((x: Value) => norm(x))(tensor([1e20, 1e20], { dtype: 'float32' }))), [R, R], 1e-6)
    expectClose(flat(grad((x: Value) => norm(x))(tensor([1e-25, 1e-25], { dtype: 'float32' }))), [R, R], 1e-6)
  })

  it('the value does not overflow or underflow', () => {
    expectClose(flat(norm(tensor([3e200, 4e200]))), [5e200])
    expectClose(flat(norm(tensor([3e-200, 4e-200]))), [5e-200])
    expectClose(flat(norm(tensor([3e300, 4e300]))), [5e300])
    expectClose(flat(norm(tensor([3e-320, 4e-320]))), [5e-320], 1e-2)
    expectClose(flat(norm(tensor([3e20, 4e20], { dtype: 'float32' }))), [5e20], 1e-6)
  })

  it('has the gradient x / |x| at those scales, for each entry', () => {
    for (const s of [1e-300, 1e-200, 1e-155, 1e155, 1e200, 1e300]) {
      expectClose(flat(grad((x: Value) => norm(x))(tensor([3 * s, 4 * s]))), [0.6, 0.8])
    }
  })

  it('scales each lane of an axis reduction on its own', () => {
    const x = tensor([
      [1, 1],
      [1e-200, 1e-200],
      [1e200, 1e200],
    ])
    expectClose(flat(norm(x, 2, 1)), [Math.SQRT2, Math.SQRT2 * 1e-200, Math.SQRT2 * 1e200])
    expectClose(flat(grad((v: Value) => sum(norm(v, 2, 1)))(x)), [R, R, R, R, R, R])
    expectClose(flat(norm(x, 2, 1, true)), [Math.SQRT2, Math.SQRT2 * 1e-200, Math.SQRT2 * 1e200])
  })

  it('has a finite, right Hessian at a large scale: (I - u u^T) / |x|', () => {
    const h = flat(hessian((x: Value) => norm(x))(tensor([3e200, 4e200])))
    const n = 5e200
    expectClose(h, [(1 - 0.36) / n, -0.48 / n, -0.48 / n, (1 - 0.64) / n])
  })

  it('leaves the ordinary range as it was: the bits of sqrt(sum(x^2))', () => {
    const xs = [0.3, -1.7, 2.9, 4.4, -0.01]
    const t = tensor(xs)
    expect(flat(norm(t))).toEqual(flat(sqrt(sum(square(t)))))
    expect(flat(grad((x: Value) => norm(x))(t))).toEqual(flat(grad((x: Value) => sqrt(sum(square(x))))(t)))
  })

  it('a forward-mode derivative at a large scale agrees', () => {
    expectClose(flat(jacfwd((x: Value) => norm(x))(tensor([3e200, 4e200]))), [0.6, 0.8])
  })

  it('std: value and gradient at 1e-200 and 1e200', () => {
    // std of [a, 3a] is a, and d std / dx = (x - mean) / (n std) = -0.5, +0.5
    expectClose(flat(std(tensor([1e200, 3e200]))), [1e200])
    expectClose(flat(std(tensor([1e-200, 3e-200]))), [1e-200])
    expectClose(flat(grad((x: Value) => std(x))(tensor([1e200, 3e200]))), [-0.5, 0.5])
    expectClose(flat(grad((x: Value) => std(x))(tensor([1e-200, 3e-200]))), [-0.5, 0.5])
    expectClose(flat(grad((x: Value) => std(x))(tensor([1e20, 3e20], { dtype: 'float32' }))), [-0.5, 0.5], 1e-6)
  })

  it('std of a constant stays a zero gradient, and ordinary values are unchanged', () => {
    expectClose(flat(grad((x: Value) => std(x))(tensor([2, 2, 2]))), [0, 0, 0])
    expectClose(flat(std(tensor([2, 4, 4, 4, 5, 5, 7, 9]))), [2])
  })

  it('works inside vmap (the plain path) and passes checkPrimitive in the ordinary range', () => {
    expectClose(
      flat(
        vmap((x: Value) => norm(x))(
          tensor([
            [3, 4],
            [6, 8],
          ]),
        ),
      ),
      [5, 10],
    )
    expect(checkPrimitive((v) => norm(v), [tensor([0.3, -1.2, 2])], { order: 2 }).failures).toEqual([])
  })
})

describe('the gradient of a norm at the zero vector is the subgradient 0', () => {
  it('for the 2-norm, the p-norms with 1 < p, and over an axis', () => {
    for (const ord of [2, 1.5, 3, 4, 10]) {
      expectClose(flat(grad((x: Value) => norm(x, ord))(zeros([2]))), [0, 0])
      expectClose(flat(grad((x: Value) => norm(x, ord))(zeros([2, 3]))), [0, 0, 0, 0, 0, 0])
    }
    expectClose(flat(grad((x: Value) => norm(x, 3))(tensor([0, 2]))), [0, 1])
    // x_i |x_i|^(p-2) / |x|^(p-1) = 2 * 2^-0.5 / 2^0.5 = 1
    expectClose(flat(grad((x: Value) => norm(x, 1.5))(tensor([0, 2]))), [0, 1])
  })

  it('lane by lane: only the zero lane gets the subgradient', () => {
    const x = tensor([
      [0, 0],
      [3, 4],
    ])
    for (const ord of [2, 3]) {
      const g = flat(grad((v: Value) => sum(norm(v, ord, 1)))(x))
      expectClose(g.slice(0, 2), [0, 0])
      expect(g.slice(2).every(Number.isFinite)).toBe(true)
    }
    expectClose(flat(grad((v: Value) => sum(norm(v, 2, 1)))(x)).slice(2), [0.6, 0.8])
  })

  it('is finite in forward mode too', () => {
    expectClose(flat(jacfwd((x: Value) => norm(x, 3))(zeros([2]))), [0, 0])
  })
})
