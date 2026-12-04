import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, hessian, jacfwd, jvp, vmap } from '../../autodiff/index.ts'
import { square, sub, sum, tanh, tensor, toFlat, type Value } from '../index.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))
// sech^2 x = 4 e^{-2|x|} / (1 + e^{-2|x|})^2, accurate for any |x|.
const sech2 = (x: number): number => (4 * Math.exp(-2 * Math.abs(x))) / (1 + Math.exp(-2 * Math.abs(x))) ** 2

describe('the derivative of tanh for a saturated input', () => {
  it('the review reproduction: grad(tanh)(20) is 4 e^-40, not 0', () => {
    expect(
      Math.abs((flat(grad((x: Value) => sum(tanh(x)))(tensor([20])))[0] as number) - 1.6993417021166e-17),
    ).toBeLessThan(1e-28)
    for (const x of [-300, -50, -25, -20, -12, -8.5, -3, 0, 0.4, 3, 8.5, 12, 19, 20, 25, 50, 300]) {
      const g = flat(grad((v: Value) => sum(tanh(v)))(tensor([x])))[0] as number
      expect(Math.abs(g - sech2(x))).toBeLessThanOrEqual(1e-14 * sech2(x))
      const t = flat(jvp(tanh, tensor([x]), tensor([1])).tangent)[0] as number
      expect(Math.abs(t - sech2(x))).toBeLessThanOrEqual(1e-14 * sech2(x))
    }
  })

  it('has the right second derivative: -2 tanh(x) sech^2(x)', () => {
    for (const x of [-12, -9, 9, 12, 20]) {
      const h = flat(hessian((v: Value) => sum(tanh(v)))(tensor([x])))[0] as number
      const want = -2 * Math.tanh(x) * sech2(x)
      expect(Math.abs(h - want)).toBeLessThanOrEqual(1e-13 * Math.abs(want))
    }
  })

  it('mixes saturated and ordinary entries in one tensor', () => {
    const xs = [0.3, -25, 1.5, 40, -0.1]
    const g = flat(grad((v: Value) => sum(tanh(v)))(tensor(xs)))
    xs.forEach((x, i) => {
      expect(Math.abs((g[i] as number) - sech2(x))).toBeLessThanOrEqual(1e-14 * sech2(x))
    })
  })

  it('holds in float32 too, which saturates sooner', () => {
    for (const x of [6, 9, 12, -12]) {
      const g = flat(grad((v: Value) => sum(tanh(v)))(tensor([x], { dtype: 'float32' })))[0] as number
      expect(Math.abs(g - sech2(x))).toBeLessThanOrEqual(1e-5 * sech2(x))
    }
  })

  it('leaves the ordinary range as it was, to the bit (1 - tanh^2)', () => {
    const t = tensor([0.3, -1.2, 2.5, -4, 0])
    expect(flat(grad((v: Value) => sum(tanh(v)))(t))).toEqual(flat(sub(1, square(tanh(t)))))
    // float32 rounds after each step, as the composition did
    const t32 = tensor([0.3, -1.2, 2.5, -3.9, 0], { dtype: 'float32' })
    expect(flat(grad((v: Value) => sum(tanh(v)))(t32))).toEqual(flat(sub(1, square(tanh(t32)))))
  })

  // Tensor review TB-5: the formula used to be chosen for the whole tensor from a look at its values, so an element's
  // gradient depended on its neighbours, and inside `vmap` (where the values cannot be read) the cancelling form was used
  // for every element (exactly 0 beyond about 19).
  it('chooses the formula for each element: a neighbour beyond the bound does not change an ordinary gradient', () => {
    const xs = [0.004, 0.3, -1.2, 2.5, -4, 7.4, 7.99]
    const alone = xs.map((x) => flat(grad((v: Value) => sum(tanh(v)))(tensor([x])))[0])
    const withSaturated = flat(grad((v: Value) => sum(tanh(v)))(tensor([...xs, 12, -40])))
    expect(withSaturated.slice(0, xs.length)).toEqual(alone)
    expect(withSaturated.slice(xs.length)).toEqual(
      [12, -40].map((x) => flat(grad((v: Value) => sum(tanh(v)))(tensor([x])))[0]),
    )
  })

  it('gives vmap the same slopes as the unbatched gradient, accurate beyond |x| = 19', () => {
    const xs = [9.5, -0.3, 25, 0.7, -19.5, 40]
    const rows = tensor([xs.slice(0, 3), xs.slice(3)])
    const batched = flat(vmap(grad((v: Value) => sum(tanh(v))))(rows))
    expect(batched).toEqual(flat(grad((v: Value) => sum(tanh(v)))(rows)))
    xs.forEach((x, i) => {
      expect(Math.abs((batched[i] as number) - sech2(x))).toBeLessThanOrEqual(1e-14 * sech2(x))
    })
    // Per-example Hessians through vmap: the diagonal is -2 tanh(x) sech^2(x).
    const h = flat(vmap(hessian((v: Value) => sum(tanh(v))))(rows))
    xs.forEach((x, i) => {
      const d = h[Math.floor(i / 3) * 9 + (i % 3) * 4] as number
      const exact = -2 * Math.tanh(x) * sech2(x)
      expect(Math.abs(d - exact)).toBeLessThanOrEqual(1e-13 * Math.abs(exact))
    })
    const jac = flat(vmap(jacfwd((v: Value) => tanh(v)))(rows))
    xs.forEach((x, i) => {
      expect(Math.abs((jac[Math.floor(i / 3) * 9 + (i % 3) * 4] as number) - sech2(x))).toBeLessThanOrEqual(
        1e-14 * sech2(x),
      )
    })
  })

  it('still passes the conformance check, with the second-order check, in both ranges', () => {
    expect(checkPrimitive(tanh, [tensor([0.3, -1.2, 2.5])], { order: 2 }).failures).toEqual([])
    expect(checkPrimitive(tanh, [tensor([9.5, -12, 0.2])], { order: 2, eps: 1e-5 }).failures).toEqual([])
  })
})
