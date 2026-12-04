// The trigamma kernel (recurrence to 10, the asymptotic series, the reflection below zero) against mpmath at 80 digits, the
// closed forms, the recurrence and reflection identities, and the Hurwitz zeta code that was the kernel of `polygamma(1, x)`
// before it (still the code of the higher orders): the two agree to a few units in the last place. The edge test lists
// where they do not: the old code gave Infinity at 1e308 and NaN at Infinity, and looped at minus Infinity.
import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { item, tensor, type Value } from '../../tensor/index.ts'
import { hurwitzZeta, trigamma as kernel, polygamma as polygammaKernel } from './_kernels.ts'
import * as S from './index.ts'

const INF = Number.POSITIVE_INFINITY
// Catalan's constant.
const CATALAN = 0.915965594177219

function rel(got: number, ref: number): number {
  return Math.abs(got - ref) / Math.abs(ref)
}

describe('trigamma kernel', () => {
  // [x, mpmath.polygamma(1, x)] at 80 digits, rounded to a double.
  const rows: readonly (readonly [number, number])[] = [
    [1e-5, 10000000001.644909],
    [0.01, 10001.621213528313],
    [0.3, 12.245364546107732],
    [0.5, 4.934802200544679],
    [0.9999, 1.6451745107027036],
    [1, 1.6449340668482264],
    [1.5, 0.9348022005446793],
    [2.5, 0.49035775610023485],
    [5.5, 0.19934238698962767],
    [9.99, 0.10527695014824179],
    [10, 0.10516633568168575],
    [10.0001, 0.10516523070978806],
    [15.5, 0.06664201358327597],
    [70, 0.014388240990859875],
    [1e3, 0.0010005001666666333],
    [1e5, 1.0000050000166667e-5],
    [1e10, 1.00000000005e-10],
    [1e15, 1.0000000000000005e-15],
    [1e150, 1e-150],
    [1e300, 1e-300],
    [1e308, 1e-308],
    [-0.5, 8.934802200544679],
    [-0.001, 1000001.6473414317],
    [-1e-5, 10000000001.644957],
    [-1.5, 9.379246644989124],
    [-2.999999, 999999999723.4501],
    [-2.000001, 999999999723.339],
    [-3.25, 19.474085068082154],
    [-10.5, 9.778757739814813],
    [-170.3, 15.073558918589168],
    [-1234.5678, 10.330468712502443],
    [-999999.75, 19.739207802178967],
  ]

  it('matches mpmath to 1e-14 from 1e-5 to 1e308 and for negative arguments, near the poles included', () => {
    for (const [x, ref] of rows) expect(rel(kernel(x), ref), `trigamma(${x})`).toBeLessThan(1e-14)
  })

  it('has the closed forms at the quarter points', () => {
    const pi2 = Math.PI ** 2
    const forms: readonly (readonly [number, number])[] = [
      [1, pi2 / 6],
      [0.5, pi2 / 2],
      [2, pi2 / 6 - 1],
      [0.25, pi2 + 8 * CATALAN],
      [0.75, pi2 - 8 * CATALAN],
      [-0.5, pi2 / 2 + 4],
    ]
    for (const [x, ref] of forms) expect(rel(kernel(x), ref), `trigamma(${x})`).toBeLessThan(4e-15)
  })

  it('satisfies the recurrence and the reflection formula', () => {
    for (const x of [0.1, 0.7, 3.3, 9.5, 12.5, 40.25]) {
      expect(Math.abs(kernel(x) - kernel(x + 1) - 1 / x ** 2), `recurrence at ${x}`).toBeLessThan(2e-15 * kernel(x))
    }
    for (const x of [0.1, 0.5, 0.9, 2.3, 7.75, -1.3]) {
      const reflected = kernel(x) + kernel(1 - x)
      expect(rel(reflected, Math.PI ** 2 / Math.sin(Math.PI * x) ** 2), `reflection at ${x}`).toBeLessThan(2e-14)
    }
  })

  it('agrees with the Hurwitz zeta code it replaced, to a few units in the last place', () => {
    // psi'(x) = zeta(2, x) for x > 0, and for x < 0 the recurrence over the poles to the first argument above 1, which is what
    // `polygamma(1, x)` did.
    for (let i = 0; i < 400; i++) {
      const x = 0.05 + i * 0.37
      expect(rel(kernel(x), hurwitzZeta(2, x)), `x = ${x}`).toBeLessThan(2e-15)
    }
    for (let i = 1; i < 300; i++) {
      const x = -i * 0.21
      if (Number.isInteger(x)) continue
      let shifted = x
      let poles = 0
      while (shifted < 1) {
        poles += 1 / shifted ** 2
        shifted += 1
      }
      expect(rel(kernel(x), poles + hurwitzZeta(2, shifted)), `x = ${x}`).toBeLessThan(2e-15)
    }
  })

  it('answers the edges: NaN, the limit at infinity, the poles, overflow and the arguments the old code lost', () => {
    expect(kernel(Number.NaN)).toBeNaN()
    expect(kernel(INF)).toBe(0)
    expect(kernel(-INF)).toBeNaN()
    for (const pole of [0, -0, -1, -2, -100, -1e300]) expect(kernel(pole), `pole ${pole}`).toBe(INF)
    // psi'(x) ~ 1 / x^2 overflows below 7.5e-155; just above it the square is a subnormal in a naive 1 / (x x).
    expect(kernel(1e-160)).toBe(INF)
    expect(kernel(5e-324)).toBe(INF)
    expect(rel(kernel(1.1e-154), 1 / 1.1e-154 ** 2 + Math.PI ** 2 / 6)).toBeLessThan(1e-15)
    // The Hurwitz route gave Infinity at 1e308 (the first term's square underflows) and NaN at Infinity.
    expect(kernel(1e308)).toBe(1e-308)
  })

  it('is what polygamma(1, x), trigamma and the derivative of digamma evaluate', () => {
    for (const x of [-7.3, -0.4, 0.02, 0.8, 4.4, 9.9, 31.5, 1e6]) {
      expect(polygammaKernel(1, x), `kernel polygamma at ${x}`).toBe(kernel(x))
      expect(item(S.polygamma(1, x)), `polygamma(1, ${x})`).toBe(kernel(x))
      expect(item(S.trigamma(x)), `trigamma(${x})`).toBe(kernel(x))
      expect(item(grad((v: Value) => S.digamma(v))(tensor(x)) as Value), `d digamma at ${x}`).toBe(kernel(x))
    }
    // The derivative of trigamma is polygamma(2, x): the higher orders keep the general code.
    expect(item(grad((v: Value) => S.trigamma(v))(tensor(2.5)) as Value)).toBe(polygammaKernel(2, 2.5))
  })
})
