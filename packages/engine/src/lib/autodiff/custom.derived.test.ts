import { describe, expect, it } from 'vitest'
import { bind1, cast, cos, definePrimitive, mul, sin, sum, tensor, toFlat, type Value } from '../tensor/index.ts'
import { checkPrimitive } from './check.ts'
import { customVjp } from './custom.ts'
import { grad, hessian, hvp, jacfwd, jacrev, jvp, vhp } from './transforms.ts'
import { vmap } from './vmap.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))
function expectClose(got: readonly number[], want: readonly number[], tol = 1e-12): void {
  expect(got.length).toBe(want.length)
  want.forEach((w, i) => {
    expect(Math.abs((got[i] ?? Number.NaN) - w)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(w)))
  })
}

// A customVjp with no jvp: x^2 with the hand-written reverse rule 2 x g.
const square = customVjp({ name: 'cvSquare', forward: (x) => mul(x, x), vjp: (g, [x]) => [mul(g, mul(x as Value, 2))] })
const cube = customVjp({
  name: 'cvCube',
  forward: (x) => mul(mul(x, x), x),
  vjp: (g, [x]) => [mul(g, mul(mul(x as Value, x as Value), 3))],
})

describe('a customVjp without a jvp rule is differentiable in forward mode and at second order', () => {
  it('the review reproduction: hessian of sum(cv(x)) at [3]', () => {
    expectClose(flat(hessian((x: Value) => sum(square(x)))(tensor([3]))), [2])
  })

  it('gives the closed-form Hessian, Hessian-vector and vector-Hessian products', () => {
    const x = tensor([3, -1, 0.5])
    expectClose(flat(hessian((v: Value) => sum(square(v)))(x)), [2, 0, 0, 0, 2, 0, 0, 0, 2])
    expectClose(flat(hvp((v: Value) => sum(square(v)), x, tensor([1, 2, 3]))), [2, 4, 6])
    expectClose(flat(vhp((v: Value) => sum(square(v)), x, tensor([1, 2, 3]))), [2, 4, 6])
    expectClose(flat(jacfwd((v: Value) => square(v))(x)), [6, 0, 0, 0, -2, 0, 0, 0, 1])
    expectClose(flat(jacrev((v: Value) => square(v))(x)), [6, 0, 0, 0, -2, 0, 0, 0, 1])
  })

  it('the tangent of the forward value is the Jacobian times the direction', () => {
    expectClose(flat(jvp(square, tensor([3, -1]), tensor([1, 2])).tangent), [6, -4])
    expectClose(flat(jvp(cube, tensor([2, -1]), tensor([1, 2])).tangent), [12, 6])
  })

  it('is composed with other operations at second order: hessian of sum(sin(cv(x)))', () => {
    const x = [0.5, 1.5]
    const h = flat(hessian((v: Value) => sum(sin(square(v))))(tensor(x)))
    // d2/dx2 sin(x^2) = 2 cos(x^2) - 4 x^2 sin(x^2)
    expectClose(h, [2 * Math.cos(0.25) - Math.sin(0.25), 0, 0, 2 * Math.cos(2.25) - 9 * Math.sin(2.25)])
  })

  it('reaches third order: grad of grad of grad of x^3 is 6', () => {
    const d3 = grad((a: Value) => grad((b: Value) => grad((c: Value) => sum(cube(c)))(b))(a))
    expectClose(flat(d3(tensor(1.7))), [6])
    // and with the cos path: d3/dx3 sin(x^3)... through a plain function of the custom one
    const d2 = hessian((v: Value) => sum(cos(cube(v))))(tensor([0.8]))
    // f = cos(x^3): f'' = -9 x^4 cos(x^3) - 6 x sin(x^3)
    expectClose(flat(d2), [-9 * 0.8 ** 4 * Math.cos(0.8 ** 3) - 6 * 0.8 * Math.sin(0.8 ** 3)])
  })

  it('handles several inputs and an input with no derivative', () => {
    const product = customVjp({
      name: 'cvProduct',
      forward: (a, b) => mul(a, b),
      vjp: (g, [a, b]) => [mul(g, b as Value), mul(g, a as Value)],
    })
    const a = tensor([1, 2, 3])
    // jvp of a function of one value that feeds both inputs: out = v * 2v = 2 v^2, tangent = 4 v t
    expectClose(flat(jvp((v: Value) => product(v, mul(v, 2)), a, tensor([1, 1, 2])).tangent), [4, 8, 24])
    expectClose(flat(hessian((v: Value) => sum(product(v, mul(v, 2))))(tensor([1, 2]))), [4, 0, 0, 4])
    // an integer input beside a float one: only the float one has a tangent
    const scaled = customVjp({
      name: 'cvScaled',
      forward: (x, k) => mul(x, cast(k, 'float64')),
      vjp: (g, [, k]) => [mul(g, cast(k as Value, 'float64')), null],
    })
    expectClose(
      flat(jvp((v: Value) => scaled(v, tensor([3], { dtype: 'int32' })), tensor([1]), tensor([2])).tangent),
      [6],
    )
  })

  it('a jvp rule written by hand is still the one used', () => {
    let calls = 0
    const hand = customVjp({
      name: 'cvHand',
      forward: (x) => mul(x, x),
      vjp: (g, [x]) => [mul(g, mul(x as Value, 2))],
      jvp: ([x], [t]) => {
        calls += 1
        return t === null || t === undefined ? null : mul(t, mul(x as Value, 2))
      },
    })
    expectClose(flat(jvp(hand, tensor([3]), tensor([1])).tangent), [6])
    expect(calls).toBe(1)
  })

  it('works under vmap and in a reverse-over-forward composition', () => {
    const batch = tensor([
      [1, 2],
      [3, 4],
    ])
    expectClose(flat(vmap((v: Value) => hessian((u: Value) => sum(square(u)))(v))(batch)), [2, 0, 0, 2, 2, 0, 0, 2])
    const f = (v: Value) => sum(mul(jvp(square, v, tensor([1, 1])).tangent, v)) // sum(2 v * v)
    expectClose(flat(grad(f)(tensor([1, 2]))), [4, 8])
  })

  it('passes the conformance check, including the second-order check', () => {
    expect(checkPrimitive((v) => square(v), [tensor([0.3, -1.2, 2])], { order: 2 }).failures).toEqual([])
    expect(
      checkPrimitive((a, b) => mul(cube(a), sin(b)), [tensor([0.3, -1.2]), tensor([2, 0.4])], { order: 2 }).failures,
    ).toEqual([])
  })
})

describe('hessian by reverse over reverse', () => {
  it('equals the default and works through a customVjp without a jvp', () => {
    const f = (v: Value) => sum(sin(square(v)))
    const x = tensor([0.5, 1.5])
    expectClose(flat(hessian(f, { mode: 'reverse' })(x)), flat(hessian(f)(x)))
    expect(hessian(f, { mode: 'reverse' })(x).shape).toEqual([2, 2])
  })
})

describe('the error for a primitive without a forward rule says what to do', () => {
  it('names the primitive and the way out', () => {
    const noJvp = definePrimitive<null>({
      name: 'onlyReverse',
      abstractEval: ([x]) => [x as NonNullable<typeof x>],
      impl: ([x]) => [x as never],
      vjp: ([g]) => [g ?? null],
    })
    expect(() => jvp((x: Value) => bind1(noJvp, [x], null), tensor([1]), tensor([1]))).toThrow(
      /onlyReverse.*no derivative rule.*jvp/,
    )
  })
})
