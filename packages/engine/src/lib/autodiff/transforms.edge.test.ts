import { describe, expect, it } from 'vitest'
import { isOmaiError } from '../base/index.ts'
import { isTraced, mul, ones, sum, tensor, toArray, toFlat, type Value, zeros } from '../tensor/index.ts'
import { grad, gradAndAux, hessian, jacfwd, jacobian, jacrev, jvp, valueAndGrad, vjp } from './transforms.ts'

describe('the aux of valueAndGrad and gradAndAux', () => {
  it('is concrete at the top level when it depends on the input', () => {
    const { grad: g, aux } = gradAndAux((x: Value) => [sum(mul(x, x)), { pred: mul(x, 3) }] as const)(tensor([1, 2]))
    expect(toArray(g)).toEqual([2, 4])
    const pred = (aux as { pred: Value }).pred
    expect(isTraced(pred)).toBe(false)
    expect(toArray(pred)).toEqual([3, 6])
  })

  it('keeps plain data, nested records, arrays and numbers untouched', () => {
    const { aux } = gradAndAux((x: Value) => [sum(x), { n: 2, tag: 'a', list: [mul(x, 2), 5], none: null }] as const)(
      tensor([1, 2]),
    )
    expect(aux.n).toBe(2)
    expect(aux.tag).toBe('a')
    expect(aux.none).toBeNull()
    expect(toArray(aux.list[0] as Value)).toEqual([2, 4])
    expect(aux.list[1]).toBe(5)
  })

  it('carries the outer trace in a nested transform: the gradient through an aux is not silently zero', () => {
    // d/dy sum(x * y) = x
    const r = grad((y: Value) => {
      const { aux } = gradAndAux((x: Value) => [sum(mul(x, y)), mul(x, y)] as const)(tensor([3, 4]))
      return sum(aux as Value)
    })(tensor([1, 2]))
    expect(toArray(r)).toEqual([3, 4])
  })

  it('works through valueAndGrad with hasAux and grad with hasAux', () => {
    const { value, aux } = valueAndGrad((x: Value) => [sum(mul(x, x)), mul(x, 2)] as const, { hasAux: true })(
      tensor([1, 2]),
    )
    expect(toArray(value)).toBe(5)
    expect(isTraced(aux as Value)).toBe(false)
    expect(toArray(aux as Value)).toEqual([2, 4])
    expect(toArray(grad((x: Value) => [sum(mul(x, x)), 0] as const, { hasAux: true })(tensor([1, 2])))).toEqual([2, 4])
  })

  it('is available from vjp with hasAux', () => {
    const { out, aux, pullback } = vjp((x: Value) => [mul(x, x), mul(x, 5)] as const, tensor([1, 2]), { hasAux: true })
    expect(toArray(out)).toEqual([1, 4])
    expect(toArray(aux)).toEqual([5, 10])
    expect(toArray(pullback(tensor([1, 1])))).toEqual([2, 4])
  })
})

describe('Jacobians and Hessians of an input with a zero-length axis', () => {
  const sumAll = (x: Value): Value => sum(x)

  it('jacfwd and jacrev agree on the shape for a scalar output', () => {
    expect(jacfwd(sumAll)(zeros([0, 3])).shape).toEqual([0, 3])
    expect(jacfwd(sumAll)(zeros([0])).shape).toEqual([0])
    expect(jacrev(sumAll)(zeros([0, 3])).shape).toEqual([0, 3])
    expect(jacrev(sumAll)(zeros([0])).shape).toEqual([0])
    expect(jacobian(sumAll)(zeros([0])).shape).toEqual([0])
  })

  it('give [...out, ...in] for a vector output', () => {
    const twice = (x: Value): Value => mul(x, 2)
    expect(jacfwd(twice)(zeros([0])).shape).toEqual([0, 0])
    expect(jacfwd(twice)(zeros([2, 0])).shape).toEqual([2, 0, 2, 0])
    expect(jacrev(twice)(zeros([2, 0])).shape).toEqual([2, 0, 2, 0])
    // an output of fixed size from an empty input: the Jacobian has a zero axis at the end
    const constant = (x: Value): Value => ones([3], { dtype: x.dtype })
    expect(jacfwd(constant)(zeros([0])).shape).toEqual([3, 0])
    expect(jacrev(constant)(zeros([0])).shape).toEqual([3, 0])
  })

  it('hessian of an empty parameter vector has shape [0, 0]', () => {
    expect(hessian(sumAll)(zeros([0])).shape).toEqual([0, 0])
    expect(hessian(sumAll)(zeros([0, 3])).shape).toEqual([0, 3, 0, 3])
  })

  it('leaves the non-empty Jacobian unchanged', () => {
    expect(toArray(jacfwd((x: Value) => mul(x, x))(tensor([1, 2])))).toEqual([
      [2, 0],
      [0, 4],
    ])
  })
})

describe('tangents and cotangents are validated', () => {
  it('jvp rejects a tangent of the wrong shape or dtype', () => {
    const f = (x: Value): Value => mul(x, x)
    expect(() => jvp(f, tensor([1, 2]), tensor(1))).toThrow(/tangent/)
    expect(() => jvp(f, tensor([1, 2]), tensor([1, 1, 1]))).toThrow(/tangent/)
    expect(() => jvp(f, tensor([1, 2]), tensor([1, 1], { dtype: 'float32' }))).toThrow(/tangent/)
    try {
      jvp(f, tensor([1, 2]), tensor(1))
    } catch (e) {
      expect(isOmaiError(e, 'shape')).toBe(true)
    }
  })

  it('jvp still takes a tangent with the right shape and dtype', () => {
    expect(toArray(jvp((x: Value) => mul(x, x), tensor([1, 2]), tensor([1, 0])).tangent)).toEqual([2, 0])
  })

  it('pullback rejects a cotangent of the wrong shape, dtype or structure', () => {
    const { pullback } = vjp((x: Value) => [mul(x, x), sum(x)] as const, tensor([1, 2]))
    expect(() => pullback([tensor([1, 1, 1]), tensor(1)] as never)).toThrow(/cotangent/)
    expect(() => pullback([tensor([1, 1], { dtype: 'float32' }), tensor(1)] as never)).toThrow(/cotangent/)
    expect(() => pullback([tensor([1, 1])] as never)).toThrow(/cotangent/)
    expect(toFlat(pullback([tensor([1, 1]), tensor(1)] as never) as Value)).toEqual(toFlat(tensor([3, 5])))
  })
})

describe('functions that do not return values', () => {
  it('say so for a Promise or a non-value result', () => {
    const asyncFn = (async (x: Value) => sum(x)) as unknown as (x: Value) => Value
    expect(() => grad(asyncFn)(tensor([1]))).toThrow(/must return a value/)
    expect(() => vjp(asyncFn, tensor([1]))).toThrow(/must return a value/)
    expect(() => valueAndGrad((() => 3) as unknown as (x: Value) => Value)(tensor([1]))).toThrow(/must return a value/)
  })
})
