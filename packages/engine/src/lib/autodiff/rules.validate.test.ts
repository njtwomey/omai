import { describe, expect, it } from 'vitest'
import { isOmaiError } from '../base/index.ts'
import {
  bind1,
  cast,
  definePrimitive,
  expandDims,
  mul,
  reshape,
  sum,
  type Tensor,
  tensor,
  toArray,
  type Value,
} from '../tensor/index.ts'
import { checkPrimitive } from './check.ts'
import { customJvp, customVjp } from './custom.ts'
import { grad, hessian, jvp } from './transforms.ts'

const double = (rule: {
  readonly vjp?: (g: Value) => Value
  readonly jvp?: (t: Value) => Value
  readonly name?: string
}) =>
  definePrimitive<null>({
    name: rule.name ?? 'double',
    abstractEval: ([x]) => [x as NonNullable<typeof x>],
    impl: ([x]) => [(x as Tensor).backend.map(x as Tensor, (v) => 2 * v, (x as Tensor).dtype)],
    jvp: (_p, [t]) => [t === null || t === undefined ? null : (rule.jvp ?? ((u: Value) => mul(u, 2)))(t)],
    vjp: ([g]) => [g === null || g === undefined ? null : (rule.vjp ?? ((u: Value) => mul(u, 2)))(g)],
  })

describe('a derivative rule that returns the wrong shape or dtype is reported', () => {
  const x = tensor([1, 2, 3])

  it('names the primitive and the input for a cotangent of the wrong shape', () => {
    const bad = customVjp({ name: 'badShape', forward: (v) => mul(v, v), vjp: (g) => [sum(g)] })
    let caught: unknown
    try {
      grad((v: Value) => sum(bad(v)))(x)
    } catch (e) {
      caught = e
    }
    expect(isOmaiError(caught, 'shape')).toBe(true)
    expect((caught as Error).message).toMatch(/badShape/)
    expect((caught as Error).message).toMatch(/input 0/)
    expect((caught as Error).message).toMatch(/\[\]/)
    expect((caught as Error).message).toMatch(/\[3\]/)
  })

  it('rejects a cotangent of a trailing size-1 axis (a [3, 1] gradient for a [3] input)', () => {
    const p = double({ name: 'column', vjp: (g) => expandDims(g, -1) })
    expect(() => grad((v: Value) => sum(bind1(p, [v], null)))(x)).toThrow(/column.*shape \[3, 1\]/)
  })

  it('rejects a cotangent of the wrong dtype', () => {
    const wrongDtype = customVjp({
      name: 'wrongDtype',
      forward: (v) => mul(v, 2),
      vjp: (g) => [cast(mul(g, 2), 'float32')],
    })
    let caught: unknown
    try {
      grad((v: Value) => sum(wrongDtype(v)))(tensor([1, 2]))
    } catch (e) {
      caught = e
    }
    expect(isOmaiError(caught, 'dtype')).toBe(true)
    expect((caught as Error).message).toMatch(/wrongDtype/)
  })

  it('rejects a tangent of the wrong shape or dtype from a jvp rule, in forward mode', () => {
    const scalarTangent = customJvp({
      name: 'scalarTangent',
      forward: (v) => mul(v, 2),
      jvp: (_x, [t]) => sum(t as Value),
    })
    expect(() => jvp(scalarTangent, x, x)).toThrow(/scalarTangent.*tangent.*\[\]/)
    const wrongDtype = customJvp({
      name: 'wrongDtypeJvp',
      forward: (v) => mul(v, 2),
      jvp: (_x, [t]) => cast(t as Value, 'float32'),
    })
    expect(() => jvp(wrongDtype, x, x)).toThrow(/wrongDtypeJvp.*float32/)
  })

  it('catches a wrong-shaped cotangent at second order too (the rule runs under an outer transform)', () => {
    const bad = customVjp({ name: 'badSecond', forward: (v) => mul(v, v), vjp: (g, [v]) => [sum(mul(g, v as Value))] })
    expect(() => grad((v: Value) => sum(grad((u: Value) => sum(bad(u)))(v)))(tensor([1, 2]))).toThrow(/badSecond/)
  })

  it('accepts correct rules unchanged, including in higher order and for float32', () => {
    const p = double({})
    expect(toArray(grad((v: Value) => sum(bind1(p, [v], null)))(x))).toEqual([2, 2, 2])
    const f32 = tensor([1, 2], { dtype: 'float32' })
    const g32 = grad((v: Value) => sum(bind1(p, [v], null)))(f32)
    expect(g32.dtype).toBe('float32')
    expect(hessian((v: Value) => sum(mul(bind1(p, [v], null), v)))(tensor([1, 2])).shape).toEqual([2, 2])
  })
})

describe('checkPrimitive validates the shape and dtype of the cotangent and the tangent', () => {
  const run = (p: ReturnType<typeof double>, input: Tensor = tensor([1, 2]) as Tensor) =>
    checkPrimitive((v) => bind1(p, [v], null), [input], { vmap: false })

  it('reports a [2, 1] gradient for a [2] input', () => {
    const report = run(double({ name: 'col', vjp: (g) => expandDims(mul(g, 2), -1) }))
    expect(report.passed).toBe(false)
    expect(report.failures.join('\n')).toMatch(/input 0/)
    expect(report.failures.join('\n')).toMatch(/shape/)
  })

  it('reports a scalar gradient for a vector input', () => {
    const report = run(double({ name: 'scalarGrad', vjp: (g) => reshape(sum(g), []) }))
    expect(report.passed).toBe(false)
    expect(report.failures.join('\n')).toMatch(/shape/)
  })

  it('reports a float32 gradient for a float64 input', () => {
    const report = run(double({ name: 'f32grad', vjp: (g) => cast(mul(g, 2), 'float32') }))
    expect(report.passed).toBe(false)
    expect(report.failures.join('\n')).toMatch(/dtype/)
  })

  it('reports a tangent of the wrong shape', () => {
    const report = run(double({ name: 'badTangent', jvp: (t) => reshape(sum(t), []) }))
    expect(report.passed).toBe(false)
    expect(report.failures.join('\n')).toMatch(/tangent|jvp/)
  })

  it('reports a missing derivative rule as a failure, not as an exception', () => {
    const noRules = definePrimitive<null>({
      name: 'noRules',
      abstractEval: ([x]) => [x as NonNullable<typeof x>],
      impl: ([x]) => [x as Tensor],
    })
    const report = run(noRules as never)
    expect(report.passed).toBe(false)
    expect(report.failures.join('\n')).toMatch(/no derivative rule/)
  })

  it('passes a correct primitive, in float64 and in float32', () => {
    expect(run(double({})).failures).toEqual([])
    expect(run(double({}), tensor([1, 2], { dtype: 'float32' }) as Tensor).failures).toEqual([])
  })
})
