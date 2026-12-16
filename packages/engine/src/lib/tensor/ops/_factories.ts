import { OmaiError } from '../../base/index.ts'
import type { BinaryKernel, UnaryKernel } from '../backend.ts'
import { batchElementwise } from '../batching.ts'
import { arg, type BatchDim, definePrimitive, type MaybeZero, type Primitive } from '../primitive.ts'
import { broadcastShapes, shapesEqual } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import type { Aval, Value } from '../traced.ts'
import { fixedBinary, fixedUnary } from './_fixed.ts'
import { broadcastTo, sumToShape } from './shape.ts'

/** A tangent broadcast to the output shape (tangents of broadcast inputs have the input's shape). */
export function toShape(t: Value, shape: readonly number[]): Value {
  return shapesEqual(t.shape, shape) ? t : broadcastTo(t, shape)
}

/** The derivative of an elementwise unary function applied to a tangent or cotangent `t`, at `x` with output `out`. */
type UnaryRule = (t: Value, x: Value, out: Value) => Value

/**
 * An elementwise unary primitive. `rule(t, x, out)` maps a tangent (or, since the Jacobian is diagonal, a cotangent)
 * through the derivative; omit it for functions whose derivative is zero (rounding, sign). A pair `{ jvp, vjp }` gives
 * the two directions their own order of multiplication (the same derivative).
 */
export function unaryPrimitive(
  kernel: UnaryKernel,
  rule?: UnaryRule | { readonly jvp: UnaryRule; readonly vjp: UnaryRule },
  options: { readonly linear?: boolean } = {},
): Primitive<null> {
  const loop = fixedUnary[kernel]
  const base = {
    name: kernel,
    ...(options.linear === true ? { linear: true } : {}),
    ...(loop === undefined ? {} : { fixed: loop }),
    abstractEval: (xs: readonly Aval[]) => [arg(xs, 0)],
    impl: (xs: readonly Tensor[]) => [arg(xs, 0).backend.unary(kernel, arg(xs, 0))],
    batch: (xs: readonly Value[], ds: readonly BatchDim[]) => batchElementwise(primitive, xs, ds, null),
  }
  function withRule(forward: UnaryRule, backward: UnaryRule): Primitive<null> {
    return definePrimitive<null>({
      ...base,
      jvp: (xs, ts, _p, outs) => {
        const t = arg(ts, 0)
        return [t === null ? null : forward(t, arg(xs, 0), arg(outs, 0))]
      },
      vjp: (gs, xs, _p, outs) => {
        const g = arg(gs, 0)
        return [g === null ? null : backward(g, arg(xs, 0), arg(outs, 0))]
      },
    })
  }
  const primitive: Primitive<null> =
    rule === undefined
      ? definePrimitive<null>({ ...base, zeroDerivative: true })
      : typeof rule === 'function'
        ? withRule(rule, rule)
        : withRule(rule.jvp, rule.vjp)
  return primitive
}

/** The rules of an elementwise binary primitive, on broadcast operands. */
export interface BinaryRules {
  jvp(a: Value, b: Value, ta: MaybeZero, tb: MaybeZero, out: Value): MaybeZero
  /** `needs[j]` is `false` when the cotangent of operand `j` would be dropped: return `null` for it without computing it. */
  vjp(g: Value, a: Value, b: Value, out: Value, needs: readonly [boolean, boolean]): readonly [MaybeZero, MaybeZero]
}

/** An elementwise binary primitive with broadcasting; cotangents are summed back to each input's shape. */
export function binaryPrimitive(
  kernel: BinaryKernel,
  rules?: BinaryRules,
  options: { readonly linear?: boolean } = {},
): Primitive<null> {
  const loop = fixedBinary[kernel]
  const base = {
    name: kernel,
    ...(options.linear === true ? { linear: true } : {}),
    ...(loop === undefined ? {} : { fixed: loop }),
    abstractEval: (xs: readonly Aval[]) => {
      const a = arg(xs, 0)
      const b = arg(xs, 1)
      if (a.dtype !== b.dtype) throw new OmaiError('dtype', `${kernel}: operands must share a dtype`)
      return [{ shape: broadcastShapes(a.shape, b.shape), dtype: a.dtype }]
    },
    impl: (xs: readonly Tensor[]) => [arg(xs, 0).backend.binary(kernel, arg(xs, 0), arg(xs, 1))],
    batch: (xs: readonly Value[], ds: readonly BatchDim[]) => batchElementwise(primitive, xs, ds, null),
  }
  function withRules(rules: BinaryRules): Primitive<null> {
    return definePrimitive<null>({
      ...base,
      jvp: (xs, ts, _p, outs) => {
        const ta = arg(ts, 0)
        const tb = arg(ts, 1)
        if (ta === null && tb === null) return [null]
        return [rules.jvp(arg(xs, 0), arg(xs, 1), ta, tb, arg(outs, 0))]
      },
      vjp: (gs, xs, _p, outs, needs) => {
        const g = arg(gs, 0)
        if (g === null) return [null, null]
        const a = arg(xs, 0)
        const b = arg(xs, 1)
        const na = needs?.[0] !== false
        const nb = needs?.[1] !== false
        const [ga, gb] = rules.vjp(g, a, b, arg(outs, 0), [na, nb])
        return [
          ga === null || !na ? null : sumToShape(ga, a.shape),
          gb === null || !nb ? null : sumToShape(gb, b.shape),
        ]
      },
    })
  }
  const primitive: Primitive<null> =
    rules === undefined ? definePrimitive<null>({ ...base, zeroDerivative: true }) : withRules(rules)
  return primitive
}
