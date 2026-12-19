/**
 * The exact GELU, `x Phi(x)`, as one primitive: one pass for the value (equal to the chain `0.5 x (1 + erf(x / sqrt 2))` bit for
 * bit on float64) that also keeps the `erf` it computed, and the closed-form slope `Phi(x) + x phi(x)`, which a first derivative
 * forms in one pass from the kept `erf` (so the backward pass costs one exponential an element, not an `erf` and one), and from
 * operations for higher ones. It lives here, not with the other fused activations in `tensor/ops`, because it needs the scalar
 * `erf` of `numerics/special`, which the tensor domain cannot import.
 */

import { erf as erfOperation } from '../../numerics/special/index.ts'
import { erfOf as erf } from '../../numerics/special/scalar.ts'
import {
  add,
  allocate,
  arg,
  batchElementwise,
  bind,
  definePrimitive,
  exp,
  isTraced,
  mul,
  type Primitive,
  square,
  type Tensor,
  type Value,
} from '../../tensor/index.ts'

const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI)

/** The value and the `erf` it holds, from operations: the chain the primitive replaces (other dtypes, whose every step rounds to the dtype). */
const chain = (v: Value): readonly [Value, Value] => {
  const e = erfOperation(mul(v, Math.SQRT1_2))
  return [mul(mul(v, 0.5), add(e, 1)), e]
}

/** The slope `Phi(x) + x phi(x)` from operations, so that it differentiates again. */
const slopeOperations = (v: Value): Value =>
  add(mul(add(erfOperation(mul(v, Math.SQRT1_2)), 1), 0.5), mul(mul(v, exp(mul(square(v), -0.5))), INV_SQRT_2PI))

/** `g` times the slope at `x`: one pass over the kept `erf` when nothing is traced (a first derivative), else from operations. */
function throughSlope(x: Value, kept: Value, g: Value): Value {
  if (![x, kept, g].some(isTraced) && [x, kept, g].every((t) => (t as Tensor).dtype === 'float64')) {
    const xs = (x as Tensor).data as Float64Array
    const es = (kept as Tensor).data as Float64Array
    const gs = (g as Tensor).data as Float64Array
    const out = allocate('float64', xs.length)
    for (let i = 0; i < out.length; i++) {
      const v = xs[i] as number
      out[i] = (gs[i] as number) * (0.5 * ((es[i] as number) + 1) + v * Math.exp(-0.5 * v * v) * INV_SQRT_2PI)
    }
    return (x as Tensor).backend.wrap('float64', (x as Tensor).shape, out)
  }
  return mul(g, slopeOperations(x))
}

const geluPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'gelu',
  abstractEval: (xs) => [arg(xs, 0), arg(xs, 0)],
  impl: (xs) => {
    const x = arg(xs, 0)
    if (x.dtype !== 'float64') return chain(x) as readonly Tensor[]
    const data = x.data as Float64Array
    const y = allocate('float64', data.length)
    const kept = allocate('float64', data.length)
    for (let i = 0; i < data.length; i++) {
      const v = data[i] as number
      const e = erf(v * Math.SQRT1_2)
      y[i] = v * 0.5 * (e + 1)
      kept[i] = e
    }
    return [x.backend.wrap('float64', x.shape, y), x.backend.wrap('float64', x.shape, kept)]
  },
  // The kept `erf` is an output no caller sees: only the rules below read it, and only when nothing is traced.
  jvp: (xs, ts, _p, outs) => {
    const t = arg(ts, 0)
    return [t === null ? null : throughSlope(arg(xs, 0), arg(outs, 1), t), null]
  },
  vjp: (gs, xs, _p, outs) => {
    const g = arg(gs, 0)
    return [g === null ? null : throughSlope(arg(xs, 0), arg(outs, 1), g)]
  },
  batch: (xs, ds) => batchElementwise(geluPrimitive, xs, ds, null),
})

/** The exact GELU of a float value, `x Phi(x)`, as one primitive. */
export function geluExact(x: Value): Value {
  return bind(geluPrimitive, [x], null)[0] as Value
}
