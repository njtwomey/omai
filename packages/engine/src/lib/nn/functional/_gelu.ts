/**
 * The exact GELU, `x Phi(x)`, as one primitive: one pass for the value (equal to the chain `0.5 x (1 + erf(x / sqrt 2))` bit for
 * bit on float64) and the closed-form slope `Phi(x) + x phi(x)`, fused into the cotangent in one pass for a first derivative and
 * written with operations for higher ones. It lives here, not with the other fused activations in `tensor/ops`, because it needs
 * the scalar `erf` of `numerics/special`, which the tensor domain cannot import.
 */

import { erf } from '../../numerics/special/_kernels.ts'
import { erf as erfOperation } from '../../numerics/special/index.ts'
import {
  add,
  arg,
  batchElementwise,
  bind1,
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

/** The chain of operations the primitive replaces (other dtypes, whose every step rounds to the dtype). */
const chain = (v: Value): Value => mul(mul(v, 0.5), add(erfOperation(mul(v, Math.SQRT1_2)), 1))

/** The slope `Phi(x) + x phi(x)` from operations, so that it differentiates again. */
const slopeOperations = (v: Value): Value =>
  add(mul(add(erfOperation(mul(v, Math.SQRT1_2)), 1), 0.5), mul(mul(v, exp(mul(square(v), -0.5))), INV_SQRT_2PI))

const value = (v: number): number => v * 0.5 * (erf(v * Math.SQRT1_2) + 1)

const slope = (v: number): number => 0.5 * (erf(v * Math.SQRT1_2) + 1) + v * Math.exp(-0.5 * v * v) * INV_SQRT_2PI

/** `g` times the slope at `x`: one pass when nothing is traced (a first derivative), else from operations. */
function throughSlope(x: Value, g: Value): Value {
  if (!isTraced(x) && !isTraced(g) && (x as Tensor).dtype === 'float64' && (g as Tensor).dtype === 'float64') {
    const t = x as Tensor
    return t.backend.map2(g as Tensor, t, (gv, xv) => gv * slope(xv), 'float64')
  }
  return mul(g, slopeOperations(x))
}

const geluPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'gelu',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: (xs) => {
    const x = arg(xs, 0)
    return [x.dtype === 'float64' ? x.backend.map(x, value, 'float64') : (chain(x) as Tensor)]
  },
  jvp: (xs, ts) => {
    const t = arg(ts, 0)
    return [t === null ? null : throughSlope(arg(xs, 0), t)]
  },
  vjp: (gs, xs) => {
    const g = arg(gs, 0)
    return [g === null ? null : throughSlope(arg(xs, 0), g)]
  },
  batch: (xs, ds) => batchElementwise(geluPrimitive, xs, ds, null),
})

/** The exact GELU of a float value, `x Phi(x)`, as one primitive. */
export function geluExact(x: Value): Value {
  return bind1(geluPrimitive, [x], null)
}
