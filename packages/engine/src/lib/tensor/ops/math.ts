/**
 * Elementwise mathematical functions as differentiable primitives: exponentials and logarithms (with accurate `expm1`
 * and `log1p`), square roots, trigonometric and hyperbolic functions and their inverses, `arctan2`, the stable sigmoid
 * and softplus, ReLU and the Heaviside step, and rounding (floor, ceiling, round half to even, truncation). The slopes of
 * `tanh` and `sigmoid` are primitives of their own (one pass, decided for each element).
 *
 * @index function Elementwise exp, log, trigonometric and hyperbolic functions with derivative rules.
 */

import { bind1, type Primitive } from '../primitive.ts'
import type { TensorLike } from '../tensor.ts'
import type { Value } from '../traced.ts'
import { coerce2, floatify, val } from './_coerce.ts'
import { binaryPrimitive, unaryPrimitive } from './_factories.ts'
import { add, cast, div, mul, neg, square, sub } from './arithmetic.ts'
import { greater, lessEqual, where } from './compare.ts'

/** The names of the elementwise math primitives. */
type MathPrimitiveName =
  | 'exp'
  | 'expm1'
  | 'log'
  | 'log1p'
  | 'log2'
  | 'log10'
  | 'sqrt'
  | 'sin'
  | 'cos'
  | 'tan'
  | 'asin'
  | 'acos'
  | 'atan'
  | 'sinh'
  | 'cosh'
  | 'tanh'
  | 'asinh'
  | 'acosh'
  | 'atanh'
  | 'sigmoid'
  | 'softplus'
  | 'relu'
  | 'sigmoidSlope'
  | 'floor'
  | 'ceil'
  | 'round'
  | 'trunc'

// The slope of tanh at x from y = tanh(x) (one kernel, decided for each element; see the `tanhSlope` kernel). y is the
// value of tanh(x) passed in so the slope need not recompute it, and carries no derivative of its own: the rules give the
// whole derivative, (1 - tanh^2)' = -2 tanh (1 - tanh^2), through x, multiplied in the order in which differentiating
// 1 - tanh^2 multiplied (forward: the tangent, the slope, then tanh; backward: the cotangent, tanh, then the slope), so second
// derivatives keep their bits.
const tanhSlopePrimitive: Primitive<null> = binaryPrimitive('tanhSlope', {
  jvp: (_x, y, tx, _ty, out) => (tx === null ? null : neg(mul(mul(mul(tx, out), y), 2))),
  vjp: (g, _x, y, out, [nx]) => [nx ? neg(mul(mul(mul(g, y), out), 2)) : null, null],
})

/** The elementwise math primitives by name (the Taylor-mode rules are keyed by them). @internal */
export const prims: Readonly<Record<MathPrimitiveName, Primitive<null>>> = {
  exp: unaryPrimitive('exp', (t, _x, out) => mul(t, out)),
  expm1: unaryPrimitive('expm1', (t, _x, out) => mul(t, add(out, 1))),
  log: unaryPrimitive('log', (t, x) => div(t, x)),
  log1p: unaryPrimitive('log1p', (t, x) => div(t, add(x, 1))),
  log2: unaryPrimitive('log2', (t, x) => div(t, mul(x, Math.LN2))),
  log10: unaryPrimitive('log10', (t, x) => div(t, mul(x, Math.LN10))),
  sqrt: unaryPrimitive('sqrt', (t, _x, out) => div(t, mul(out, 2))),
  sin: unaryPrimitive('sin', (t, x) => mul(t, cos(x))),
  cos: unaryPrimitive('cos', (t, x) => neg(mul(t, sin(x)))),
  tan: unaryPrimitive('tan', (t, _x, out) => mul(t, add(square(out), 1))),
  asin: unaryPrimitive('asin', (t, x) => div(t, sqrt(sub(1, square(x))))),
  acos: unaryPrimitive('acos', (t, x) => neg(div(t, sqrt(sub(1, square(x)))))),
  atan: unaryPrimitive('atan', (t, x) => div(t, add(square(x), 1))),
  sinh: unaryPrimitive('sinh', (t, x) => mul(t, cosh(x))),
  cosh: unaryPrimitive('cosh', (t, x) => mul(t, sinh(x))),
  // The slope of tanh, 1 - tanh^2, cancels for a large |x|: tanh rounds to 1 and the slope to exactly 0 beyond about 19
  // in float64 (and loses its digits well before), where the value is 4 e^{-2|x|}. The slope kernel decides for each
  // element: 1 - tanh^2 in the ordinary range, 4 sigmoid(2x) sigmoid(-2x) beyond |x| = 8 (4 in float32), which does not
  // cancel; so an element's gradient does not depend on its neighbours, and `vmap` gets the same slopes.
  tanh: unaryPrimitive('tanh', (t, x, out) => mul(t, bind1(tanhSlopePrimitive, [x, out], null))),
  asinh: unaryPrimitive('asinh', (t, x) => div(t, sqrt(add(square(x), 1)))),
  acosh: unaryPrimitive('acosh', (t, x) => div(t, sqrt(sub(square(x), 1)))),
  atanh: unaryPrimitive('atanh', (t, x) => div(t, sub(1, square(x)))),
  // sigmoid' = sigmoid(x) sigmoid(-x), one kernel: avoids forming 1 - sigmoid(x), which cancels for large x.
  sigmoid: unaryPrimitive('sigmoid', (t, x) => mul(t, bind1(prims.sigmoidSlope, [x], null))),
  // (sigmoid(x) sigmoid(-x))' = sigmoid(x) sigmoid(-x) (sigmoid(-x) - sigmoid(x)) = -sigmoid'(x) tanh(x / 2), with no
  // cancellation near 0.
  sigmoidSlope: unaryPrimitive('sigmoidSlope', (t, x, out) => mul(t, neg(mul(out, tanh(mul(x, 0.5)))))),
  // softplus' = sigmoid.
  softplus: unaryPrimitive('softplus', (t, x) => mul(t, sigmoid(x))),
  // The subgradient 0 at 0; the cotangent of a NaN input passes through (NaN fails `x <= 0`), as the selection did.
  relu: unaryPrimitive('relu', (t, x) => where(lessEqual(x, 0), 0, t)),
  floor: unaryPrimitive('floor'),
  ceil: unaryPrimitive('ceil'),
  round: unaryPrimitive('round'),
  trunc: unaryPrimitive('trunc'),
}

// d atan2(y, x) = (x dy - y dx) / (x^2 + y^2)
const atan2Primitive: Primitive<null> = binaryPrimitive('atan2', {
  jvp: (y, x, ty, tx) => {
    const r2 = add(square(x), square(y))
    const a = ty === null ? null : mul(ty, x)
    const b = tx === null ? null : mul(tx, y)
    return div(a === null ? neg(b as Value) : b === null ? a : sub(a, b), r2)
  },
  vjp: (g, y, x, _out, [ny, nx]) => {
    const r2 = add(square(x), square(y))
    return [ny ? div(mul(g, x), r2) : null, nx ? neg(div(mul(g, y), r2)) : null]
  },
})

function apply(p: Primitive<null>, x: TensorLike): Value {
  return bind1(p, [floatify(x)], null)
}

/**
 * The slope of `tanh` at `x` from its value `y = tanh(x)`, as the derivative rule of `tanh` forms it: `1 - y^2`, and beyond
 * `|x| = 8` four times the slope of the logistic function at `2x` (where `1 - y^2` has cancelled). `y` carries no derivative of its
 * own: the rules differentiate through `x`. For the derivative rules of fused primitives that contain a `tanh`, which then step
 * their gradients as the chain of operations did.
 *
 * @param x - The argument of the `tanh`.
 * @param y - The value `tanh(x)`.
 * @returns The slope.
 * @internal
 * @example
 * ```ts
 * import { tanh, tanhSlope, tensor, toArray } from 'omai-engine/tensor'
 * const x = tensor([0])
 * toArray(tanhSlope(x, tanh(x))) // => [1]
 * ```
 */
export function tanhSlope(x: Value, y: Value): Value {
  return bind1(tanhSlopePrimitive, [x, y], null)
}

/**
 * The slope of the logistic function at `x`, `sigmoid(x) sigmoid(-x)`, as the derivative rule of `sigmoid` forms it (one kernel, no
 * `1 - sigmoid(x)` to cancel). For the derivative rules of fused primitives that contain a `sigmoid`.
 *
 * @param x - The argument of the `sigmoid`.
 * @returns The slope.
 * @internal
 * @example
 * ```ts
 * import { sigmoidSlope, tensor, toArray } from 'omai-engine/tensor'
 * toArray(sigmoidSlope(tensor([0]))) // => [0.25]
 * ```
 */
export function sigmoidSlope(x: Value): Value {
  return bind1(prims.sigmoidSlope, [x], null)
}

/**
 * Elementwise exponential.
 *
 * @param x - Input.
 * @returns `e^x`.
 * @example
 * ```ts
 * import { exp, tensor, toArray } from 'omai-engine/tensor'
 * toArray(exp(tensor([0, 1]))) // => [1, 2.718282]
 * ```
 */
export function exp(x: TensorLike): Value {
  return apply(prims.exp, x)
}

/**
 * Elementwise `e^x - 1`, accurate for small `x`.
 *
 * @param x - Input.
 * @returns `expm1(x)`.
 * @example
 * ```ts
 * import { expm1, tensor, toArray } from 'omai-engine/tensor'
 * toArray(expm1(tensor([1e-10]))) // => [1e-10]
 * ```
 */
export function expm1(x: TensorLike): Value {
  return apply(prims.expm1, x)
}

/**
 * Elementwise natural logarithm (NaN for negative input, -Infinity at 0).
 *
 * @param x - Input.
 * @returns `ln x`.
 * @example
 * ```ts
 * import { log, tensor, toArray } from 'omai-engine/tensor'
 * toArray(log(tensor([1, Math.E]))) // => [0, 1]
 * ```
 */
export function log(x: TensorLike): Value {
  return apply(prims.log, x)
}

/**
 * Elementwise `ln(1 + x)`, accurate for small `x`.
 *
 * @param x - Input.
 * @returns `log1p(x)`.
 * @example
 * ```ts
 * import { log1p, tensor, toArray } from 'omai-engine/tensor'
 * toArray(log1p(tensor([0]))) // => [0]
 * ```
 */
export function log1p(x: TensorLike): Value {
  return apply(prims.log1p, x)
}

/**
 * Elementwise base-2 logarithm.
 *
 * @param x - Input.
 * @returns `log2 x`.
 * @example
 * ```ts
 * import { log2, tensor, toArray } from 'omai-engine/tensor'
 * toArray(log2(tensor([8]))) // => [3]
 * ```
 */
export function log2(x: TensorLike): Value {
  return apply(prims.log2, x)
}

/**
 * Elementwise base-10 logarithm.
 *
 * @param x - Input.
 * @returns `log10 x`.
 * @example
 * ```ts
 * import { log10, tensor, toArray } from 'omai-engine/tensor'
 * toArray(log10(tensor([1000]))) // => [3]
 * ```
 */
export function log10(x: TensorLike): Value {
  return apply(prims.log10, x)
}

/**
 * Elementwise square root.
 *
 * @param x - Input.
 * @returns `sqrt(x)`.
 * @example
 * ```ts
 * import { sqrt, tensor, toArray } from 'omai-engine/tensor'
 * toArray(sqrt(tensor([4, 9]))) // => [2, 3]
 * ```
 */
export function sqrt(x: TensorLike): Value {
  return apply(prims.sqrt, x)
}

/**
 * Elementwise sine.
 *
 * @param x - Input in radians.
 * @returns `sin x`.
 * @example
 * ```ts
 * import { sin, tensor, toArray } from 'omai-engine/tensor'
 * toArray(sin(tensor([0, Math.PI / 2]))) // => [0, 1]
 * ```
 */
export function sin(x: TensorLike): Value {
  return apply(prims.sin, x)
}

/**
 * Elementwise cosine.
 *
 * @param x - Input in radians.
 * @returns `cos x`.
 * @example
 * ```ts
 * import { cos, tensor, toArray } from 'omai-engine/tensor'
 * toArray(cos(tensor([0]))) // => [1]
 * ```
 */
export function cos(x: TensorLike): Value {
  return apply(prims.cos, x)
}

/**
 * Elementwise tangent.
 *
 * @param x - Input in radians.
 * @returns `tan x`.
 * @example
 * ```ts
 * import { tan, tensor, toArray } from 'omai-engine/tensor'
 * toArray(tan(tensor([Math.PI / 4]))) // => [1]
 * ```
 */
export function tan(x: TensorLike): Value {
  return apply(prims.tan, x)
}

/**
 * Elementwise inverse sine.
 *
 * @param x - Input in [-1, 1].
 * @returns `arcsin x`.
 * @example
 * ```ts
 * import { arcsin, tensor, toArray } from 'omai-engine/tensor'
 * toArray(arcsin(tensor([1]))) // => [1.570796]
 * ```
 */
export function arcsin(x: TensorLike): Value {
  return apply(prims.asin, x)
}

/**
 * Elementwise inverse cosine.
 *
 * @param x - Input in [-1, 1].
 * @returns `arccos x`.
 * @example
 * ```ts
 * import { arccos, tensor, toArray } from 'omai-engine/tensor'
 * toArray(arccos(tensor([1]))) // => [0]
 * ```
 */
export function arccos(x: TensorLike): Value {
  return apply(prims.acos, x)
}

/**
 * Elementwise inverse tangent.
 *
 * @param x - Input.
 * @returns `arctan x`.
 * @example
 * ```ts
 * import { arctan, tensor, toArray } from 'omai-engine/tensor'
 * toArray(arctan(tensor([1]))) // => [0.785398]
 * ```
 */
export function arctan(x: TensorLike): Value {
  return apply(prims.atan, x)
}

/**
 * Elementwise hyperbolic sine.
 *
 * @param x - Input.
 * @returns `sinh x`.
 * @example
 * ```ts
 * import { sinh, tensor, toArray } from 'omai-engine/tensor'
 * toArray(sinh(tensor([0]))) // => [0]
 * ```
 */
export function sinh(x: TensorLike): Value {
  return apply(prims.sinh, x)
}

/**
 * Elementwise hyperbolic cosine.
 *
 * @param x - Input.
 * @returns `cosh x`.
 * @example
 * ```ts
 * import { cosh, tensor, toArray } from 'omai-engine/tensor'
 * toArray(cosh(tensor([0]))) // => [1]
 * ```
 */
export function cosh(x: TensorLike): Value {
  return apply(prims.cosh, x)
}

/**
 * Elementwise hyperbolic tangent.
 *
 * @param x - Input.
 * @returns `tanh x`.
 * @example
 * ```ts
 * import { tanh, tensor, toArray } from 'omai-engine/tensor'
 * toArray(tanh(tensor([0]))) // => [0]
 * ```
 */
export function tanh(x: TensorLike): Value {
  return apply(prims.tanh, x)
}

/**
 * Elementwise inverse hyperbolic sine.
 *
 * @param x - Input.
 * @returns `arcsinh x`.
 * @example
 * ```ts
 * import { arcsinh, tensor, toArray } from 'omai-engine/tensor'
 * toArray(arcsinh(tensor([0]))) // => [0]
 * ```
 */
export function arcsinh(x: TensorLike): Value {
  return apply(prims.asinh, x)
}

/**
 * Elementwise inverse hyperbolic cosine.
 *
 * @param x - Input at least 1.
 * @returns `arccosh x`.
 * @example
 * ```ts
 * import { arccosh, tensor, toArray } from 'omai-engine/tensor'
 * toArray(arccosh(tensor([1]))) // => [0]
 * ```
 */
export function arccosh(x: TensorLike): Value {
  return apply(prims.acosh, x)
}

/**
 * Elementwise inverse hyperbolic tangent.
 *
 * @param x - Input in (-1, 1).
 * @returns `arctanh x`.
 * @example
 * ```ts
 * import { arctanh, tensor, toArray } from 'omai-engine/tensor'
 * toArray(arctanh(tensor([0]))) // => [0]
 * ```
 */
export function arctanh(x: TensorLike): Value {
  return apply(prims.atanh, x)
}

/**
 * Elementwise logistic sigmoid, computed without overflow for large `|x|`.
 *
 * @param x - Input.
 * @returns `1 / (1 + e^-x)`.
 * @example
 * ```ts
 * import { sigmoid, tensor, toArray } from 'omai-engine/tensor'
 * toArray(sigmoid(tensor([0, 1000, -1000]))) // => [0.5, 1, 0]
 * ```
 */
export function sigmoid(x: TensorLike): Value {
  return apply(prims.sigmoid, x)
}

/**
 * Elementwise softplus `log(1 + e^x)`, computed stably as `x + log1p(e^-x)` for x > 0 and `log1p(e^x)` otherwise, so
 * neither branch overflows; one kernel, whose derivative is `sigmoid(x)` everywhere (1/2 at 0).
 *
 * @param x - Input.
 * @returns `softplus(x)`.
 * @example
 * ```ts
 * import { softplus, tensor, toArray } from 'omai-engine/tensor'
 * toArray(softplus(tensor([0, 1000]))) // => [0.693147, 1000]
 * ```
 */
export function softplus(x: TensorLike): Value {
  return apply(prims.softplus, x)
}

/**
 * Elementwise rectified linear unit (subgradient 0 at 0), one kernel. NaN propagates, as in numpy's `maximum(x, 0)`,
 * torch and JAX (a diverged network must not turn into a clean zero); integer and bool input keep their dtype.
 *
 * @param x - Input.
 * @returns `max(x, 0)`, NaN where `x` is NaN.
 * @example
 * ```ts
 * import { relu, tensor, toArray } from 'omai-engine/tensor'
 * toArray(relu(tensor([-1, 2]))) // => [0, 2]
 * relu(tensor([Number.NaN])).data[0] // => NaN
 * ```
 */
export function relu(x: TensorLike): Value {
  const v = val(x)
  // bool counts as int32, as numpy's maximum(x, 0) does.
  return bind1(prims.relu, [v.dtype === 'bool' ? cast(v, 'int32') : v], null)
}

/**
 * Elementwise Heaviside step: 1 where `x > 0`, else 0 (the derivative of {@link relu}).
 *
 * @param x - Input.
 * @returns The step function of `x` in the input's float dtype.
 * @example
 * ```ts
 * import { step, tensor, toArray } from 'omai-engine/tensor'
 * toArray(step(tensor([-1, 0, 2]))) // => [0, 0, 1]
 * ```
 */
export function step(x: TensorLike): Value {
  const v = floatify(x)
  return cast(where(greater(v, 0), 1, 0), v.dtype)
}

/**
 * Elementwise floor. Its derivative is zero.
 *
 * @param x - Input.
 * @returns The largest integer not above `x`.
 * @example
 * ```ts
 * import { floor, tensor, toArray } from 'omai-engine/tensor'
 * toArray(floor(tensor([1.5, -1.5]))) // => [1, -2]
 * ```
 */
export function floor(x: TensorLike): Value {
  return apply(prims.floor, x)
}

/**
 * Elementwise ceiling. Its derivative is zero.
 *
 * @param x - Input.
 * @returns The smallest integer not below `x`.
 * @example
 * ```ts
 * import { ceil, tensor, toArray } from 'omai-engine/tensor'
 * toArray(ceil(tensor([1.5, -1.5]))) // => [2, -1]
 * ```
 */
export function ceil(x: TensorLike): Value {
  return apply(prims.ceil, x)
}

/**
 * Elementwise rounding to the nearest integer, halves to even (numpy semantics). Its derivative is zero.
 *
 * @param x - Input.
 * @returns The rounded values.
 * @example
 * ```ts
 * import { round, tensor, toArray } from 'omai-engine/tensor'
 * toArray(round(tensor([0.5, 1.5, 2.5, -0.5]))) // => [0, 2, 2, -0]
 * ```
 */
export function round(x: TensorLike): Value {
  return apply(prims.round, x)
}

/**
 * Elementwise truncation towards zero. Its derivative is zero.
 *
 * @param x - Input.
 * @returns The integer part of `x`.
 * @example
 * ```ts
 * import { trunc, tensor, toArray } from 'omai-engine/tensor'
 * toArray(trunc(tensor([1.7, -1.7]))) // => [1, -1]
 * ```
 */
export function trunc(x: TensorLike): Value {
  return apply(prims.trunc, x)
}

/**
 * Elementwise two-argument arctangent (the angle of the point `(x, y)`).
 *
 * @param y - Ordinate.
 * @param x - Abscissa.
 * @returns `atan2(y, x)` in `(-pi, pi]`.
 * @example
 * ```ts
 * import { arctan2, tensor, toArray } from 'omai-engine/tensor'
 * toArray(arctan2(tensor([1]), tensor([-1]))) // => [2.356194]
 * ```
 */
export function arctan2(y: TensorLike, x: TensorLike): Value {
  return bind1(atan2Primitive, coerce2(y, x, 'float'), null)
}
