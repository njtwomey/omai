/**
 * The activation functions of `omai-engine/nn` as one primitive each: `silu`, `mish`, `elu`, `selu`, `celu`, `leakyRelu`,
 * `hardswish`, `softsign`, `logsigmoid`, softplus with a sharpness and the tanh form of GELU, in place of chains of three to ten
 * operations. The value is one fused pass equal to its chain bit for bit; the slope is a closed form, fused into the cotangent in
 * one pass for a first derivative with nothing else traced, and from operations otherwise so that it differentiates again.
 */

import type { ActivationKernel } from '../backend.ts'
import { batchElementwise } from '../batching.ts'
import { arg, bind1, definePrimitive, type Primitive } from '../primitive.ts'
import type { Tensor, TensorLike } from '../tensor.ts'
import { isTraced, type Value } from '../traced.ts'
import { floatify } from './_coerce.ts'
import { abs, add, clip, div, minimum, mul, neg, pow, square, sub } from './arithmetic.ts'
import { greater, less, where } from './compare.ts'
import { exp, expm1, sigmoid, softplus, tanh } from './math.ts'

/** The function and its plain numbers (see {@link ActivationKernel}). */
interface ActivationParams {
  readonly kind: ActivationKernel
  readonly scalars: readonly number[]
}

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI)

const scalar = (s: readonly number[], i: number): number => s[i] as number

/** Each function as the chain of operations it replaces: the value for a dtype or a backend without the fused kernel. */
const chains: Record<ActivationKernel, (v: Value, s: readonly number[]) => Value> = {
  silu: (v) => mul(v, sigmoid(v)),
  mish: (v) => mul(v, tanh(softplus(v))),
  elu: (v, s) => where(greater(v, 0), v, mul(expm1(minimum(v, 0)), scalar(s, 0))),
  selu: (v, s) => mul(where(greater(v, 0), v, mul(expm1(minimum(v, 0)), scalar(s, 0))), scalar(s, 1)),
  celu: (v, s) => where(greater(v, 0), v, mul(expm1(div(minimum(v, 0), scalar(s, 0))), scalar(s, 0))),
  leakyRelu: (v, s) => where(greater(v, 0), v, mul(v, scalar(s, 0))),
  hardswish: (v) => mul(v, div(clip(add(v, 3), 0, 6), 6)),
  softsign: (v) => div(v, add(abs(v), 1)),
  logsigmoid: (v) => neg(softplus(neg(v))),
  softplusBeta: (v, s) => {
    const bx = mul(v, scalar(s, 0))
    return where(greater(bx, scalar(s, 1)), v, div(softplus(bx), scalar(s, 0)))
  },
  geluTanh: (v) => {
    const inner = mul(add(v, mul(pow(v, 3), 0.044715)), SQRT_2_OVER_PI)
    return mul(mul(v, 0.5), add(tanh(inner), 1))
  },
}

/** The slope of each function, in closed form, from operations (what the fused kernel computes, so that it differentiates again). */
const slopes: Record<ActivationKernel, (v: Value, s: readonly number[]) => Value> = {
  silu: (v) => {
    const s = sigmoid(v)
    return mul(s, add(mul(v, sub(1, s)), 1))
  },
  // As the kernel: tanh(softplus(x)) = n / (n + 2) with n = e^x (e^x + 2), 1 - tanh^2 = 4 (n + 1) / (n + 2)^2, the argument stopped at 30.
  mish: (v) => {
    const c = minimum(v, 30)
    const w = exp(c)
    const n = mul(w, add(w, 2))
    const d = add(n, 2)
    return add(div(n, d), mul(mul(c, div(w, add(w, 1))), div(mul(add(n, 1), 4), mul(d, d))))
  },
  elu: (v, s) => where(greater(v, 0), 1, mul(exp(minimum(v, 0)), scalar(s, 0))),
  selu: (v, s) => where(greater(v, 0), scalar(s, 1), mul(mul(exp(minimum(v, 0)), scalar(s, 0)), scalar(s, 1))),
  celu: (v, s) => where(greater(v, 0), 1, exp(div(minimum(v, 0), scalar(s, 0)))),
  leakyRelu: (v, s) => where(greater(v, 0), 1, scalar(s, 0)),
  hardswish: (v) => where(less(v, -3), 0, where(greater(v, 3), 1, add(div(v, 3), 0.5))),
  softsign: (v) => div(1, square(add(abs(v), 1))),
  logsigmoid: (v) => sigmoid(neg(v)),
  softplusBeta: (v, s) => {
    const bx = mul(v, scalar(s, 0))
    return where(greater(bx, scalar(s, 1)), 1, sigmoid(bx))
  },
  geluTanh: (v) => {
    const v2 = mul(v, v)
    const t = tanh(mul(add(v, mul(mul(v2, v), 0.044715)), SQRT_2_OVER_PI))
    const dinner = mul(add(mul(v2, 3 * 0.044715), 1), SQRT_2_OVER_PI)
    return add(mul(add(t, 1), 0.5), mul(mul(mul(v, 0.5), sub(1, mul(t, t))), dinner))
  },
}

/** `g` times the slope at `x`: one fused pass when nothing is traced (a first derivative), else from operations. */
function throughSlope(p: ActivationParams, x: Value, g: Value): Value {
  if (!isTraced(x) && !isTraced(g)) {
    const fused = (x as Tensor).backend.activationGrad?.(p.kind, x as Tensor, g as Tensor, p.scalars)
    if (fused !== undefined) return fused
  }
  return mul(g, slopes[p.kind](x, p.scalars))
}

const activationPrimitive: Primitive<ActivationParams> = definePrimitive<ActivationParams>({
  name: 'activation',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: (xs, p) => {
    const x = arg(xs, 0)
    return [x.backend.activation?.(p.kind, x, p.scalars) ?? (chains[p.kind](x, p.scalars) as Tensor)]
  },
  jvp: (xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : throughSlope(p, arg(xs, 0), t)]
  },
  vjp: (gs, xs, p) => {
    const g = arg(gs, 0)
    return [g === null ? null : throughSlope(p, arg(xs, 0), g)]
  },
  batch: (xs, ds, p) => batchElementwise(activationPrimitive, xs, ds, p),
  describe: (p) => p.kind,
})

/**
 * An activation function as one primitive: one fused pass for the value (equal to the chain of operations it replaces bit
 * for bit on float64) and a closed-form slope (fused into the cotangent in one pass for a first derivative, from operations for
 * higher ones). The functions and their plain numbers are those of {@link ActivationKernel}; the callers in `omai-engine/nn` are
 * the public face of these.
 *
 * @param kind - The function.
 * @param x - Input (made float).
 * @param scalars - Its plain numbers, in the order of {@link ActivationKernel} (none for `silu`).
 * @returns The activation, differentiable to any order.
 * @internal
 * @example
 * ```ts
 * import { fusedActivation, tensor, toArray } from 'omai-engine/tensor'
 * toArray(fusedActivation('leakyRelu', tensor([-2, 3]), [0.1])) // => [-0.2, 3]
 * ```
 */
export function fusedActivation(kind: ActivationKernel, x: TensorLike, scalars: readonly number[] = []): Value {
  return bind1(activationPrimitive, [floatify(x)], { kind, scalars })
}
