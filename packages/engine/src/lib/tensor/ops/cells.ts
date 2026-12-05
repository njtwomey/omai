/**
 * The recurrent cells as primitives: one step of an LSTM or a GRU is one primitive each in place of the fifteen or so operations of
 * its chain (a sum of the two parts of the pre-activations, a split, three logistic functions, two tanh, the products and sums of the
 * state update). The value is one fused pass, equal to the chain bit for bit; when a transformation is looking, the pass also leaves
 * the results of its library calls (the exponentials and the tanh) as a third output, the residuals, which the gradient of a first
 * derivative with nothing else traced reads in one fused kernel that steps through the chain's reverse sweep in its order of operations
 * (so it equals the chain's gradient bit for bit too). Every other transformation (a second derivative, `vmap`, forward mode, Taylor
 * mode) takes the closed form from operations. The projections of a cell from its input and its hidden state stay on the matrix product: the primitives take their
 * results. `omai-engine/nn` (`lstmCell`, `gruCell`, `recurrent`) is the public face of these.
 */

import { batchLeading } from '../batching.ts'
import { zeros } from '../create.ts'
import { arg, bind, definePrimitive, type MaybeZero, type Primitive } from '../primitive.ts'
import type { Tensor } from '../tensor.ts'
import { isTraced, type Value } from '../traced.ts'
import { scalar } from './_coerce.ts'
import { add, mul, neg, sub } from './arithmetic.ts'
import { sigmoid, sigmoidSlope, tanh, tanhSlope } from './math.ts'
import { broadcastTo, concat, split } from './shape.ts'

/** `a + b` where either may be a symbolic zero. */
const add0 = (a: MaybeZero, b: MaybeZero): MaybeZero => (a === null ? b : b === null ? a : add(a, b))

/** `a - b` where either may be a symbolic zero. */
const sub0 = (a: MaybeZero, b: MaybeZero): MaybeZero => (b === null ? a : a === null ? neg(b) : sub(a, b))

/** `a b` where `a` may be a symbolic zero. */
const scale = (a: MaybeZero, b: Value): MaybeZero => (a === null ? null : mul(a, b))

/** Whether any of the values is traced (a transformation other than the one in progress is looking at them). */
const anyTraced = (xs: readonly MaybeZero[]): boolean => xs.some((x) => x !== null && isTraced(x))

/** The residuals' shape of a cell step: the last axis of the state's shape times `factor`. */
const widened = (shape: readonly number[], factor: number): readonly number[] => [
  ...shape.slice(0, -1),
  factor * lastOf(shape),
]

/** The last axis of a shape (0 for a scalar). */
const lastOf = (shape: readonly number[]): number => shape[shape.length - 1] ?? 0

/** Whether the shapes agree in every axis but the last. */
const sameLead = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((n, i) => i === a.length - 1 || n === b[i])

// ---------------------------------------------------------------------------------------------------------------------
// LSTM
// ---------------------------------------------------------------------------------------------------------------------

interface LstmGates {
  readonly zi: Value
  readonly zf: Value
  readonly zg: Value
  readonly zo: Value
  readonly i: Value
  readonly f: Value
  readonly g: Value
  readonly o: Value
}

/** The pre-activations and the gates of an LSTM step from the two parts of the pre-activations (gate order input, forget, cell, output). */
function lstmGates(xi: Value, hp: Value): LstmGates {
  const [zi, zf, zg, zo] = split(add(xi, hp), 4, -1) as [Value, Value, Value, Value]
  return { zi, zf, zg, zo, i: sigmoid(zi), f: sigmoid(zf), g: tanh(zg), o: sigmoid(zo) }
}

/** The chain of operations an LSTM step was made of: the value of the primitive for another dtype, another shape or a backend without the kernel. */
function chainLstm(xi: Value, hp: Value, c: Value): [Value, Value] {
  const { i, f, g, o } = lstmGates(xi, hp)
  const c2 = add(mul(f, c), mul(i, g))
  return [mul(o, tanh(c2)), c2]
}

/** The cotangents of `z` and `c` of an LSTM step from operations, in the order of the chain's reverse sweep (the fused kernel's formulas). */
function lstmGradient(xi: Value, hp: Value, c: Value, gh: MaybeZero, gc: MaybeZero): [Value, Value] {
  const { zi, zf, zg, zo, i, f, g, o } = lstmGates(xi, hp)
  const c2 = add(mul(f, c), mul(i, g))
  const tc = tanh(c2)
  let gc2: Value
  let go: Value | null = null
  if (gh === null) {
    gc2 = gc as Value
  } else {
    const viaTanh = mul(mul(gh, o), tanhSlope(c2, tc))
    gc2 = gc === null ? viaTanh : add(gc, viaTanh)
    go = mul(gh, tc)
  }
  const dzi = mul(mul(gc2, g), sigmoidSlope(zi))
  const dzf = mul(mul(gc2, c), sigmoidSlope(zf))
  const dzg = mul(mul(gc2, i), tanhSlope(zg, g))
  const dzo = go === null ? broadcastTo(scalar(0, dzi.dtype), dzi.shape) : mul(go, sigmoidSlope(zo))
  return [concat([dzi, dzf, dzg, dzo], -1), mul(gc2, f)]
}

/** The tangents of `h'` and `c'` of an LSTM step from the tangents of its inputs, from operations. */
function lstmTangent(
  xi: Value,
  hp: Value,
  c: Value,
  txi: MaybeZero,
  thp: MaybeZero,
  tc: MaybeZero,
): [MaybeZero, MaybeZero] {
  const { zi, zf, zg, zo, i, f, g, o } = lstmGates(xi, hp)
  const c2 = add(mul(f, c), mul(i, g))
  const tz = add0(txi, thp)
  const [tzi, tzf, tzg, tzo] = tz === null ? [null, null, null, null] : split(tz, 4, -1)
  const ti = scale(tzi ?? null, sigmoidSlope(zi))
  const tf = scale(tzf ?? null, sigmoidSlope(zf))
  const tg = scale(tzg ?? null, tanhSlope(zg, g))
  const to = scale(tzo ?? null, sigmoidSlope(zo))
  const dc2 = add0(add0(scale(tf, c), scale(tc, f)), add0(scale(ti, g), scale(tg, i)))
  const th = tanh(c2)
  const dtanh = dc2 === null ? null : mul(dc2, tanhSlope(c2, th))
  return [add0(scale(to, th), scale(dtanh, o)), dc2]
}

// The parameter is whether a transformation is looking (`keep`): the step then has a third output, the residuals of its kernel.
const lstmStepPrimitive: Primitive<boolean> = definePrimitive<boolean>({
  name: 'lstmStep',
  abstractEval: (xs, keep) => {
    const c = arg(xs, 2)
    return keep ? [c, c, { dtype: 'float64', shape: widened(c.shape, 5) }] : [c, c]
  },
  impl: (xs, keep) => {
    const xi = arg(xs, 0)
    const hp = arg(xs, 1)
    const c = arg(xs, 2)
    const fused = xi.backend.lstmStep?.(xi, hp, c, keep)
    if (fused !== undefined) return fused
    const [h2, c2] = chainLstm(xi, hp, c) as unknown as readonly [Tensor, Tensor]
    // A backend without the kernel has no residuals to keep: a placeholder, which the gradient does not read.
    return keep ? [h2, c2, zeros(widened(c.shape, 5))] : [h2, c2]
  },
  jvp: (xs, ts, keep) => {
    const [th, tc] = lstmTangent(arg(xs, 0), arg(xs, 1), arg(xs, 2), arg(ts, 0), arg(ts, 1), arg(ts, 2))
    return keep ? [th, tc, null] : [th, tc]
  },
  // With nothing else traced the gradient is one fused kernel; under another transformation (a second derivative, `vmap`) it is the
  // same closed form from operations, which that transformation can differentiate or batch.
  vjp: (gs, xs, _keep, outs, needs) => {
    const residuals = outs[2]
    const gh = arg(gs, 0)
    const gc = arg(gs, 1)
    if (gh === null && gc === null) return [null, null, null]
    const xi = arg(xs, 0)
    const hp = arg(xs, 1)
    const c = arg(xs, 2)
    let result: readonly [Value, Value] | undefined
    if (residuals !== undefined && !anyTraced([gh, gc, residuals, ...xs])) {
      result = (xi as Tensor).backend.lstmStepGrad?.(
        xi as Tensor,
        hp as Tensor,
        c as Tensor,
        (gh ?? undefined) as Tensor | undefined,
        (gc ?? undefined) as Tensor | undefined,
        residuals as Tensor,
      )
    }
    const [dz, dc] = result ?? lstmGradient(xi, hp, c, gh, gc)
    return [needs?.[0] === false ? null : dz, needs?.[1] === false ? null : dz, needs?.[2] === false ? null : dc]
  },
  // The rows of a batch are independent: the batch joins the leading axes.
  batch: (xs, ds, keep, n) => batchLeading(lstmStepPrimitive, xs, ds, keep, n),
  describe: () => 'lstm step',
})

/**
 * One step of an LSTM as a primitive: from the input part `xi` and the hidden part `hp` of the gate pre-activations (`[..., 4H]`, in
 * the order input, forget, cell, output) and the cell state `c` (`[..., H]`), the new hidden state `o tanh(c')` and cell state
 * `c' = f c + i g` with the gates `sigmoid`, `sigmoid`, `tanh`, `sigmoid` of `xi + hp`. On float64 it is one fused pass equal to the
 * chain of operations it replaces bit for bit, with a closed-form gradient (one fused kernel for a first derivative with nothing else
 * traced, from operations for higher ones, forward mode, Taylor mode and `vmap`); any other dtype or shapes that do not line up take the
 * chain itself.
 *
 * @param xi - The input part of the pre-activations `[..., 4H]`, with the input bias.
 * @param hp - The hidden part `[..., 4H]`, with the hidden bias.
 * @param c - The cell state `[..., H]`.
 * @returns `[h', c']`, each `[..., H]`.
 * @internal
 * @example
 * ```ts
 * import { fusedLstmStep, tensor, toArray, zeros } from 'omai-engine/tensor'
 * const [h, c] = fusedLstmStep(zeros([1, 4]), zeros([1, 4]), tensor([[2]]))
 * toArray(c) // => [[1]]
 * toArray(h) // => [[0.38079707797788243]]
 * ```
 */
export function fusedLstmStep(xi: Value, hp: Value, c: Value): readonly [Value, Value] {
  const fits =
    xi.dtype === 'float64' &&
    hp.dtype === 'float64' &&
    c.dtype === 'float64' &&
    xi.shape.length >= 1 &&
    xi.shape.length === hp.shape.length &&
    xi.shape.every((n, i) => n === hp.shape[i]) &&
    sameLead(xi.shape, c.shape) &&
    lastOf(xi.shape) === 4 * lastOf(c.shape)
  if (!fits) return chainLstm(xi, hp, c)
  const [h, c2] = bind(lstmStepPrimitive, [xi, hp, c], isTraced(xi) || isTraced(hp) || isTraced(c))
  return [h as Value, c2 as Value]
}

// ---------------------------------------------------------------------------------------------------------------------
// GRU
// ---------------------------------------------------------------------------------------------------------------------

interface GruGates {
  readonly zr: Value
  readonly zz: Value
  readonly hn: Value
  readonly r: Value
  readonly z: Value
  readonly pre: Value
  readonly n: Value
}

/** The gates and the candidate of a GRU step from the two parts of the pre-activations (gate order reset, update, new). */
function gruGates(xi: Value, hp: Value): GruGates {
  const [xr, xz, xn] = split(xi, 3, -1) as [Value, Value, Value]
  const [hr, hz, hn] = split(hp, 3, -1) as [Value, Value, Value]
  const zr = add(xr, hr)
  const zz = add(xz, hz)
  const r = sigmoid(zr)
  const z = sigmoid(zz)
  const pre = add(xn, mul(r, hn))
  return { zr, zz, hn, r, z, pre, n: tanh(pre) }
}

/** The chain of operations a GRU step was made of: the value of the primitive for another dtype, another shape or a backend without the kernel. */
function chainGru(xi: Value, hp: Value, h: Value): Value {
  const { z, n } = gruGates(xi, hp)
  return add(n, mul(z, sub(h, n)))
}

/** The cotangents of `xi`, `hp` and `h` of a GRU step from operations, in the order of the chain's reverse sweep (the fused kernel's formulas). */
function gruGradient(xi: Value, hp: Value, h: Value, g: Value): [Value, Value, Value] {
  const { zr, zz, hn, r, z, pre, n } = gruGates(xi, hp)
  const gd = mul(g, z)
  const gz = mul(g, sub(h, n))
  const gpn = mul(sub(g, gd), tanhSlope(pre, n))
  const gpr = mul(mul(gpn, hn), sigmoidSlope(zr))
  const gpz = mul(gz, sigmoidSlope(zz))
  return [concat([gpr, gpz, gpn], -1), concat([gpr, gpz, mul(gpn, r)], -1), gd]
}

/** The tangent of `h'` of a GRU step from the tangents of its inputs, from operations. */
function gruTangent(xi: Value, hp: Value, h: Value, txi: MaybeZero, thp: MaybeZero, th: MaybeZero): MaybeZero {
  const { zr, zz, hn, r, z, pre, n } = gruGates(xi, hp)
  const [txr, txz, txn] = txi === null ? [null, null, null] : split(txi, 3, -1)
  const [thr, thz, thn] = thp === null ? [null, null, null] : split(thp, 3, -1)
  const tr = scale(add0(txr ?? null, thr ?? null), sigmoidSlope(zr))
  const tz = scale(add0(txz ?? null, thz ?? null), sigmoidSlope(zz))
  const tpre = add0(txn ?? null, add0(scale(tr, hn), scale(thn ?? null, r)))
  const tn = scale(tpre, tanhSlope(pre, n))
  const dd = sub0(th, tn)
  return add0(tn, add0(scale(tz, sub(h, n)), scale(dd, z)))
}

// As the LSTM step, the parameter is whether a transformation is looking: the step then has a second output, the residuals.
const gruStepPrimitive: Primitive<boolean> = definePrimitive<boolean>({
  name: 'gruStep',
  abstractEval: (xs, keep) => {
    const h = arg(xs, 2)
    return keep ? [h, { dtype: 'float64', shape: widened(h.shape, 3) }] : [h]
  },
  impl: (xs, keep) => {
    const xi = arg(xs, 0)
    const hp = arg(xs, 1)
    const h = arg(xs, 2)
    const fused = xi.backend.gruStep?.(xi, hp, h, keep)
    if (fused !== undefined) return fused
    const h2 = chainGru(xi, hp, h) as Tensor
    return keep ? [h2, zeros(widened(h.shape, 3))] : [h2]
  },
  jvp: (xs, ts, keep) => {
    const th = gruTangent(arg(xs, 0), arg(xs, 1), arg(xs, 2), arg(ts, 0), arg(ts, 1), arg(ts, 2))
    return keep ? [th, null] : [th]
  },
  // As the LSTM step: one fused kernel for a first derivative with nothing else traced, the closed form from operations otherwise.
  vjp: (gs, xs, _keep, outs, needs) => {
    const residuals = outs[1]
    const g = arg(gs, 0)
    if (g === null) return [null, null, null]
    const xi = arg(xs, 0)
    const hp = arg(xs, 1)
    const h = arg(xs, 2)
    let result: readonly [Value, Value, Value] | undefined
    if (residuals !== undefined && !anyTraced([g, residuals, ...xs])) {
      result = (xi as Tensor).backend.gruStepGrad?.(
        xi as Tensor,
        hp as Tensor,
        h as Tensor,
        g as Tensor,
        residuals as Tensor,
      )
    }
    const [dxi, dhp, dh] = result ?? gruGradient(xi, hp, h, g)
    return [needs?.[0] === false ? null : dxi, needs?.[1] === false ? null : dhp, needs?.[2] === false ? null : dh]
  },
  batch: (xs, ds, keep, n) => batchLeading(gruStepPrimitive, xs, ds, keep, n),
  describe: () => 'gru step',
})

/**
 * One step of a GRU as a primitive: from the input part `xi` and the hidden part `hp` of the pre-activations (`[..., 3H]`, in the
 * order reset, update, new) and the hidden state `h` (`[..., H]`), the new hidden state `h' = n + z (h - n)` with
 * `r = sigmoid(xi_r + hp_r)`, `z = sigmoid(xi_z + hp_z)` and `n = tanh(xi_n + r hp_n)`. On float64 it is one fused pass equal to the chain of
 * operations it replaces bit for bit, with a closed-form gradient (one fused kernel for a first derivative with nothing else traced,
 * from operations for higher ones, forward mode, Taylor mode and `vmap`); any other dtype or shapes that do not line up take the chain
 * itself.
 *
 * @param xi - The input part of the pre-activations `[..., 3H]`, with the input bias.
 * @param hp - The hidden part `[..., 3H]`, with the hidden bias.
 * @param h - The hidden state `[..., H]`.
 * @returns The next hidden state `[..., H]`.
 * @internal
 * @example
 * ```ts
 * import { fusedGruStep, tensor, toArray, zeros } from 'omai-engine/tensor'
 * toArray(fusedGruStep(zeros([1, 3]), zeros([1, 3]), tensor([[2]]))) // => [[1]]
 * ```
 */
export function fusedGruStep(xi: Value, hp: Value, h: Value): Value {
  const fits =
    xi.dtype === 'float64' &&
    hp.dtype === 'float64' &&
    h.dtype === 'float64' &&
    xi.shape.length >= 1 &&
    xi.shape.length === hp.shape.length &&
    xi.shape.every((n, i) => n === hp.shape[i]) &&
    sameLead(xi.shape, h.shape) &&
    lastOf(xi.shape) === 3 * lastOf(h.shape)
  if (!fits) return chainGru(xi, hp, h)
  const [out] = bind(gruStepPrimitive, [xi, hp, h], isTraced(xi) || isTraced(hp) || isTraced(h))
  return out as Value
}
