/**
 * Reductions over axes: sums, products, extrema (ties share the gradient), means, two-pass variances and standard
 * deviations, argmax and argmin, cumulative sums and products, the stable `logsumexp`, `softmax` and `logSoftmax`, and
 * vector norms of any order.
 *
 * @index function Sums, means, extrema, argmax, cumulative ops, softmax and logsumexp over axes.
 */

import { OmaiError } from '../../base/index.ts'
import type { ReduceKernel } from '../backend.ts'
import { batchAtFront, batchedAxis } from '../batching.ts'
import { arg, type BatchDim, type BatchResult, bind1, definePrimitive, type Primitive } from '../primitive.ts'
import { normaliseAxes, normaliseAxis, sizeOf } from '../shape.ts'
import type { Tensor, TensorLike } from '../tensor.ts'
import { isTraced, type Value } from '../traced.ts'
import { floatify, val } from './_coerce.ts'
import { fixedCumsum, fixedSum } from './_fixed.ts'
import { abs, add, cast, clip, div, mul, neg, pow, square, stopGradient, sub } from './arithmetic.ts'
import { equal, greater, isfinite, isnan, less, logicalAnd, logicalOr, where } from './compare.ts'
import { exp, floor, log, log2, sqrt } from './math.ts'
import { broadcastTo, concat, flip, reshape, sliceAxis, transpose } from './shape.ts'

interface ReduceParams {
  readonly axes: readonly number[]
  readonly keepDims: boolean
}

function keptShape(shape: readonly number[], axes: readonly number[]): number[] {
  return shape.map((n, a) => (axes.includes(a) ? 1 : n))
}

function reducedShape(shape: readonly number[], p: ReduceParams): number[] {
  return p.keepDims ? keptShape(shape, p.axes) : shape.filter((_, a) => !p.axes.includes(a))
}

/** Bring a reduced value back to the input's shape (keeping reduced axes as length 1, then broadcasting). */
function expandBack(g: Value, shape: readonly number[], axes: readonly number[]): Value {
  return broadcastTo(reshape(g, keptShape(shape, axes)), shape)
}

// Whether `x` has a zero entry (-0 included), by reading its concrete value: `true` or `false`, and `null` when the
// value cannot be read (inside `vmap`). A choice of formula only: both formulas give the same function.
function containsZero(x: Value): boolean | null {
  const data = concreteData(x)
  return data === undefined ? null : (data as Float64Array).indexOf(0) !== -1
}

/** `v` moved one step along `axis` with a one at the start: `[1, v_0, ..., v_{n-2}]`. */
function shiftRight(v: Value, axis: number): Value {
  const n = v.shape[axis] as number
  if (n === 0) return v
  const one = cast(
    broadcastTo(
      1,
      v.shape.map((m, a) => (a === axis ? 1 : m)),
    ),
    v.dtype,
  )
  return n === 1 ? one : concat([one, sliceAxis(v, axis, 0, n - 1)], axis)
}

/**
 * The linear recurrence `y_k = a_k y_{k-1} + b_k` along an axis, with `y_{-1} = 0`: a scan with a multiplier and no
 * division, so it is exact where a division by `a` is not (the derivatives of `cumprod` at a zero). Written with
 * operations, so it differentiates to every order.
 */
function affineScan(a: Value, b: Value, axis: number): Value {
  const n = a.shape[axis] as number
  if (n === 0) return b
  const ys: Value[] = []
  let previous: Value | null = null
  for (let k = 0; k < n; k++) {
    const bk = sliceAxis(b, axis, k, k + 1)
    previous = previous === null ? bk : add(mul(sliceAxis(a, axis, k, k + 1), previous), bk)
    ys.push(previous)
  }
  return concat(ys, axis)
}

/**
 * The product of all the other elements of each reduced group, at every position, by prefix and suffix products
 * (`prod_{j<i} x_j * prod_{j>i} x_j`): no division, so it is exact and differentiable at zeros, to every order.
 */
function prodOfOthersExact(x: Value, axes: readonly number[]): Value {
  const rank = x.shape.length
  const kept = Array.from({ length: rank }, (_, a) => a).filter((a) => !axes.includes(a))
  const perm = [...kept, ...axes]
  const keptSizes = kept.map((a) => x.shape[a] as number)
  const reducedSizes = axes.map((a) => x.shape[a] as number)
  const last = kept.length
  const lanes = reshape(transpose(x, perm), [...keptSizes, sizeOf(reducedSizes)])
  const before = shiftRight(cumprod(lanes, last), last)
  const after = flip(shiftRight(cumprod(flip(lanes, last), last), last), last)
  const others = reshape(mul(before, after), [...keptSizes, ...reducedSizes])
  const inverse = perm.map((_, a) => perm.indexOf(a))
  return transpose(others, inverse)
}

/**
 * The product of all the other elements of each reduced group, at every position: `out / x` where the group has no
 * zero, the product of the rest where it has exactly one (at the zero itself), and 0 everywhere else. Built from
 * safe divisions, so there is no 0/0 and the rule stays differentiable. At a point with a zero the entries are the
 * prefix-and-suffix products instead ({@link prodOfOthersExact}): the safe-division form is a constant where the zero is,
 * so it is right at first order but has the wrong Hessian there.
 */
function prodOfOthers(x: Value, axes: readonly number[]): Value {
  if (containsZero(x) === true) return prodOfOthersExact(x, axes)
  const isZero = equal(x, 0)
  const safe = where(isZero, 1, x)
  const nonZeroProduct = prod(safe, axes, true)
  const zeroCount = sum(isZero, axes, true)
  return where(
    isZero,
    where(equal(zeroCount, 1), nonZeroProduct, 0),
    where(equal(zeroCount, 0), div(nonZeroProduct, safe), 0),
  )
}

/** The numbers a value stands for, through any eager traces; undefined for an abstract trace that holds none. */
function concreteData(v: Value): ArrayLike<number> | undefined {
  let x: Value = v
  while (isTraced(x)) {
    const primal = (x as { primal?: Value }).primal
    if (primal === undefined) return undefined
    x = primal
  }
  return x.data
}

/**
 * The power of two (one per reduced group, with the reduced axes kept as length 1) by which the entries of each group are
 * divided so that their squares (their p-th powers) stay in range, or undefined when every entry is of ordinary scale. The
 * squares of entries beyond 1e154 or below 1e-154 (1e19 and 1e-19 in float32) leave the range of the dtype: the norm
 * overflowed to Infinity or underflowed to 0 and its gradient was flattened to 0. The scale is a constant (no gradient), a
 * power of two (so dividing by it is exact), and ordinary groups get 1; the value is then s f(x / s) and the gradient the
 * exact f'(x / s).
 */
function rescaleFor(v: Value, axes: readonly number[], p: number): Value | undefined {
  // Entries 2^-band .. 2^band have p-th powers well inside the range of the dtype.
  const float32 = v.dtype === 'float32'
  const band = Math.min(float32 ? 100 : 200, (float32 ? 100 : 500) / Math.max(p, 1))
  const data = concreteData(v)
  if (data !== undefined) {
    const hi = 2 ** band
    const lo = 2 ** -band
    let ordinary = true
    for (let i = 0; i < data.length && ordinary; i++) {
      const a = Math.abs(data[i] ?? 0)
      if (a !== 0 && Number.isFinite(a) && (a > hi || a < lo)) ordinary = false
    }
    if (ordinary) return undefined
  }
  const m = stopGradient(max(abs(v), axes, true))
  const outside = logicalAnd(
    isfinite(m),
    logicalOr(greater(m, 2 ** band), logicalAnd(less(m, 2 ** -band), greater(m, 0))),
  )
  const limit = float32 ? 120 : 1000
  const exponent = clip(floor(log2(where(outside, m, 1))), -limit, limit)
  return where(outside, pow(2, exponent), 1)
}

/** A scale with the reduced axes kept (as {@link rescaleFor} returns it) shaped like the reduced result. */
function reducedLike(s: Value, shape: readonly number[], axes: readonly number[], keepDims: boolean): Value {
  return keepDims
    ? s
    : reshape(
        s,
        shape.filter((_, a) => !axes.includes(a)),
      )
}

/** `sqrt` with a zero gradient at zero (the subgradient of a norm) instead of 0 * Infinity; NaN still propagates. */
function sqrtZeroGradient(s: Value): Value {
  const isZero = equal(s, 0)
  return where(isZero, 0, sqrt(where(isZero, 1, s)))
}

/** `s ** exponent` with a zero gradient at `s = 0` (the subgradient of a norm) instead of 0 * Infinity. */
function powZeroGradient(s: Value, exponent: number): Value {
  const isZero = equal(s, 0)
  return where(isZero, 0, pow(where(isZero, 1, s), exponent))
}

function reducePrimitive(op: ReduceKernel): Primitive<ReduceParams> {
  const primitive: Primitive<ReduceParams> = definePrimitive<ReduceParams>({
    name: `reduce_${op}`,
    ...(op === 'sum' ? { linear: true, fixed: fixedSum } : {}),
    abstractEval: (xs, p) => [{ shape: reducedShape(arg(xs, 0).shape, p), dtype: arg(xs, 0).dtype }],
    impl: (xs, p) => [arg(xs, 0).backend.reduce(op, arg(xs, 0), p.axes, p.keepDims)],
    jvp: (xs, ts, p, outs) => {
      const t = arg(ts, 0)
      if (t === null) return [null]
      const x = arg(xs, 0)
      if (op === 'sum') return [sum(t, p.axes, p.keepDims)]
      const out = expandBack(arg(outs, 0), x.shape, p.axes)
      if (op === 'prod') return [sum(mul(t, prodOfOthers(x, p.axes)), p.axes, p.keepDims)]
      const mask = cast(equal(x, out), x.dtype)
      const share = div(mask, expandBack(sum(mask, p.axes, true), x.shape, p.axes))
      return [sum(mul(t, share), p.axes, p.keepDims)]
    },
    vjp: (gs, xs, p, outs) => {
      const g = arg(gs, 0)
      if (g === null) return [null]
      const x = arg(xs, 0)
      const gx = expandBack(g, x.shape, p.axes)
      if (op === 'sum') return [gx]
      const out = expandBack(arg(outs, 0), x.shape, p.axes)
      if (op === 'prod') return [mul(gx, prodOfOthers(x, p.axes))]
      const mask = cast(equal(x, out), x.dtype)
      return [mul(gx, div(mask, expandBack(sum(mask, p.axes, true), x.shape, p.axes)))]
    },
    // Reduce the same axes of every example in place; the batch axis shifts left past dropped axes.
    batch: (xs, ds, p) => {
      const d = arg(ds, 0) ?? 0
      const axes = p.axes.map((a) => batchedAxis(a, d))
      const dim = p.keepDims ? d : d - p.axes.filter((a) => a < d).length
      return { outputs: [bind1(primitive, [arg(xs, 0)], { axes, keepDims: p.keepDims })], dims: [dim] }
    },
    describe: (p) => `axes=[${p.axes.join(',')}]`,
  })
  return primitive
}

const sumPrimitive = reducePrimitive('sum')
const prodPrimitive = reducePrimitive('prod')
const maxPrimitive = reducePrimitive('max')
const minPrimitive = reducePrimitive('min')

function argPrimitive(op: 'max' | 'min'): Primitive<{ readonly axis: number; readonly keepDims: boolean }> {
  const primitive: Primitive<{ readonly axis: number; readonly keepDims: boolean }> = definePrimitive<{
    readonly axis: number
    readonly keepDims: boolean
  }>({
    name: `arg${op}`,
    abstractEval: (xs, p) => {
      const shape = arg(xs, 0).shape
      return [
        {
          shape: p.keepDims ? shape.map((n, a) => (a === p.axis ? 1 : n)) : shape.filter((_, a) => a !== p.axis),
          dtype: 'int32',
        },
      ]
    },
    impl: (xs, p) => [arg(xs, 0).backend.argReduce(op, arg(xs, 0), p.axis, p.keepDims)],
    batch: (xs, ds, p) => {
      const d = arg(ds, 0) ?? 0
      const axis = batchedAxis(p.axis, d)
      const dim = p.keepDims || p.axis >= d ? d : d - 1
      return { outputs: [bind1(primitive, [arg(xs, 0)], { axis, keepDims: p.keepDims })], dims: [dim] }
    },
    zeroDerivative: true,
  })
  return primitive
}

const argmaxPrimitive = argPrimitive('max')
const argminPrimitive = argPrimitive('min')

interface ScanParams {
  readonly axis: number
  readonly reverse: boolean
}

const cumsumPrimitive: Primitive<ScanParams> = definePrimitive<ScanParams>({
  name: 'cumsum',
  linear: true,
  fixed: fixedCumsum,
  abstractEval: (xs) => [arg(xs, 0)],
  impl: (xs, p) => [arg(xs, 0).backend.scan('sum', arg(xs, 0), p.axis, p.reverse)],
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(cumsumPrimitive, [t], p)]
  },
  vjp: (gs, _xs, p) => {
    const g = arg(gs, 0)
    return [g === null ? null : bind1(cumsumPrimitive, [g], { axis: p.axis, reverse: !p.reverse })]
  },
  batch: (xs, ds, p) => scanBatch(cumsumPrimitive, xs, ds, p),
})

// The scan of the rules below runs forward along the axis; a reverse cumprod is a forward one on the flipped axis.
const oriented = (v: Value, p: ScanParams): Value => (p.reverse ? flip(v, p.axis) : v)

// d out_k = x_k d out_{k-1} + out_{k-1} t_k: the tangent of the recurrence out_k = x_k out_{k-1}, with no division.
function cumprodTangent(x: Value, t: Value, out: Value, p: ScanParams): Value {
  const previous = shiftRight(oriented(out, p), p.axis)
  return oriented(affineScan(oriented(x, p), mul(previous, oriented(t, p)), p.axis), p)
}

// The adjoint of that recurrence: c_k = g_k + x_{k+1} c_{k+1} (a scan from the end), and the cotangent of x_k is
// c_k out_{k-1}. No division, so it is exact at zeros.
function cumprodCotangent(g: Value, x: Value, out: Value, p: ScanParams): Value {
  const xs = oriented(x, p)
  const n = xs.shape[p.axis] as number
  if (n === 0) return g
  const one = cast(
    broadcastTo(
      0,
      xs.shape.map((m, a) => (a === p.axis ? 1 : m)),
    ),
    xs.dtype,
  )
  const next = n === 1 ? one : concat([sliceAxis(xs, p.axis, 1, n), one], p.axis)
  const c = flip(affineScan(flip(next, p.axis), flip(oriented(g, p), p.axis), p.axis), p.axis)
  return oriented(mul(c, shiftRight(oriented(out, p), p.axis)), p)
}

const cumprodPrimitive: Primitive<ScanParams> = definePrimitive<ScanParams>({
  name: 'cumprod',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: (xs, p) => [arg(xs, 0).backend.scan('prod', arg(xs, 0), p.axis, p.reverse)],
  // The usual formulas divide by the input, which is fast and exact away from zeros; at a zero (or where the input
  // cannot be read, inside `vmap`) the divisions are replaced by the recurrences above.
  jvp: (xs, ts, p, outs) => {
    const t = arg(ts, 0)
    if (t === null) return [null]
    if (containsZero(arg(xs, 0)) !== false) return [cumprodTangent(arg(xs, 0), t, arg(outs, 0), p)]
    return [mul(arg(outs, 0), bind1(cumsumPrimitive, [div(t, arg(xs, 0))], p))]
  },
  vjp: (gs, xs, p, outs) => {
    const g = arg(gs, 0)
    if (g === null) return [null]
    if (containsZero(arg(xs, 0)) !== false) return [cumprodCotangent(g, arg(xs, 0), arg(outs, 0), p)]
    const back = bind1(cumsumPrimitive, [mul(g, arg(outs, 0))], { axis: p.axis, reverse: !p.reverse })
    return [div(back, arg(xs, 0))]
  },
  batch: (xs, ds, p) => scanBatch(cumprodPrimitive, xs, ds, p),
})

function scanBatch(
  primitive: Primitive<ScanParams>,
  xs: readonly Value[],
  ds: readonly BatchDim[],
  p: ScanParams,
): BatchResult {
  const d = arg(ds, 0) ?? 0
  return { outputs: [bind1(primitive, [arg(xs, 0)], { axis: batchedAxis(p.axis, d), reverse: p.reverse })], dims: [d] }
}

function reduceWith(
  p: Primitive<ReduceParams>,
  x: Value,
  axis: number | readonly number[] | undefined,
  keepDims: boolean,
): Value {
  const axes = normaliseAxes(axis, x.shape.length)
  if (axes.length === 0) return x
  return bind1(p, [x], { axes, keepDims })
}

/**
 * Sum over axes (all axes by default). Bool sums count as int32. An int32 sum wraps modulo 2^32 (numpy widens to int64, and
 * there is no int64 dtype here): cast to float64 first, or use {@link mean}, which goes through float64, when the total can
 * pass 2^31.
 *
 * @param x - Input.
 * @param axis - An axis or list of axes; negative values count from the end.
 * @param keepDims - Keep reduced axes with length 1.
 * @returns The sum.
 * @index function Sum over axes.
 * @example
 * ```ts
 * import { sum, tensor, toArray } from 'omai-engine/tensor'
 * const x = tensor([[1, 2], [3, 4]])
 * toArray(sum(x)) // => 10
 * toArray(sum(x, 0)) // => [4, 6]
 * ```
 */
export function sum(x: TensorLike, axis?: number | readonly number[], keepDims = false): Value {
  return reduceWith(sumPrimitive, intForBool(val(x)), axis, keepDims)
}

/**
 * Product over axes (all axes by default). The derivatives are exact at zeros too, to every order: the gradient at a
 * point with one zero is the product of the others at that entry and 0 elsewhere, and the Hessian is the symmetric
 * matrix of products of all but two entries.
 *
 * @param x - Input.
 * @param axis - An axis or list of axes.
 * @param keepDims - Keep reduced axes with length 1.
 * @returns The product.
 * @example
 * ```ts
 * import { prod, tensor, toArray } from 'omai-engine/tensor'
 * toArray(prod(tensor([2, 3, 4]))) // => 24
 * ```
 * @example
 * ```ts
 * import { hessian } from 'omai-engine/autodiff'
 * import { prod, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(hessian((x: Value) => prod(x))(tensor([0, 2, 3]))) // => [[0, 3, 2], [3, 0, 0], [2, 0, 0]]
 * ```
 */
export function prod(x: TensorLike, axis?: number | readonly number[], keepDims = false): Value {
  return reduceWith(prodPrimitive, intForBool(val(x)), axis, keepDims)
}

/**
 * Maximum over axes (all axes by default); NaN propagates, ties share the gradient.
 *
 * @param x - Input.
 * @param axis - An axis or list of axes.
 * @param keepDims - Keep reduced axes with length 1.
 * @returns The maximum.
 * @example
 * ```ts
 * import { max, tensor, toArray } from 'omai-engine/tensor'
 * toArray(max(tensor([[1, 5], [3, 2]]), 1)) // => [5, 3]
 * ```
 */
export function max(x: TensorLike, axis?: number | readonly number[], keepDims = false): Value {
  return reduceWith(maxPrimitive, val(x), axis, keepDims)
}

/**
 * Minimum over axes (all axes by default); NaN propagates, ties share the gradient.
 *
 * @param x - Input.
 * @param axis - An axis or list of axes.
 * @param keepDims - Keep reduced axes with length 1.
 * @returns The minimum.
 * @example
 * ```ts
 * import { min, tensor, toArray } from 'omai-engine/tensor'
 * toArray(min(tensor([[1, 5], [3, 2]]), 1)) // => [1, 2]
 * ```
 */
export function min(x: TensorLike, axis?: number | readonly number[], keepDims = false): Value {
  return reduceWith(minPrimitive, val(x), axis, keepDims)
}

/**
 * Arithmetic mean over axes (all axes by default); integers give float64.
 *
 * @param x - Input.
 * @param axis - An axis or list of axes.
 * @param keepDims - Keep reduced axes with length 1.
 * @returns The mean.
 * @index function Mean over axes.
 * @example
 * ```ts
 * import { mean, tensor, toArray } from 'omai-engine/tensor'
 * toArray(mean(tensor([[1, 2], [3, 4]]), 0)) // => [2, 3]
 * ```
 */
export function mean(x: TensorLike, axis?: number | readonly number[], keepDims = false): Value {
  const v = floatify(x)
  const axes = normaliseAxes(axis, v.shape.length)
  const count = sizeOf(axes.map((a) => v.shape[a] ?? 1))
  return div(sum(v, axes, keepDims), count)
}

/** Options for {@link variance} and {@link std}. */
export interface VarianceOptions {
  readonly ddof?: number
  readonly keepDims?: boolean
}

/**
 * Variance over axes, computed in two passes (mean first) for accuracy (numpy `var`).
 *
 * @param x - Input.
 * @param axis - An axis or list of axes (all by default).
 * @param options - `ddof` (delta degrees of freedom, default 0) and `keepDims`.
 * @returns The variance.
 * @example
 * ```ts
 * import { variance, tensor, toArray } from 'omai-engine/tensor'
 * toArray(variance(tensor([1, 2, 3, 4]))) // => 1.25
 * toArray(variance(tensor([1, 2, 3, 4]), undefined, { ddof: 1 })) // => 1.666667
 * ```
 */
export function variance(x: TensorLike, axis?: number | readonly number[], options: VarianceOptions = {}): Value {
  const v = floatify(x)
  const axes = normaliseAxes(axis, v.shape.length)
  const n = sizeOf(axes.map((a) => v.shape[a] ?? 1))
  const ddof = options.ddof ?? 0
  if (n - ddof <= 0) throw new OmaiError('value', `variance: ${n} values leave no degrees of freedom with ddof ${ddof}`)
  const centred = sub(v, mean(v, axes, true))
  // Not rescaled: where the squares leave the range so does the variance, and the gradient 2 (x - mean) / (n - ddof) is
  // computed without squares, so it is right at every scale. Only the standard deviation, whose value stays in range, is.
  return div(sum(square(centred), axes, options.keepDims ?? false), n - ddof)
}

/**
 * Standard deviation over axes (the square root of {@link variance}; its gradient is 0, not NaN, where the variance
 * is 0).
 *
 * @param x - Input.
 * @param axis - An axis or list of axes.
 * @param options - `ddof` and `keepDims`.
 * @returns The standard deviation.
 * @example
 * ```ts
 * import { std, tensor, toArray } from 'omai-engine/tensor'
 * toArray(std(tensor([2, 4, 4, 4, 5, 5, 7, 9]))) // => 2
 * toArray(std(tensor([1e200, -1e200]))) // => 1e200
 * ```
 */
export function std(x: TensorLike, axis?: number | readonly number[], options: VarianceOptions = {}): Value {
  const v = floatify(x)
  const axes = normaliseAxes(axis, v.shape.length)
  const n = sizeOf(axes.map((a) => v.shape[a] ?? 1))
  const ddof = options.ddof ?? 0
  if (n - ddof <= 0) throw new OmaiError('value', `variance: ${n} values leave no degrees of freedom with ddof ${ddof}`)
  const keepDims = options.keepDims ?? false
  const centred = sub(v, mean(v, axes, true))
  // At ordinary scale the variance (the bits are unchanged); beyond it s sqrt(sum((x / s)^2) / n), whose value and gradient
  // stay in range where the squares of the plain formula do not.
  const s = rescaleFor(centred, axes, 2)
  if (s === undefined) return sqrtZeroGradient(div(sum(square(centred), axes, keepDims), n - ddof))
  const scaled = div(sum(square(div(centred, s)), axes, keepDims), n - ddof)
  return mul(sqrtZeroGradient(scaled), reducedLike(s, v.shape, axes, keepDims))
}

/**
 * Index of the maximum along an axis (the first one on ties; NaN wins). Flattens when no axis is given.
 *
 * @param x - Input.
 * @param axis - The axis (default: over the flattened input).
 * @param keepDims - Keep the reduced axis with length 1 (with no axis, every axis becomes 1, as numpy's `keepdims`).
 * @returns int32 indices.
 * @example
 * ```ts
 * import { argmax, tensor, toArray } from 'omai-engine/tensor'
 * toArray(argmax(tensor([[1, 5], [3, 2]]), 1)) // => [1, 0]
 * ```
 */
export function argmax(x: TensorLike, axis?: number, keepDims = false): Value {
  const v = val(x)
  if (axis === undefined) {
    const index = bind1(argmaxPrimitive, [reshape(v, [-1])], { axis: 0, keepDims: false })
    return keepDims
      ? reshape(
          index,
          v.shape.map(() => 1),
        )
      : index
  }
  return bind1(argmaxPrimitive, [v], { axis: normaliseAxis(axis, v.shape.length), keepDims })
}

/**
 * Index of the minimum along an axis (the first one on ties). Flattens when no axis is given.
 *
 * @param x - Input.
 * @param axis - The axis (default: over the flattened input).
 * @param keepDims - Keep the reduced axis with length 1 (with no axis, every axis becomes 1, as numpy's `keepdims`).
 * @returns int32 indices.
 * @example
 * ```ts
 * import { argmin, tensor, toArray } from 'omai-engine/tensor'
 * toArray(argmin(tensor([3, 1, 2]))) // => 1
 * ```
 */
export function argmin(x: TensorLike, axis?: number, keepDims = false): Value {
  const v = val(x)
  if (axis === undefined) {
    const index = bind1(argminPrimitive, [reshape(v, [-1])], { axis: 0, keepDims: false })
    return keepDims
      ? reshape(
          index,
          v.shape.map(() => 1),
        )
      : index
  }
  return bind1(argminPrimitive, [v], { axis: normaliseAxis(axis, v.shape.length), keepDims })
}

/** Bool input counts as int32 in sums and products (a bool running total would wrap at 256). */
function intForBool(v: Value): Value {
  return v.dtype === 'bool' ? cast(v, 'int32') : v
}

/**
 * Cumulative sum along an axis (flattened when no axis is given). Bool input counts as int32.
 *
 * @param x - Input.
 * @param axis - The axis.
 * @param reverse - Accumulate from the end.
 * @returns The running sums.
 * @example
 * ```ts
 * import { cumsum, tensor, toArray } from 'omai-engine/tensor'
 * toArray(cumsum(tensor([1, 2, 3]))) // => [1, 3, 6]
 * ```
 */
export function cumsum(x: TensorLike, axis?: number, reverse = false): Value {
  const v = intForBool(val(x))
  const input = axis === undefined ? reshape(v, [-1]) : v
  return bind1(cumsumPrimitive, [input], {
    axis: axis === undefined ? 0 : normaliseAxis(axis, v.shape.length),
    reverse,
  })
}

/**
 * Cumulative product along an axis (flattened when no axis is given). Bool input counts as int32. Its derivatives
 * are exact everywhere, also with zeros in the input: away from zeros they divide by the input, at a zero they run
 * the recurrence `out_k = x_k out_{k-1}` forward (tangent) and backward (cotangent) without dividing.
 *
 * @param x - Input.
 * @param axis - The axis.
 * @param reverse - Accumulate from the end.
 * @returns The running products.
 * @example
 * ```ts
 * import { cumprod, tensor, toArray } from 'omai-engine/tensor'
 * toArray(cumprod(tensor([1, 2, 3]))) // => [1, 2, 6]
 * ```
 */
export function cumprod(x: TensorLike, axis?: number, reverse = false): Value {
  const v = intForBool(val(x))
  const input = axis === undefined ? reshape(v, [-1]) : v
  return bind1(cumprodPrimitive, [input], {
    axis: axis === undefined ? 0 : normaliseAxis(axis, v.shape.length),
    reverse,
  })
}

/**
 * `log(sum(exp(x - shift))) + shift` with the reduced axes kept, the shift being the maximum where it is finite and 0
 * where it is not: rows that are entirely -Infinity (or hold +Infinity or NaN) are shifted by 0 so the result stays exact,
 * and so are empty reductions (no maximum exists; the result is log(0) = -Infinity, as in scipy). A lane holding
 * +Infinity gives +Infinity. The value of {@link logsumexpPrimitive} where the backend has no fused kernel.
 */
function shiftedLogsumexp(v: Value, axes: readonly number[]): Value {
  const empty = axes.some((a) => v.shape[a] === 0)
  const m = empty ? undefined : max(v, axes, true)
  const shift = m === undefined ? 0 : where(isfinite(m), m, 0)
  return add(log(sum(exp(sub(v, shift)), axes, true)), shift)
}

// Whether a concrete look at `v` finds +Infinity, and `null` where the value cannot be read (inside `vmap`).
function hasPositiveInfinity(v: Value): boolean | null {
  const data = concreteData(v)
  return data === undefined ? null : (data as Float64Array).indexOf(Number.POSITIVE_INFINITY) !== -1
}

/** The lanes of a reduction that hold +Infinity: the entries, their number per lane, and the lanes that hold any. */
interface InfiniteLanes {
  readonly infinite: Value
  readonly count: Value
  readonly lane: Value
}

/** The lanes that hold +Infinity, or `null` when a concrete look finds none (inside `vmap` any lane may hold one). */
function infiniteLanes(x: Value, axes: readonly number[]): InfiniteLanes | null {
  if (hasPositiveInfinity(x) === false) return null
  const infinite = equal(x, Number.POSITIVE_INFINITY)
  const count = sum(cast(infinite, x.dtype), axes, true)
  return { infinite, count, lane: greater(count, 0) }
}

/**
 * `exp(x - shift)` and its sum per lane (the reduced axes kept), the shift being the maximum where it is finite and 0
 * where it is not; a lane holding +Infinity is taken as zeros (its result is the limit, chosen by the caller). The shift
 * carries no derivative.
 */
function shiftedExp(x: Value, axes: readonly number[], lanes: InfiniteLanes | null): { e: Value; s: Value } {
  const x0 = lanes === null ? x : where(lanes.lane, 0, x)
  const m = stopGradient(max(x0, axes, true))
  const e = exp(sub(x0, where(isfinite(m), m, 0)))
  return { e, s: sum(e, axes, true) }
}

/**
 * The gradient of `logsumexp` for a cotangent `g` (the reduced axes kept) as the operations compute it, `(g / s) e` with
 * `e = exp(x - shift)` and `s` its sum per lane, and on a lane holding +Infinity the limit of the softmax: the weight shared
 * equally by its k infinite entries (`g / k` there; a NaN entry passes `g`, 0 elsewhere). The value of
 * {@link logsumexpGradPrimitive} where the backend has no fused kernel.
 */
function logsumexpGradComposed(x: Value, g: Value, axes: readonly number[]): Value {
  const lanes = infiniteLanes(x, axes)
  const { e, s } = shiftedExp(x, axes, lanes)
  const usual = mul(div(g, s), e)
  if (lanes === null) return usual
  const limit = where(lanes.infinite, div(g, where(lanes.lane, lanes.count, 1)), where(isnan(x), g, 0))
  return where(lanes.lane, limit, usual)
}

interface LaneParams {
  readonly axes: readonly number[]
}

/** The weights of the log-sum-exp of each lane, the softmax (its gradient for a cotangent of ones). */
function logsumexpWeights(x: Value, axes: readonly number[]): Value {
  return bind1(logsumexpGradPrimitive, [x, cast(broadcastTo(1, keptShape(x.shape, axes)), x.dtype)], { axes })
}

/**
 * The gradient of `logsumexp` for a cotangent `g` with the reduced axes kept: `(g / s) exp(x - shift)` per lane, as the
 * composition of operations computes it (so the gradient keeps its bits and its accuracy: `exp(x - logsumexp(x))` would
 * carry the rounding error of the logarithm, |logsumexp| times the unit roundoff), in one fused pass where the backend has
 * the kernel. On a lane holding +Infinity, the limit of the softmax.
 */
const logsumexpGradPrimitive: Primitive<LaneParams> = definePrimitive<LaneParams>({
  name: 'logsumexpGrad',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: (xs, p) => {
    const x = arg(xs, 0)
    const g = arg(xs, 1)
    return [x.backend.logsumexpGrad?.(x, g, p.axes) ?? (logsumexpGradComposed(x, g, p.axes) as Tensor)]
  },
  // The tangent the composition (g / s) e had, operation for operation (so Hessians taken forward over reverse keep their
  // bits); on a lane holding +Infinity the limit, linear in g.
  jvp: (xs, ts, p) => {
    const x = arg(xs, 0)
    const g = arg(xs, 1)
    const tx = arg(ts, 0)
    const tg = arg(ts, 1)
    const lanes = infiniteLanes(x, p.axes)
    const { e, s } = shiftedExp(x, p.axes, lanes)
    const q = div(g, s)
    const te = tx === null ? null : mul(tx, e)
    const ts2 = te === null ? null : sum(te, p.axes, true)
    const tq =
      ts2 === null ? (tg === null ? null : div(tg, s)) : div(tg === null ? neg(mul(ts2, q)) : sub(tg, mul(ts2, q)), s)
    const fromQ = tq === null ? null : mul(tq, e)
    const fromE = te === null ? null : mul(q, te)
    const usual = fromQ === null ? (fromE as Value) : fromE === null ? fromQ : add(fromQ, fromE)
    if (lanes === null) return [usual]
    const limit =
      tg === null ? 0 : where(lanes.infinite, div(tg, where(lanes.lane, lanes.count, 1)), where(isnan(x), tg, 0))
    return [where(lanes.lane, limit, usual)]
  },
  // d(g w)/dx = g w (delta - w), so the cotangent of x is u - w sum(u) with u = c g w; that of g is sum(c w). Constant on a
  // lane holding +Infinity.
  vjp: (gs, xs, p, outs, needs) => {
    const c = arg(gs, 0)
    if (c === null) return [null, null]
    const x = arg(xs, 0)
    const w = logsumexpWeights(x, p.axes)
    const cg = needs?.[1] === false ? null : sum(mul(c, w), p.axes, true)
    if (needs?.[0] === false) return [null, cg]
    const u = mul(c, arg(outs, 0))
    const cx = sub(u, mul(w, sum(u, p.axes, true)))
    const lanes = infiniteLanes(x, p.axes)
    return [lanes === null ? cx : where(lanes.lane, 0, cx), cg]
  },
  batch: (xs, ds, p, n) => ({
    outputs: [bind1(logsumexpGradPrimitive, batchAtFront(xs, ds, n), { axes: p.axes.map((a) => a + 1) })],
    dims: [0],
  }),
  describe: (p) => `axes=[${p.axes.join(',')}]`,
})

/**
 * `logsumexp` with the reduced axes kept, as one primitive: the shifted form, fused where the backend has the kernel, and
 * the gradient in one pass ({@link logsumexpGradPrimitive}), each lane deciding for itself whether it holds +Infinity
 * (also inside `vmap`, where the values cannot be read).
 */
const logsumexpPrimitive: Primitive<LaneParams> = definePrimitive<LaneParams>({
  name: 'logsumexp',
  abstractEval: (xs, p) => [{ shape: keptShape(arg(xs, 0).shape, p.axes), dtype: arg(xs, 0).dtype }],
  impl: (xs, p) => {
    const x = arg(xs, 0)
    return [x.backend.logsumexp?.(x, p.axes, true) ?? (shiftedLogsumexp(x, p.axes) as Tensor)]
  },
  // The tangent the composition had: sum(t e) / s, and on a lane holding +Infinity the limit, the mean of t over its
  // infinite entries (a NaN entry passes its t).
  jvp: (xs, ts, p) => {
    const t = arg(ts, 0)
    if (t === null) return [null]
    const x = arg(xs, 0)
    const lanes = infiniteLanes(x, p.axes)
    const { e, s } = shiftedExp(x, p.axes, lanes)
    const usual = div(sum(mul(t, e), p.axes, true), s)
    if (lanes === null) return [usual]
    const limit = sum(
      where(lanes.infinite, div(t, where(lanes.lane, lanes.count, 1)), where(isnan(x), t, 0)),
      p.axes,
      true,
    )
    return [where(lanes.lane, limit, usual)]
  },
  vjp: (gs, xs, p) => {
    const g = arg(gs, 0)
    return [g === null ? null : bind1(logsumexpGradPrimitive, [arg(xs, 0), g], p)]
  },
  batch: (xs, ds, p) => {
    const d = arg(ds, 0) ?? 0
    const axes = p.axes.map((a) => batchedAxis(a, d))
    return { outputs: [bind1(logsumexpPrimitive, [arg(xs, 0)], { axes })], dims: [d] }
  },
  describe: (p) => `axes=[${p.axes.join(',')}]`,
})

/**
 * `log(sum(exp(x)))` over axes, computed stably by shifting by the maximum, as one primitive: one fused pass forward
 * where the backend has the kernel, and the gradient, the softmax `exp(x - out)`, in one pass. A lane with `+Infinity`
 * has the value `+Infinity` and the limit of the softmax as gradient (the weight shared equally by the infinite entries);
 * a lane of only `-Infinity` has a NaN gradient. Each lane decides for itself, inside `vmap` too.
 *
 * @param x - Input.
 * @param axis - An axis or axes (default: all).
 * @param keepDims - Keep reduced axes with length 1.
 * @returns The log-sum-exp.
 * @concept log-sum-exp
 * @index function Log of the sum of exponentials, computed stably.
 * @example
 * ```ts
 * import { logsumexp, tensor, toArray } from 'omai-engine/tensor'
 * toArray(logsumexp(tensor([1000, 1000]))) // => 1000.693147
 * ```
 */
export function logsumexp(x: TensorLike, axis?: number | readonly number[], keepDims = false): Value {
  const v = floatify(x)
  const axes = normaliseAxes(axis, v.shape.length)
  const out = bind1(logsumexpPrimitive, [v], { axes })
  return keepDims
    ? out
    : reshape(
        out,
        v.shape.filter((_, a) => !axes.includes(a)),
      )
}

/** `softmax` as the composition of operations: the value of {@link softmaxPrimitive} where the backend has no fused kernel. */
function softmaxComposed(v: Value, axis: number): Value {
  const m = max(v, axis, true)
  // Rows with no finite maximum (all -Infinity, or an Infinity) are not shifted, as in `logsumexp`.
  const e = exp(sub(v, where(isfinite(m), m, 0)))
  return div(e, sum(e, axis, true))
}

/**
 * `softmax` along one axis as one primitive: fused forward where the backend has the kernel, and the rule
 * `y (t - sum(t y))` for tangents and cotangents alike (the Jacobian is symmetric).
 */
const softmaxPrimitive: Primitive<{ readonly axis: number }> = definePrimitive<{ readonly axis: number }>({
  name: 'softmax',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: (xs, p) => {
    const x = arg(xs, 0)
    return [x.backend.softmax?.(x, p.axis) ?? (softmaxComposed(x, p.axis) as Tensor)]
  },
  jvp: (_xs, ts, p, outs) => {
    const t = arg(ts, 0)
    const y = arg(outs, 0)
    return [t === null ? null : mul(y, sub(t, sum(mul(t, y), p.axis, true)))]
  },
  vjp: (gs, _xs, p, outs) => {
    const g = arg(gs, 0)
    const y = arg(outs, 0)
    return [g === null ? null : mul(y, sub(g, sum(mul(g, y), p.axis, true)))]
  },
  batch: (xs, ds, p) => {
    const d = arg(ds, 0) ?? 0
    return { outputs: [bind1(softmaxPrimitive, [arg(xs, 0)], { axis: batchedAxis(p.axis, d) })], dims: [d] }
  },
  describe: (p) => `axis=${p.axis}`,
})

/**
 * Softmax along an axis: `exp(x - max) / sum(exp(x - max))`, as scipy computes it. Dividing by the sum keeps the
 * probabilities exact where `exp(x - logsumexp(x))` would carry the rounding error of the shifted logarithm (a pair of
 * logits at 1e4 in float32 gives 0.5 and 0.5 here, 0.4999 and 0.4999 through the logarithm). One primitive: fused forward
 * where the backend has the kernel, and the derivative `y (g - sum(g y))`.
 *
 * @param x - Logits.
 * @param axis - The axis (default -1).
 * @returns Probabilities that sum to one along `axis`.
 * @concept softmax
 * @index function Softmax along an axis.
 * @example
 * ```ts
 * import { softmax, tensor, toArray } from 'omai-engine/tensor'
 * toArray(softmax(tensor([0, Math.log(3)]))) // => [0.25, 0.75]
 * toArray(softmax(tensor([1e5, 1e5]))) // => [0.5, 0.5]
 * ```
 */
export function softmax(x: TensorLike, axis = -1): Value {
  const v = floatify(x)
  const axes = normaliseAxes(axis, v.shape.length)
  // A zero-length axis has no maximum and no elements: the result is the empty tensor, as before.
  if (axes.some((a) => v.shape[a] === 0)) return exp(sub(v, logsumexp(v, axis, true)))
  return bind1(softmaxPrimitive, [v], { axis: axes[0] as number })
}

/**
 * Log-softmax along an axis (`x - logsumexp(x)`), the stable input to cross-entropy.
 *
 * @param x - Logits.
 * @param axis - The axis (default -1).
 * @returns Log-probabilities.
 * @example
 * ```ts
 * import { logSoftmax, tensor, toArray } from 'omai-engine/tensor'
 * toArray(logSoftmax(tensor([0, 0]))) // => [-0.693147, -0.693147]
 * ```
 */
export function logSoftmax(x: TensorLike, axis = -1): Value {
  const v = floatify(x)
  return sub(v, logsumexp(v, axis, true))
}

/**
 * Vector norm over axes (all by default): `ord` 2 (Euclidean, the default), 1, `Infinity`, `-Infinity` or any p > 0.
 * The gradient of the 2-norm at the zero vector is 0. Entries whose squares (p-th powers) leave the range of the dtype are
 * scaled by a power of two per reduced group, so the value and the gradient are right at 1e-200 and 1e200. Matrix norms other than Frobenius are in `numerics/linalg`.
 *
 * @param x - Input.
 * @param ord - The order (default 2).
 * @param axis - An axis or axes.
 * @param keepDims - Keep reduced axes with length 1.
 * @returns The norm.
 * @example
 * ```ts
 * import { norm, tensor, toArray } from 'omai-engine/tensor'
 * toArray(norm(tensor([3, 4]))) // => 5
 * toArray(norm(tensor([3, -4]), 1)) // => 7
 * // Squares beyond the double range are avoided by an exact power-of-two scaling (the gradient stays x / |x|).
 * toArray(norm(tensor([1e200, 1e200]))) // => 1.4142135623730951e200
 * ```
 */
export function norm(x: TensorLike, ord = 2, axis?: number | readonly number[], keepDims = false): Value {
  const v = floatify(x)
  if (ord === 1) return sum(abs(v), axis, keepDims)
  if (ord === Infinity) return max(abs(v), axis, keepDims)
  if (ord === -Infinity) return min(abs(v), axis, keepDims)
  if (ord !== 2 && !(ord > 0)) throw new OmaiError('value', `norm: order must be positive, got ${ord}`)
  const axes = normaliseAxes(axis, v.shape.length)
  const s = rescaleFor(v, axes, ord)
  if (s === undefined) {
    return ord === 2
      ? sqrtZeroGradient(sum(square(v), axis, keepDims))
      : powZeroGradient(sum(pow(abs(v), ord), axis, keepDims), 1 / ord)
  }
  const scale = reducedLike(s, v.shape, axes, keepDims)
  const scaled = div(v, s)
  return mul(
    ord === 2
      ? sqrtZeroGradient(sum(square(scaled), axes, keepDims))
      : powZeroGradient(sum(pow(abs(scaled), ord), axes, keepDims), 1 / ord),
    scale,
  )
}
