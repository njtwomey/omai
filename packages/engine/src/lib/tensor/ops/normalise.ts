/**
 * Normalisation as primitives: batch, layer, RMS, group and instance normalisation are one primitive each in place of the eight
 * to ten operations of their chains. The forward value is one pass for the statistics of each lane and one for the normalise
 * and affine step, equal to the chain bit for bit; the derivative rules are the standard closed forms, written with operations
 * so that they differentiate again (the Hessian of a network with a normalisation layer), and a first derivative taken with
 * nothing else traced runs as one fused kernel. Lanes of any layout are described by a {@link NormSpec}; the layers of
 * `omai-engine/nn` are the public face of these.
 */

import { OmaiError } from '../../base/index.ts'
import type { NormLayout, NormSpec } from '../backend.ts'
import { moveBatchAxis } from '../batching.ts'
import { arg, type BatchDim, bind, bind1, definePrimitive, type MaybeZero, type Primitive } from '../primitive.ts'
import { type Shape, shapesEqual, sizeOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { isTraced, type Value } from '../traced.ts'
import { add, div, mul, neg, square, sub } from './arithmetic.ts'
import { sqrt } from './math.ts'
import { sum } from './reduce.ts'
import { broadcastTo, reshape, sumToShape } from './shape.ts'

/** What a primitive of this file is applied with: the lanes, and which of its inputs after `x` are present. */
interface NormParams {
  readonly spec: NormSpec
  readonly hasWeight: boolean
  readonly hasBias: boolean
  /** Also return the mean and the variance of each lane (centring only): they carry no derivative. */
  readonly stats: boolean
}

/** A layout as a four-axis view of the input: its shape, the axes of a lane, the shape of the parameters and the lane size. */
interface View {
  readonly shape: Shape
  readonly axes: readonly number[]
  readonly affine: Shape
  readonly count: number
  readonly stats: Shape
}

function viewOf(layout: NormLayout): View {
  if (layout.kind === 'rows') {
    const { rows, n, rps, chunk } = layout
    const blocks = n / chunk
    return {
      shape: [rows / rps, rps, blocks, chunk],
      axes: [2, 3],
      affine: [1, rps, blocks, 1],
      count: n,
      stats: [rows],
    }
  }
  const { groups, outer, channels, inner } = layout
  return {
    shape: [groups, outer, channels, inner],
    axes: [1, 3],
    affine: [1, 1, channels, 1],
    count: outer * inner,
    stats: [groups, channels],
  }
}

const sizeOfLayout = (layout: NormLayout): number =>
  layout.kind === 'rows' ? layout.rows * layout.n : layout.groups * layout.outer * layout.channels * layout.inner

const affineLengthOf = (layout: NormLayout): number =>
  layout.kind === 'rows' ? (layout.rps * layout.n) / layout.chunk : layout.channels

/** A layout that `n` examples of the lanes' layout make: the lanes of each example stay its own. */
function stacked(layout: NormLayout, n: number): NormLayout {
  return layout.kind === 'rows' ? { ...layout, rows: layout.rows * n } : { ...layout, groups: layout.groups * n }
}

/** The mean and variance of each lane, its root `sd` with eps and the normalised value, from operations. */
function composedLanes(
  x4: Value,
  spec: NormSpec,
  view: View,
): { readonly mean: Value | null; readonly variance: Value; readonly sd: Value; readonly hat: Value } {
  const mean = spec.center ? div(sum(x4, view.axes, true), view.count) : null
  const centred = mean === null ? x4 : sub(x4, mean)
  const variance = div(sum(square(centred), view.axes, true), view.count)
  const sd = sqrt(add(variance, spec.eps))
  return { mean, variance, sd, hat: div(centred, sd) }
}

/** The value of the primitive from operations: the chain the fused kernel replaces (other dtypes, backends without the kernel). */
function composedForward(xs: readonly Value[], p: NormParams): readonly Value[] {
  const x = arg(xs, 0)
  const view = viewOf(p.spec.layout)
  const { mean, variance, hat } = composedLanes(reshape(x, view.shape), p.spec, view)
  let y = hat
  let next = 1
  if (p.hasWeight) y = mul(y, reshape(arg(xs, next++), view.affine))
  if (p.hasBias) y = add(y, reshape(arg(xs, next), view.affine))
  const out = [reshape(y, x.shape)]
  if (p.stats && mean !== null) out.push(reshape(mean, view.stats), reshape(variance, view.stats))
  return out
}

/** The gradients of `[x, weight, bias]` (those `wants`) from operations, for a cotangent `g` of the output. */
function composedGradient(
  xs: readonly Value[],
  g: Value,
  p: NormParams,
  wants: readonly [boolean, boolean, boolean],
): MaybeZero[] {
  const x = arg(xs, 0)
  const view = viewOf(p.spec.layout)
  const { sd, hat } = composedLanes(reshape(x, view.shape), p.spec, view)
  const g4 = reshape(g, view.shape)
  const weight = p.hasWeight ? arg(xs, 1) : null
  const result: MaybeZero[] = xs.map(() => null)
  if (wants[0]) {
    const gh = weight === null ? g4 : mul(g4, reshape(weight, view.affine))
    const shared = div(sum(mul(gh, hat), view.axes, true), view.count)
    const centred = p.spec.center ? sub(gh, div(sum(gh, view.axes, true), view.count)) : gh
    result[0] = reshape(div(sub(centred, mul(hat, shared)), sd), x.shape)
  }
  if (p.hasWeight && wants[1]) {
    result[1] = reshape(sumToShape(mul(g4, hat), view.affine), arg(xs, 1).shape)
  }
  if (p.hasBias && wants[2]) {
    const at = p.hasWeight ? 2 : 1
    result[at] = reshape(sumToShape(g4, view.affine), arg(xs, at).shape)
  }
  return result
}

const normalisePrimitive: Primitive<NormParams> = definePrimitive<NormParams>({
  name: 'normalise',
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    const stats = { shape: viewOf(p.spec.layout).stats, dtype: x.dtype }
    return p.stats ? [x, stats, stats] : [x]
  },
  impl: (xs, p) => {
    const x = arg(xs, 0)
    const at = (i: number): Tensor | undefined => (i < xs.length ? arg(xs, i) : undefined)
    const weight = p.hasWeight ? at(1) : undefined
    const bias = p.hasBias ? at(p.hasWeight ? 2 : 1) : undefined
    const fused = x.backend.normalise?.(p.spec, x, weight, bias, p.stats)
    return fused ?? (composedForward(xs, p) as readonly Tensor[])
  },
  // The tangent of the normalised value is (t - mean(t) - hat mean(t hat)) / sd (the Jacobian is symmetric, so the same form
  // serves the cotangent), times the weight; the weight's tangent scales the normalised value and the bias's is added.
  jvp: (xs, ts, p) => {
    const x = arg(xs, 0)
    const view = viewOf(p.spec.layout)
    const { sd, hat } = composedLanes(reshape(x, view.shape), p.spec, view)
    const weight = p.hasWeight ? reshape(arg(xs, 1), view.affine) : null
    let y: Value | null = null
    const tx = arg(ts, 0)
    if (tx !== null) {
      const t4 = reshape(tx, view.shape)
      const centred = p.spec.center ? sub(t4, div(sum(t4, view.axes, true), view.count)) : t4
      const shared = div(sum(mul(t4, hat), view.axes, true), view.count)
      const dhat = div(sub(centred, mul(hat, shared)), sd)
      y = weight === null ? dhat : mul(dhat, weight)
    }
    const tw = p.hasWeight ? arg(ts, 1) : null
    if (tw !== null) {
      const term = mul(hat, reshape(tw, view.affine))
      y = y === null ? term : add(y, term)
    }
    const tb = p.hasBias ? arg(ts, p.hasWeight ? 2 : 1) : null
    if (tb !== null) {
      const term = reshape(tb, view.affine)
      y = y === null ? broadcastTo(term, view.shape) : add(y, term)
    }
    const out: MaybeZero[] = [y === null ? null : reshape(y, x.shape)]
    if (p.stats) out.push(null, null)
    return out
  },
  // With nothing else traced the gradient is one fused kernel; under another transformation (a second derivative, `vmap`)
  // it is the same closed form from operations, which that transformation can differentiate or batch.
  vjp: (gs, xs, p, _outs, needs) => {
    const g = arg(gs, 0)
    if (g === null) return xs.map(() => null)
    const wants: [boolean, boolean, boolean] = [
      needs?.[0] !== false,
      p.hasWeight && needs?.[1] !== false,
      p.hasBias && needs?.[p.hasWeight ? 2 : 1] !== false,
    ]
    const x = arg(xs, 0)
    if (!isTraced(g) && !xs.some(isTraced)) {
      const weight = p.hasWeight ? (arg(xs, 1) as Tensor) : undefined
      const fused = (x as Tensor).backend.normaliseGrad?.(p.spec, x as Tensor, g as Tensor, weight, {
        x: wants[0],
        weight: wants[1],
        bias: wants[2],
      })
      if (fused !== undefined) {
        const out: MaybeZero[] = xs.map(() => null)
        out[0] = fused[0] ?? null
        if (p.hasWeight && fused[1] !== undefined) out[1] = reshape(fused[1], arg(xs, 1).shape)
        const at = p.hasWeight ? 2 : 1
        if (p.hasBias && fused[2] !== undefined) out[at] = reshape(fused[2], arg(xs, at).shape)
        return out
      }
    }
    return composedGradient(xs, g, p, wants)
  },
  // The examples of a batch are lanes of their own: the batch joins the rows (or the groups) of the layout. Parameters that are
  // batched too go through operations after the normalisation, as the chain applied them.
  batch: (xs, ds, p, n) => {
    const layout = stacked(p.spec.layout, n)
    const stack = (v: Value, d: BatchDim): Value => moveBatchAxis(v, d, 0, n)
    const x = stack(arg(xs, 0), arg(ds, 0))
    const view = viewOf(p.spec.layout)
    const withStats = (outs: readonly Value[]): Value[] => [
      outs[0] as Value,
      ...(p.stats
        ? [reshape(outs[1] as Value, [n, ...view.stats]), reshape(outs[2] as Value, [n, ...view.stats])]
        : []),
    ]
    const parameters = xs.slice(1)
    if (ds.slice(1).every((d) => d === null)) {
      const outs = bind(normalisePrimitive, [x, ...parameters], { ...p, spec: { ...p.spec, layout } })
      return { outputs: withStats(outs), dims: outs.map(() => 0) }
    }
    const outs = bind(normalisePrimitive, [x], {
      ...p,
      spec: { ...p.spec, layout },
      hasWeight: false,
      hasBias: false,
    })
    let y = reshape(outs[0] as Value, [n, ...view.shape])
    let next = 1
    const lift = (v: Value, d: BatchDim): Value => reshape(stack(v, d), [n, ...view.affine])
    if (p.hasWeight) {
      y = mul(y, lift(arg(xs, next), arg(ds, next)))
      next++
    }
    if (p.hasBias) y = add(y, lift(arg(xs, next), arg(ds, next)))
    const shaped = reshape(y, x.shape)
    return { outputs: withStats([shaped, ...outs.slice(1)]), dims: [0, ...(p.stats ? [0, 0] : [])] }
  },
  describe: (p) =>
    `${p.spec.layout.kind}, ${p.spec.center ? 'centred' : 'rms'}, eps=${p.spec.eps}${p.hasWeight ? ', weight' : ''}${
      p.hasBias ? ', bias' : ''
    }`,
})

/** Options of {@link normaliseLanes}. @internal */
export interface NormaliseOptions {
  /** A scale with one entry per parameter of the layout (a flat vector or any shape of that size). */
  readonly weight?: Value
  /** A shift of the same size. */
  readonly bias?: Value
  /** Also return the mean and the variance of each lane, with no derivative (centring normalisations only). */
  readonly stats?: boolean
}

/**
 * Normalise the lanes of `x` as one primitive: `(x - mean) / sqrt(variance + eps)` per lane (`x / sqrt(mean of squares +
 * eps)` without centring), times `weight` and plus `bias`. It is the fused form of the chain of `mean`, `variance`, `sub`,
 * `sqrt`, `div`, `mul` and `add` and equals it bit for bit on float64; its derivatives are the standard closed forms (one fused
 * kernel for a first derivative with nothing else traced), and it batches under `vmap` with each example's lanes of its own.
 *
 * @param x - The input, with as many elements as the layout covers.
 * @param spec - The lanes' layout, whether to centre and eps.
 * @param options - Weight, bias and whether to return the lanes' statistics.
 * @returns `[y]`, or `[y, mean, variance]` with `stats`.
 * @throws OmaiError with code `shape` when the layout does not match the shapes, or `value` for statistics without centring.
 * @internal
 * @example
 * ```ts
 * import { normaliseLanes, tensor, toArray } from 'omai-engine/tensor'
 * const layout = { kind: 'rows', rows: 1, n: 2, rps: 1, chunk: 1 } as const
 * const [y] = normaliseLanes(tensor([[1, 3]]), { layout, center: true, eps: 0 })
 * toArray(y as never) // => [[-1, 1]]
 * ```
 */
export function normaliseLanes(x: Value, spec: NormSpec, options: NormaliseOptions = {}): readonly Value[] {
  const { layout } = spec
  const bad =
    layout.kind === 'rows'
      ? layout.chunk < 1 || layout.rps < 1 || layout.n % layout.chunk !== 0 || layout.rows % layout.rps !== 0
      : false
  if (bad)
    throw new OmaiError('shape', 'normalise: the rows must divide into samples and the lanes into parameter chunks')
  if (sizeOf(x.shape) !== sizeOfLayout(layout)) {
    throw new OmaiError(
      'shape',
      `normalise: the layout covers ${sizeOfLayout(layout)} elements, the input has [${x.shape.join(', ')}]`,
    )
  }
  const stats = options.stats ?? false
  if (stats && !spec.center) throw new OmaiError('value', 'normalise: statistics need a centring normalisation')
  const length = affineLengthOf(layout)
  for (const t of [options.weight, options.bias]) {
    if (t === undefined) continue
    if (sizeOf(t.shape) !== length) {
      throw new OmaiError('shape', `normalise: the parameters have ${length} entries, got [${t.shape.join(', ')}]`)
    }
    if (t.dtype !== x.dtype) throw new OmaiError('dtype', 'normalise: the parameters must share the input dtype')
  }
  const inputs = [
    x,
    ...(options.weight === undefined ? [] : [options.weight]),
    ...(options.bias === undefined ? [] : [options.bias]),
  ]
  return bind(normalisePrimitive, inputs, {
    spec,
    hasWeight: options.weight !== undefined,
    hasBias: options.bias !== undefined,
    stats,
  })
}

/** What {@link normaliseFixedPrimitive} is applied with. */
interface FixedParams {
  readonly spec: NormSpec
  readonly hasWeight: boolean
  readonly hasBias: boolean
}

/** The statistics of each channel as they broadcast against the four-axis view, the root of the variance with eps and the normalised value. */
function fixedLanes(
  xs: readonly Value[],
  p: FixedParams,
): { readonly view: View; readonly mean: Value; readonly variance: Value; readonly sd: Value; readonly hat: Value } {
  const view = viewOf(p.spec.layout)
  const mean = reshape(arg(xs, 1), view.affine)
  const variance = reshape(arg(xs, 2), view.affine)
  const sd = sqrt(add(variance, p.spec.eps))
  return { view, mean, variance, sd, hat: div(sub(reshape(arg(xs, 0), view.shape), mean), sd) }
}

/** The value of the primitive from operations: the chain the fused kernel replaces. */
function fixedForward(xs: readonly Value[], p: FixedParams): Value {
  const { view, hat } = fixedLanes(xs, p)
  let y = hat
  if (p.hasWeight) y = mul(y, reshape(arg(xs, 3), view.affine))
  if (p.hasBias) y = add(y, reshape(arg(xs, p.hasWeight ? 4 : 3), view.affine))
  return reshape(y, arg(xs, 0).shape)
}

const normaliseFixedPrimitive: Primitive<FixedParams> = definePrimitive<FixedParams>({
  name: 'normaliseFixed',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: (xs, p) => {
    const x = arg(xs, 0)
    const at = (i: number): Tensor | undefined => (i < xs.length ? arg(xs, i) : undefined)
    const weight = p.hasWeight ? at(3) : undefined
    const bias = p.hasBias ? at(p.hasWeight ? 4 : 3) : undefined
    const fused = x.backend.normaliseFixed?.(p.spec, x, arg(xs, 1), arg(xs, 2), weight, bias)
    return [fused ?? (fixedForward(xs, p) as Tensor)]
  },
  // y = hat w + b with hat = (x - mean) / sd and sd^2 = variance + eps: d hat = (t_x - t_mean) / sd - hat t_variance / (2 sd^2).
  jvp: (xs, ts, p) => {
    const { view, sd, hat } = fixedLanes(xs, p)
    const wide = (i: number): Value | null => {
      const t = arg(ts, i)
      return t === null ? null : reshape(t, i === 0 ? view.shape : view.affine)
    }
    const tx = wide(0)
    const tm = wide(1)
    const tv = wide(2)
    const terms: Value[] = []
    if (tx !== null) terms.push(div(tx, sd))
    if (tm !== null) terms.push(neg(div(tm, sd)))
    if (tv !== null) terms.push(neg(mul(div(mul(hat, tv), mul(sd, sd)), 0.5)))
    const dhat = terms.reduce<Value | null>((total, term) => (total === null ? term : add(total, term)), null)
    let y: Value | null = dhat === null ? null : p.hasWeight ? mul(dhat, reshape(arg(xs, 3), view.affine)) : dhat
    const tw = p.hasWeight ? wide(3) : null
    if (tw !== null) y = y === null ? mul(hat, tw) : add(y, mul(hat, tw))
    const tb = p.hasBias ? wide(p.hasWeight ? 4 : 3) : null
    if (tb !== null) y = y === null ? broadcastTo(tb, view.shape) : add(y, tb)
    // A tangent of the statistics alone has the shape of the parameters: broadcast it to the input's.
    return [
      y === null ? null : reshape(shapesEqual(y.shape, view.shape) ? y : broadcastTo(y, view.shape), arg(xs, 0).shape),
    ]
  },
  vjp: (gs, xs, p, _outs, needs) => {
    const g = arg(gs, 0)
    if (g === null) return xs.map(() => null)
    const { view, sd, hat } = fixedLanes(xs, p)
    const wanted = (i: number): boolean => needs?.[i] !== false
    const g4 = reshape(g, view.shape)
    const gh = p.hasWeight ? mul(g4, reshape(arg(xs, 3), view.affine)) : g4
    const total = (v: Value): Value => sumToShape(v, view.affine)
    const result: MaybeZero[] = xs.map(() => null)
    const toInput = (v: Value, i: number): Value => reshape(v, arg(xs, i).shape)
    if (wanted(0)) result[0] = toInput(div(gh, sd), 0)
    if (wanted(1)) result[1] = toInput(neg(total(div(gh, sd))), 1)
    if (wanted(2)) result[2] = toInput(neg(mul(div(total(mul(gh, hat)), mul(sd, sd)), 0.5)), 2)
    if (p.hasWeight && wanted(3)) result[3] = toInput(total(mul(g4, hat)), 3)
    const at = p.hasWeight ? 4 : 3
    if (p.hasBias && wanted(at)) result[at] = toInput(total(g4), at)
    return result
  },
  // The examples share the statistics and the parameters: the batch joins the groups of the layout. Statistics or parameters that
  // are batched too go through the chain of operations.
  batch: (xs, ds, p, n) => {
    const stack = (v: Value, d: BatchDim): Value => moveBatchAxis(v, d, 0, n)
    const x = stack(arg(xs, 0), arg(ds, 0))
    if (ds.slice(1).every((d) => d === null)) {
      const layout = stacked(p.spec.layout, n)
      return {
        outputs: [bind1(normaliseFixedPrimitive, [x, ...xs.slice(1)], { ...p, spec: { ...p.spec, layout } })],
        dims: [0],
      }
    }
    const view = viewOf(p.spec.layout)
    const lift = (i: number): Value => reshape(stack(arg(xs, i), arg(ds, i)), [n, ...view.affine])
    const sd = sqrt(add(lift(2), p.spec.eps))
    let y = div(sub(reshape(x, [n, ...view.shape]), lift(1)), sd)
    if (p.hasWeight) y = mul(y, lift(3))
    if (p.hasBias) y = add(y, lift(p.hasWeight ? 4 : 3))
    return { outputs: [reshape(y, x.shape)], dims: [0] }
  },
  describe: (p) =>
    `channels, fixed statistics, eps=${p.spec.eps}${p.hasWeight ? ', weight' : ''}${p.hasBias ? ', bias' : ''}`,
})

/**
 * Normalise by given statistics, as one primitive: for each channel of a `channels` layout, `(x - mean) / sqrt(variance + eps)`
 * times `weight` and plus `bias` (batch normalisation in evaluation). It is the fused form of the chain of `sub`, `add`,
 * `sqrt`, `div`, `mul` and `add`, equal to it bit for bit on float64; every input is differentiable, in the closed form from
 * operations, and it batches under `vmap`.
 *
 * @param x - The input, with as many elements as the layout covers.
 * @param spec - A `channels` layout that centres, and eps.
 * @param mean - The mean of each channel.
 * @param variance - The variance of each channel.
 * @param options - Weight and bias, one entry for each channel.
 * @returns The normalised input.
 * @throws OmaiError with code `shape` when the layout, the statistics or the parameters do not match the shapes, `dtype` for
 *   another dtype than the input's, or `value` for a layout that is not `channels`.
 * @internal
 * @example
 * ```ts
 * import { normaliseFixedLanes, tensor, toArray } from 'omai-engine/tensor'
 * const layout = { kind: 'channels', groups: 1, outer: 2, channels: 1, inner: 1 } as const
 * toArray(normaliseFixedLanes(tensor([[1], [3]]), { layout, center: true, eps: 0 }, tensor([2]), tensor([1]))) // => [[-1], [1]]
 * ```
 */
export function normaliseFixedLanes(
  x: Value,
  spec: NormSpec,
  mean: Value,
  variance: Value,
  options: Pick<NormaliseOptions, 'weight' | 'bias'> = {},
): Value {
  const { layout } = spec
  if (layout.kind !== 'channels' || !spec.center) {
    throw new OmaiError('value', 'normaliseFixed: the statistics are those of the channels of a centring normalisation')
  }
  if (sizeOf(x.shape) !== sizeOfLayout(layout)) {
    throw new OmaiError(
      'shape',
      `normaliseFixed: the layout covers ${sizeOfLayout(layout)} elements, the input has [${x.shape.join(', ')}]`,
    )
  }
  for (const t of [mean, variance, options.weight, options.bias]) {
    if (t === undefined) continue
    if (sizeOf(t.shape) !== layout.channels) {
      throw new OmaiError('shape', `normaliseFixed: expected ${layout.channels} entries, got [${t.shape.join(', ')}]`)
    }
    if (t.dtype !== x.dtype)
      throw new OmaiError('dtype', 'normaliseFixed: the statistics and parameters must share the input dtype')
  }
  const inputs = [
    x,
    mean,
    variance,
    ...(options.weight === undefined ? [] : [options.weight]),
    ...(options.bias === undefined ? [] : [options.bias]),
  ]
  return bind1(normaliseFixedPrimitive, inputs, {
    spec,
    hasWeight: options.weight !== undefined,
    hasBias: options.bias !== undefined,
  })
}
