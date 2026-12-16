/**
 * Shape manipulation, numpy style: reshaping and flattening, transposes and axis moves, inserting and removing length-1
 * axes, broadcasting and its adjoint `sumToShape`, joining (`concat`, `stack`) and splitting, flips, rolls, tiles and
 * repeats, constant padding, and `slidingWindowView` with step and dilation.
 *
 * @index function Reshape, transpose, stack, concatenate and broadcasting.
 */

import { OmaiError } from '../../base/index.ts'
import { batchAtFront, batchedAxis, moveBatchAxis } from '../batching.ts'
import { cpu } from '../cpu.ts'
import { allocate, type DType, resultType } from '../dtype.ts'
import { arg, bind, bind1, definePrimitive, type Primitive } from '../primitive.ts'
import { broadcastShapes, formatShape, normaliseAxis, type Shape, shapesEqual, sizeOf } from '../shape.ts'
import type { Tensor, TensorLike } from '../tensor.ts'
import type { Value } from '../traced.ts'
import { asDtype, coerce2, integerOrThrow, val } from './_coerce.ts'
import { fixedBroadcastTo, fixedConcat, fixedReshape, fixedSplit, fixedTranspose } from './_fixed.ts'
import { slice, take } from './indexing.ts'
import { sum } from './reduce.ts'

const reshapePrimitive: Primitive<{ readonly shape: Shape }> = definePrimitive<{ readonly shape: Shape }>({
  name: 'reshape',
  linear: true,
  fixed: fixedReshape,
  abstractEval: (xs, p) => [{ shape: p.shape, dtype: arg(xs, 0).dtype }],
  impl: (xs, p) => [arg(xs, 0).backend.wrap(arg(xs, 0).dtype, p.shape, arg(xs, 0).data)],
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : reshape(t, p.shape)]
  },
  vjp: (gs, xs) => {
    const g = arg(gs, 0)
    return [g === null ? null : reshape(g, arg(xs, 0).shape)]
  },
  batch: (xs, ds, p, n) => ({
    outputs: [reshape(moveBatchAxis(arg(xs, 0), arg(ds, 0), 0, n), [n, ...p.shape])],
    dims: [0],
  }),
  describe: (p) => formatShape(p.shape),
})

const transposePrimitive: Primitive<{ readonly perm: readonly number[] }> = definePrimitive<{
  readonly perm: readonly number[]
}>({
  name: 'transpose',
  linear: true,
  fixed: fixedTranspose,
  abstractEval: (xs, p) => [{ shape: p.perm.map((a) => arg(xs, 0).shape[a] ?? 1), dtype: arg(xs, 0).dtype }],
  impl: (xs, p) => [arg(xs, 0).backend.transpose(arg(xs, 0), p.perm)],
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : transpose(t, p.perm)]
  },
  vjp: (gs, _xs, p) => {
    const g = arg(gs, 0)
    const inverse = p.perm.map((_, i) => p.perm.indexOf(i))
    return [g === null ? null : transpose(g, inverse)]
  },
  batch: (xs, ds, p) => {
    const d = arg(ds, 0) ?? 0
    return { outputs: [transpose(arg(xs, 0), [d, ...p.perm.map((a) => batchedAxis(a, d))])], dims: [0] }
  },
  describe: (p) => `[${p.perm.join(', ')}]`,
})

const broadcastPrimitive: Primitive<{ readonly shape: Shape }> = definePrimitive<{ readonly shape: Shape }>({
  name: 'broadcastTo',
  linear: true,
  fixed: fixedBroadcastTo,
  abstractEval: (xs, p) => [{ shape: p.shape, dtype: arg(xs, 0).dtype }],
  impl: (xs, p) => [arg(xs, 0).backend.broadcastTo(arg(xs, 0), p.shape)],
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : broadcastTo(t, p.shape)]
  },
  vjp: (gs, xs) => {
    const g = arg(gs, 0)
    return [g === null ? null : sumToShape(g, arg(xs, 0).shape)]
  },
  batch: (xs, ds, p, n) => {
    const x = moveBatchAxis(arg(xs, 0), arg(ds, 0), 0, n)
    const ones = new Array<number>(p.shape.length + 1 - x.shape.length).fill(1)
    return { outputs: [broadcastTo(reshape(x, [n, ...ones, ...x.shape.slice(1)]), [n, ...p.shape])], dims: [0] }
  },
  describe: (p) => formatShape(p.shape),
})

interface ConcatParams {
  readonly axis: number
}

const concatPrimitive: Primitive<ConcatParams> = definePrimitive<ConcatParams>({
  name: 'concat',
  linear: true,
  fixed: fixedConcat,
  abstractEval: (xs, p) => {
    const first = arg(xs, 0)
    const total = xs.reduce((acc, x) => acc + (x.shape[p.axis] ?? 0), 0)
    return [{ shape: first.shape.map((n, a) => (a === p.axis ? total : n)), dtype: first.dtype }]
  },
  impl: (xs, p) => [arg(xs, 0).backend.concat(xs, p.axis)],
  jvp: (xs, ts, p) => {
    if (ts.every((t) => t === null)) return [null]
    const parts = ts.map((t, i) => (t === null ? zerosOf(arg(xs, i)) : t))
    return [bind1(concatPrimitive, parts, p)]
  },
  // A part that nothing tracked depends on (`needs`) gets no slice of the cotangent. When every part needs one, the
  // cotangent is split once (the transpose of a concatenation), so its own gradient is one concatenation again.
  vjp: (gs, xs, p, _outs, needs) => {
    const g = arg(gs, 0)
    if (g === null) return xs.map(() => null)
    if (xs.length > 1 && (needs === undefined || needs.every((n) => n))) {
      return bind(splitPrimitive, [g], { axis: p.axis, sizes: xs.map((x) => x.shape[p.axis] ?? 0) })
    }
    let offset = 0
    return xs.map((x, i) => {
      const n = x.shape[p.axis] ?? 0
      const part = needs?.[i] === false ? null : sliceAxis(g, p.axis, offset, offset + n)
      offset += n
      return part
    })
  },
  batch: (xs, ds, p, n) => ({
    outputs: [bind1(concatPrimitive, batchAtFront(xs, ds, n), { axis: p.axis + 1 })],
    dims: [0],
  }),
  describe: (p) => `axis=${p.axis}`,
})

interface SplitParams {
  readonly axis: number
  /** The length of each piece along the axis, in order; they add up to the axis's length. */
  readonly sizes: readonly number[]
}

// The inverse of `concat`: one input cut into consecutive pieces along an axis, with one output per piece. Its vjp is one
// concatenation of the pieces' cotangents (zeros for a piece nothing depends on), so splitting a vector of length n
// into k pieces costs O(n) in reverse mode; k slices would scatter each piece's cotangent into zeros of length n.
const splitPrimitive: Primitive<SplitParams> = definePrimitive<SplitParams>({
  name: 'split',
  linear: true,
  fixed: fixedSplit,
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    return p.sizes.map((size) => ({ shape: x.shape.map((n, a) => (a === p.axis ? size : n)), dtype: x.dtype }))
  },
  impl: (xs, p) => {
    const x = arg(xs, 0)
    const steps = x.shape.map(() => 1)
    let offset = 0
    return p.sizes.map((size) => {
      const starts = x.shape.map((_, a) => (a === p.axis ? offset : 0))
      const stops = x.shape.map((n, a) => (a === p.axis ? offset + size : n))
      offset += size
      return x.backend.slice(x, starts, stops, steps)
    })
  },
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return t === null ? p.sizes.map(() => null) : bind(splitPrimitive, [t], p)
  },
  vjp: (gs, xs, p) => {
    if (gs.every((g) => g === null)) return [null]
    if (gs.length === 1) return [arg(gs, 0)]
    const x = arg(xs, 0)
    const parts = gs.map((g, i) => {
      if (g !== null) return g
      const shape = x.shape.map((n, a) => (a === p.axis ? (p.sizes[i] ?? 0) : n))
      return cpu.wrap(x.dtype, shape, allocate(x.dtype, sizeOf(shape)))
    })
    return [bind1(concatPrimitive, parts, { axis: p.axis })]
  },
  batch: (xs, ds, p) => {
    const d = arg(ds, 0) ?? 0
    return {
      outputs: bind(splitPrimitive, [arg(xs, 0)], { axis: batchedAxis(p.axis, d), sizes: p.sizes }),
      dims: p.sizes.map(() => d),
    }
  },
  describe: (p) => `axis=${p.axis}, sizes=[${p.sizes.join(', ')}]`,
})

interface PadParams {
  readonly widths: readonly (readonly [number, number])[]
  readonly value: number
}

const padPrimitive: Primitive<PadParams> = definePrimitive<PadParams>({
  name: 'pad',
  linear: true,
  abstractEval: (xs, p) => [
    {
      shape: arg(xs, 0).shape.map((n, a) => n + (p.widths[a]?.[0] ?? 0) + (p.widths[a]?.[1] ?? 0)),
      dtype: arg(xs, 0).dtype,
    },
  ],
  impl: (xs, p) => [arg(xs, 0).backend.pad(arg(xs, 0), p.widths, p.value)],
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(padPrimitive, [t], { widths: p.widths, value: 0 })]
  },
  vjp: (gs, xs, p) => {
    const g = arg(gs, 0)
    if (g === null) return [null]
    const x = arg(xs, 0)
    const starts = p.widths.map(([before]) => before)
    const stops = x.shape.map((n, a) => (p.widths[a]?.[0] ?? 0) + n)
    return [slice(g, starts, stops)]
  },
  batch: (xs, ds, p) => {
    const d = arg(ds, 0) ?? 0
    const widths = [...p.widths]
    widths.splice(d, 0, [0, 0])
    return { outputs: [bind1(padPrimitive, [arg(xs, 0)], { widths, value: p.value })], dims: [d] }
  },
})

function zerosOf(x: Value): Value {
  return broadcastTo(coerce2(0, x, 'any')[0], x.shape)
}

/**
 * Give a value a new shape with the same number of elements; one axis may be `-1` and is inferred. Reshaping never
 * copies (tensors are immutable, so sharing storage is safe).
 *
 * @param x - Input.
 * @param shape - The new shape.
 * @returns The reshaped value.
 * @throws OmaiError with code `shape` when sizes differ.
 * @index function Change the shape of a value.
 * @example
 * ```ts
 * import { reshape, arange } from 'omai-engine/tensor'
 * reshape(arange(0, 6), [2, -1]).shape // => [2, 3]
 * ```
 */
export function reshape(x: TensorLike, shape: Shape): Value {
  const v = val(x)
  const total = sizeOf(v.shape)
  const known = shape.filter((n) => n !== -1)
  if (shape.length - known.length > 1) throw new OmaiError('shape', 'reshape: at most one axis may be -1')
  const knownSize = sizeOf(known)
  const resolved = shape.map((n) => (n === -1 ? total / knownSize : n))
  if (sizeOf(resolved) !== total || resolved.some((n) => !Number.isInteger(n) || n < 0)) {
    throw new OmaiError('shape', `reshape: cannot view ${formatShape(v.shape)} as ${formatShape(shape)}`, {
      from: v.shape,
      to: shape,
    })
  }
  if (shapesEqual(resolved, v.shape)) return v
  return bind1(reshapePrimitive, [v], { shape: resolved })
}

/**
 * Flatten to one dimension.
 *
 * @param x - Input.
 * @returns A 1-D value.
 * @example
 * ```ts
 * import { flatten, tensor } from 'omai-engine/tensor'
 * flatten(tensor([[1, 2], [3, 4]])).shape // => [4]
 * ```
 */
export function flatten(x: TensorLike): Value {
  return reshape(x, [-1])
}

/**
 * Permute axes; by default reverse them (a matrix transpose for 2-D input).
 *
 * @param x - Input.
 * @param perm - The new order of axes (negative axes allowed).
 * @returns The transposed value.
 * @example
 * ```ts
 * import { transpose, tensor, toArray } from 'omai-engine/tensor'
 * toArray(transpose(tensor([[1, 2, 3]]))) // => [[1], [2], [3]]
 * ```
 */
export function transpose(x: TensorLike, perm?: readonly number[]): Value {
  const v = val(x)
  const rank = v.shape.length
  // numpy: ValueError "axes don't match array" (a short permutation that starts with the identity used to return x unchanged).
  if (perm !== undefined && perm.length !== rank) {
    throw new OmaiError('shape', `transpose: [${perm.join(', ')}] is not a permutation of ${rank} axes`)
  }
  const p = (perm ?? v.shape.map((_, i) => rank - 1 - i)).map((a) => normaliseAxis(a, rank))
  if (p.every((a, i) => a === i)) return v
  return bind1(transposePrimitive, [v], { perm: p })
}

/**
 * Exchange two axes.
 *
 * @param x - Input.
 * @param a - First axis.
 * @param b - Second axis.
 * @returns The value with the axes swapped.
 * @example
 * ```ts
 * import { swapaxes, zeros } from 'omai-engine/tensor'
 * swapaxes(zeros([2, 3, 4]), 0, 2).shape // => [4, 3, 2]
 * ```
 */
export function swapaxes(x: TensorLike, a: number, b: number): Value {
  const v = val(x)
  const rank = v.shape.length
  const perm = v.shape.map((_, i) => i)
  const i = normaliseAxis(a, rank)
  const j = normaliseAxis(b, rank)
  perm[i] = j
  perm[j] = i
  return transpose(v, perm)
}

/**
 * Move an axis to a new position, keeping the order of the others.
 *
 * @param x - Input.
 * @param source - The axis to move.
 * @param destination - Where it goes.
 * @returns The value with the axis moved.
 * @example
 * ```ts
 * import { moveaxis, zeros } from 'omai-engine/tensor'
 * moveaxis(zeros([2, 3, 4]), 0, -1).shape // => [3, 4, 2]
 * ```
 */
export function moveaxis(x: TensorLike, source: number, destination: number): Value {
  const v = val(x)
  const rank = v.shape.length
  const s = normaliseAxis(source, rank)
  const d = normaliseAxis(destination, rank)
  const rest = v.shape.map((_, i) => i).filter((i) => i !== s)
  rest.splice(d, 0, s)
  return transpose(v, rest)
}

/**
 * Insert a length-1 axis.
 *
 * @param x - Input.
 * @param axis - Position of the new axis (negative counts from the end of the result).
 * @returns The expanded value.
 * @example
 * ```ts
 * import { expandDims, zeros } from 'omai-engine/tensor'
 * expandDims(zeros([3]), 0).shape // => [1, 3]
 * ```
 */
export function expandDims(x: TensorLike, axis: number): Value {
  const v = val(x)
  const a = normaliseAxis(axis, v.shape.length + 1)
  const shape = [...v.shape]
  shape.splice(a, 0, 1)
  return reshape(v, shape)
}

/**
 * Remove length-1 axes (all of them, or the given ones).
 *
 * @param x - Input.
 * @param axis - Axes to remove; each must have length 1.
 * @returns The squeezed value.
 * @throws OmaiError with code `shape` when a named axis does not have length 1.
 * @example
 * ```ts
 * import { squeeze, zeros } from 'omai-engine/tensor'
 * squeeze(zeros([1, 3, 1])).shape // => [3]
 * ```
 */
export function squeeze(x: TensorLike, axis?: number | readonly number[]): Value {
  const v = val(x)
  const rank = v.shape.length
  const axes =
    axis === undefined
      ? v.shape.map((n, i) => (n === 1 ? i : -1)).filter((i) => i >= 0)
      : (typeof axis === 'number' ? [axis] : axis).map((a) => normaliseAxis(a, rank))
  if (new Set(axes).size !== axes.length) throw new OmaiError('shape', `squeeze: repeated axis in [${axes.join(', ')}]`)
  for (const a of axes) {
    if (v.shape[a] !== 1) throw new OmaiError('shape', `squeeze: axis ${a} has length ${v.shape[a]}, not 1`)
  }
  return reshape(
    v,
    v.shape.filter((_, i) => !axes.includes(i)),
  )
}

/**
 * Broadcast a value to a larger shape (numpy rules).
 *
 * @param x - Input.
 * @param shape - A shape `x` broadcasts to.
 * @returns The broadcast value.
 * @throws OmaiError with code `shape` when `x` does not broadcast to `shape`.
 * @example
 * ```ts
 * import { broadcastTo, tensor, toArray } from 'omai-engine/tensor'
 * toArray(broadcastTo(tensor([1, 2]), [2, 2])) // => [[1, 2], [1, 2]]
 * ```
 */
export function broadcastTo(x: TensorLike, shape: Shape): Value {
  const v = val(x)
  if (shapesEqual(v.shape, shape)) return v
  const target = broadcastShapes(v.shape, shape)
  if (!shapesEqual(target, shape)) {
    throw new OmaiError('shape', `cannot broadcast ${formatShape(v.shape)} to ${formatShape(shape)}`)
  }
  return bind1(broadcastPrimitive, [v], { shape: [...shape] })
}

/**
 * Sum a broadcast value back to a smaller shape: the adjoint of broadcasting, used by every broadcasting derivative.
 *
 * @param x - A value whose shape is a broadcast of `shape`.
 * @param shape - The target shape.
 * @returns A value with exactly `shape`.
 * @example
 * ```ts
 * import { sumToShape, ones, toArray } from 'omai-engine/tensor'
 * toArray(sumToShape(ones([3, 2]), [2])) // => [3, 3]
 * ```
 */
export function sumToShape(x: TensorLike, shape: Shape): Value {
  const v = val(x)
  if (shapesEqual(v.shape, shape)) return v
  // The input must be a broadcast of `shape` (the adjoint of broadcasting); anything else used to be reshaped silently.
  let broadcast: Shape | undefined
  try {
    broadcast = broadcastShapes(shape, v.shape)
  } catch {
    broadcast = undefined
  }
  if (broadcast === undefined || !shapesEqual(broadcast, v.shape)) {
    throw new OmaiError('shape', `sumToShape: ${formatShape(v.shape)} is not a broadcast of ${formatShape(shape)}`)
  }
  const lead = v.shape.length - shape.length
  const axes: number[] = []
  for (let axis = 0; axis < v.shape.length; axis++) {
    if (axis < lead || ((shape[axis - lead] ?? 1) === 1 && (v.shape[axis] ?? 1) !== 1)) axes.push(axis)
  }
  return reshape(axes.length === 0 ? v : sum(v, axes, true), shape)
}

/**
 * Join values along an existing axis.
 *
 * @param xs - Values with equal shapes except along `axis`.
 * @param axis - The axis (default 0).
 * @returns The concatenation.
 * @throws OmaiError with code `shape` when shapes disagree off the axis.
 * @index function Join values along an axis.
 * @example
 * ```ts
 * import { concat, tensor, toArray } from 'omai-engine/tensor'
 * toArray(concat([tensor([1, 2]), tensor([3])])) // => [1, 2, 3]
 * ```
 */
export function concat<D extends DType>(xs: readonly Tensor<D>[], axis?: number): Tensor<D>
export function concat(xs: readonly TensorLike[], axis?: number): Value
export function concat(xs: readonly TensorLike[], axis = 0): Value {
  const vs = xs.map(val)
  const first = vs[0]
  if (first === undefined) throw new OmaiError('value', 'concat: need at least one value')
  const a = normaliseAxis(axis, first.shape.length)
  const dtype = vs.reduce((d, v) => resultType(d, v.dtype), first.dtype)
  for (const v of vs) {
    if (v.shape.length !== first.shape.length || v.shape.some((n, i) => i !== a && n !== first.shape[i])) {
      throw new OmaiError(
        'shape',
        `concat: ${formatShape(v.shape)} does not match ${formatShape(first.shape)} off axis ${a}`,
      )
    }
  }
  const same = vs.map((v) => asDtype(v, dtype))
  return same.length === 1 ? (same[0] as Value) : bind1(concatPrimitive, same, { axis: a })
}

/**
 * Join values along a new axis.
 *
 * @param xs - Values of one shape.
 * @param axis - Position of the new axis (default 0).
 * @returns The stack.
 * @index function Stack values along a new axis.
 * @example
 * ```ts
 * import { stack, tensor } from 'omai-engine/tensor'
 * stack([tensor([1, 2]), tensor([3, 4])]).shape // => [2, 2]
 * ```
 */
export function stack(xs: readonly TensorLike[], axis = 0): Value {
  return concat(
    xs.map((x) => expandDims(x, axis)),
    axis,
  )
}

/**
 * Take a contiguous range along one axis.
 *
 * @param x - Input.
 * @param axis - The axis.
 * @param start - First index.
 * @param stop - Exclusive end.
 * @returns The slice.
 * @example
 * ```ts
 * import { sliceAxis, tensor, toArray } from 'omai-engine/tensor'
 * toArray(sliceAxis(tensor([[1, 2, 3]]), 1, 1, 3)) // => [[2, 3]]
 * ```
 */
export function sliceAxis(x: TensorLike, axis: number, start: number, stop: number): Value {
  const v = val(x)
  const a = normaliseAxis(axis, v.shape.length)
  return slice(
    v,
    v.shape.map((_, i) => (i === a ? start : 0)),
    v.shape.map((n, i) => (i === a ? stop : n)),
  )
}

/**
 * Split into pieces along an axis, by a number of equal sections or at given indices (numpy `split`). The pieces are
 * the outputs of one operation, so a gradient through them is one concatenation of theirs, whatever their number.
 *
 * @param x - Input.
 * @param sections - A number of equal sections, or the indices at which to split.
 * @param axis - The axis (default 0).
 * @returns The pieces.
 * @throws OmaiError with code `shape` when equal sections do not divide the axis.
 * @example
 * ```ts
 * import { split, tensor, toArray } from 'omai-engine/tensor'
 * split(tensor([1, 2, 3, 4]), 2).map(toArray) // => [[1, 2], [3, 4]]
 * split(tensor([1, 2, 3, 4]), [1]).map(toArray) // => [[1], [2, 3, 4]]
 * ```
 */
export function split(x: TensorLike, sections: number | readonly number[], axis = 0): Value[] {
  const v = val(x)
  const a = normaliseAxis(axis, v.shape.length)
  const n = v.shape[a] ?? 0
  let cuts: number[]
  if (typeof sections === 'number') {
    if (!Number.isInteger(sections) || sections < 1) {
      throw new OmaiError('value', `split: sections must be a positive integer, got ${sections}`)
    }
    if (n % sections !== 0) throw new OmaiError('shape', `split: ${sections} sections do not divide length ${n}`)
    cuts = Array.from({ length: sections - 1 }, (_, i) => ((i + 1) * n) / sections)
  } else cuts = [...sections]
  const bounds = [0, ...cuts, n]
  const sizes = consecutiveSizes(bounds, n)
  // Cuts out of order give overlapping pieces, as numpy's do: one slice each.
  if (sizes === null) return bounds.slice(0, -1).map((start, i) => sliceAxis(v, a, start, bounds[i + 1] ?? n))
  return [...bind(splitPrimitive, [v], { axis: a, sizes })]
}

// The lengths of the pieces between consecutive bounds, which count from the end when negative and are clamped to the
// axis (Python's slices), or `null` when a bound is not an integer or comes before the one ahead of it.
function consecutiveSizes(bounds: readonly number[], n: number): number[] | null {
  const sizes: number[] = []
  let at = 0
  for (const bound of bounds.slice(1)) {
    if (!Number.isInteger(bound)) return null
    const stop = Math.min(Math.max(bound < 0 ? bound + n : bound, 0), n)
    if (stop < at) return null
    sizes.push(stop - at)
    at = stop
  }
  return sizes
}

/**
 * Split into the slices along an axis, without that axis (numpy `unstack`, torch `unbind`): the inverse of
 * {@link stack}. One operation makes every slice, so a gradient through them is one concatenation of theirs.
 *
 * @param x - Input with at least one axis.
 * @param axis - The axis (default 0).
 * @returns One value per index along the axis.
 * @example
 * ```ts
 * import { unstack, tensor, toArray } from 'omai-engine/tensor'
 * unstack(tensor([[1, 2], [3, 4]])).map(toArray) // => [[1, 2], [3, 4]]
 * unstack(tensor([[1, 2], [3, 4]]), 1).map(toArray) // => [[1, 3], [2, 4]]
 * ```
 */
export function unstack(x: TensorLike, axis = 0): Value[] {
  const v = val(x)
  const a = normaliseAxis(axis, v.shape.length)
  const n = v.shape[a] ?? 0
  if (n === 0) return []
  const shape = v.shape.filter((_, i) => i !== a)
  const pieces = bind(splitPrimitive, [v], { axis: a, sizes: new Array<number>(n).fill(1) })
  return pieces.map((piece) => reshape(piece, shape))
}

/**
 * Split into `n` nearly equal chunks along an axis (the last may be shorter, like `torch.chunk`).
 *
 * @param x - Input.
 * @param n - Number of chunks.
 * @param axis - The axis (default 0).
 * @returns The chunks.
 * @example
 * ```ts
 * import { chunk, arange } from 'omai-engine/tensor'
 * chunk(arange(0, 5), 2).map((c) => c.shape[0]) // => [3, 2]
 * ```
 */
export function chunk(x: TensorLike, n: number, axis = 0): Value[] {
  if (!Number.isInteger(n) || n < 1) throw new OmaiError('value', `chunk: n must be a positive integer, got ${n}`)
  const v = val(x)
  const a = normaliseAxis(axis, v.shape.length)
  const len = v.shape[a] ?? 0
  const size = Math.ceil(len / n)
  const cuts: number[] = []
  for (let c = size; c < len; c += size) cuts.push(c)
  return split(v, cuts, a)
}

/**
 * Reverse the order of elements along axes (all by default).
 *
 * @param x - Input.
 * @param axis - An axis or axes.
 * @returns The flipped value.
 * @example
 * ```ts
 * import { flip, tensor, toArray } from 'omai-engine/tensor'
 * toArray(flip(tensor([1, 2, 3]))) // => [3, 2, 1]
 * ```
 */
export function flip(x: TensorLike, axis?: number | readonly number[]): Value {
  const v = val(x)
  const rank = v.shape.length
  const axes =
    axis === undefined
      ? v.shape.map((_, i) => i)
      : (typeof axis === 'number' ? [axis] : axis).map((a) => normaliseAxis(a, rank))
  if (new Set(axes).size !== axes.length) throw new OmaiError('shape', `flip: repeated axis in [${axes.join(', ')}]`)
  return slice(
    v,
    v.shape.map(() => undefined),
    v.shape.map(() => undefined),
    v.shape.map((_, i) => (axes.includes(i) ? -1 : 1)),
  )
}

/**
 * Roll elements along an axis (flattened when no axis is given): elements shifted past the end wrap to the start.
 *
 * @param x - Input.
 * @param shift - Number of places (may be negative).
 * @param axis - The axis.
 * @returns The rolled value.
 * @example
 * ```ts
 * import { roll, tensor, toArray } from 'omai-engine/tensor'
 * toArray(roll(tensor([1, 2, 3, 4]), 1)) // => [4, 1, 2, 3]
 * ```
 */
export function roll(x: TensorLike, shift: number, axis?: number): Value {
  const v = val(x)
  integerOrThrow('roll', 'shift', shift)
  if (axis === undefined) return reshape(roll(reshape(v, [-1]), shift, 0), v.shape)
  const a = normaliseAxis(axis, v.shape.length)
  const n = v.shape[a] ?? 0
  // Nothing to move along an empty axis (numpy returns it as it is; `shift % 0` is NaN).
  if (n === 0) return v
  const s = ((shift % n) + n) % n
  if (s === 0) return v
  return concat([sliceAxis(v, a, n - s, n), sliceAxis(v, a, 0, n - s)], a)
}

/**
 * Repeat a whole value along each axis (numpy `tile`).
 *
 * @param x - Input.
 * @param reps - Repetitions per axis (aligned to the trailing axes).
 * @returns The tiled value.
 * @example
 * ```ts
 * import { tile, tensor, toArray } from 'omai-engine/tensor'
 * toArray(tile(tensor([1, 2]), [2])) // => [1, 2, 1, 2]
 * ```
 */
export function tile(x: TensorLike, reps: readonly number[]): Value {
  let v = val(x)
  const rank = Math.max(v.shape.length, reps.length)
  v = reshape(v, [...new Array<number>(rank - v.shape.length).fill(1), ...v.shape])
  const r = [...new Array<number>(rank - reps.length).fill(1), ...reps]
  // Interleave a repetition axis before each axis, broadcast it, then merge pairs.
  const paired = v.shape.flatMap((n) => [1, n])
  const target = v.shape.flatMap((n, i) => [r[i] ?? 1, n])
  return reshape(
    broadcastTo(reshape(v, paired), target),
    v.shape.map((n, i) => n * (r[i] ?? 1)),
  )
}

/**
 * Repeat each element along an axis (numpy `repeat`); flattens when no axis is given.
 *
 * @param x - Input.
 * @param repeats - Copies of each element (one number, or one per element along the axis).
 * @param axis - The axis.
 * @returns The value with elements repeated.
 * @example
 * ```ts
 * import { repeat, tensor, toArray } from 'omai-engine/tensor'
 * toArray(repeat(tensor([1, 2]), 2)) // => [1, 1, 2, 2]
 * ```
 */
export function repeat(x: TensorLike, repeats: number | readonly number[], axis?: number): Value {
  const v = axis === undefined ? reshape(val(x), [-1]) : val(x)
  const a = axis === undefined ? 0 : normaliseAxis(axis, v.shape.length)
  const n = v.shape[a] ?? 0
  const counts = typeof repeats === 'number' ? new Array<number>(n).fill(repeats) : repeats
  // numpy: ValueError for a list of the wrong length and for a negative count; a fractional count is refused here (numpy
  // would truncate it).
  if (typeof repeats !== 'number' && repeats.length !== n) {
    throw new OmaiError('shape', `repeat: ${repeats.length} counts for an axis of length ${n}`)
  }
  if (counts.some((c) => !Number.isInteger(c) || c < 0)) {
    throw new OmaiError('value', 'repeat: counts must be non-negative integers')
  }
  const indices: number[] = []
  counts.forEach((c, i) => {
    for (let k = 0; k < c; k++) indices.push(i)
  })
  return take(v, indices, a)
}

/**
 * Pad with a constant value (other modes are in `numerics/convolution`).
 *
 * @param x - Input.
 * @param widths - `[before, after]` per axis, or one pair for every axis.
 * @param value - The fill value (default 0).
 * @returns The padded value.
 * @example
 * ```ts
 * import { pad, tensor, toArray } from 'omai-engine/tensor'
 * toArray(pad(tensor([1, 2]), [[1, 2]])) // => [0, 1, 2, 0, 0]
 * ```
 */
export function pad(x: TensorLike, widths: readonly (readonly [number, number])[], value = 0): Value {
  const v = val(x)
  const all = widths.length === 1 ? v.shape.map(() => widths[0] as readonly [number, number]) : widths
  if (all.length !== v.shape.length) throw new OmaiError('shape', `pad: need ${v.shape.length} width pairs`)
  if (all.some((w) => w.length !== 2 || !Number.isInteger(w[0]) || !Number.isInteger(w[1]) || w[0] < 0 || w[1] < 0)) {
    throw new OmaiError('value', 'pad: widths must be non-negative integers (a crop is a slice)')
  }
  return bind1(padPrimitive, [v], { widths: all, value })
}

/** Options of {@link slidingWindowView}. */
export interface SlidingWindowOptions {
  /** The axis or axes the windows slide along (default: the last `windowShape.length` axes). */
  readonly axis?: number | readonly number[]
  /** Distance between consecutive window starts (default 1). */
  readonly step?: number | readonly number[]
  /** Spacing between the elements of a window (default 1). */
  readonly dilation?: number | readonly number[]
}

/**
 * Windows sliding along one or more axes, as numpy's `sliding_window_view` with optional step and dilation: along an
 * axis of length n, window i holds the elements `i * step + j * dilation` for j < w. Each such axis becomes the window
 * count `floor((n - dilation (w - 1) - 1) / step) + 1`, and the window dimensions are appended at the end in the order
 * of the axes. A gather (a copy, not a view), differentiable in x; overlapping windows accumulate in the gradient.
 *
 * @param x - Input.
 * @param windowShape - The window length, or one per axis.
 * @param options - Axes, steps and dilations.
 * @returns The windows: the shape of x with each window axis replaced by its count, then the window lengths.
 * @throws OmaiError with code `value` when a window does not fit.
 * @example
 * ```ts
 * import { slidingWindowView, tensor, toArray } from 'omai-engine/tensor'
 * toArray(slidingWindowView(tensor([0, 1, 2, 3, 4]), 3)) // => [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
 * toArray(slidingWindowView(tensor([0, 1, 2, 3, 4, 5]), 2, { step: 2, dilation: 3 })) // => [[0, 3], [2, 5]]
 * ```
 */
export function slidingWindowView(
  x: TensorLike,
  windowShape: number | readonly number[],
  options: SlidingWindowOptions = {},
): Value {
  let v = val(x)
  const rank = v.shape.length
  const windows = typeof windowShape === 'number' ? [windowShape] : windowShape
  const rawAxes =
    options.axis === undefined
      ? windows.map((_, i) => rank - windows.length + i)
      : typeof options.axis === 'number'
        ? [options.axis]
        : options.axis
  if (rawAxes.length !== windows.length)
    throw new OmaiError('shape', 'slidingWindowView: need one axis per window length')
  const per = (o: number | readonly number[] | undefined, i: number): number =>
    o === undefined ? 1 : typeof o === 'number' ? o : (o[i] ?? 1)
  for (const [i, w] of windows.entries()) {
    const a = normaliseAxis(rawAxes[i] ?? -1, rank)
    const step = per(options.step, i)
    const dilation = per(options.dilation, i)
    const n = v.shape[a] ?? 0
    if (
      !(
        Number.isInteger(w) &&
        w >= 1 &&
        Number.isInteger(step) &&
        step >= 1 &&
        Number.isInteger(dilation) &&
        dilation >= 1
      )
    )
      throw new OmaiError('value', 'slidingWindowView: window, step and dilation must be positive integers')
    const span = dilation * (w - 1) + 1
    if (span > n) throw new OmaiError('value', `slidingWindowView: a window spanning ${span} exceeds axis length ${n}`)
    const count = Math.floor((n - span) / step) + 1
    const idx = new Int32Array(count * w)
    for (let k = 0; k < count; k++) for (let j = 0; j < w; j++) idx[k * w + j] = k * step + j * dilation
    // take puts the [count, w] index block at axis a; the window axis then moves to the end.
    v = moveaxis(take(v, cpu.wrap('int32', [count, w], idx), a), a + 1, -1)
  }
  return v
}
