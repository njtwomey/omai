/**
 * The `Tensor` type, an n-dimensional array with a dtype, a shape and contiguous row-major storage owned by a backend,
 * and the ways in and out of it: `tensor` (like `numpy.array`), wrapping existing storage, conversion of tensor-like
 * inputs, `fromVector` (a float64 vector from a list), and `toArray`, `toFlat`, `toVector`, `toMatrix`, `item` and `clone`.
 *
 * @index structure The Tensor type, its constructors and conversions to plain arrays.
 */

import { OmaiError } from '../base/index.ts'
import type { Backend } from './backend.ts'
import { cpu } from './cpu.ts'
import { allocate, type DType, type Storage, toBool, toInt32 } from './dtype.ts'
import { formatShape, type Shape, sizeOf } from './shape.ts'
import { isTraced, type Value } from './traced.ts'

/**
 * An n-dimensional array: a dtype, a shape and contiguous row-major storage, plus the backend that owns it.
 *
 * Tensors are immutable by contract: no operation writes into an existing tensor's `data` (the object is not frozen, so
 * the contract is the only guard). Outside a transformation a tensor is just an array, with no gradient machinery attached.
 * Several operations return their input itself or share its buffer: `reshape` shares the buffer (a view), `fromStorage`
 * keeps the typed array it is given, and `reshape` to the same shape, `cast` to the same dtype, `concat` of one tensor,
 * `transpose` by the identity, `broadcastTo` to the same shape, `roll` by 0 and an empty-axes reduction return the same
 * object; `slice`, `flip`, `take`, `pad` and the other gathers copy.
 *
 * @concept tensor
 */
export interface Tensor<D extends DType = DType, S extends Shape = Shape> {
  readonly kind: 'tensor'
  readonly dtype: D
  readonly shape: S
  readonly data: Storage<D>
  readonly backend: Backend
}

/** Nested arrays of numbers (or booleans), as accepted by {@link tensor} and returned by {@link toArray}. */
export type NestedArray = number | boolean | readonly NestedArray[]

/** Anything that can be turned into a tensor: a value, a typed array, or nested arrays of numbers. */
export type TensorLike = Value | NestedArray | Float64Array | Float32Array | Int32Array | Uint8Array

/** Options shared by tensor constructors. */
export interface CreateOptions<D extends DType> {
  readonly dtype?: D
  readonly backend?: Backend
}

function inferShape(values: NestedArray): number[] {
  const shape: number[] = []
  let level: NestedArray = values
  while (Array.isArray(level)) {
    shape.push(level.length)
    level = (level as readonly NestedArray[])[0] ?? 0
  }
  return shape
}

/** A leaf of a nested array as a number (a boolean as 1 or 0); throws for anything else. */
function leaf(v: NestedArray): number {
  if (typeof v === 'number') return v
  if (typeof v === 'boolean') return v ? 1 : 0
  throw new OmaiError('shape', 'ragged nested array: expected a number')
}

/**
 * Write the numbers of a nested array of rank `shape.length` (at least 1) into `out` in row-major order from `at`, the
 * innermost level by a plain loop; returns the index after the last. The checks meet a ragged array where a depth-first
 * walk meets it.
 */
function flatten(values: NestedArray, shape: Shape, depth: number, out: { [i: number]: number }, at: number): number {
  if (!Array.isArray(values) || values.length !== shape[depth]) {
    throw new OmaiError('shape', `ragged nested array at depth ${depth}: expected length ${shape[depth]}`)
  }
  const items = values as readonly NestedArray[]
  const last = shape.length - 1
  if (depth === last) {
    for (let i = 0; i < items.length; i++) out[at + i] = leaf(items[i] as NestedArray)
    return at + items.length
  }
  if (depth === last - 1) {
    // The last two levels in one loop (a call per row of a matrix of many short rows was the cost): each row is checked where
    // the recursive walk would check it, with the same message.
    const m = shape[last] as number
    let next = at
    for (let r = 0; r < items.length; r++) {
      const row = items[r] as NestedArray
      if (!Array.isArray(row) || row.length !== m) {
        throw new OmaiError('shape', `ragged nested array at depth ${last}: expected length ${m}`)
      }
      const leaves = row as readonly NestedArray[]
      for (let j = 0; j < m; j++) out[next + j] = leaf(leaves[j] as NestedArray)
      next += m
    }
    return next
  }
  let next = at
  for (const v of items) next = flatten(v, shape, depth + 1, out, next)
  return next
}

function inferDType(values: NestedArray): DType {
  let level: NestedArray = values
  while (Array.isArray(level)) level = (level as readonly NestedArray[])[0] ?? 0
  return typeof level === 'boolean' ? 'bool' : 'float64'
}

/**
 * Create a tensor from a number or nested arrays (like `numpy.array`). Numbers give float64, booleans give bool; a
 * `bool` dtype stores 0 or 1 whatever the numbers (nonzero and NaN are true), and an `int32` dtype truncates towards zero and
 * saturates at the ends of the range with NaN as 0 (see {@link toInt32}).
 *
 * @param values - A scalar or rectangular nested array.
 * @param options - The dtype (inferred by default) and backend (default the CPU backend).
 * @returns A new tensor whose shape is inferred from the nesting.
 * @throws OmaiError with code `shape` for ragged input, or for an array in the place of the options (a shape is not an option).
 * @concept tensor
 * @index function Create a tensor from numbers or nested arrays, like numpy.array.
 * @example
 * ```ts
 * import { tensor } from 'omai-engine/tensor'
 * const t = tensor([[1, 2, 3], [4, 5, 6]])
 * t.shape // => [2, 3]
 * t.dtype // => 'float64'
 * ```
 */
export function tensor<D extends DType = 'float64'>(
  values: NestedArray,
  options: CreateOptions<D> = {},
): Tensor<NoInfer<D>> {
  // A shape in the place of the options (`tensor(data, [2, 3])`, as torch.tensor never takes and numpy.reshape does) was read as no
  // options and gave the shape of the nesting, silently; say what to call.
  if (Array.isArray(options) || ArrayBuffer.isView(options))
    throw new OmaiError(
      'shape',
      'tensor: the second argument is the options { dtype, backend }, not a shape; use reshape(tensor(values), shape) or fromStorage(data, shape)',
    )
  const dtype = (options.dtype ?? inferDType(values)) as D
  const shape = inferShape(values)
  const data = allocate(dtype, sizeOf(shape))
  // Float storage takes the numbers as they come (a float32 array rounds each as it is stored); int32 and bool convert.
  const direct = dtype === 'float64' || dtype === 'float32'
  const flat = direct ? data : new Float64Array(data.length)
  if (shape.length === 0) flat[0] = leaf(values)
  else flatten(values, shape, 0, flat, 0)
  if (!direct)
    for (let i = 0; i < flat.length; i++) {
      const v = flat[i] ?? 0
      // Bool storage is 0 or 1 (nonzero and NaN are true, as numpy and `cast`), never a raw byte.
      data[i] = dtype === 'int32' ? toInt32(v) : toBool(v)
    }
  return (options.backend ?? cpu).wrap(dtype, shape, data)
}

/**
 * Wrap existing storage as a tensor without copying. The caller hands over `data` and must not mutate it afterwards,
 * and is trusted: bool storage must already hold only 0 and 1.
 *
 * @param data - Row-major storage of the dtype's class.
 * @param shape - The shape; its size must equal `data.length`.
 * @param dtype - The element type.
 * @param backend - The owning backend (default CPU).
 * @returns The tensor.
 * @throws OmaiError with code `shape` when sizes disagree.
 * @example
 * ```ts
 * import { fromStorage } from 'omai-engine/tensor'
 * fromStorage(new Float64Array([1, 2, 3, 4]), [2, 2], 'float64').shape // => [2, 2]
 * ```
 */
export function fromStorage<D extends DType, S extends Shape>(
  data: Storage<D>,
  shape: S,
  dtype: D,
  backend: Backend = cpu,
): Tensor<D, S> {
  return backend.wrap(dtype, shape, data) as Tensor<D, S>
}

/**
 * A float64 vector holding a copy of a list of numbers: how a routine that computed in plain arrays hands a result back
 * as a tensor, once, at its boundary.
 *
 * @param values - The numbers (an array or a typed array); they are copied.
 * @returns A tensor of shape `[values.length]`.
 * @example
 * ```ts
 * import { fromVector } from 'omai-engine/tensor'
 * fromVector([1, 2, 3]).shape // => [3]
 * ```
 */
export function fromVector(values: ArrayLike<number>): Tensor<'float64', [number]> {
  return fromStorage(Float64Array.from(values), [values.length], 'float64')
}

/**
 * Whether a value is a concrete tensor.
 *
 * @param value - Any value.
 * @returns `true` for tensors.
 * @example
 * ```ts
 * import { isTensor, tensor } from 'omai-engine/tensor'
 * isTensor(tensor([1])) // => true
 * isTensor([1]) // => false
 * ```
 */
export function isTensor(value: unknown): value is Tensor {
  return typeof value === 'object' && value !== null && (value as { kind?: unknown }).kind === 'tensor'
}

/**
 * Whether a value is a tensor or a traced value.
 *
 * @param value - Any value.
 * @returns `true` for values operations accept without conversion.
 * @example
 * ```ts
 * import { isValue, tensor } from 'omai-engine/tensor'
 * isValue(tensor(1)) // => true
 * isValue(1) // => false
 * ```
 */
export function isValue(value: unknown): value is Value {
  return isTensor(value) || isTraced(value)
}

/**
 * Convert anything tensor-like to a value: values pass through; typed arrays and nested arrays become tensors.
 *
 * @param x - A value, typed array, number, boolean or nested array.
 * @param dtype - The dtype for new tensors (inferred by default; typed arrays keep their dtype).
 * @returns A value.
 * @index function Convert tensor-like input to a value.
 * @example
 * ```ts
 * import { asTensor } from 'omai-engine/tensor'
 * asTensor([1, 2]).shape // => [2]
 * asTensor(new Int32Array([1, 2])).dtype // => 'int32'
 * ```
 */
export function asTensor(x: TensorLike, dtype?: DType): Value {
  if (isValue(x)) return x
  if (x instanceof Float64Array) return cpu.wrap('float64', [x.length], x.slice())
  if (x instanceof Float32Array) return cpu.wrap('float32', [x.length], x.slice())
  if (x instanceof Int32Array) return cpu.wrap('int32', [x.length], x.slice())
  if (x instanceof Uint8Array)
    return cpu.wrap(
      'bool',
      [x.length],
      x.map((v) => (v === 0 ? 0 : 1)),
    )
  if (ArrayBuffer.isView(x)) {
    throw new OmaiError(
      'dtype',
      `asTensor: ${x.constructor.name} has no dtype (use Float64Array, Float32Array, Int32Array or Uint8Array)`,
    )
  }
  return dtype === undefined ? tensor(x as NestedArray) : tensor(x as NestedArray, { dtype })
}

/**
 * Convert a tensor to nested arrays of numbers (like `tolist()`); booleans become 0 and 1.
 *
 * @param t - A concrete tensor.
 * @returns A number for a scalar, otherwise nested arrays matching the shape.
 * @index function Tensor to nested arrays.
 * @example
 * ```ts
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(tensor([[1, 2], [3, 4]])) // => [[1, 2], [3, 4]]
 * ```
 */
export function toArray(t: Value): NestedArray {
  const x = concrete(t, 'toArray')
  const rank = x.shape.length
  const build = (depth: number, offset: number): NestedArray => {
    if (depth === rank) return x.data[offset] ?? 0
    const n = x.shape[depth] ?? 0
    if (depth === rank - 1) return numbersFrom(x.data, offset, n)
    const inner = sizeOf(x.shape.slice(depth + 1))
    const out: NestedArray[] = []
    for (let i = 0; i < n; i++) out.push(build(depth + 1, offset + i * inner))
    return out
  }
  return build(0, 0)
}

/**
 * `count` elements of storage from `offset` as plain numbers, by a loop into an array of that length: `Array.from` on a
 * typed array walks its iterator, about 20 ns an element and 200 ns for a single one, which made every conversion of a
 * small tensor cost more than the operations that produced it.
 */
function numbersFrom(data: ArrayLike<number>, offset: number, count: number): number[] {
  const out = new Array<number>(count)
  for (let i = 0; i < count; i++) out[i] = data[offset + i] as number
  return out
}

/**
 * The elements of a tensor as a flat array of numbers, in row-major order.
 *
 * @param t - A concrete tensor.
 * @returns The elements.
 * @index function Elements of a tensor as a flat array.
 * @example
 * ```ts
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(tensor([[1, 2], [3, 4]])) // => [1, 2, 3, 4]
 * ```
 */
export function toFlat(t: Value): number[] {
  const data = concrete(t, 'toFlat').data
  return numbersFrom(data, 0, data.length)
}

/**
 * The numbers of a vector given as a tensor-like, for a function whose own loop reads plain numbers (a sampler's weights,
 * a list of fractions): a rank-1 tensor, a typed array or a flat array of numbers. A flat array of numbers is returned
 * as it is, without a copy, so the caller must not write into the result.
 *
 * @param x - The vector: a tensor, a typed array or a nested array of depth one.
 * @param name - The caller's name, for error messages.
 * @returns The elements.
 * @throws OmaiError with code `shape` unless `x` has rank 1, and `not-differentiable` for a traced value.
 * @example
 * ```ts
 * import { tensor, toVector } from 'omai-engine/tensor'
 * toVector(tensor([1, 2, 3]), 'example') // => [1, 2, 3]
 * toVector(new Float64Array([4, 5]), 'example') // => [4, 5]
 * ```
 */
export function toVector(x: TensorLike, name: string): readonly number[] {
  if (Array.isArray(x) && x.every((v) => typeof v === 'number')) return x as readonly number[]
  if (ArrayBuffer.isView(x) && !(x instanceof DataView)) {
    const view = x as ArrayLike<number>
    return numbersFrom(view, 0, view.length)
  }
  const t = concrete(asTensor(x), name)
  if (t.shape.length !== 1)
    throw new OmaiError('shape', `${name}: expected a vector, got shape ${formatShape(t.shape)}`)
  return numbersFrom(t.data, 0, t.data.length)
}

/**
 * The rows of a matrix given as a tensor-like, for a function whose own loops read plain numbers (a design matrix read
 * once at the boundary): a rank-2 tensor or a list of rows of numbers. A list of rows of numbers is returned as it is,
 * without a copy (ragged rows included, for a function whose rows differ in length), so the caller must not write into
 * the result; an empty list is no rows.
 *
 * @param x - The matrix: a tensor or a nested array of depth two.
 * @param name - The caller's name, for error messages.
 * @returns The rows.
 * @throws OmaiError with code `shape` unless `x` is a list of rows or has rank 2, and `not-differentiable` for a
 * traced value.
 * @index function Rows of a matrix tensor-like as plain numbers, read once.
 * @example
 * ```ts
 * import { tensor, toMatrix } from 'omai-engine/tensor'
 * toMatrix(tensor([[1, 2], [3, 4]]), 'example') // => [[1, 2], [3, 4]]
 * toMatrix([[5, 6]], 'example') // => [[5, 6]]
 * ```
 */
export function toMatrix(x: TensorLike, name: string): readonly (readonly number[])[] {
  if (Array.isArray(x)) {
    if (x.length === 0) return []
    const plain = (r: unknown): boolean => Array.isArray(r) && r.every((v) => typeof v === 'number')
    if (x.every(plain)) return x as readonly (readonly number[])[]
  }
  const t = concrete(asTensor(x), name)
  if (t.shape.length !== 2)
    throw new OmaiError('shape', `${name}: expected a matrix, got shape ${formatShape(t.shape)}`)
  return toArray(t) as readonly (readonly number[])[]
}

/**
 * The single value of a one-element tensor (like `item()`).
 *
 * @param t - A concrete tensor with exactly one element.
 * @returns The value.
 * @throws OmaiError with code `shape` when the tensor has more than one element.
 * @index function The number in a one-element tensor.
 * @example
 * ```ts
 * import { item, tensor } from 'omai-engine/tensor'
 * item(tensor([[3.5]])) // => 3.5
 * ```
 */
export function item(t: Value): number {
  const x = concrete(t, 'item')
  if (x.data.length !== 1) {
    throw new OmaiError('shape', `item: tensor of shape ${formatShape(x.shape)} has ${x.data.length} elements`)
  }
  return x.data[0] ?? 0
}

/**
 * A copy of a tensor with fresh storage.
 *
 * @param t - A concrete tensor.
 * @returns The copy.
 * @example
 * ```ts
 * import { clone, tensor } from 'omai-engine/tensor'
 * const a = tensor([1, 2])
 * clone(a).data === a.data // => false
 * ```
 */
export function clone<D extends DType>(t: Tensor<D>): Tensor<D> {
  return t.backend.wrap(t.dtype, t.shape, t.data.slice() as Storage<D>)
}

function concrete(t: Value, where: string): Tensor {
  if (isTraced(t)) {
    t.trace.recording?.refuse(`${where} read a value while recording`)
    throw new OmaiError('not-differentiable', `${where} needs a concrete tensor, not a traced value`)
  }
  return t
}
