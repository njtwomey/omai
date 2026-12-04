import { roundHalfEven } from '../../base/index.ts'
import type { BinaryKernel, CompareKernel, PredicateKernel, UnaryKernel } from '../backend.ts'
import { allocate, type DType, type Storage, toInt32 } from '../dtype.ts'
import { broadcastShapes, type Shape, sizeOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { assertSameDtype, broadcastIndex, wrap } from './_util.ts'
import {
  arithmeticRows,
  arithmeticRows64,
  compareRows,
  compareRows64,
  planBroadcast,
  powKernel,
  runFn2,
  runRows2,
  runRows3,
  whereRows,
  whereRows64,
} from './broadcast.ts'

/** The unary kernels with a loop of their own below: the most used ones, and the fused composites. */
type LoopKernel =
  | 'neg'
  | 'abs'
  | 'exp'
  | 'log'
  | 'sqrt'
  | 'log1p'
  | 'tanh'
  | 'sigmoid'
  | 'softplus'
  | 'relu'
  | 'sigmoidSlope'

/** The fused composites, which round to float32 after every step of their composition (see {@link float32Loops}). */
type CompositeKernel = 'softplus' | 'sigmoidSlope'

const unaryKernels: Record<Exclude<UnaryKernel, LoopKernel>, (x: number) => number> = {
  // numpy: the sign of -0 is +0 (and NaN stays NaN).
  sign: (x) => (x > 0 ? 1 : x < 0 ? -1 : x === 0 ? 0 : x),
  expm1: Math.expm1,
  log2: Math.log2,
  log10: Math.log10,
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
  asin: Math.asin,
  acos: Math.acos,
  atan: Math.atan,
  sinh: Math.sinh,
  cosh: Math.cosh,
  asinh: Math.asinh,
  acosh: Math.acosh,
  atanh: Math.atanh,
  floor: Math.floor,
  ceil: Math.ceil,
  // Round half to even, as numpy does.
  round: roundHalfEven,
  trunc: Math.trunc,
}

/** Python's `%`: the exact remainder of `a % b` moved to the sign of the divisor (numpy `mod`, no `a / b` rounding). */
function pyMod(a: number, b: number): number {
  const r = a % b
  // A zero result takes the sign of the divisor (numpy: copysign(0, b)); `-1 % 1` is -0 in JavaScript.
  if (r === 0) return b < 0 || Object.is(b, -0) ? -0 : 0
  return r < 0 !== b < 0 ? r + b : r
}

/** Python's `//` as numpy computes it: `(a - fmod(a, b)) / b`, corrected for the sign and rounded to the nearest whole. */
function floorDivide(a: number, b: number): number {
  if (b === 0) return a / b
  const r = a % b
  let div = (a - r) / b
  if (r !== 0 && r < 0 !== b < 0) div -= 1
  if (div === 0) {
    // A zero quotient keeps the sign of a / b, signed zeros included (numpy: copysign(0, a / b)).
    const q = a / b
    return q < 0 || Object.is(q, -0) ? -0 : 0
  }
  const floor = Math.floor(div)
  return div - floor > 0.5 ? floor + 1 : floor
}

/** The scalar function of each binary kernel: the reference the loops of `broadcast.ts` are tested against. */
export const binaryKernels: Record<BinaryKernel, (a: number, b: number) => number> = {
  add: (a, b) => a + b,
  sub: (a, b) => a - b,
  mul: (a, b) => a * b,
  div: (a, b) => a / b,
  // C99 and numpy: 1 ** y and x ** 0 are 1 even for NaN and Infinity (JavaScript's `**` gives NaN).
  pow: powKernel,
  max: (a, b) => (Number.isNaN(a) || Number.isNaN(b) ? Number.NaN : Math.max(a, b)),
  min: (a, b) => (Number.isNaN(a) || Number.isNaN(b) ? Number.NaN : Math.min(a, b)),
  atan2: Math.atan2,
  floorDiv: (a, b) => floorDivide(a, b),
  // Python semantics: the result takes the sign of the divisor.
  mod: pyMod,
  // Branch-free (the outcome of a comparison of real data is not predictable): 1, 1/2 or 0, and 0 for NaN.
  maxShare: (a, b) => Number(a > b) + 0.5 * Number(a === b),
  tanhSlope,
}

/**
 * The scalar function of each comparison: the reference the loops of `broadcast.ts` are tested against. `Number(a < b)` is
 * the branch-free form of `a < b ? 1 : 0` (see `broadcast.ts`).
 */
export const compareKernels: Record<CompareKernel, (a: number, b: number) => number> = {
  eq: (a, b) => Number(a === b),
  ne: (a, b) => Number(a !== b),
  lt: (a, b) => Number(a < b),
  le: (a, b) => Number(a <= b),
  gt: (a, b) => Number(a > b),
  ge: (a, b) => Number(a >= b),
}

const predicateKernels: Record<PredicateKernel, (x: number) => boolean> = {
  isnan: Number.isNaN,
  isfinite: Number.isFinite,
  isinf: (x) => x === Infinity || x === -Infinity,
}

// The most used unary kernels get a loop of their own: the per-element call of `unaryKernels[op]` is shared by every op
// and so megamorphic (negating a million elements takes 9.6 ms through it, 1.5 ms in a loop of its own).
type Loop = (out: Storage<DType>, data: Storage<DType>) => void

// Split by sign so exp never overflows.
function sigmoid(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x))
}

// The fused composites below compute what their compositions of kernels computed, operation for operation, so a fused
// result equals the composed one bit for bit; in float32 each step is rounded to float32 as the composition stored it.

// softplus: x + log1p(e^-x) for x > 0 and log1p(e^x) otherwise (NaN included), so neither branch overflows.
function softplus(x: number): number {
  return x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x))
}

function softplus32(x: number): number {
  const f = Math.fround
  return x > 0 ? f(x + f(Math.log1p(f(Math.exp(-x))))) : f(Math.log1p(f(Math.exp(x))))
}

// sigmoid'(x) = sigmoid(x) sigmoid(-x), which does not form 1 - sigmoid(x) (that cancels for large x). With e = e^{-|x|}
// the two factors are 1 / (1 + e) and e / (1 + e), the very quotients `sigmoid` forms on either side of 0, from one
// exponential.
function sigmoidSlope(x: number): number {
  const e = Math.exp(-Math.abs(x))
  const d = 1 + e
  return (1 / d) * (e / d)
}

function sigmoidSlope32(x: number): number {
  const f = Math.fround
  const e = Math.exp(-Math.abs(x))
  const d = 1 + e
  return f(f(1 / d) * f(e / d))
}

// The slope of tanh at x from t = tanh(x), decided for each element: 1 - t^2, except beyond |x| = 8, where t rounds
// towards 1 and the difference cancels (to exactly 0 beyond about 19); there 4 sigmoid(2x) sigmoid(-2x) =
// 4 e^{-2|x|} / (1 + e^{-2|x|})^2, which does not.
function tanhSlope(x: number, t: number): number {
  return Math.abs(x) > 8 ? sigmoidSlope(x * 2) * 4 : 1 - t * t
}

// float32 saturates sooner: the bound is 4.
function tanhSlope32(x: number, t: number): number {
  const f = Math.fround
  return Math.abs(x) > 4 ? f(sigmoidSlope32(f(x * 2)) * 4) : f(1 - f(t * t))
}

const unaryLoops: Record<LoopKernel, Loop> = {
  neg: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = -(data[i] ?? 0)
  },
  abs: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.abs(data[i] ?? 0)
  },
  exp: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.exp(data[i] ?? 0)
  },
  log: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.log(data[i] ?? 0)
  },
  sqrt: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(data[i] ?? 0)
  },
  log1p: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.log1p(data[i] ?? 0)
  },
  tanh: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.tanh(data[i] ?? 0)
  },
  sigmoid: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = sigmoid(data[i] ?? 0)
  },
  softplus: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = softplus(data[i] ?? 0)
  },
  // Math.max(x, 0) is where(x <= 0, 0, x) for every input: +0 for -0, NaN for NaN, and no branch.
  relu: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.max(data[i] ?? 0, 0)
  },
  sigmoidSlope: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = sigmoidSlope(data[i] ?? 0)
  },
}

/** The float32 loops of the fused composites: each step rounded to float32, as the composition of kernels stored it. */
const float32Loops: Record<CompositeKernel, Loop> = {
  softplus: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = softplus32(data[i] ?? 0)
  },
  sigmoidSlope: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = sigmoidSlope32(data[i] ?? 0)
  },
}

/** The unary loops again, for float64 storage only (the float64 copies of `broadcast.ts` explain why). */
const unaryLoops64: Record<LoopKernel, (out: Float64Array, data: Float64Array) => void> = {
  neg: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = -(data[i] as number)
  },
  abs: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.abs(data[i] as number)
  },
  exp: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.exp(data[i] as number)
  },
  log: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.log(data[i] as number)
  },
  sqrt: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(data[i] as number)
  },
  log1p: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.log1p(data[i] as number)
  },
  tanh: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.tanh(data[i] as number)
  },
  sigmoid: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = sigmoid(data[i] as number)
  },
  softplus: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = softplus(data[i] as number)
  },
  relu: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = Math.max(data[i] as number, 0)
  },
  sigmoidSlope: (out, data) => {
    for (let i = 0; i < out.length; i++) out[i] = sigmoidSlope(data[i] as number)
  },
}

function hasLoop(op: UnaryKernel): op is LoopKernel {
  return Object.hasOwn(unaryLoops, op)
}

function isComposite(op: UnaryKernel): op is CompositeKernel {
  return Object.hasOwn(float32Loops, op)
}

export function unary<D extends DType>(op: UnaryKernel, x: Tensor<D>): Tensor<D> {
  const out = allocate(x.dtype, x.data.length)
  if (hasLoop(op)) {
    if (x.dtype === 'float64') unaryLoops64[op](out as Float64Array, x.data as Float64Array)
    else if (x.dtype === 'float32' && isComposite(op)) float32Loops[op](out, x.data)
    else unaryLoops[op](out, x.data)
  } else {
    const kernel = unaryKernels[op]
    for (let i = 0; i < out.length; i++) out[i] = kernel(x.data[i] ?? 0)
  }
  return wrap(x.dtype, x.shape, out)
}

export function predicate(op: PredicateKernel, x: Tensor): Tensor<'bool'> {
  const kernel = predicateKernels[op]
  const out = allocate('bool', x.data.length)
  for (let i = 0; i < out.length; i++) out[i] = Number(kernel(x.data[i] ?? 0))
  return wrap('bool', x.shape, out)
}

export function map<D extends DType>(x: Tensor, fn: (v: number) => number, dtype: D): Tensor<D> {
  const out = allocate(dtype, x.data.length)
  for (let i = 0; i < out.length; i++) out[i] = fn(x.data[i] ?? 0)
  return wrap(dtype, x.shape, out)
}

/**
 * How an operand of an elementwise kernel is read: `1` when it has the output's size (every element in turn; an equal
 * shape, since a broadcast that expands nothing keeps the layout), `0` when it has a single element, and `null` when it
 * needs an index map.
 */
function readStride(data: ArrayLike<number>, size: number): 0 | 1 | null {
  return data.length === size ? 1 : data.length === 1 ? 0 : null
}

/**
 * `fn` over two broadcast operands. The common layouts (see `broadcast.ts`) run as strided row loops with no index maps;
 * any other broadcast keeps the general path, {@link map2Indexed}.
 */
export function map2<D extends DType>(a: Tensor, b: Tensor, fn: (x: number, y: number) => number, dtype: D): Tensor<D> {
  const shape = broadcastShapes(a.shape, b.shape)
  const size = sizeOf(shape)
  const plan = size === 0 ? null : planBroadcast(shape, [a.shape, b.shape])
  if (plan === null) return map2Indexed(a, b, fn, dtype)
  const out = allocate(dtype, size)
  runFn2(fn, out, a.data, b.data, plan)
  return wrap(dtype, shape, out)
}

/** The general broadcast kernel: an output-sized index map per operand (used when {@link map2} has no layout for the shapes). */
export function map2Indexed<D extends DType>(
  a: Tensor,
  b: Tensor,
  fn: (x: number, y: number) => number,
  dtype: D,
): Tensor<D> {
  const shape = broadcastShapes(a.shape, b.shape)
  const size = sizeOf(shape)
  const out = allocate(dtype, size)
  const sa = readStride(a.data, size)
  const sb = readStride(b.data, size)
  if (sa !== null && sb !== null) {
    // Equal shapes or a one-element operand: read in place, no index maps.
    for (let i = 0; i < size; i++) out[i] = fn(a.data[i * sa] ?? 0, b.data[i * sb] ?? 0)
    return wrap(dtype, shape, out)
  }
  const ia = broadcastIndex(shape, a.shape)
  const ib = broadcastIndex(shape, b.shape)
  for (let i = 0; i < out.length; i++) out[i] = fn(a.data[ia[i] ?? 0] ?? 0, b.data[ib[i] ?? 0] ?? 0)
  return wrap(dtype, shape, out)
}

/** How two operands of the output's size map onto it: both in place, or one of them a single element. */
type Layout = 'same' | 'left' | 'right'

function layoutOf(a: Tensor, b: Tensor, size: number): Layout | null {
  if (a.data.length === size && b.data.length === size) return 'same'
  if (a.data.length === 1 && b.data.length === size) return 'left'
  if (b.data.length === 1 && a.data.length === size) return 'right'
  return null
}

// The four field operations get loops of their own: a single call site per element would be shared by every binary
// kernel, which makes it megamorphic (11 ms against 2 ms for a million elements). The results are the same IEEE
// operations as `binaryKernels`. `fieldLoops64` repeats them for float64 storage only (see `broadcast.ts` for why).
const fieldLoops: Partial<
  Record<BinaryKernel, (out: Storage<DType>, ad: Storage<DType>, bd: Storage<DType>, layout: Layout) => void>
> = {
  add: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] ?? 0) + (bd[i] ?? 0)
    else if (layout === 'left') for (let i = 0, x = ad[0] ?? 0; i < n; i++) out[i] = x + (bd[i] ?? 0)
    else for (let i = 0, y = bd[0] ?? 0; i < n; i++) out[i] = (ad[i] ?? 0) + y
  },
  sub: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] ?? 0) - (bd[i] ?? 0)
    else if (layout === 'left') for (let i = 0, x = ad[0] ?? 0; i < n; i++) out[i] = x - (bd[i] ?? 0)
    else for (let i = 0, y = bd[0] ?? 0; i < n; i++) out[i] = (ad[i] ?? 0) - y
  },
  mul: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] ?? 0) * (bd[i] ?? 0)
    else if (layout === 'left') for (let i = 0, x = ad[0] ?? 0; i < n; i++) out[i] = x * (bd[i] ?? 0)
    else for (let i = 0, y = bd[0] ?? 0; i < n; i++) out[i] = (ad[i] ?? 0) * y
  },
  div: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] ?? 0) / (bd[i] ?? 0)
    else if (layout === 'left') for (let i = 0, x = ad[0] ?? 0; i < n; i++) out[i] = x / (bd[i] ?? 0)
    else for (let i = 0, y = bd[0] ?? 0; i < n; i++) out[i] = (ad[i] ?? 0) / y
  },
}

const fieldLoops64: Partial<
  Record<BinaryKernel, (out: Float64Array, ad: Float64Array, bd: Float64Array, layout: Layout) => void>
> = {
  add: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] as number) + (bd[i] as number)
    else if (layout === 'left') for (let i = 0, x = ad[0] as number; i < n; i++) out[i] = x + (bd[i] as number)
    else for (let i = 0, y = bd[0] as number; i < n; i++) out[i] = (ad[i] as number) + y
  },
  sub: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] as number) - (bd[i] as number)
    else if (layout === 'left') for (let i = 0, x = ad[0] as number; i < n; i++) out[i] = x - (bd[i] as number)
    else for (let i = 0, y = bd[0] as number; i < n; i++) out[i] = (ad[i] as number) - y
  },
  mul: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] as number) * (bd[i] as number)
    else if (layout === 'left') for (let i = 0, x = ad[0] as number; i < n; i++) out[i] = x * (bd[i] as number)
    else for (let i = 0, y = bd[0] as number; i < n; i++) out[i] = (ad[i] as number) * y
  },
  div: (out, ad, bd, layout) => {
    const n = out.length
    if (layout === 'same') for (let i = 0; i < n; i++) out[i] = (ad[i] as number) / (bd[i] as number)
    else if (layout === 'left') for (let i = 0, x = ad[0] as number; i < n; i++) out[i] = x / (bd[i] as number)
    else for (let i = 0, y = bd[0] as number; i < n; i++) out[i] = (ad[i] as number) / y
  },
}

export function binary<D extends DType>(op: BinaryKernel, a: Tensor<D>, b: Tensor<D>): Tensor<D> {
  assertSameDtype(a, b, op)
  if (op === 'tanhSlope' && a.data.length === b.data.length && a.dtype !== 'int32' && a.dtype !== 'bool') {
    // The slope of tanh reads x and tanh(x) of one shape, one pass; float32 rounds after every step, as the composition
    // stored it. Other layouts take the general path below (float64 arithmetic, rounded once at the store).
    const out = allocate(a.dtype, a.data.length)
    if (a.dtype === 'float32') for (let i = 0; i < out.length; i++) out[i] = tanhSlope32(a.data[i] ?? 0, b.data[i] ?? 0)
    else for (let i = 0; i < out.length; i++) out[i] = tanhSlope(a.data[i] ?? 0, b.data[i] ?? 0)
    return wrap(a.dtype, broadcastShapes(a.shape, b.shape), out)
  }
  // An int32 product is formed in 32 bits (`Math.imul`): a double holds it exactly only below 2^53, and the low bits of a
  // larger one are lost before the store wraps it (numpy's same-dtype int32 multiplication wraps modulo 2^32).
  if (op === 'mul' && a.dtype === 'int32') return map2(a, b, Math.imul, a.dtype)
  const shape = broadcastShapes(a.shape, b.shape)
  const size = sizeOf(shape)
  const layout = layoutOf(a, b, size)
  if (a.dtype === 'float64') {
    const out = binary64(op, a.data as Float64Array, b.data as Float64Array, a.shape, b.shape, shape, size, layout)
    if (out !== undefined) return wrap(a.dtype, shape, out as Storage<D>)
  } else {
    const loop = fieldLoops[op]
    if (loop !== undefined && layout !== null) {
      const out = allocate(a.dtype, size)
      loop(out, a.data, b.data, layout)
      return wrap(a.dtype, shape, out)
    }
    const row = Object.hasOwn(arithmeticRows, op) ? arithmeticRows[op as keyof typeof arithmeticRows] : undefined
    const plan = row === undefined || size === 0 ? null : planBroadcast(shape, [a.shape, b.shape])
    if (row !== undefined && plan !== null) {
      const out = allocate(a.dtype, size)
      runRows2(row, out, a.data, b.data, plan)
      return wrap(a.dtype, shape, out)
    }
  }
  return map2(a, b, binaryKernels[op], a.dtype)
}

/** The loops of {@link binary} for two float64 operands, or `undefined` where it takes the general path. */
function binary64(
  op: BinaryKernel,
  ad: Float64Array,
  bd: Float64Array,
  aShape: Shape,
  bShape: Shape,
  shape: Shape,
  size: number,
  layout: Layout | null,
): Float64Array | undefined {
  const loop = fieldLoops64[op]
  if (loop !== undefined && layout !== null) {
    const out = allocate('float64', size)
    loop(out, ad, bd, layout)
    return out
  }
  const rows = Object.hasOwn(arithmeticRows64, op) ? arithmeticRows64[op as keyof typeof arithmeticRows64] : undefined
  const row =
    rows ?? (Object.hasOwn(arithmeticRows, op) ? arithmeticRows[op as keyof typeof arithmeticRows] : undefined)
  const plan = row === undefined || size === 0 ? null : planBroadcast(shape, [aShape, bShape])
  if (row === undefined || plan === null) return undefined
  const out = allocate('float64', size)
  if (rows !== undefined) runRows2(rows, out, ad, bd, plan)
  else runRows2(row, out, ad, bd, plan)
  return out
}

export function compare(op: CompareKernel, a: Tensor, b: Tensor): Tensor<'bool'> {
  const shape = broadcastShapes(a.shape, b.shape)
  const size = sizeOf(shape)
  const plan = size === 0 ? null : planBroadcast(shape, [a.shape, b.shape])
  if (plan === null) return map2(a, b, compareKernels[op], 'bool')
  const out = allocate('bool', size)
  if (a.dtype === 'float64' && b.dtype === 'float64')
    runRows2(compareRows64[op], out, a.data as Float64Array, b.data as Float64Array, plan)
  else runRows2(compareRows[op], out, a.data, b.data, plan)
  return wrap('bool', shape, out)
}

export function where<D extends DType>(condition: Tensor<'bool'>, a: Tensor<D>, b: Tensor<D>): Tensor<D> {
  assertSameDtype(a, b, 'where')
  const shape = broadcastShapes(condition.shape, broadcastShapes(a.shape, b.shape))
  const size = sizeOf(shape)
  const plan = size === 0 ? null : planBroadcast(shape, [condition.shape, a.shape, b.shape])
  if (plan === null) return whereIndexed(condition, a, b)
  const out = allocate(a.dtype, size)
  if (a.dtype === 'float64')
    runRows3(whereRows64, out as Float64Array, condition.data, a.data as Float64Array, b.data as Float64Array, plan)
  else runRows3(whereRows, out, condition.data, a.data, b.data, plan)
  return wrap(a.dtype, shape, out)
}

/** The general `where`: an output-sized index map per operand (used when {@link where} has no layout for the shapes). */
export function whereIndexed<D extends DType>(condition: Tensor<'bool'>, a: Tensor<D>, b: Tensor<D>): Tensor<D> {
  assertSameDtype(a, b, 'where')
  const shape = broadcastShapes(condition.shape, broadcastShapes(a.shape, b.shape))
  const size = sizeOf(shape)
  const out = allocate(a.dtype, size)
  const sc = readStride(condition.data, size)
  const sa = readStride(a.data, size)
  const sb = readStride(b.data, size)
  if (sc !== null && sa !== null && sb !== null) {
    for (let i = 0; i < size; i++) out[i] = condition.data[i * sc] ? (a.data[i * sa] ?? 0) : (b.data[i * sb] ?? 0)
    return wrap(a.dtype, shape, out)
  }
  const ic = broadcastIndex(shape, condition.shape)
  const ia = broadcastIndex(shape, a.shape)
  const ib = broadcastIndex(shape, b.shape)
  for (let i = 0; i < out.length; i++) {
    out[i] = condition.data[ic[i] ?? 0] ? (a.data[ia[i] ?? 0] ?? 0) : (b.data[ib[i] ?? 0] ?? 0)
  }
  return wrap(a.dtype, shape, out)
}

export function cast<D extends DType>(x: Tensor, dtype: D): Tensor<D> {
  const out = allocate(dtype, x.data.length)
  if (dtype === 'int32') for (let i = 0; i < out.length; i++) out[i] = toInt32(x.data[i] ?? 0)
  // `Number(x !== 0)` stores the same 0 or 1 as `x !== 0 ? 1 : 0` without a branch (see `broadcast.ts`).
  else if (dtype === 'bool') for (let i = 0; i < out.length; i++) out[i] = Number(x.data[i] !== 0)
  else out.set(x.data)
  return wrap(dtype, x.shape, out)
}
