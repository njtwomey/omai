// Fixed-shape loops for the steps of a replayed recording (compiled gradients): a few operations, each written by hand
// for inputs of one set of shapes, writing into storage of its own that the next call overwrites. Each gives what the
// library kernel gives, to the bit; where there is no loop (another dtype or backend) the recording calls the kernel.

import { pairwiseSumRange } from '../../base/index.ts'
import { sigmoid, softplus } from '../_cpu/_scalar.ts'
import { broadcastIndex, lanes } from '../_cpu/_util.ts'
import { sigmoidSlope } from '../_cpu/elementwise.ts'
import { reducedBlock } from '../_cpu/reduce.ts'
import type { BinaryKernel, CompareKernel, PredicateKernel, UnaryKernel } from '../backend.ts'
import { cpu } from '../cpu.ts'
import { allocate, type DType, type Storage, toInt32 } from '../dtype.ts'
import type { FixedKernel } from '../primitive.ts'
import { broadcastShapes, type Shape, sizeOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'

/** What a primitive's `fixed` field is: the loop for one step, from its recorded inputs. */
export type Fixed<P> = (inputs: readonly Tensor[], params: P, constant: readonly boolean[]) => FixedKernel | null

// The same record, in the same order of keys, as the backend's own `wrap`, without its checks and its copy of the shape.
const tensorOf = <D extends DType>(dtype: D, shape: Shape, data: Storage<D>): Tensor<D> => ({
  kind: 'tensor',
  dtype,
  shape,
  data,
  backend: cpu,
})

const at = (xs: readonly Tensor[], i: number): Tensor => xs[i] as Tensor
const doubles = (x: Tensor): boolean => x.dtype === 'float64' && x.backend === cpu
// The dtypes a model's counts and tests have, beside float64.
const plain = (d: DType): boolean => d === 'float64' || d === 'int32' || d === 'bool'
const integersOrDoubles = (x: Tensor): boolean => (x.dtype === 'float64' || x.dtype === 'int32') && x.backend === cpu
type Numbers = Float64Array | Int32Array
const values = (xs: readonly Tensor[], i: number): Float64Array => (xs[i] as Tensor).data as Float64Array
const numbers = (xs: readonly Tensor[], i: number): Numbers => (xs[i] as Tensor).data as Numbers

// Binary operations with broadcasting: each operand is read through the map from the output's elements to its own.
type Rows2 = (o: Float64Array, a: Float64Array, ia: Int32Array, b: Float64Array, ib: Int32Array) => void

const addRows: Rows2 = (o, a, ia, b, ib) => {
  for (let i = 0; i < o.length; i++) o[i] = (a[ia[i] as number] as number) + (b[ib[i] as number] as number)
}
const subRows: Rows2 = (o, a, ia, b, ib) => {
  for (let i = 0; i < o.length; i++) o[i] = (a[ia[i] as number] as number) - (b[ib[i] as number] as number)
}
const mulRows: Rows2 = (o, a, ia, b, ib) => {
  for (let i = 0; i < o.length; i++) o[i] = (a[ia[i] as number] as number) * (b[ib[i] as number] as number)
}
const divRows: Rows2 = (o, a, ia, b, ib) => {
  for (let i = 0; i < o.length; i++) o[i] = (a[ia[i] as number] as number) / (b[ib[i] as number] as number)
}
const maxRows: Rows2 = (o, a, ia, b, ib) => {
  for (let i = 0; i < o.length; i++) {
    const x = a[ia[i] as number] as number
    const y = b[ib[i] as number] as number
    o[i] = Number.isNaN(x) || Number.isNaN(y) ? Number.NaN : Math.max(x, y)
  }
}
const minRows: Rows2 = (o, a, ia, b, ib) => {
  for (let i = 0; i < o.length; i++) {
    const x = a[ia[i] as number] as number
    const y = b[ib[i] as number] as number
    o[i] = Number.isNaN(x) || Number.isNaN(y) ? Number.NaN : Math.min(x, y)
  }
}
const maxShareRows: Rows2 = (o, a, ia, b, ib) => {
  for (let i = 0; i < o.length; i++) {
    const x = a[ia[i] as number] as number
    const y = b[ib[i] as number] as number
    o[i] = Number(x > y) + 0.5 * Number(x === y)
  }
}

const binary =
  (rows: Rows2): Fixed<null> =>
  (xs) => {
    const a = at(xs, 0)
    const b = at(xs, 1)
    if (!doubles(a) || !doubles(b)) return null
    const shape = broadcastShapes(a.shape, b.shape)
    const out = allocate('float64', sizeOf(shape))
    const ia = broadcastIndex(shape, a.shape)
    const ib = broadcastIndex(shape, b.shape)
    return (now) => {
      rows(out, values(now, 0), ia, values(now, 1), ib)
      return [tensorOf('float64', shape, out)]
    }
  }

// A sum of int32 (counts): the store wraps modulo 2^32, as the kernel's does.
const addIntegers: Fixed<null> = (xs) => {
  const a = at(xs, 0)
  const b = at(xs, 1)
  if (a.dtype !== 'int32' || b.dtype !== 'int32' || a.backend !== cpu || b.backend !== cpu) return null
  const shape = broadcastShapes(a.shape, b.shape)
  const out = allocate('int32', sizeOf(shape))
  const ia = broadcastIndex(shape, a.shape)
  const ib = broadcastIndex(shape, b.shape)
  return (now) => {
    const x = numbers(now, 0)
    const y = numbers(now, 1)
    for (let i = 0; i < out.length; i++) out[i] = (x[ia[i] as number] as number) + (y[ib[i] as number] as number)
    return [tensorOf('int32', shape, out)]
  }
}

const addDoubles = binary(addRows)

/** The loops of the binary kernels that have one. */
export const fixedBinary: Partial<Record<BinaryKernel, Fixed<null>>> = {
  add: (xs, p, constant) => (at(xs, 0).dtype === 'int32' ? addIntegers : addDoubles)(xs, p, constant),
  sub: binary(subRows),
  mul: binary(mulRows),
  div: binary(divRows),
  max: binary(maxRows),
  min: binary(minRows),
  maxShare: binary(maxShareRows),
}

type Rows1 = (o: Float64Array, a: Float64Array) => void

const negRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = -(a[i] as number)
}
const expRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = Math.exp(a[i] as number)
}
const logRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = Math.log(a[i] as number)
}
const log1pRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = Math.log1p(a[i] as number)
}
const tanhRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = Math.tanh(a[i] as number)
}
const sigmoidRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = sigmoid(a[i] as number)
}
const softplusRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = softplus(a[i] as number)
}
const sigmoidSlopeRows: Rows1 = (o, a) => {
  for (let i = 0; i < o.length; i++) o[i] = sigmoidSlope(a[i] as number)
}

const unary =
  (rows: Rows1): Fixed<null> =>
  (xs) => {
    const x = at(xs, 0)
    if (!doubles(x)) return null
    const out = allocate('float64', x.data.length)
    return (now) => {
      rows(out, values(now, 0))
      return [tensorOf('float64', x.shape, out)]
    }
  }

/** The loops of the unary kernels that have one. */
export const fixedUnary: Partial<Record<UnaryKernel, Fixed<null>>> = {
  neg: unary(negRows),
  exp: unary(expRows),
  log: unary(logRows),
  log1p: unary(log1pRows),
  tanh: unary(tanhRows),
  sigmoid: unary(sigmoidRows),
  softplus: unary(softplusRows),
  sigmoidSlope: unary(sigmoidSlopeRows),
}

type Test = (o: Uint8Array, a: Float64Array) => void

const predicate =
  (rows: Test): Fixed<null> =>
  (xs) => {
    const x = at(xs, 0)
    if (!doubles(x)) return null
    const out = allocate('bool', x.data.length)
    return (now) => {
      rows(out, values(now, 0))
      return [tensorOf('bool', x.shape, out)]
    }
  }

/** The loops of the predicates that have one. */
export const fixedPredicate: Partial<Record<PredicateKernel, Fixed<null>>> = {
  isnan: predicate((o, a) => {
    for (let i = 0; i < o.length; i++) o[i] = Number(Number.isNaN(a[i] as number))
  }),
  isfinite: predicate((o, a) => {
    for (let i = 0; i < o.length; i++) o[i] = Number(Number.isFinite(a[i] as number))
  }),
}

type Tests2 = (o: Uint8Array, a: Numbers, ia: Int32Array, b: Numbers, ib: Int32Array) => void

const comparison =
  (rows: Tests2): Fixed<null> =>
  (xs) => {
    const a = at(xs, 0)
    const b = at(xs, 1)
    if (!integersOrDoubles(a) || !integersOrDoubles(b)) return null
    const shape = broadcastShapes(a.shape, b.shape)
    const out = allocate('bool', sizeOf(shape))
    const ia = broadcastIndex(shape, a.shape)
    const ib = broadcastIndex(shape, b.shape)
    return (now) => {
      rows(out, numbers(now, 0), ia, numbers(now, 1), ib)
      return [tensorOf('bool', shape, out)]
    }
  }

/** The loops of the comparisons that have one. */
export const fixedCompare: Partial<Record<CompareKernel, Fixed<null>>> = {
  eq: comparison((o, a, ia, b, ib) => {
    for (let i = 0; i < o.length; i++) o[i] = Number((a[ia[i] as number] as number) === (b[ib[i] as number] as number))
  }),
  ne: comparison((o, a, ia, b, ib) => {
    for (let i = 0; i < o.length; i++) o[i] = Number((a[ia[i] as number] as number) !== (b[ib[i] as number] as number))
  }),
  lt: comparison((o, a, ia, b, ib) => {
    for (let i = 0; i < o.length; i++) o[i] = Number((a[ia[i] as number] as number) < (b[ib[i] as number] as number))
  }),
  gt: comparison((o, a, ia, b, ib) => {
    for (let i = 0; i < o.length; i++) o[i] = Number((a[ia[i] as number] as number) > (b[ib[i] as number] as number))
  }),
  ge: comparison((o, a, ia, b, ib) => {
    for (let i = 0; i < o.length; i++) o[i] = Number((a[ia[i] as number] as number) >= (b[ib[i] as number] as number))
  }),
}

/** The loop of `cast` between float64, int32 and bool. */
export const fixedCast: Fixed<{ readonly dtype: DType }> = (xs, p) => {
  const x = at(xs, 0)
  const { dtype } = p
  if (x.backend !== cpu || !plain(x.dtype) || !plain(dtype)) return null
  const out = allocate(dtype, x.data.length)
  return (now) => {
    const data = at(now, 0).data as ArrayLike<number>
    if (dtype === 'int32') for (let i = 0; i < out.length; i++) out[i] = toInt32(data[i] as number)
    else if (dtype === 'bool') for (let i = 0; i < out.length; i++) out[i] = Number(data[i] !== 0)
    else out.set(data)
    return [tensorOf(dtype, x.shape, out)]
  }
}

/** The loop of `where`. */
export const fixedWhere: Fixed<null> = (xs) => {
  const c = at(xs, 0)
  const a = at(xs, 1)
  const b = at(xs, 2)
  if (c.dtype !== 'bool' || c.backend !== cpu || !doubles(a) || !doubles(b)) return null
  const shape = broadcastShapes(c.shape, broadcastShapes(a.shape, b.shape))
  const out = allocate('float64', sizeOf(shape))
  const ic = broadcastIndex(shape, c.shape)
  const ia = broadcastIndex(shape, a.shape)
  const ib = broadcastIndex(shape, b.shape)
  return (now) => {
    const test = at(now, 0).data
    const x = values(now, 1)
    const y = values(now, 2)
    for (let i = 0; i < out.length; i++) {
      out[i] = test[ic[i] as number] ? (x[ia[i] as number] as number) : (y[ib[i] as number] as number)
    }
    return [tensorOf('float64', shape, out)]
  }
}

/**
 * The loop of a sum over adjacent axes, every axis among them, in the backend's order of addition: pairwise along a
 * contiguous float64 lane of eight elements or more, in storage order otherwise.
 */
export const fixedSum: Fixed<{ readonly axes: readonly number[]; readonly keepDims: boolean }> = (xs, p) => {
  const x = at(xs, 0)
  if (!integersOrDoubles(x)) return null
  const block = reducedBlock(x.shape, p.axes)
  if (block === null) return null
  const { outer, n, inner } = block
  const reduced = new Set(p.axes)
  const kept = x.shape.map((d, axis) => (reduced.has(axis) ? 1 : d))
  const shape = p.keepDims ? kept : x.shape.filter((_, axis) => !reduced.has(axis))
  // Added up in doubles, as the kernel adds; an int32 result is stored from them.
  const total = allocate('float64', outer * inner)
  const out = x.dtype === 'int32' ? allocate('int32', total.length) : total
  const pairwise = x.dtype === 'float64' && inner === 1 && n >= 8
  return (now) => {
    const data = numbers(now, 0)
    if (pairwise) for (let o = 0; o < outer; o++) total[o] = pairwiseSumRange(data as Float64Array, o * n, n)
    else {
      total.fill(0)
      for (let o = 0; o < outer; o++) {
        for (let i = 0; i < n; i++) {
          const from = (o * n + i) * inner
          for (let k = 0; k < inner; k++)
            total[o * inner + k] = (total[o * inner + k] as number) + (data[from + k] as number)
        }
      }
    }
    if (out !== total) out.set(total)
    return [tensorOf(x.dtype, shape, out)]
  }
}

/** The loop of `cumsum`: the running sums along one axis, forward or reverse. */
export const fixedCumsum: Fixed<{ readonly axis: number; readonly reverse: boolean }> = (xs, p) => {
  const x = at(xs, 0)
  if (!doubles(x)) return null
  const { outer, n, inner } = lanes(x.shape, p.axis)
  const out = allocate('float64', x.data.length)
  const start = p.reverse ? (n - 1) * inner : 0
  const step = p.reverse ? -inner : inner
  return (now) => {
    const data = values(now, 0)
    for (let o = 0; o < outer; o++) {
      const first = o * n * inner + start
      for (let k = 0; k < inner; k++) {
        let total = 0
        for (let i = 0, j = first + k; i < n; i++, j += step) {
          total += data[j] as number
          out[j] = total
        }
      }
    }
    return [tensorOf('float64', x.shape, out)]
  }
}

// A movement of data is a table of positions, found by running the backend's own kernel on an array of positions.
const positionsOf = (shape: Shape): Tensor => {
  const out = allocate('float64', sizeOf(shape))
  for (let i = 0; i < out.length; i++) out[i] = i
  return tensorOf('float64', shape, out)
}
const tableOf = (positions: Tensor): Int32Array => cpu.cast(positions, 'int32').data as Int32Array

// Each element of the result is one element of the input.
function gather(x: Tensor, moved: (positions: Tensor) => Tensor): FixedKernel | null {
  if (!doubles(x)) return null
  const source = moved(positionsOf(x.shape))
  const table = tableOf(source)
  const out = allocate('float64', table.length)
  return (now) => {
    const data = values(now, 0)
    for (let i = 0; i < out.length; i++) out[i] = data[table[i] as number] as number
    return [tensorOf('float64', source.shape, out)]
  }
}

// Each element of the input is added to one element of a result of zeros, in the input's order.
function scatter(table: Int32Array, shape: Shape): FixedKernel {
  const out = allocate('float64', sizeOf(shape))
  return (now) => {
    const data = values(now, 0)
    out.fill(0)
    for (let i = 0; i < table.length; i++) {
      const to = table[i] as number
      out[to] = (out[to] as number) + (data[i] as number)
    }
    return [tensorOf('float64', shape, out)]
  }
}

/** The loop of `slice`. */
export const fixedSlice: Fixed<{
  readonly starts: readonly number[]
  readonly stops: readonly number[]
  readonly steps: readonly number[]
}> = (xs, p) => gather(at(xs, 0), (positions) => cpu.slice(positions, p.starts, p.stops, p.steps))

/** The loop of `sliceScatter`, the adjoint of `slice`. */
export const fixedSliceScatter: Fixed<{
  readonly shape: Shape
  readonly starts: readonly number[]
  readonly steps: readonly number[]
}> = (xs, p) => {
  const g = at(xs, 0)
  if (!doubles(g)) return null
  const stops = p.starts.map((s, i) => s + (g.shape[i] ?? 0) * (p.steps[i] ?? 1))
  return scatter(tableOf(cpu.slice(positionsOf(p.shape), p.starts, stops, p.steps)), p.shape)
}

/** The loop of `take` at indices the recording holds fixed. */
export const fixedTake: Fixed<{ readonly axis: number }> = (xs, p, constant) =>
  constant[1] === true
    ? gather(at(xs, 0), (positions) => cpu.take(positions, at(xs, 1).data as Int32Array, p.axis))
    : null

/** The loop of `takeScatter` of a vector at indices the recording holds fixed. */
export const fixedTakeScatter: Fixed<{ readonly axis: number; readonly size: number }> = (xs, p, constant) =>
  constant[1] === true && doubles(at(xs, 0)) && at(xs, 0).shape.length === 1
    ? scatter(at(xs, 1).data as Int32Array, [p.size])
    : null

/** The loop of `transpose`. */
export const fixedTranspose: Fixed<{ readonly perm: readonly number[] }> = (xs, p) =>
  gather(at(xs, 0), (positions) => cpu.transpose(positions, p.perm))

/** The loop of `broadcastTo`. */
export const fixedBroadcastTo: Fixed<{ readonly shape: Shape }> = (xs, p) =>
  gather(at(xs, 0), (positions) => cpu.broadcastTo(positions, p.shape))

// Copies `count` elements of `from`, starting at `start`, into `to` from `into`.
const copy = (to: Float64Array, into: number, from: Float64Array, start: number, count: number): void => {
  for (let i = 0; i < count; i++) to[into + i] = from[start + i] as number
}

/** The loop of `concat`. */
export const fixedConcat: Fixed<{ readonly axis: number }> = (xs, p) => {
  if (xs.length === 0 || !xs.every(doubles)) return null
  const first = at(xs, 0).shape
  const outer = sizeOf(first.slice(0, p.axis))
  const blocks = xs.map((x) => sizeOf(x.shape.slice(p.axis)))
  const total = xs.reduce((sum, x) => sum + (x.shape[p.axis] ?? 0), 0)
  const shape = first.map((d, axis) => (axis === p.axis ? total : d))
  const out = allocate('float64', sizeOf(shape))
  return (now) => {
    let into = 0
    for (let o = 0; o < outer; o++) {
      for (let k = 0; k < blocks.length; k++) {
        const block = blocks[k] as number
        copy(out, into, values(now, k), o * block, block)
        into += block
      }
    }
    return [tensorOf('float64', shape, out)]
  }
}

/** The loop of `split`. */
export const fixedSplit: Fixed<{ readonly axis: number; readonly sizes: readonly number[] }> = (xs, p) => {
  const x = at(xs, 0)
  if (!doubles(x)) return null
  const { outer, n, inner } = lanes(x.shape, p.axis)
  let offset = 0
  const parts = p.sizes.map((size) => {
    const shape = x.shape.map((d, axis) => (axis === p.axis ? size : d))
    const part = { shape, out: allocate('float64', sizeOf(shape)), from: offset * inner, block: size * inner }
    offset += size
    return part
  })
  return (now) => {
    const data = values(now, 0)
    return parts.map(({ shape, out, from, block }) => {
      for (let o = 0; o < outer; o++) copy(out, o * block, data, o * n * inner + from, block)
      return tensorOf('float64', shape, out)
    })
  }
}

/** The loop of `reshape`: the same data under another shape. */
export const fixedReshape: Fixed<{ readonly shape: Shape }> = (xs, p) =>
  at(xs, 0).backend === cpu ? (now) => [tensorOf(at(now, 0).dtype, p.shape, at(now, 0).data)] : null
