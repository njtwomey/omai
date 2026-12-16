// Fixed-shape loops for the steps of a replayed recording (compiled gradients): a few operations, each written by hand
// for inputs of one set of shapes, writing into storage of its own that the next call overwrites. Each gives what the
// library kernel gives, to the bit; where there is no loop (another dtype or backend) the recording calls the kernel.

import { pairwiseSumRange } from '../../base/index.ts'
import { broadcastIndex } from '../_cpu/_util.ts'
import type { BinaryKernel, CompareKernel, PredicateKernel, UnaryKernel } from '../backend.ts'
import { cpu } from '../cpu.ts'
import { allocate, type DType, type Storage } from '../dtype.ts'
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
const values = (xs: readonly Tensor[], i: number): Float64Array => (xs[i] as Tensor).data as Float64Array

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

/** The loops of the binary kernels that have one. */
export const fixedBinary: Partial<Record<BinaryKernel, Fixed<null>>> = {
  add: binary(addRows),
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

const greaterOrEqual: Fixed<null> = (xs) => {
  const a = at(xs, 0)
  const b = at(xs, 1)
  if (!doubles(a) || !doubles(b)) return null
  const shape = broadcastShapes(a.shape, b.shape)
  const out = allocate('bool', sizeOf(shape))
  const ia = broadcastIndex(shape, a.shape)
  const ib = broadcastIndex(shape, b.shape)
  return (now) => {
    const x = values(now, 0)
    const y = values(now, 1)
    for (let i = 0; i < out.length; i++)
      out[i] = Number((x[ia[i] as number] as number) >= (y[ib[i] as number] as number))
    return [tensorOf('bool', shape, out)]
  }
}

/** The loops of the comparisons that have one. */
export const fixedCompare: Partial<Record<CompareKernel, Fixed<null>>> = { ge: greaterOrEqual }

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

/** The loop of a sum over every axis: the backend's order of addition (pairwise from eight elements up). */
export const fixedSum: Fixed<{ readonly axes: readonly number[]; readonly keepDims: boolean }> = (xs, p) => {
  const x = at(xs, 0)
  if (!doubles(x) || x.shape.length === 0 || new Set(p.axes).size !== x.shape.length) return null
  const shape = p.keepDims ? x.shape.map(() => 1) : []
  const out = allocate('float64', 1)
  const n = x.data.length
  return (now) => {
    const data = values(now, 0)
    if (n >= 8) out[0] = pairwiseSumRange(data, 0, n)
    else {
      let total = 0
      for (let i = 0; i < n; i++) total += data[i] as number
      out[0] = total
    }
    return [tensorOf('float64', shape, out)]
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

/** The loop of `reshape`: the same data under another shape. */
export const fixedReshape: Fixed<{ readonly shape: Shape }> = (xs, p) =>
  at(xs, 0).backend === cpu ? (now) => [tensorOf(at(now, 0).dtype, p.shape, at(now, 0).data)] : null
