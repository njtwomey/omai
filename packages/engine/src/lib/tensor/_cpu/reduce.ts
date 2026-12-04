import { OmaiError } from '../../base/index.ts'
import type { ReduceKernel } from '../backend.ts'
import { allocate, type DType, type Storage } from '../dtype.ts'
import { sizeOf, stridesOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { lanes, mergeAxes, nextRow, wrap } from './_util.ts'

/**
 * The reduced axes as one block of outer, reduced and inner extents (flat index `(o * n + i) * inner + k`), when they are
 * adjacent; `null` for a set with a gap (`[0, 2]`), which keeps the strided walk.
 */
function reducedBlock(
  shape: readonly number[],
  axes: readonly number[],
): { readonly outer: number; readonly n: number; readonly inner: number } | null {
  const lo = Math.min(...axes)
  const hi = Math.max(...axes)
  if (axes.length === 0 || lo < 0 || hi >= shape.length || hi - lo + 1 !== new Set(axes).size) return null
  return { outer: sizeOf(shape.slice(0, lo)), n: sizeOf(shape.slice(lo, hi + 1)), inner: sizeOf(shape.slice(hi + 1)) }
}

/**
 * The reductions over a block of adjacent axes, as plain loops per operation (no closure per element). Every output takes its
 * elements in ascending storage order from the identity, as the strided walk does, so sums and products are bit-identical to
 * it; the maximum and minimum are order-free (NaN propagates, +0 beats -0), so a row is reduced with four running values.
 */
function reduceLanes(
  op: ReduceKernel,
  data: ArrayLike<number>,
  outer: number,
  n: number,
  inner: number,
  acc: Float64Array,
): void {
  if (inner === 1) {
    for (let o = 0; o < outer; o++) {
      const base = o * n
      if (op === 'sum') {
        let a = 0
        for (let j = 0; j < n; j++) a += data[base + j] as number
        acc[o] = a
      } else if (op === 'prod') {
        let a = 1
        for (let j = 0; j < n; j++) a *= data[base + j] as number
        acc[o] = a
      } else if (op === 'max') {
        let a = -Infinity
        let b = -Infinity
        let c = -Infinity
        let d = -Infinity
        let j = 0
        for (; j + 3 < n; j += 4) {
          a = Math.max(a, data[base + j] as number)
          b = Math.max(b, data[base + j + 1] as number)
          c = Math.max(c, data[base + j + 2] as number)
          d = Math.max(d, data[base + j + 3] as number)
        }
        for (; j < n; j++) a = Math.max(a, data[base + j] as number)
        acc[o] = Math.max(Math.max(a, b), Math.max(c, d))
      } else {
        let a = Infinity
        let b = Infinity
        let c = Infinity
        let d = Infinity
        let j = 0
        for (; j + 3 < n; j += 4) {
          a = Math.min(a, data[base + j] as number)
          b = Math.min(b, data[base + j + 1] as number)
          c = Math.min(c, data[base + j + 2] as number)
          d = Math.min(d, data[base + j + 3] as number)
        }
        for (; j < n; j++) a = Math.min(a, data[base + j] as number)
        acc[o] = Math.min(Math.min(a, b), Math.min(c, d))
      }
    }
    return
  }
  for (let o = 0; o < outer; o++) {
    const dst = o * inner
    for (let i = 0; i < n; i++) {
      const src = (o * n + i) * inner
      if (op === 'sum')
        for (let k = 0; k < inner; k++) acc[dst + k] = (acc[dst + k] as number) + (data[src + k] as number)
      else if (op === 'prod')
        for (let k = 0; k < inner; k++) acc[dst + k] = (acc[dst + k] as number) * (data[src + k] as number)
      else if (op === 'max')
        for (let k = 0; k < inner; k++) acc[dst + k] = Math.max(acc[dst + k] as number, data[src + k] as number)
      else for (let k = 0; k < inner; k++) acc[dst + k] = Math.min(acc[dst + k] as number, data[src + k] as number)
    }
  }
}

/** {@link reduceLanes} again, for float64 storage only (see `broadcast.ts` for why a copy). */
function reduceLanes64(
  op: ReduceKernel,
  data: Float64Array,
  outer: number,
  n: number,
  inner: number,
  acc: Float64Array,
): void {
  if (inner === 1) {
    for (let o = 0; o < outer; o++) {
      const base = o * n
      if (op === 'sum') {
        let a = 0
        for (let j = 0; j < n; j++) a += data[base + j] as number
        acc[o] = a
      } else if (op === 'prod') {
        let a = 1
        for (let j = 0; j < n; j++) a *= data[base + j] as number
        acc[o] = a
      } else if (op === 'max') {
        let a = -Infinity
        let b = -Infinity
        let c = -Infinity
        let d = -Infinity
        let j = 0
        for (; j + 3 < n; j += 4) {
          a = Math.max(a, data[base + j] as number)
          b = Math.max(b, data[base + j + 1] as number)
          c = Math.max(c, data[base + j + 2] as number)
          d = Math.max(d, data[base + j + 3] as number)
        }
        for (; j < n; j++) a = Math.max(a, data[base + j] as number)
        acc[o] = Math.max(Math.max(a, b), Math.max(c, d))
      } else {
        let a = Infinity
        let b = Infinity
        let c = Infinity
        let d = Infinity
        let j = 0
        for (; j + 3 < n; j += 4) {
          a = Math.min(a, data[base + j] as number)
          b = Math.min(b, data[base + j + 1] as number)
          c = Math.min(c, data[base + j + 2] as number)
          d = Math.min(d, data[base + j + 3] as number)
        }
        for (; j < n; j++) a = Math.min(a, data[base + j] as number)
        acc[o] = Math.min(Math.min(a, b), Math.min(c, d))
      }
    }
    return
  }
  for (let o = 0; o < outer; o++) {
    const dst = o * inner
    for (let i = 0; i < n; i++) {
      const src = (o * n + i) * inner
      if (op === 'sum')
        for (let k = 0; k < inner; k++) acc[dst + k] = (acc[dst + k] as number) + (data[src + k] as number)
      else if (op === 'prod')
        for (let k = 0; k < inner; k++) acc[dst + k] = (acc[dst + k] as number) * (data[src + k] as number)
      else if (op === 'max')
        for (let k = 0; k < inner; k++) acc[dst + k] = Math.max(acc[dst + k] as number, data[src + k] as number)
      else for (let k = 0; k < inner; k++) acc[dst + k] = Math.min(acc[dst + k] as number, data[src + k] as number)
    }
  }
}

const identity: Record<ReduceKernel, number> = { sum: 0, prod: 1, max: -Infinity, min: Infinity }
/**
 * The reductions the blocks of adjacent axes do not cover: reduced axes with a gap (`[0, 2]`), no reduced axes, a 0-d tensor,
 * and the product of int32 values (`imul`: the product wraps modulo 2^32 at every step, which a double accumulator would
 * not). `strides` are the output's strides on the kept axes and 0 on the reduced ones, so the walk over the input rows lands
 * on the accumulator of each element's output. Axes are merged where the walk allows and the last one is a plain loop: a
 * fold into one accumulator when it is a reduced axis, an element-wise combine into a run of accumulators when it is a kept
 * one. Every output takes its elements in ascending storage order from the identity, as the walk with a callback per
 * element did, so sums and products are bit-identical to it (the maximum and minimum are order-free: NaN propagates, +0
 * beats -0).
 */
function foldStrided(
  op: ReduceKernel,
  imul: boolean,
  data: Float64Array,
  shape: readonly number[],
  strides: readonly number[],
  acc: Float64Array,
): void {
  const size = sizeOf(shape)
  if (size === 0) return
  const { extents, steps } = mergeAxes(shape, strides)
  const last = extents.length - 1
  const n = extents[last] ?? 1
  const step = steps[last] ?? 0
  const counter = new Array<number>(Math.max(last, 0)).fill(0)
  let offset = 0
  for (let i = 0; i < size; i += n) {
    if (step === 0) {
      let s = acc[offset] as number
      if (imul) for (let k = 0; k < n; k++) s = Math.imul(s, data[i + k] as number)
      else if (op === 'sum') for (let k = 0; k < n; k++) s += data[i + k] as number
      else if (op === 'prod') for (let k = 0; k < n; k++) s *= data[i + k] as number
      else if (op === 'max') for (let k = 0; k < n; k++) s = Math.max(s, data[i + k] as number)
      else for (let k = 0; k < n; k++) s = Math.min(s, data[i + k] as number)
      acc[offset] = s
    } else if (imul) {
      for (let k = 0, o = offset; k < n; k++, o += step) acc[o] = Math.imul(acc[o] as number, data[i + k] as number)
    } else if (op === 'sum') {
      for (let k = 0, o = offset; k < n; k++, o += step) acc[o] = (acc[o] as number) + (data[i + k] as number)
    } else if (op === 'prod') {
      for (let k = 0, o = offset; k < n; k++, o += step) acc[o] = (acc[o] as number) * (data[i + k] as number)
    } else if (op === 'max') {
      for (let k = 0, o = offset; k < n; k++, o += step) acc[o] = Math.max(acc[o] as number, data[i + k] as number)
    } else {
      for (let k = 0, o = offset; k < n; k++, o += step) acc[o] = Math.min(acc[o] as number, data[i + k] as number)
    }
    offset += nextRow(counter, extents, steps)
  }
}

export function reduce<D extends DType>(
  op: ReduceKernel,
  x: Tensor<D>,
  axes: readonly number[],
  keepDims: boolean,
): Tensor<D> {
  const reduced = new Set(axes)
  // max and min have no identity in the dtype: an empty reduction with outputs to fill is numpy's ValueError.
  if ((op === 'max' || op === 'min') && x.data.length === 0 && sizeOf(x.shape.filter((_, a) => !reduced.has(a))) > 0) {
    throw new OmaiError('value', `${op}: cannot reduce a zero-length axis (no identity)`, { shape: x.shape })
  }
  const keptShape = x.shape.map((n, axis) => (reduced.has(axis) ? 1 : n))
  const outShape = keepDims ? keptShape : x.shape.filter((_, axis) => !reduced.has(axis))
  // Accumulate in float64: integer storage cannot hold the +-Infinity identities of max and min.
  const acc = allocate('float64', sizeOf(outShape)).fill(identity[op])
  const block = reducedBlock(x.shape, axes)
  // An int32 product wraps modulo 2^32 at every step (`Math.imul`): a double accumulator would lose the low bits past 2^53.
  const imul = op === 'prod' && x.dtype === 'int32'
  if (block !== null && !imul) {
    // Adjacent reduced axes (the first k, the last k, or a block in the middle): plain loops per operation.
    if (x.data instanceof Float64Array) reduceLanes64(op, x.data, block.outer, block.n, block.inner, acc)
    else reduceLanes(op, x.data, block.outer, block.n, block.inner, acc)
  } else {
    // A gap between the reduced axes, none at all (every output is its one element folded into the identity: a sum turns -0
    // into 0 + -0 = +0), or an int32 product: the rows of the input with the output's strides on kept axes and zero on reduced
    // ones. The other dtypes are widened first (exactly), so the one loop only ever sees float64 storage.
    const strides = stridesOf(keptShape).map((s, axis) => (reduced.has(axis) ? 0 : s))
    foldStrided(op, imul, x.data instanceof Float64Array ? x.data : new Float64Array(x.data), x.shape, strides, acc)
  }
  // A float64 result is the accumulator itself; other dtypes store it into their own storage.
  if (x.dtype === 'float64') return wrap(x.dtype, outShape, acc as Storage<D>)
  const out = allocate(x.dtype, acc.length)
  for (let i = 0; i < acc.length; i++) out[i] = acc[i] ?? 0
  return wrap(x.dtype, outShape, out)
}

/**
 * `log(sum(exp(x)))` over a block of adjacent axes of a float64 tensor, fused: a maximum pass, then one pass of `exp(x - shift)`
 * summed in storage order from zero, then `log(sum) + shift`, with the shift the maximum where it is finite and 0 where it is
 * not (all `-Infinity`, a `+Infinity` or a NaN). It is the arithmetic of the composition `ops/reduce.ts` otherwise builds from
 * `max`, `sub`, `exp`, `sum`, `log` and `add`, bit for bit, in two passes and one allocation. `undefined` where the fused loop does not apply
 * (another dtype, axes with a gap, an empty reduction), and the caller composes the operations instead.
 */
export function logsumexp(x: Tensor, axes: readonly number[], keepDims: boolean): Tensor | undefined {
  if (x.dtype !== 'float64') return undefined
  const block = reducedBlock(x.shape, axes)
  if (block === null || block.n === 0) return undefined
  const { outer, n, inner } = block
  const data = x.data as Float64Array
  const out = allocate('float64', outer * inner)
  if (inner === 1) {
    for (let o = 0; o < outer; o++) {
      const base = o * n
      let a = -Infinity
      let b = -Infinity
      let c = -Infinity
      let d = -Infinity
      let j = 0
      for (; j + 3 < n; j += 4) {
        a = Math.max(a, data[base + j] as number)
        b = Math.max(b, data[base + j + 1] as number)
        c = Math.max(c, data[base + j + 2] as number)
        d = Math.max(d, data[base + j + 3] as number)
      }
      for (; j < n; j++) a = Math.max(a, data[base + j] as number)
      const top = Math.max(Math.max(a, b), Math.max(c, d))
      const shift = Number.isFinite(top) ? top : 0
      let total = 0
      for (let i = 0; i < n; i++) total += Math.exp((data[base + i] as number) - shift)
      out[o] = Math.log(total) + shift
    }
  } else {
    const shift = new Float64Array(inner)
    const total = new Float64Array(inner)
    for (let o = 0; o < outer; o++) {
      shift.fill(-Infinity)
      total.fill(0)
      for (let i = 0; i < n; i++) {
        const src = (o * n + i) * inner
        for (let k = 0; k < inner; k++) shift[k] = Math.max(shift[k] as number, data[src + k] as number)
      }
      for (let k = 0; k < inner; k++) if (!Number.isFinite(shift[k])) shift[k] = 0
      for (let i = 0; i < n; i++) {
        const src = (o * n + i) * inner
        for (let k = 0; k < inner; k++)
          total[k] = (total[k] as number) + Math.exp((data[src + k] as number) - (shift[k] as number))
      }
      for (let k = 0; k < inner; k++) out[o * inner + k] = Math.log(total[k] as number) + (shift[k] as number)
    }
  }
  const reduced = new Set(axes)
  const shape = keepDims ? x.shape.map((m, a) => (reduced.has(a) ? 1 : m)) : x.shape.filter((_, a) => !reduced.has(a))
  return wrap('float64', shape, out)
}

/**
 * The gradient of `logsumexp` over a block of adjacent axes of a float64 tensor for a cotangent `g` (the reduced axes kept),
 * fused: per lane the maximum, the shift (the maximum where it is finite, else 0), `e = exp(x - shift)` stored and summed in
 * storage order from zero, then `(g / s) e` in place: the arithmetic of the composition in `ops/reduce.ts` (`div`, `mul` over
 * `exp`, `sub`, `sum`), bit for bit, in one allocation. A lane whose maximum is +Infinity takes the limit of the softmax:
 * `g / k` at its k infinite entries, `g` at a NaN, 0 elsewhere. `undefined` for another dtype or axes with a gap.
 */
export function logsumexpGrad(x: Tensor, g: Tensor, axes: readonly number[]): Tensor | undefined {
  if (x.dtype !== 'float64' || g.dtype !== 'float64') return undefined
  const block = reducedBlock(x.shape, axes)
  if (block === null) return undefined
  const { outer, n, inner } = block
  if (g.data.length !== outer * inner) return undefined
  const data = x.data as Float64Array
  const gd = g.data as Float64Array
  const res = allocate('float64', data.length)
  for (let o = 0; o < outer; o++) {
    for (let k = 0; k < inner; k++) {
      const scale = gd[o * inner + k] as number
      let top = -Infinity
      for (let i = 0; i < n; i++) top = Math.max(top, data[(o * n + i) * inner + k] as number)
      let count = 0
      // +Infinity or NaN: the lane may hold +Infinity.
      if (!(top < Infinity)) for (let i = 0; i < n; i++) if (data[(o * n + i) * inner + k] === Infinity) count++
      if (count > 0) {
        for (let i = 0; i < n; i++) {
          const at = (o * n + i) * inner + k
          const v = data[at] as number
          res[at] = v === Infinity ? scale / count : Number.isNaN(v) ? scale : 0
        }
        continue
      }
      const shift = Number.isFinite(top) ? top : 0
      let total = 0
      for (let i = 0; i < n; i++) {
        const at = (o * n + i) * inner + k
        const e = Math.exp((data[at] as number) - shift)
        res[at] = e
        total += e
      }
      const q = scale / total
      for (let i = 0; i < n; i++) {
        const at = (o * n + i) * inner + k
        res[at] = q * (res[at] as number)
      }
    }
  }
  return wrap('float64', x.shape, res)
}

/**
 * `softmax` along one axis of a float64 tensor, fused: per lane the maximum, the shift (the maximum where it is finite, 0
 * where it is not: all `-Infinity`, a `+Infinity` or a NaN), `exp(x - shift)` stored and summed in storage order from
 * zero, then each divided by the sum. It is the arithmetic of the composition `ops/reduce.ts` otherwise builds from `max`,
 * `isfinite`, `where`, `sub`, `exp`, `sum` and `div`, bit for bit, in one allocation. `undefined` where the fused loop
 * does not apply (another dtype, an empty axis), and the caller composes the operations instead.
 */
export function softmax(x: Tensor, axis: number): Tensor | undefined {
  if (x.dtype !== 'float64') return undefined
  const { outer, n, inner } = lanes(x.shape, axis)
  if (n === 0) return undefined
  const data = x.data as Float64Array
  const out = allocate('float64', data.length)
  if (inner === 1) {
    for (let o = 0; o < outer; o++) {
      const base = o * n
      let top = -Infinity
      for (let j = 0; j < n; j++) top = Math.max(top, data[base + j] as number)
      const shift = Number.isFinite(top) ? top : 0
      let total = 0
      for (let j = 0; j < n; j++) {
        const e = Math.exp((data[base + j] as number) - shift)
        out[base + j] = e
        total += e
      }
      for (let j = 0; j < n; j++) out[base + j] = (out[base + j] as number) / total
    }
  } else {
    const shift = new Float64Array(inner)
    const total = new Float64Array(inner)
    for (let o = 0; o < outer; o++) {
      shift.fill(-Infinity)
      total.fill(0)
      for (let i = 0; i < n; i++) {
        const src = (o * n + i) * inner
        for (let k = 0; k < inner; k++) shift[k] = Math.max(shift[k] as number, data[src + k] as number)
      }
      for (let k = 0; k < inner; k++) if (!Number.isFinite(shift[k])) shift[k] = 0
      for (let i = 0; i < n; i++) {
        const src = (o * n + i) * inner
        for (let k = 0; k < inner; k++) {
          const e = Math.exp((data[src + k] as number) - (shift[k] as number))
          out[src + k] = e
          total[k] = (total[k] as number) + e
        }
      }
      for (let i = 0; i < n; i++) {
        const src = (o * n + i) * inner
        for (let k = 0; k < inner; k++) out[src + k] = (out[src + k] as number) / (total[k] as number)
      }
    }
  }
  return wrap('float64', x.shape, out)
}

export function argReduce(op: 'max' | 'min', x: Tensor, axis: number, keepDims: boolean): Tensor<'int32'> {
  const { outer, n, inner } = lanes(x.shape, axis)
  if (n === 0 && outer * inner > 0) throw new OmaiError('value', `arg${op}: cannot reduce a zero-length axis`)
  const out = allocate('int32', outer * inner)
  const data = x.data
  if (inner === 1) {
    // Along the last axis: one running extreme per row, no strided index (the same first-NaN and first-extreme rules as below).
    for (let o = 0; o < outer; o++) {
      const base = o * n
      let best = 0
      let bestValue = data[base] as number
      if (!Number.isNaN(bestValue)) {
        if (op === 'max') {
          for (let i = 1; i < n; i++) {
            const v = data[base + i] as number
            if (v > bestValue) {
              best = i
              bestValue = v
            } else if (Number.isNaN(v)) {
              best = i
              break
            }
          }
        } else {
          for (let i = 1; i < n; i++) {
            const v = data[base + i] as number
            if (v < bestValue) {
              best = i
              bestValue = v
            } else if (Number.isNaN(v)) {
              best = i
              break
            }
          }
        }
      }
      out[o] = best
    }
    const kept = keepDims ? x.shape.map((s, a) => (a === axis ? 1 : s)) : x.shape.filter((_, a) => a !== axis)
    return wrap('int32', kept, out)
  }
  for (let o = 0; o < outer; o++) {
    for (let k = 0; k < inner; k++) {
      let best = 0
      let bestValue = x.data[o * n * inner + k] ?? Number.NaN
      for (let i = 1; i < n && !Number.isNaN(bestValue); i++) {
        const v = x.data[(o * n + i) * inner + k] ?? Number.NaN
        // NaN wins (numpy returns the first NaN); otherwise the first extreme value.
        if (Number.isNaN(v) || (op === 'max' ? v > bestValue : v < bestValue)) {
          best = i
          bestValue = v
        }
      }
      out[o * inner + k] = best
    }
  }
  const shape = keepDims ? x.shape.map((s, a) => (a === axis ? 1 : s)) : x.shape.filter((_, a) => a !== axis)
  return wrap('int32', shape, out)
}

/**
 * Cumulative sums and products along an axis. Every lane runs from the identity in scan order (`reverse` from the end), so
 * the first output is `0 + x` or `1 * x` and each later one the previous running value combined with its element. The loops go
 * row by row through the storage (a lane's step `i` is a whole row of `inner` running values), one loop per operation.
 * Float64 reads the running values back from the previous output row, which holds them exactly; float32, int32 and bool
 * storage rounds or wraps what it stores, so they keep the running values in a float64 row (an int32 product wraps at every
 * step, as in `reduce`).
 */
export function scan<D extends DType>(op: 'sum' | 'prod', x: Tensor<D>, axis: number, reverse: boolean): Tensor<D> {
  const { outer, n, inner } = lanes(x.shape, axis)
  const out = allocate(x.dtype, x.data.length)
  if (n === 0 || inner === 0) return wrap(x.dtype, x.shape, out)
  // The offset of a lane's first row in scan order, and the step from one row to the next.
  const start = reverse ? (n - 1) * inner : 0
  const step = reverse ? -inner : inner
  if (x.dtype === 'float64') scan64(op, x.data as Float64Array, out as Float64Array, outer, n, inner, start, step)
  else {
    const data = x.data
    const imul = op === 'prod' && x.dtype === 'int32'
    const acc = new Float64Array(inner)
    for (let o = 0; o < outer; o++) {
      const first = o * n * inner + start
      acc.fill(op === 'sum' ? 0 : 1)
      for (let i = 0, at = first; i < n; i++, at += step) {
        if (op === 'sum')
          for (let k = 0; k < inner; k++) {
            acc[k] = (acc[k] as number) + (data[at + k] as number)
            out[at + k] = acc[k] as number
          }
        else if (imul)
          for (let k = 0; k < inner; k++) {
            acc[k] = Math.imul(acc[k] as number, data[at + k] as number)
            out[at + k] = acc[k] as number
          }
        else
          for (let k = 0; k < inner; k++) {
            acc[k] = (acc[k] as number) * (data[at + k] as number)
            out[at + k] = acc[k] as number
          }
      }
    }
  }
  return wrap(x.dtype, x.shape, out)
}

/** The float64 loops of {@link scan}: the running values are the previous output row. */
function scan64(
  op: 'sum' | 'prod',
  data: Float64Array,
  out: Float64Array,
  outer: number,
  n: number,
  inner: number,
  start: number,
  step: number,
): void {
  for (let o = 0; o < outer; o++) {
    const first = o * n * inner + start
    if (inner === 1) {
      let a = op === 'sum' ? 0 : 1
      if (op === 'sum')
        for (let i = 0, at = first; i < n; i++, at += step) {
          a += data[at] as number
          out[at] = a
        }
      else
        for (let i = 0, at = first; i < n; i++, at += step) {
          a *= data[at] as number
          out[at] = a
        }
    } else if (op === 'sum') {
      for (let k = 0; k < inner; k++) out[first + k] = 0 + (data[first + k] as number)
      for (let i = 1, at = first + step; i < n; i++, at += step)
        for (let k = 0; k < inner; k++) out[at + k] = (out[at - step + k] as number) + (data[at + k] as number)
    } else {
      for (let k = 0; k < inner; k++) out[first + k] = 1 * (data[first + k] as number)
      for (let i = 1, at = first + step; i < n; i++, at += step)
        for (let k = 0; k < inner; k++) out[at + k] = (out[at - step + k] as number) * (data[at + k] as number)
    }
  }
}
