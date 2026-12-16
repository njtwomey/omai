import { OmaiError, pairwiseSumRange } from '../../base/index.ts'
import type { ReduceKernel } from '../backend.ts'
import { allocate, type DType, type Storage } from '../dtype.ts'
import { sizeOf, stridesOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { lanes, mergeAxes, nextRow, wrap } from './_util.ts'

/**
 * The reduced axes as one block of outer, reduced and inner extents (flat index `(o * n + i) * inner + k`), when they are
 * adjacent; `null` for a set with a gap (`[0, 2]`), which keeps the strided walk.
 */
export function reducedBlock(
  shape: readonly number[],
  axes: readonly number[],
): { readonly outer: number; readonly n: number; readonly inner: number } | null {
  const lo = Math.min(...axes)
  const hi = Math.max(...axes)
  if (axes.length === 0 || lo < 0 || hi >= shape.length || hi - lo + 1 !== new Set(axes).size) return null
  return { outer: sizeOf(shape.slice(0, lo)), n: sizeOf(shape.slice(lo, hi + 1)), inner: sizeOf(shape.slice(hi + 1)) }
}

/**
 * The reductions over a block of adjacent axes, as plain loops per operation (no closure per element). A product takes its
 * elements in ascending storage order from the identity. A float sum along the contiguous axis (`inner === 1`) is numpy's blocked
 * pairwise sum of each row ({@link pairwiseSumRange}: eight running sums per block of 128, the blocks added pairwise); the sums
 * of rows shorter than 8, of int32 and of bool, and the sums down a column (`inner > 1`, one running sum per column), add in
 * ascending storage order from zero. The maximum and minimum are order-free (NaN propagates, +0 beats -0), so a row is reduced
 * with four running values.
 */
function reduceLanes(
  op: ReduceKernel,
  data: ArrayLike<number>,
  outer: number,
  n: number,
  inner: number,
  acc: Float64Array,
): void {
  if (inner === 1 && op === 'sum' && data instanceof Float32Array && n >= 8) {
    // float32 keeps its float64 accumulation: each row is widened (exactly) and summed in the blocked order of float64.
    const row = new Float64Array(n)
    for (let o = 0; o < outer; o++) {
      row.set(data.subarray(o * n, o * n + n))
      acc[o] = pairwiseSumRange(row, 0, n)
    }
    return
  }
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
    // The accumulators of this outer index as a view that starts at 0 (see `reduceLanes64`).
    const out = outer === 1 ? acc : acc.subarray(o * inner, (o + 1) * inner)
    for (let i = 0; i < n; i++) {
      const src = (o * n + i) * inner
      if (op === 'sum') for (let k = 0; k < inner; k++) out[k] = (out[k] as number) + (data[src + k] as number)
      else if (op === 'prod') for (let k = 0; k < inner; k++) out[k] = (out[k] as number) * (data[src + k] as number)
      else if (op === 'max')
        for (let k = 0; k < inner; k++) out[k] = Math.max(out[k] as number, data[src + k] as number)
      else for (let k = 0; k < inner; k++) out[k] = Math.min(out[k] as number, data[src + k] as number)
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
        if (n >= 8) acc[o] = pairwiseSumRange(data, base, n)
        else {
          let a = 0
          for (let j = 0; j < n; j++) a += data[base + j] as number
          acc[o] = a
        }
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
    // The accumulators of this outer index as a view that starts at 0: `out[k]` instead of `acc[o * inner + k]` lets the engine drop the
    // bounds check of the accumulator in the inner loop (a column sum of 1000 x 1000 takes 1.0 ms instead of 1.2).
    const out = outer === 1 ? acc : acc.subarray(o * inner, (o + 1) * inner)
    for (let i = 0; i < n; i++) {
      const src = (o * n + i) * inner
      if (op === 'sum') for (let k = 0; k < inner; k++) out[k] = (out[k] as number) + (data[src + k] as number)
      else if (op === 'prod') for (let k = 0; k < inner; k++) out[k] = (out[k] as number) * (data[src + k] as number)
      else if (op === 'max')
        for (let k = 0; k < inner; k++) out[k] = Math.max(out[k] as number, data[src + k] as number)
      else for (let k = 0; k < inner; k++) out[k] = Math.min(out[k] as number, data[src + k] as number)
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
 * beats -0). These sums stay in order, not pairwise: the fused normalisation kernels (`normalise.ts`) add their channel sums
 * and the gradients of the scale and shift in this order and equal the composition bit for bit.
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
 * `exp(x - shift)` of `n` consecutive elements of `data` from `from`, and their blocked pairwise sum: the same additions in the same
 * order as `pairwiseSumRange` over the exponentials (eight running sums per block of up to 128, blocks combined by halving at
 * a multiple of 8), with the exponential taken as each term is added, so a row is read once and the additions hide behind
 * the exponentials. The terms are written to `buf` (from `at`, the row's offset in a buffer the size of `data`) when `keep` is
 * set; otherwise every block reuses `buf` from 0 (a scratch of 128). The terms are never -0, so no `+ 0` is needed, and the
 * callers add rows of fewer than 8 terms in a loop of their own (a call per row costs more than the additions).
 */
function expSum(
  data: Float64Array,
  from: number,
  n: number,
  shift: number,
  buf: Float64Array,
  at: number,
  keep: boolean,
): number {
  if (n < 8) {
    let s = 0
    for (let i = 0; i < n; i++) {
      const e = Math.exp((data[from + i] as number) - shift)
      buf[at + i] = e
      s += e
    }
    return s
  }
  if (n <= 128) {
    let r0 = Math.exp((data[from] as number) - shift)
    let r1 = Math.exp((data[from + 1] as number) - shift)
    let r2 = Math.exp((data[from + 2] as number) - shift)
    let r3 = Math.exp((data[from + 3] as number) - shift)
    let r4 = Math.exp((data[from + 4] as number) - shift)
    let r5 = Math.exp((data[from + 5] as number) - shift)
    let r6 = Math.exp((data[from + 6] as number) - shift)
    let r7 = Math.exp((data[from + 7] as number) - shift)
    buf[at] = r0
    buf[at + 1] = r1
    buf[at + 2] = r2
    buf[at + 3] = r3
    buf[at + 4] = r4
    buf[at + 5] = r5
    buf[at + 6] = r6
    buf[at + 7] = r7
    const end = n - (n % 8)
    let i = 8
    for (; i < end; i += 8) {
      const p = from + i
      const q = at + i
      const e0 = Math.exp((data[p] as number) - shift)
      const e1 = Math.exp((data[p + 1] as number) - shift)
      const e2 = Math.exp((data[p + 2] as number) - shift)
      const e3 = Math.exp((data[p + 3] as number) - shift)
      const e4 = Math.exp((data[p + 4] as number) - shift)
      const e5 = Math.exp((data[p + 5] as number) - shift)
      const e6 = Math.exp((data[p + 6] as number) - shift)
      const e7 = Math.exp((data[p + 7] as number) - shift)
      buf[q] = e0
      buf[q + 1] = e1
      buf[q + 2] = e2
      buf[q + 3] = e3
      buf[q + 4] = e4
      buf[q + 5] = e5
      buf[q + 6] = e6
      buf[q + 7] = e7
      r0 += e0
      r1 += e1
      r2 += e2
      r3 += e3
      r4 += e4
      r5 += e5
      r6 += e6
      r7 += e7
    }
    let s = r0 + r1 + (r2 + r3) + (r4 + r5 + (r6 + r7))
    for (; i < n; i++) {
      const e = Math.exp((data[from + i] as number) - shift)
      buf[at + i] = e
      s += e
    }
    return s
  }
  let half = Math.floor(n / 2)
  half -= half % 8
  const left = expSum(data, from, half, shift, buf, at, keep)
  return left + expSum(data, from + half, n - half, shift, buf, keep ? at + half : at, keep)
}

/**
 * `log(sum(exp(x)))` over a block of adjacent axes of a float64 tensor, fused: a maximum pass, then one pass of `exp(x - shift)`
 * summed (as `sum` does), then `log(sum) + shift`, with the shift the maximum where it is finite and 0 where it is
 * not (all `-Infinity`, a `+Infinity` or a NaN). It is the arithmetic of the composition `ops/reduce.ts` otherwise builds from
 * `max`, `sub`, `exp`, `sum`, `log` and `add`, bit for bit (the sum of the terms as `sum` adds them: blocked pairwise along a
 * contiguous axis, one running sum per column otherwise), in two passes and one allocation. `undefined` where the fused loop does not apply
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
    // The exponentials of a lane are summed block by block (their blocked pairwise sum: the `sum` of the composition).
    const terms = new Float64Array(Math.min(n, 128))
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
      if (n < 8) for (let i = 0; i < n; i++) total += Math.exp((data[base + i] as number) - shift)
      else total = expSum(data, base, n, shift, terms, 0, false)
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
 * fused: per lane the maximum, the shift (the maximum where it is finite, else 0), `e = exp(x - shift)` stored and summed as `sum`
 * adds them (blocked pairwise along a contiguous axis, in order down a column), then `(g / s) e` in place: the arithmetic of the
 * composition in `ops/reduce.ts` (`div`, `mul` over `exp`, `sub`, `sum`), bit for bit, in one allocation. A lane whose maximum is
 * +Infinity takes the limit of the softmax:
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
      // A contiguous lane (`inner === 1`) sums its terms in blocks pairwise, as `sum` does; a column adds them in order.
      let total = 0
      if (inner === 1 && n >= 8) total = expSum(data, o * n, n, shift, res, o * n, true)
      else {
        for (let i = 0; i < n; i++) {
          const at = (o * n + i) * inner + k
          const e = Math.exp((data[at] as number) - shift)
          res[at] = e
          total += e
        }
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
 * where it is not: all `-Infinity`, a `+Infinity` or a NaN), `exp(x - shift)` stored and summed as `sum` adds them (blocked
 * pairwise along a contiguous axis, in order down a column), then each divided by the sum. It is the arithmetic of the composition `ops/reduce.ts` otherwise builds from `max`,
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
      if (n < 8) {
        for (let j = 0; j < n; j++) {
          const e = Math.exp((data[base + j] as number) - shift)
          out[base + j] = e
          total += e
        }
      } else total = expSum(data, base, n, shift, out, base, true)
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
