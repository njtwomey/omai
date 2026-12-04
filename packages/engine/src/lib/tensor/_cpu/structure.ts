import { OmaiError } from '../../base/index.ts'
import { allocate, type DType, toBool, toInt32 } from '../dtype.ts'
import { broadcastShapes, formatShape, type Shape, sizeOf, stridesOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { assertSameDtype, broadcastIndex, gatherStrided, lanes, scatterStrided, wrap } from './_util.ts'
import { planBroadcast, runCopy } from './broadcast.ts'

/**
 * The batched product `op(A) op(B)` of the last two axes, where `op` is the identity or, with `transA` or `transB`, the
 * transpose of that operand, read in place: the vjp of a product needs `G B^T` and `A^T G`, and a transposed copy of a
 * constant design matrix cost more than the product itself. Every entry of the result is accumulated from 0 over the
 * contracted axis in ascending order, as the product of a transposed copy is, so the bits are the same.
 */
export function matmul<D extends DType>(a: Tensor<D>, b: Tensor<D>, transA = false, transB = false): Tensor<D> {
  assertSameDtype(a, b, 'matmul')
  const ra = a.shape.length
  const rb = b.shape.length
  const rowsA = a.shape[ra - 2] ?? 1
  const colsA = a.shape[ra - 1] ?? 1
  const rowsB = b.shape[rb - 2] ?? 1
  const colsB = b.shape[rb - 1] ?? 1
  const m = transA ? colsA : rowsA
  const k = transA ? rowsA : colsA
  const k2 = transB ? colsB : rowsB
  const n = transB ? rowsB : colsB
  if (ra < 2 || rb < 2 || k !== k2) {
    const show = (s: readonly number[], t: boolean): string => (t ? `${formatShape(s)}^T` : formatShape(s))
    throw new OmaiError('shape', `matmul: shapes ${show(a.shape, transA)} and ${show(b.shape, transB)} do not align`)
  }
  const batchA = a.shape.slice(0, -2)
  const batchB = b.shape.slice(0, -2)
  const batch = broadcastShapes(batchA, batchB)
  const ia = broadcastIndex(batch, batchA)
  const ib = broadcastIndex(batch, batchB)
  const out = allocate(a.dtype, sizeOf(batch) * m * n)
  // Entry (i, p) of op(A) is at i * sai + p * sap of its matrix and entry (p, j) of op(B) at p * sbp + j * sbj.
  const sai = transA ? 1 : k
  const sap = transA ? m : 1
  const sbp = transB ? 1 : n
  const sbj = transB ? k : 1
  if (a.dtype === 'int32') {
    // An int32 product is formed with `Math.imul` and the sum wraps modulo 2^32 at every step, as numpy's int32 `matmul` does.
    productInt32(a.data as Int32Array, b.data as Int32Array, out as Int32Array, ia, ib, m, k, n, sai, sap, sbp, sbj)
    return wrap(a.dtype, [...batch, m, n], out)
  }
  // float32 and bool take the float64 kernel on widened copies and round once at the store, as BLAS and numpy do for
  // float32 (a float32 running sum loses 1% on a dot of 1e6 values of 0.1 with ones). The float32 products are exact in a
  // double; a bool entry is the count of its true products modulo 256, as a `Uint8Array` stored at every step gave.
  const wide = a.dtype === 'float64'
  const x = wide ? (a.data as Float64Array) : Float64Array.from(a.data)
  const y = wide ? (b.data as Float64Array) : Float64Array.from(b.data)
  const z = wide ? (out as Float64Array) : new Float64Array(out.length)
  if (n === 1 && m < 4) productDotsFloat64(x, y, z, ia, ib, m, k, sai, sap)
  else if (m < 4 && n < 4) productSmallFloat64(x, y, z, ia, ib, m, k, n, sai, sap, sbp, sbj)
  else productFloat64(x, y, z, ia, ib, m, k, n, sai, sap, sbp, sbj)
  if (!wide) out.set(z)
  return wrap(a.dtype, [...batch, m, n], out)
}

// The float64 products of a batch, C = op(A) op(B) with the strides of `matmul`: product t reads the matrices ia[t] of A and
// ib[t] of B and writes matrix t of C (m x n, row-major). The kernel keeps a 4 x 4 block of C in sixteen locals over the
// whole contracted axis (four entries of op(A) and four of op(B) read per step, sixteen products added), so C is read and
// written once instead of once per step: 3 to 4 times the speed of the plain i-p-j loop. The edges take 4 x 1, 1 x 4 and
// 1 x 1 blocks. Every entry is a sum from 0 over p in ascending order with the product written a * b, the arithmetic of the
// plain loop, so the bits are the same (no zero skipping: 0 * Infinity and 0 * NaN are NaN, as in IEEE and numpy).
function productFloat64(
  a: Float64Array,
  b: Float64Array,
  out: Float64Array,
  ia: Int32Array,
  ib: Int32Array,
  m: number,
  k: number,
  n: number,
  sai: number,
  sap: number,
  sbp: number,
  sbj: number,
): void {
  const m4 = m - (m % 4)
  const n4 = n - (n % 4)
  for (let t = 0; t < ia.length; t++) {
    const offA = (ia[t] as number) * m * k
    const offB = (ib[t] as number) * k * n
    const offC = t * m * n
    for (let i = 0; i < m4; i += 4) {
      const a0 = offA + i * sai
      const a1 = a0 + sai
      const a2 = a1 + sai
      const a3 = a2 + sai
      const c0 = offC + i * n
      const c1 = c0 + n
      const c2 = c1 + n
      const c3 = c2 + n
      for (let j = 0; j < n4; j += 4) {
        const b0 = offB + j * sbj
        const b1 = b0 + sbj
        const b2 = b1 + sbj
        const b3 = b2 + sbj
        let s00 = 0
        let s01 = 0
        let s02 = 0
        let s03 = 0
        let s10 = 0
        let s11 = 0
        let s12 = 0
        let s13 = 0
        let s20 = 0
        let s21 = 0
        let s22 = 0
        let s23 = 0
        let s30 = 0
        let s31 = 0
        let s32 = 0
        let s33 = 0
        for (let p = 0, pa = 0, pb = 0; p < k; p++, pa += sap, pb += sbp) {
          const x0 = a[a0 + pa] as number
          const x1 = a[a1 + pa] as number
          const x2 = a[a2 + pa] as number
          const x3 = a[a3 + pa] as number
          const y0 = b[b0 + pb] as number
          const y1 = b[b1 + pb] as number
          const y2 = b[b2 + pb] as number
          const y3 = b[b3 + pb] as number
          s00 += x0 * y0
          s01 += x0 * y1
          s02 += x0 * y2
          s03 += x0 * y3
          s10 += x1 * y0
          s11 += x1 * y1
          s12 += x1 * y2
          s13 += x1 * y3
          s20 += x2 * y0
          s21 += x2 * y1
          s22 += x2 * y2
          s23 += x2 * y3
          s30 += x3 * y0
          s31 += x3 * y1
          s32 += x3 * y2
          s33 += x3 * y3
        }
        out[c0 + j] = s00
        out[c0 + j + 1] = s01
        out[c0 + j + 2] = s02
        out[c0 + j + 3] = s03
        out[c1 + j] = s10
        out[c1 + j + 1] = s11
        out[c1 + j + 2] = s12
        out[c1 + j + 3] = s13
        out[c2 + j] = s20
        out[c2 + j + 1] = s21
        out[c2 + j + 2] = s22
        out[c2 + j + 3] = s23
        out[c3 + j] = s30
        out[c3 + j + 1] = s31
        out[c3 + j + 2] = s32
        out[c3 + j + 3] = s33
      }
      for (let j = n4; j < n; j++) {
        const bj = offB + j * sbj
        let s0 = 0
        let s1 = 0
        let s2 = 0
        let s3 = 0
        for (let p = 0, pa = 0, pb = 0; p < k; p++, pa += sap, pb += sbp) {
          const y = b[bj + pb] as number
          s0 += (a[a0 + pa] as number) * y
          s1 += (a[a1 + pa] as number) * y
          s2 += (a[a2 + pa] as number) * y
          s3 += (a[a3 + pa] as number) * y
        }
        out[c0 + j] = s0
        out[c1 + j] = s1
        out[c2 + j] = s2
        out[c3 + j] = s3
      }
    }
    for (let i = m4; i < m; i++) {
      const ai = offA + i * sai
      const ci = offC + i * n
      for (let j = 0; j < n4; j += 4) {
        const b0 = offB + j * sbj
        const b1 = b0 + sbj
        const b2 = b1 + sbj
        const b3 = b2 + sbj
        let s0 = 0
        let s1 = 0
        let s2 = 0
        let s3 = 0
        for (let p = 0, pa = 0, pb = 0; p < k; p++, pa += sap, pb += sbp) {
          const x = a[ai + pa] as number
          s0 += x * (b[b0 + pb] as number)
          s1 += x * (b[b1 + pb] as number)
          s2 += x * (b[b2 + pb] as number)
          s3 += x * (b[b3 + pb] as number)
        }
        out[ci + j] = s0
        out[ci + j + 1] = s1
        out[ci + j + 2] = s2
        out[ci + j + 3] = s3
      }
      for (let j = n4; j < n; j++) {
        const bj = offB + j * sbj
        let s = 0
        for (let p = 0, pa = 0, pb = 0; p < k; p++, pa += sap, pb += sbp)
          s += (a[ai + pa] as number) * (b[bj + pb] as number)
        out[ci + j] = s
      }
    }
  }
}

// `productFloat64` for matrices too small for a block of four (fewer than four rows and four columns), where the edge loops
// of the blocks are all there is: one sum per entry. Rows of A and columns of B at unit stride (no transpose flag) take the
// loop with the A index and the B step written plainly; a transposed operand takes the general strides. A batch of 1000
// products of 3 x 3 and 3 x 3 takes 75 µs here, 83 µs through the edge loops of the blocks and 67 µs for the plain loop before
// the blocks (2 x 2: 35, 37 and 31 µs; 3 x 3 and 3 x 2: 56, 61 and 57 µs).
function productSmallFloat64(
  a: Float64Array,
  b: Float64Array,
  out: Float64Array,
  ia: Int32Array,
  ib: Int32Array,
  m: number,
  k: number,
  n: number,
  sai: number,
  sap: number,
  sbp: number,
  sbj: number,
): void {
  const unit = sap === 1 && sbj === 1
  for (let t = 0; t < ia.length; t++) {
    const offA = (ia[t] as number) * m * k
    const offB = (ib[t] as number) * k * n
    const offC = t * m * n
    for (let i = 0; i < m; i++) {
      const ai = offA + i * sai
      const ci = offC + i * n
      if (unit) {
        for (let j = 0; j < n; j++) {
          let s = 0
          for (let p = 0, pb = offB + j; p < k; p++, pb += sbp) s += (a[ai + p] as number) * (b[pb] as number)
          out[ci + j] = s
        }
      } else {
        for (let j = 0; j < n; j++) {
          const bj = offB + j * sbj
          let s = 0
          for (let p = 0; p < k; p++) s += (a[ai + p * sap] as number) * (b[bj + p * sbp] as number)
          out[ci + j] = s
        }
      }
    }
  }
}

// `productFloat64` for fewer than four rows times one column (a small matrix times a vector, the shape of a batch of
// state updates): one dot product per row with the vector read straight along p (its stride is 1 whether it is a column or a
// transposed row) and A walked by pointer, so the transpose flags cost nothing extra. A sum from 0 over p in ascending order,
// as in the blocks. A batch of 1000 products of 3 x 3 and 3 x 1 takes 29 µs here, 36 µs through `productSmallFloat64` and
// 26 µs for the row-dot loop before the blocks. From four rows the blocks win (4 x 4 times 4 x 1: 28 µs, against 37).
function productDotsFloat64(
  a: Float64Array,
  b: Float64Array,
  out: Float64Array,
  ia: Int32Array,
  ib: Int32Array,
  m: number,
  k: number,
  sai: number,
  sap: number,
): void {
  for (let t = 0; t < ia.length; t++) {
    const offA = (ia[t] as number) * m * k
    const offB = (ib[t] as number) * k
    const offC = t * m
    for (let i = 0; i < m; i++) {
      let s = 0
      for (let p = 0, pa = offA + i * sai, pb = offB; p < k; p++, pa += sap, pb++)
        s += (a[pa] as number) * (b[pb] as number)
      out[offC + i] = s
    }
  }
}

// The int32 form of `productFloat64`: the same 4 x 4 blocks, each step adding `Math.imul` of the two entries and wrapping the
// running sum to int32 (`| 0`), the arithmetic of the plain loop, so the result is the same; the edges are plain sums.
function productInt32(
  a: Int32Array,
  b: Int32Array,
  out: Int32Array,
  ia: Int32Array,
  ib: Int32Array,
  m: number,
  k: number,
  n: number,
  sai: number,
  sap: number,
  sbp: number,
  sbj: number,
): void {
  const m4 = m - (m % 4)
  const n4 = n - (n % 4)
  for (let t = 0; t < ia.length; t++) {
    const offA = (ia[t] as number) * m * k
    const offB = (ib[t] as number) * k * n
    const offC = t * m * n
    for (let i = 0; i < m4; i += 4) {
      const a0 = offA + i * sai
      const a1 = a0 + sai
      const a2 = a1 + sai
      const a3 = a2 + sai
      const c0 = offC + i * n
      const c1 = c0 + n
      const c2 = c1 + n
      const c3 = c2 + n
      for (let j = 0; j < n4; j += 4) {
        const b0 = offB + j * sbj
        const b1 = b0 + sbj
        const b2 = b1 + sbj
        const b3 = b2 + sbj
        let s00 = 0
        let s01 = 0
        let s02 = 0
        let s03 = 0
        let s10 = 0
        let s11 = 0
        let s12 = 0
        let s13 = 0
        let s20 = 0
        let s21 = 0
        let s22 = 0
        let s23 = 0
        let s30 = 0
        let s31 = 0
        let s32 = 0
        let s33 = 0
        for (let p = 0, pa = 0, pb = 0; p < k; p++, pa += sap, pb += sbp) {
          const x0 = a[a0 + pa] as number
          const x1 = a[a1 + pa] as number
          const x2 = a[a2 + pa] as number
          const x3 = a[a3 + pa] as number
          const y0 = b[b0 + pb] as number
          const y1 = b[b1 + pb] as number
          const y2 = b[b2 + pb] as number
          const y3 = b[b3 + pb] as number
          s00 = (s00 + Math.imul(x0, y0)) | 0
          s01 = (s01 + Math.imul(x0, y1)) | 0
          s02 = (s02 + Math.imul(x0, y2)) | 0
          s03 = (s03 + Math.imul(x0, y3)) | 0
          s10 = (s10 + Math.imul(x1, y0)) | 0
          s11 = (s11 + Math.imul(x1, y1)) | 0
          s12 = (s12 + Math.imul(x1, y2)) | 0
          s13 = (s13 + Math.imul(x1, y3)) | 0
          s20 = (s20 + Math.imul(x2, y0)) | 0
          s21 = (s21 + Math.imul(x2, y1)) | 0
          s22 = (s22 + Math.imul(x2, y2)) | 0
          s23 = (s23 + Math.imul(x2, y3)) | 0
          s30 = (s30 + Math.imul(x3, y0)) | 0
          s31 = (s31 + Math.imul(x3, y1)) | 0
          s32 = (s32 + Math.imul(x3, y2)) | 0
          s33 = (s33 + Math.imul(x3, y3)) | 0
        }
        out[c0 + j] = s00
        out[c0 + j + 1] = s01
        out[c0 + j + 2] = s02
        out[c0 + j + 3] = s03
        out[c1 + j] = s10
        out[c1 + j + 1] = s11
        out[c1 + j + 2] = s12
        out[c1 + j + 3] = s13
        out[c2 + j] = s20
        out[c2 + j + 1] = s21
        out[c2 + j + 2] = s22
        out[c2 + j + 3] = s23
        out[c3 + j] = s30
        out[c3 + j + 1] = s31
        out[c3 + j + 2] = s32
        out[c3 + j + 3] = s33
      }
    }
    // The right edge of the full row blocks, then the rows below them.
    for (let i = 0; i < m; i++) {
      const ai = offA + i * sai
      const ci = offC + i * n
      for (let j = i < m4 ? n4 : 0; j < n; j++) {
        const bj = offB + j * sbj
        let s = 0
        for (let p = 0, pa = 0, pb = 0; p < k; p++, pa += sap, pb += sbp) {
          s = (s + Math.imul(a[ai + pa] as number, b[bj + pb] as number)) | 0
        }
        out[ci + j] = s
      }
    }
  }
}

export function transpose<D extends DType>(x: Tensor<D>, perm: readonly number[]): Tensor<D> {
  const rank = x.shape.length
  if (perm.length !== rank || new Set(perm).size !== rank || perm.some((p) => p < 0 || p >= rank)) {
    throw new OmaiError('shape', `transpose: [${perm.join(', ')}] is not a permutation of ${rank} axes`)
  }
  const outShape = perm.map((p) => x.shape[p] ?? 1)
  const inStrides = stridesOf(x.shape)
  const out = allocate(x.dtype, x.data.length)
  gatherStrided(
    out,
    x.data,
    outShape,
    perm.map((p) => inStrides[p] ?? 0),
  )
  return wrap(x.dtype, outShape, out)
}

export function broadcastTo<D extends DType>(x: Tensor<D>, shape: Shape): Tensor<D> {
  const target = broadcastShapes(x.shape, shape)
  if (target.length !== shape.length || target.some((n, i) => n !== shape[i])) {
    throw new OmaiError('shape', `cannot broadcast ${formatShape(x.shape)} to ${formatShape(shape)}`)
  }
  const plan = sizeOf(shape) === 0 ? null : planBroadcast(shape, [x.shape])
  if (plan === null) return broadcastToIndexed(x, shape)
  const out = allocate(x.dtype, sizeOf(shape))
  runCopy(out, x.data, plan)
  return wrap(x.dtype, shape, out)
}

/** The general `broadcastTo`: an output-sized index map (used when {@link broadcastTo} has no layout for the shapes). */
export function broadcastToIndexed<D extends DType>(x: Tensor<D>, shape: Shape): Tensor<D> {
  const index = broadcastIndex(shape, x.shape)
  const out = allocate(x.dtype, index.length)
  for (let i = 0; i < out.length; i++) out[i] = x.data[index[i] ?? 0] ?? 0
  return wrap(x.dtype, shape, out)
}

function sliceShape(starts: readonly number[], stops: readonly number[], steps: readonly number[]): number[] {
  return starts.map((start, i) => {
    const step = steps[i] ?? 1
    const stop = stops[i] ?? start
    return Math.max(0, Math.ceil((stop - start) / step))
  })
}

export function slice<D extends DType>(
  x: Tensor<D>,
  starts: readonly number[],
  stops: readonly number[],
  steps: readonly number[],
): Tensor<D> {
  const outShape = sliceShape(starts, stops, steps)
  const strides = stridesOf(x.shape)
  const base = starts.reduce((acc, s, i) => acc + s * (strides[i] ?? 0), 0)
  const out = allocate(x.dtype, sizeOf(outShape))
  gatherStrided(
    out,
    x.data,
    outShape,
    strides.map((s, i) => s * (steps[i] ?? 1)),
    base,
  )
  return wrap(x.dtype, outShape, out)
}

export function sliceScatter<D extends DType>(
  values: Tensor<D>,
  shape: Shape,
  starts: readonly number[],
  steps: readonly number[],
): Tensor<D> {
  const strides = stridesOf(shape)
  const base = starts.reduce((acc, s, i) => acc + s * (strides[i] ?? 0), 0)
  const out = allocate(values.dtype, sizeOf(shape))
  scatterStrided(
    out,
    values.data,
    values.shape,
    strides.map((s, i) => s * (steps[i] ?? 1)),
    base,
    true,
  )
  return wrap(values.dtype, shape, out)
}

export function concat<D extends DType>(xs: readonly Tensor<D>[], axis: number): Tensor<D> {
  const first = xs[0]
  if (first === undefined) throw new OmaiError('value', 'concat: need at least one tensor')
  const total = xs.reduce((acc, x) => acc + (x.shape[axis] ?? 0), 0)
  const shape = first.shape.map((n, a) => (a === axis ? total : n))
  const { outer, inner } = lanes(shape, axis)
  const out = allocate(first.dtype, sizeOf(shape))
  let offsetAxis = 0
  for (const x of xs) {
    const n = x.shape[axis] ?? 0
    for (let o = 0; o < outer; o++) {
      const src = o * n * inner
      const dst = (o * total + offsetAxis) * inner
      out.set(x.data.subarray(src, src + n * inner), dst)
    }
    offsetAxis += n
  }
  return wrap(first.dtype, shape, out)
}

export function pad<D extends DType>(
  x: Tensor<D>,
  widths: readonly (readonly [number, number])[],
  value: number,
): Tensor<D> {
  const shape = x.shape.map((n, a) => n + (widths[a]?.[0] ?? 0) + (widths[a]?.[1] ?? 0))
  const out = allocate(x.dtype, sizeOf(shape))
  // The fill goes through the dtype's own conversion: a bool tensor holds exactly 0 or 1, an int32 one the saturated integer.
  const fill = x.dtype === 'bool' ? toBool(value) : x.dtype === 'int32' ? toInt32(value) : value
  if (fill !== 0) out.fill(fill)
  const strides = stridesOf(shape)
  const base = widths.reduce((acc, [before], a) => acc + before * (strides[a] ?? 0), 0)
  scatterStrided(out, x.data, x.shape, strides, base, false)
  return wrap(x.dtype, shape, out)
}

export function take<D extends DType>(x: Tensor<D>, indices: Int32Array, axis: number): Tensor<D> {
  const { outer, n, inner } = lanes(x.shape, axis)
  const out = allocate(x.dtype, outer * indices.length * inner)
  if (inner === 1 && outer > 0) {
    // Gathering along the last axis (or a vector): the bounds are checked once over the indices (a negative index is a huge
    // unsigned one, so one comparison covers both ends; every row reads the same indices, so the first failing index is the
    // one reported, as in the general loop), then each row is a plain copy.
    const m = indices.length
    for (let t = 0; t < m; t++) {
      const index = indices[t] as number
      if (index >>> 0 >= n) throw new OmaiError('value', `take: index ${index} out of range for length ${n}`)
    }
    const data = x.data
    if (outer === 1) for (let t = 0; t < m; t++) out[t] = data[indices[t] as number] as number
    else
      for (let o = 0; o < outer; o++) {
        const from = o * n
        const to = o * m
        for (let t = 0; t < m; t++) out[to + t] = data[from + (indices[t] as number)] as number
      }
    return wrap(
      x.dtype,
      x.shape.map((s, a) => (a === axis ? m : s)),
      out,
    )
  }
  for (let o = 0; o < outer; o++) {
    for (let t = 0; t < indices.length; t++) {
      const index = indices[t] ?? 0
      if (index < 0 || index >= n) throw new OmaiError('value', `take: index ${index} out of range for length ${n}`)
      const src = (o * n + index) * inner
      const dst = (o * indices.length + t) * inner
      for (let k = 0; k < inner; k++) out[dst + k] = x.data[src + k] ?? 0
    }
  }
  return wrap(
    x.dtype,
    x.shape.map((s, a) => (a === axis ? indices.length : s)),
    out,
  )
}

export function takeScatter<D extends DType>(
  updates: Tensor<D>,
  indices: Int32Array,
  axis: number,
  size: number,
): Tensor<D> {
  const shape = updates.shape.map((s, a) => (a === axis ? size : s))
  const { outer, inner } = lanes(shape, axis)
  const out = allocate(updates.dtype, sizeOf(shape))
  // One comparison per index (a negative index is a huge unsigned one): an index equal to `size` or -1 would write into the
  // neighbouring row of the last-axis loop.
  for (let t = 0; t < indices.length; t++) {
    const index = indices[t] as number
    if (index >>> 0 >= size) throw new OmaiError('value', `takeScatter: index ${index} out of range for size ${size}`)
  }
  if (inner === 1) {
    // Scattering along the last axis (segment sums of a vector): the accumulation order is that of the loop below.
    const m = indices.length
    const data = updates.data
    for (let o = 0; o < outer; o++) {
      const from = o * m
      const to = o * size
      for (let t = 0; t < m; t++) {
        const dst = to + (indices[t] as number)
        out[dst] = (out[dst] as number) + (data[from + t] as number)
      }
    }
    return wrap(updates.dtype, shape, out)
  }
  for (let o = 0; o < outer; o++) {
    for (let t = 0; t < indices.length; t++) {
      const src = (o * indices.length + t) * inner
      const dst = (o * size + (indices[t] ?? 0)) * inner
      for (let k = 0; k < inner; k++) out[dst + k] = (out[dst + k] ?? 0) + (updates.data[src + k] ?? 0)
    }
  }
  return wrap(updates.dtype, shape, out)
}

export function takeAlongAxis<D extends DType>(x: Tensor<D>, indices: Tensor<'int32'>, axis: number): Tensor<D> {
  const { outer, n, inner } = lanes(x.shape, axis)
  const m = indices.shape[axis] ?? 0
  const out = allocate(x.dtype, outer * m * inner)
  if (inner === 1) {
    // Picking along the last axis: a running offset per row, the bounds check per index as below.
    const data = x.data
    const picks = indices.data
    for (let o = 0; o < outer; o++) {
      const from = o * n
      const to = o * m
      for (let t = 0; t < m; t++) {
        const index = picks[to + t] as number
        if (index < 0 || index >= n) {
          throw new OmaiError('value', `takeAlongAxis: index ${index} out of range for length ${n}`)
        }
        out[to + t] = data[from + index] as number
      }
    }
    return wrap(x.dtype, indices.shape, out)
  }
  for (let o = 0; o < outer; o++) {
    for (let t = 0; t < m; t++) {
      for (let k = 0; k < inner; k++) {
        const pos = (o * m + t) * inner + k
        const index = indices.data[pos] ?? 0
        if (index < 0 || index >= n) {
          throw new OmaiError('value', `takeAlongAxis: index ${index} out of range for length ${n}`)
        }
        out[pos] = x.data[(o * n + index) * inner + k] ?? 0
      }
    }
  }
  return wrap(x.dtype, indices.shape, out)
}

export function putAlongAxisAdd<D extends DType>(
  updates: Tensor<D>,
  indices: Tensor<'int32'>,
  axis: number,
  shape: Shape,
): Tensor<D> {
  const { outer, n, inner } = lanes(shape, axis)
  const m = indices.shape[axis] ?? 0
  const out = allocate(updates.dtype, sizeOf(shape))
  const picked = indices.data
  for (let t = 0; t < picked.length; t++) {
    const index = picked[t] as number
    if (index >>> 0 >= n) throw new OmaiError('value', `putAlongAxisAdd: index ${index} out of range for length ${n}`)
  }
  if (inner === 1) {
    const data = updates.data
    const picks = indices.data
    for (let o = 0; o < outer; o++) {
      const from = o * m
      const to = o * n
      for (let t = 0; t < m; t++) {
        const dst = to + (picks[from + t] as number)
        out[dst] = (out[dst] as number) + (data[from + t] as number)
      }
    }
    return wrap(updates.dtype, shape, out)
  }
  for (let o = 0; o < outer; o++) {
    for (let t = 0; t < m; t++) {
      for (let k = 0; k < inner; k++) {
        const pos = (o * m + t) * inner + k
        const dst = (o * n + (indices.data[pos] ?? 0)) * inner + k
        out[dst] = (out[dst] ?? 0) + (updates.data[pos] ?? 0)
      }
    }
  }
  return wrap(updates.dtype, shape, out)
}
