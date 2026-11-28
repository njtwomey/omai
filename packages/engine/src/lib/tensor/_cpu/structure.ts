import { OmaiError } from '../../base/index.ts'
import { allocate, type DType, toBool, toInt32 } from '../dtype.ts'
import { broadcastShapes, formatShape, type Shape, sizeOf, stridesOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { assertSameDtype, broadcastIndex, lanes, walkStrided, wrap } from './_util.ts'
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
  const count = sizeOf(batch)
  const out = allocate(a.dtype, count * m * n)
  for (let t = 0; t < count; t++) {
    const offA = (ia[t] ?? 0) * m * k
    const offB = (ib[t] ?? 0) * k * n
    const offC = t * m * n
    if (transA || transB) {
      productTransposed(a.dtype, a.data, b.data, out, offA, offB, offC, m, k, n, transA, transB)
      continue
    }
    if (n === 1 && a.dtype === 'float64') {
      // A matrix times a vector (or a column): one dot product per row, walking A along its rows. The terms are added in the
      // same order (from 0, over p) as the general loop below, so the result is bit for bit the same, about 4 times faster (in
      // float64: a narrower dtype rounds the running sum at every step, which the general loop does by storing it).
      for (let i = 0; i < m; i++) {
        const rowA = offA + i * k
        let s = 0
        for (let p = 0; p < k; p++) s += (a.data[rowA + p] ?? 0) * (b.data[offB + p] ?? 0)
        out[offC + i] = s
      }
      continue
    }
    if (a.dtype === 'float32' || a.dtype === 'int32') {
      // A narrow dtype accumulates each output row in a float64 buffer and rounds once at the end, as BLAS and numpy do for
      // float32 (a float32 running sum loses 1% on a dot of 1e6 values of 0.1 with ones). The float32 products are exact in a
      // double. An int32 product is formed with `Math.imul` and the sum wraps modulo 2^32, as numpy's int32 `matmul` does.
      const wrapInt = a.dtype === 'int32'
      const rowSum = new Float64Array(n)
      for (let i = 0; i < m; i++) {
        rowSum.fill(0)
        for (let p = 0; p < k; p++) {
          const aip = a.data[offA + i * k + p] ?? 0
          const rowB = offB + p * n
          if (wrapInt)
            for (let j = 0; j < n; j++) rowSum[j] = ((rowSum[j] as number) + Math.imul(aip, b.data[rowB + j] ?? 0)) | 0
          else for (let j = 0; j < n; j++) rowSum[j] = (rowSum[j] as number) + aip * (b.data[rowB + j] ?? 0)
        }
        const rowC = offC + i * n
        for (let j = 0; j < n; j++) out[rowC + j] = rowSum[j] as number
      }
      continue
    }
    for (let i = 0; i < m; i++) {
      for (let p = 0; p < k; p++) {
        // No zero skipping: 0 * Infinity and 0 * NaN are NaN, as in IEEE and numpy.
        const aip = a.data[offA + i * k + p] ?? 0
        const rowB = offB + p * n
        const rowC = offC + i * n
        for (let j = 0; j < n; j++) out[rowC + j] = (out[rowC + j] ?? 0) + aip * (b.data[rowB + j] ?? 0)
      }
    }
  }
  return wrap(a.dtype, [...batch, m, n], out)
}

// One product of a batch with a transposed operand (see `matmul`). Entry (i, p) of op(A) is at offA + i * sai + p * sap
// and entry (p, j) of op(B) at offB + p * sbp + j * sbj. float64 has a loop per case that reads both operands along their
// rows; the other dtypes repeat the arithmetic of the plain product (a float64 row buffer rounded once for float32,
// `Math.imul` wrapping modulo 2^32 for int32, a store per step otherwise) with strided reads.
function productTransposed(
  dtype: DType,
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  out: { [i: number]: number },
  offA: number,
  offB: number,
  offC: number,
  m: number,
  k: number,
  n: number,
  transA: boolean,
  transB: boolean,
): void {
  if (dtype === 'float64') {
    if (!transA) {
      // A B^T: entry (i, j) is the dot product of row i of A and row j of B. Four rows of B at a time keep four sums
      // going at once (each still adds its terms in the order of p from 0); one contracted term is an outer product.
      for (let i = 0; i < m; i++) {
        const rowA = offA + i * k
        const rowC = offC + i * n
        if (k === 1) {
          const x = a[rowA] as number
          for (let j = 0; j < n; j++) out[rowC + j] = 0 + x * (b[offB + j] as number)
          continue
        }
        let j = 0
        for (; j + 3 < n; j += 4) {
          const b0 = offB + j * k
          const b1 = b0 + k
          const b2 = b1 + k
          const b3 = b2 + k
          let s0 = 0
          let s1 = 0
          let s2 = 0
          let s3 = 0
          for (let p = 0; p < k; p++) {
            const x = a[rowA + p] as number
            s0 += x * (b[b0 + p] as number)
            s1 += x * (b[b1 + p] as number)
            s2 += x * (b[b2 + p] as number)
            s3 += x * (b[b3 + p] as number)
          }
          out[rowC + j] = s0
          out[rowC + j + 1] = s1
          out[rowC + j + 2] = s2
          out[rowC + j + 3] = s3
        }
        for (; j < n; j++) {
          const rowB = offB + j * k
          let s = 0
          for (let p = 0; p < k; p++) s += (a[rowA + p] as number) * (b[rowB + p] as number)
          out[rowC + j] = s
        }
      }
      return
    }
    if (!transB) {
      // A^T B: rows p of A and B add their outer product to the result, p ascending, four rows at a time (one load and
      // store of an entry for four terms, added left to right), so every entry takes its terms in the order of p from 0.
      let p = 0
      for (; p + 3 < k; p += 4) {
        const a0 = offA + p * m
        const a1 = a0 + m
        const a2 = a1 + m
        const a3 = a2 + m
        const b0 = offB + p * n
        const b1 = b0 + n
        const b2 = b1 + n
        const b3 = b2 + n
        for (let i = 0; i < m; i++) {
          const x0 = a[a0 + i] as number
          const x1 = a[a1 + i] as number
          const x2 = a[a2 + i] as number
          const x3 = a[a3 + i] as number
          const rowC = offC + i * n
          for (let j = 0; j < n; j++) {
            out[rowC + j] =
              (out[rowC + j] as number) +
              x0 * (b[b0 + j] as number) +
              x1 * (b[b1 + j] as number) +
              x2 * (b[b2 + j] as number) +
              x3 * (b[b3 + j] as number)
          }
        }
      }
      for (; p < k; p++) {
        const rowA = offA + p * m
        const rowB = offB + p * n
        for (let i = 0; i < m; i++) {
          const aip = a[rowA + i] as number
          const rowC = offC + i * n
          for (let j = 0; j < n; j++) out[rowC + j] = (out[rowC + j] as number) + aip * (b[rowB + j] as number)
        }
      }
      return
    }
    // A^T B^T: column i of A against row j of B.
    for (let i = 0; i < m; i++) {
      const rowC = offC + i * n
      for (let j = 0; j < n; j++) {
        const rowB = offB + j * k
        let s = 0
        for (let p = 0; p < k; p++) s += (a[offA + p * m + i] as number) * (b[rowB + p] as number)
        out[rowC + j] = s
      }
    }
    return
  }
  const sai = transA ? 1 : k
  const sap = transA ? m : 1
  const sbp = transB ? 1 : n
  const sbj = transB ? k : 1
  if (dtype === 'float32' || dtype === 'int32') {
    const wrapInt = dtype === 'int32'
    const rowSum = new Float64Array(n)
    for (let i = 0; i < m; i++) {
      rowSum.fill(0)
      for (let p = 0; p < k; p++) {
        const aip = a[offA + i * sai + p * sap] ?? 0
        const rowB = offB + p * sbp
        if (wrapInt)
          for (let j = 0; j < n; j++) rowSum[j] = ((rowSum[j] as number) + Math.imul(aip, b[rowB + j * sbj] ?? 0)) | 0
        else for (let j = 0; j < n; j++) rowSum[j] = (rowSum[j] as number) + aip * (b[rowB + j * sbj] ?? 0)
      }
      const rowC = offC + i * n
      for (let j = 0; j < n; j++) out[rowC + j] = rowSum[j] as number
    }
    return
  }
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < k; p++) {
      const aip = a[offA + i * sai + p * sap] ?? 0
      const rowB = offB + p * sbp
      const rowC = offC + i * n
      for (let j = 0; j < n; j++) out[rowC + j] = (out[rowC + j] ?? 0) + aip * (b[rowB + j * sbj] ?? 0)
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
  walkStrided(
    outShape,
    perm.map((p) => inStrides[p] ?? 0),
    (i, offset) => {
      out[i] = x.data[offset] ?? 0
    },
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
  walkStrided(
    outShape,
    strides.map((s, i) => s * (steps[i] ?? 1)),
    (i, offset) => {
      out[i] = x.data[offset] ?? 0
    },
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
  walkStrided(
    values.shape,
    strides.map((s, i) => s * (steps[i] ?? 1)),
    (i, offset) => {
      out[offset] = (out[offset] ?? 0) + (values.data[i] ?? 0)
    },
    base,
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
  walkStrided(
    x.shape,
    strides,
    (i, offset) => {
      out[offset] = x.data[i] ?? 0
    },
    base,
  )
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
