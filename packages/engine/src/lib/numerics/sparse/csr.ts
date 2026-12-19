/**
 * Sparse matrices in compressed sparse row form (as `scipy.sparse.csr_array`): construction from arrays, dense matrices
 * or coordinates, conversion to dense, matrix-vector and matrix-matrix products, transposes, diagonals and sums, all
 * differentiable in the stored values, plus the `LinearOperator` interface that lets solvers take CSR, dense or
 * implicit matrices alike.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  allocate,
  arg,
  batchRows,
  bincount,
  bind1,
  concat,
  concreteOrThrow,
  definePrimitive,
  fromStorage,
  matmul,
  moveaxis,
  mul,
  type Primitive,
  primalOf,
  promoteFloat,
  reshape,
  segmentSum,
  sizeOf,
  square,
  sumToShape,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  toVector,
  type Value,
} from '../../tensor/index.ts'
import { dgemv } from '../linalg/blas.ts'

/**
 * A sparse matrix in compressed sparse row form (scipy.sparse.csr_array): row i holds the entries
 * values[indptr[i] .. indptr[i + 1]] in columns indices[...]. The structure is fixed; the values are a Value, so products
 * are differentiable in them.
 */
export interface CsrMatrix {
  readonly shape: readonly [number, number]
  readonly indptr: Int32Array
  readonly indices: Int32Array
  readonly values: Value
  /** The row of each stored entry (expanded from indptr). */
  readonly rows: Int32Array
}

function rowsOf(indptr: Int32Array): Int32Array {
  const n = indptr.length - 1
  const rows = new Int32Array(indptr[n] ?? 0)
  for (let i = 0; i < n; i++) rows.fill(i, indptr[i] ?? 0, indptr[i + 1] ?? 0)
  return rows
}

/**
 * A CSR matrix from its arrays, or from a dense matrix (keeping the non-zero entries).
 *
 * @param source - A dense matrix, or `{ indptr, indices, values, shape }`.
 * @returns The matrix.
 * @concept sparse-matrices
 * @index structure Compressed sparse row matrix from a dense matrix or its arrays.
 * @example
 * ```ts
 * import { csr } from 'omai-engine/numerics/sparse'
 * Array.from(csr([[1, 0], [0, 2]]).indices) // => [0, 1]
 * ```
 */
export function csr(
  source:
    | TensorLike
    | {
        readonly indptr: ArrayLike<number>
        readonly indices: ArrayLike<number>
        readonly values: TensorLike
        readonly shape: readonly [number, number]
      },
): CsrMatrix {
  if (typeof source === 'object' && source !== null && 'indptr' in source) {
    const indptr = Int32Array.from(source.indptr)
    const indices = Int32Array.from(source.indices)
    const [values] = promoteFloat(source.values) as [Value]
    if (
      indptr.length !== source.shape[0] + 1 ||
      (indptr[indptr.length - 1] ?? 0) !== indices.length ||
      values.shape[0] !== indices.length
    ) {
      throw new OmaiError('shape', 'csr: inconsistent indptr, indices and values')
    }
    return { shape: source.shape, indptr, indices, values, rows: rowsOf(indptr) }
  }
  const dense = concreteOrThrow(promoteFloat(source as TensorLike)[0] as Tensor, 'csr')
  if (dense.shape.length !== 2) throw new OmaiError('shape', 'csr: a dense source must be a matrix')
  const [m = 0, n = 0] = dense.shape
  const indptr = new Int32Array(m + 1)
  const indices: number[] = []
  const values: number[] = []
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      const v = dense.data[i * n + j] ?? 0
      if (v !== 0) {
        indices.push(j)
        values.push(v)
      }
    }
    indptr[i + 1] = indices.length
  }
  return csr({
    indptr,
    indices,
    values: fromStorage(Float64Array.from(values), [values.length], 'float64'),
    shape: [m, n],
  })
}

/**
 * A CSR matrix from coordinates (scipy's coo_array(...).tocsr()): entries sorted by row then column, duplicates summed
 * (the summation is a segment sum, so the values stay differentiable).
 *
 * @param rows - Row of each entry.
 * @param cols - Column of each entry.
 * @param values - Values.
 * @param shape - Matrix shape.
 * @returns The matrix.
 * @example
 * ```ts
 * import { fromCoo, toDense } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(toDense(fromCoo([0, 1, 0], [1, 0, 1], [1, 2, 3], [2, 2]))) // => [[0, 4], [2, 0]]
 * ```
 */
export function fromCoo(
  rows: ArrayLike<number>,
  cols: TensorLike,
  values: TensorLike,
  shape: readonly [number, number],
): CsrMatrix {
  const colsFlat = toVector(cols, 'fromCoo')
  const [v] = promoteFloat(values) as [Value]
  const order = Array.from({ length: rows.length }, (_, i) => i).sort(
    (a, b) => (rows[a] ?? 0) - (rows[b] ?? 0) || (colsFlat[a] ?? 0) - (colsFlat[b] ?? 0),
  )
  const segment = new Int32Array(order.length)
  const keys: [number, number][] = []
  order.forEach((k, i) => {
    const r = rows[k] ?? 0
    const c = colsFlat[k] ?? 0
    if (r < 0 || r >= shape[0] || c < 0 || c >= shape[1])
      throw new OmaiError('value', 'fromCoo: an index is out of range')
    const prev = keys[keys.length - 1]
    if (prev === undefined || prev[0] !== r || prev[1] !== c) keys.push([r, c])
    segment[i] = keys.length - 1
  })
  const sorted = take(v, fromStorage(Int32Array.from(order), [order.length], 'int32'), 0)
  const summed = segmentSum(sorted, fromStorage(segment, [segment.length], 'int32'), keys.length)
  const indptr = new Int32Array(shape[0] + 1)
  for (const [r] of keys) indptr[r + 1] = (indptr[r + 1] ?? 0) + 1
  for (let i = 0; i < shape[0]; i++) indptr[i + 1] = (indptr[i + 1] ?? 0) + (indptr[i] ?? 0)
  return { shape, indptr, indices: Int32Array.from(keys, (k) => k[1]), values: summed, rows: rowsOf(indptr) }
}

/**
 * The dense matrix of a CSR matrix (differentiable in the values).
 *
 * @param a - The matrix.
 * @returns `[m, n]`.
 * @example
 * ```ts
 * import { csr, toDense } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(toDense(csr([[0, 3], [4, 0]]))) // => [[0, 3], [4, 0]]
 * ```
 */
export function toDense(a: CsrMatrix): Value {
  const [m, n] = a.shape
  const flat = Int32Array.from(a.rows, (r, k) => r * n + (a.indices[k] ?? 0))
  const dense = segmentSum(a.values, fromStorage(flat, [flat.length], 'int32'), m * n)
  return reshape(dense, [m, n])
}

/**
 * The product of a CSR structure and a vector on plain arrays: `out[oo + i]` is the sum over the stored entries of row i of
 * `v[vo + k] * x[xo + column]`, each row summed in stored order from zero. The arithmetic of {@link spmvPrimitive}, which runs
 * it for each member of a batch, and of the operators' own products ({@link asOperator}).
 */
function csrRowSums(
  indptr: Int32Array,
  indices: Int32Array,
  v: ArrayLike<number>,
  vo: number,
  x: ArrayLike<number>,
  xo: number,
  out: { [i: number]: number },
  oo: number,
): void {
  const m = indptr.length - 1
  for (let i = 0; i < m; i++) {
    let s = 0
    for (let k = indptr[i] ?? 0, end = indptr[i + 1] ?? 0; k < end; k++)
      s += (v[vo + k] ?? 0) * (x[xo + (indices[k] ?? 0)] ?? 0)
    out[oo + i] = s
  }
}

/** The fixed structure of a CSR matrix, the static parameters of {@link spmvPrimitive}. */
interface SpmvParams {
  readonly indptr: Int32Array
  readonly indices: Int32Array
  readonly rows: Int32Array
  readonly cols: number
}

/**
 * y = A x for a CSR structure, with the stored values and x as inputs: a loop over the typed arrays, summing each row in
 * stored order. Bilinear in (values, x), so its derivative rules are the same product and the gather/scatter pair. For
 * the batch rule, an input may carry leading axes (a stack of products with one structure); the other then has the same
 * leading axes or none (one matrix, or one vector, for every product).
 */
const spmvPrimitive: Primitive<SpmvParams> = definePrimitive<SpmvParams>({
  name: 'spmv',
  abstractEval: (xs, p) => [{ shape: [...leadOf(xs), p.indptr.length - 1], dtype: arg(xs, 0).dtype }],
  impl: ([values, x], { indptr, indices, cols }) => {
    const vt = values as NonNullable<typeof values>
    const xt = x as NonNullable<typeof x>
    const v = vt.data
    const xd = xt.data
    const m = indptr.length - 1
    const lead = leadOf([vt, xt])
    const rows = sizeOf(lead)
    const vs = vt.shape.length > 1 ? indices.length : 0
    const xs = xt.shape.length > 1 ? cols : 0
    const out = allocate(vt.dtype, rows * m)
    for (let r = 0; r < rows; r++) csrRowSums(indptr, indices, v, r * vs, xd, r * xs, out, r * m)
    return [vt.backend.wrap(vt.dtype, [...lead, m], out)]
  },
  jvp: ([values, x], [tv, tx], p) => {
    const dv = tv === null || tv === undefined ? null : bind1(spmvPrimitive, [tv, x as Value], p)
    const dx = tx === null || tx === undefined ? null : bind1(spmvPrimitive, [values as Value, tx], p)
    return [dv === null ? dx : dx === null ? dv : add(dv, dx)]
  },
  // An input nothing tracked depends on (`needs`) gets no cotangent. With leading axes the gather and the scatter run
  // along the last axis (the scatter with the entries first, so each sum still takes its terms in stored order), and an
  // input shared by every product gets the sum of their cotangents.
  vjp: ([g], [values, x], p, _outs, needs) => {
    if (g === null || g === undefined) return [null, null]
    const vv = values as Value
    const xv = x as Value
    const last = g.shape.length - 1
    const gRows = take(g, fromStorage(p.rows, [p.rows.length], 'int32'), last)
    const idx = fromStorage(p.indices, [p.indices.length], 'int32')
    const dv = needs?.[0] === false ? null : sumToShape(mul(gRows, take(xv, idx, xv.shape.length - 1)), vv.shape)
    if (needs?.[1] === false) return [dv, null]
    const terms = mul(vv, gRows)
    const dx =
      last === 0 ? segmentSum(terms, idx, p.cols) : moveaxis(segmentSum(moveaxis(terms, -1, 0), idx, p.cols), 0, -1)
    return [dv, sumToShape(dx, xv.shape)]
  },
  // The examples of a batch are products with one structure; a matrix or a vector shared by them is not copied.
  batch: (xs, ds, p, size) => ({ outputs: [bind1(spmvPrimitive, batchRows(xs, ds, size), p)], dims: [0] }),
})

// The leading (row) axes of a batched call: those of whichever input has any.
function leadOf(xs: readonly { readonly shape: readonly number[] }[]): number[] {
  const withLead = xs.find((x) => x.shape.length > 1)
  return withLead === undefined ? [] : withLead.shape.slice(0, -1)
}

/**
 * The sparse matrix-vector product y = A x (differentiable in A's values and in x): a loop over the stored entries
 * that sums each row in stored order.
 *
 * @param a - The matrix `[m, n]`.
 * @param x - Vector `[n]`.
 * @returns `[m]`.
 * @example
 * ```ts
 * import { csr, spmv } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(spmv(csr([[1, 0, 2], [0, 3, 0]]), [1, 1, 1])) // => [3, 3]
 * ```
 */
export function spmv(a: CsrMatrix, x: TensorLike): Value {
  const [vals, xv] = promoteFloat(a.values, x) as [Value, Value]
  if (xv.shape.length !== 1 || xv.shape[0] !== a.shape[1])
    throw new OmaiError('shape', 'spmv: x must have one entry per column')
  return bind1(spmvPrimitive, [vals, xv], { indptr: a.indptr, indices: a.indices, rows: a.rows, cols: a.shape[1] })
}

/**
 * The sparse-dense product A B (differentiable in A's values and in B).
 *
 * @param a - The matrix `[m, n]`.
 * @param b - Dense `[n, k]`.
 * @returns `[m, k]`.
 * @example
 * ```ts
 * import { csr, spmm } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(spmm(csr([[1, 0], [0, 2]]), [[1, 2], [3, 4]])) // => [[1, 2], [6, 8]]
 * ```
 */
export function spmm(a: CsrMatrix, b: TensorLike): Value {
  const [bv] = promoteFloat(b) as [Value]
  if (bv.shape.length !== 2 || bv.shape[0] !== a.shape[1]) throw new OmaiError('shape', 'spmm: b must be [n, k]')
  const gathered = take(bv, fromStorage(a.indices, [a.indices.length], 'int32'), 0)
  return segmentSum(
    mul(reshape(a.values, [-1, 1]), gathered),
    fromStorage(a.rows, [a.rows.length], 'int32'),
    a.shape[0],
  )
}

/**
 * The transpose, as a CSR matrix (its values a permutation of A's, so still differentiable).
 *
 * @param a - The matrix.
 * @returns A^T.
 * @example
 * ```ts
 * import { csr, toDense, transposeCsr } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(toDense(transposeCsr(csr([[1, 2], [0, 3]])))) // => [[1, 0], [2, 3]]
 * ```
 */
export function transposeCsr(a: CsrMatrix): CsrMatrix {
  const [m, n] = a.shape
  return fromCoo(a.indices, a.rows, a.values, [n, m])
}

/** Whether similarity `s` of column `i` goes before the entry kept at `r` (ties: the lower column first). */
function ranksAbove(s: number, i: number, similarities: Float64Array, columns: Int32Array, r: number): boolean {
  const other = similarities[r] ?? 0
  return s > other || (s === other && i < (columns[r] ?? 0))
}

/** The nearest columns of every column, `[columns, k]`, the most similar first. */
export interface ColumnNeighbours {
  /** The column indices; 0 beside a similarity of 0, where fewer than k columns share a row. */
  readonly indices: Tensor<'int32'>
  /** Their similarities; 0 where there is no neighbour. */
  readonly similarities: Tensor<'float64'>
}

/**
 * The k most similar columns of every column of a sparse matrix, by cosine similarity
 * `(a_i . a_j) / (|a_i| |a_j|)`, shrunk towards 0 by `c / (c + shrinkage)` with c the number of rows that hold both.
 * Only columns that share a row are compared, so the cost is the sum of the squared row lengths, not columns squared.
 *
 * @param a - The matrix `[rows, columns]` (a primal: the result is not differentiable).
 * @param k - How many neighbours to keep.
 * @param options - The shrinkage (default 0).
 * @returns The neighbours.
 * @index function Nearest columns of a sparse matrix by cosine similarity.
 * @example
 * ```ts
 * import { columnNeighbours, csr } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * const x = csr([[1, 1, 0], [1, 1, 0], [0, 1, 1]])
 * toArray(columnNeighbours(x, 1).indices) // => [[1], [0], [1]]
 * ```
 */
export function columnNeighbours(a: CsrMatrix, k: number, options: { shrinkage?: number } = {}): ColumnNeighbours {
  if (!(Number.isInteger(k) && k >= 1)) throw new OmaiError('value', 'columnNeighbours: k must be a positive integer')
  const shrinkage = options.shrinkage ?? 0
  const n = a.shape[1]
  const byColumn = transposeCsr({ ...a, values: primalOf(a.values) })
  const rowValues = toFlat(primalOf(a.values))
  const columnValues = toFlat(primalOf(byColumn.values))
  const norms = toFlat(bincount(fromStorage(a.indices, [a.indices.length], 'int32'), n, square(primalOf(a.values))))
  const indices = new Int32Array(n * k)
  const similarities = new Float64Array(n * k)
  // The dot products and shared rows of one column with those it meets, cleared after each column.
  const dot = new Float64Array(n)
  const shared = new Int32Array(n)
  const met: number[] = []
  for (let j = 0; j < n; j++) {
    for (let p = byColumn.indptr[j] ?? 0; p < (byColumn.indptr[j + 1] ?? 0); p++) {
      const row = byColumn.indices[p] ?? 0
      const value = columnValues[p] ?? 0
      for (let q = a.indptr[row] ?? 0; q < (a.indptr[row + 1] ?? 0); q++) {
        const i = a.indices[q] ?? 0
        if (i === j) continue
        if (shared[i] === 0) met.push(i)
        shared[i] = (shared[i] ?? 0) + 1
        dot[i] = (dot[i] ?? 0) + value * (rowValues[q] ?? 0)
      }
    }
    // The k best so far stay sorted in the output, so a column met by thousands is not sorted whole.
    const first = j * k
    let kept = 0
    for (const i of met) {
      const c = shared[i] ?? 0
      const s = ((dot[i] ?? 0) / Math.sqrt((norms[i] ?? 0) * (norms[j] ?? 0))) * (c / (c + shrinkage))
      dot[i] = 0
      shared[i] = 0
      if (kept === k && !ranksAbove(s, i, similarities, indices, first + k - 1)) continue
      let r = first + (kept < k ? kept++ : k - 1)
      for (; r > first && ranksAbove(s, i, similarities, indices, r - 1); r--) {
        similarities[r] = similarities[r - 1] ?? 0
        indices[r] = indices[r - 1] ?? 0
      }
      similarities[r] = s
      indices[r] = i
    }
    met.length = 0
  }
  return {
    indices: fromStorage(indices, [n, k], 'int32') as Tensor<'int32'>,
    similarities: fromStorage(similarities, [n, k], 'float64') as Tensor<'float64'>,
  }
}

/**
 * A diagonal (or offset-diagonal) CSR matrix (scipy.sparse.diags with one diagonal).
 *
 * @param diagonal - The entries.
 * @param offset - 0 for the main diagonal, k above, -k below (default 0).
 * @param size - Matrix size (default length + |offset|).
 * @returns The matrix.
 * @example
 * ```ts
 * import { diagCsr, toDense } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(toDense(diagCsr([1, 2]))) // => [[1, 0], [0, 2]]
 * ```
 */
export function diagCsr(diagonal: TensorLike, offset = 0, size?: number): CsrMatrix {
  const [d] = promoteFloat(diagonal) as [Value]
  const len = d.shape[0] ?? 0
  const n = size ?? len + Math.abs(offset)
  const rows = Array.from({ length: len }, (_, i) => (offset >= 0 ? i : i - offset))
  const cols = Array.from({ length: len }, (_, i) => (offset >= 0 ? i + offset : i))
  return fromCoo(rows, cols, d, [n, n])
}

/**
 * The sum of CSR matrices of the same shape (a CSR matrix of the union pattern).
 *
 * @param a - First matrix.
 * @param b - Second matrix.
 * @param beta - Scale of b (default 1): a + beta b.
 * @returns The sum.
 * @example
 * ```ts
 * import { csrAdd, diagCsr, toDense } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(toDense(csrAdd(diagCsr([1, 1]), diagCsr([1], 1, 2), 2))) // => [[1, 2], [0, 1]]
 * ```
 */
export function csrAdd(a: CsrMatrix, b: CsrMatrix, beta = 1): CsrMatrix {
  if (a.shape[0] !== b.shape[0] || a.shape[1] !== b.shape[1]) throw new OmaiError('shape', 'csrAdd: shapes differ')
  const rows = [...a.rows, ...b.rows]
  const cols = [...a.indices, ...b.indices]
  return fromCoo(rows, cols, concat([a.values, mul(b.values, beta)], 0), a.shape)
}

/**
 * The diagonal of a CSR matrix (zeros where nothing is stored).
 *
 * @param a - The matrix.
 * @returns The diagonal `[min(m, n)]`.
 * @example
 * ```ts
 * import { csr, csrDiagonal } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(csrDiagonal(csr([[1, 2], [0, 3]]))) // => [1, 3]
 * ```
 */
export function csrDiagonal(a: CsrMatrix): Value {
  const n = Math.min(a.shape[0], a.shape[1])
  const picks: number[] = []
  const slots: number[] = []
  a.rows.forEach((r, k) => {
    if (r === a.indices[k] && r < n) {
      picks.push(k)
      slots.push(r)
    }
  })
  const values = take(a.values, fromStorage(Int32Array.from(picks), [picks.length], 'int32'), 0)
  return segmentSum(values, fromStorage(Int32Array.from(slots), [slots.length], 'int32'), n)
}

/** A linear operator: anything with a shape and a matrix-vector product (CSR matrices, dense matrices, implicit maps). */
export interface LinearOperator {
  readonly shape: readonly [number, number]
  readonly matvec: (x: Value) => Value
  /** The transpose product A^T x, when available. */
  readonly rmatvec?: (x: Value) => Value
  /**
   * The product A x on plain float64 arrays, for an operator that can compute it without tensors (the operators of
   * {@link asOperator} for CSR and dense matrices do). The Krylov solvers and eigensolvers use it when it is there: it
   * returns a new array, never its argument.
   */
  readonly matvecKernel?: (x: Float64Array) => Float64Array
  /** The transpose product A^T x on plain float64 arrays (as `matvecKernel`). */
  readonly rmatvecKernel?: (x: Float64Array) => Float64Array
}

/**
 * A linear operator from a CSR matrix, a dense matrix or an operator.
 *
 * @param a - The matrix or operator.
 * @returns The operator.
 * @example
 * ```ts
 * import { asOperator, csr } from 'omai-engine/numerics/sparse'
 * asOperator(csr([[2, 0], [0, 3]])).shape // => [2, 2]
 * ```
 */
export function asOperator(a: CsrMatrix | TensorLike | LinearOperator): LinearOperator {
  if (typeof a === 'object' && a !== null && 'matvec' in a) return a as LinearOperator
  if (typeof a === 'object' && a !== null && 'indptr' in a) {
    const m = a as CsrMatrix
    let t: CsrMatrix | undefined
    const transposed = (): CsrMatrix => {
      if (t === undefined) t = transposeCsr(m)
      return t
    }
    // The products on plain arrays read the stored values once, when first used. The transpose product is a product of the
    // transposed matrix (its rows in the order of the columns), as `rmatvec` takes it.
    let direct: ((x: Float64Array) => Float64Array) | undefined
    let directT: ((x: Float64Array) => Float64Array) | undefined
    return {
      shape: m.shape,
      matvec: (x) => spmv(m, x),
      rmatvec: (x) => spmv(transposed(), x),
      matvecKernel: (x) => {
        direct ??= csrKernel(m)
        return direct(x)
      },
      rmatvecKernel: (x) => {
        directT ??= csrKernel(transposed())
        return directT(x)
      },
    }
  }
  const [d] = promoteFloat(a as TensorLike) as [Value]
  if (d.shape.length !== 2) throw new OmaiError('shape', 'asOperator: a dense operator must be a matrix')
  const shape: [number, number] = [d.shape[0] ?? 0, d.shape[1] ?? 0]
  let data: ArrayLike<number> | undefined
  const values = (): ArrayLike<number> => {
    data ??= concreteOrThrow(primalOf(d), 'asOperator').data
    return data
  }
  return {
    shape,
    matvec: (x) => reshape(matmul(d, x), [shape[0]]),
    rmatvec: (x) => reshape(matmul(swapaxes(d, 0, 1), x), [shape[1]]),
    matvecKernel: (x) => dgemv(values(), shape[0], shape[1], x),
    rmatvecKernel: (x) => dgemv(values(), shape[0], shape[1], x, true),
  }
}

/**
 * The product of an operator with a vector on plain float64 arrays, as a function that returns a new array each time: the
 * operator's own kernel when it has one (the CSR and dense operators of {@link asOperator}), else its tensor product with
 * one copy of the result. The Krylov solvers and eigensolvers take their products from here.
 *
 * @param op - The operator.
 * @param transpose - Whether to take the transpose product A^T x (default false).
 * @returns The product on arrays.
 * @throws OmaiError with code `value` when the transpose product is asked of an operator that has none.
 * @example
 * ```ts
 * import { asOperator, matvecKernel } from 'omai-engine/numerics/sparse'
 * Array.from(matvecKernel(asOperator([[1, 2], [3, 4]]))(Float64Array.from([1, 1]))) // => [3, 7]
 * Array.from(matvecKernel(asOperator([[1, 2], [3, 4]]), true)(Float64Array.from([1, 1]))) // => [4, 6]
 * ```
 */
export function matvecKernel(op: LinearOperator, transpose = false): (x: Float64Array) => Float64Array {
  const direct = transpose ? op.rmatvecKernel : op.matvecKernel
  if (direct !== undefined) return direct
  const f = transpose ? op.rmatvec : op.matvec
  if (f === undefined) throw new OmaiError('value', 'the operator has no transpose product')
  return (x) => {
    const y = concreteOrThrow(primalOf(f(fromStorage(x, [x.length], 'float64'))), 'the operator product').data
    // A copy, so that an operator that returns a tensor over its own storage can never be written through.
    return y instanceof Float64Array ? y.slice() : Float64Array.from(y)
  }
}

/** The product with a CSR matrix on plain arrays, from its stored values at the time of the first product. */
function csrKernel(m: CsrMatrix): (x: Float64Array) => Float64Array {
  let values: ArrayLike<number> | undefined
  return (x) => {
    values ??= concreteOrThrow(primalOf(m.values), 'asOperator').data
    const out = new Float64Array(m.shape[0])
    csrRowSums(m.indptr, m.indices, values, 0, x, 0, out, 0)
    return out
  }
}

/**
 * The number of stored entries.
 *
 * @param a - The matrix.
 * @returns The count.
 * @example
 * ```ts
 * import { csr, nnz } from 'omai-engine/numerics/sparse'
 * nnz(csr([[1, 0, 2], [0, 3, 0]])) // => 3
 * ```
 */
export function nnz(a: CsrMatrix): number {
  return a.indices.length
}

/**
 * The stored values as numbers (primal), for kernels that do not need derivatives.
 *
 * @param a - The matrix.
 * @returns The values, in storage order.
 * @example
 * ```ts
 * import { csr, primalValues } from 'omai-engine/numerics/sparse'
 * primalValues(csr([[1, 0, 2], [0, 3, 0]])) // => [1, 2, 3]
 * ```
 */
export function primalValues(a: CsrMatrix): number[] {
  return toFlat(primalOf(a.values))
}
