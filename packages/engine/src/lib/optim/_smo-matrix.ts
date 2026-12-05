// The matrix Q of an SMO dual as the solver reads it: by rows, and by columns where Q is not symmetric. The solvers need
// only a row or a column of Q at a step and its diagonal, so a dual states its Q either as a dense row-major array or as
// a signed, indexed view of a Gram matrix (`Q(i, j) = s_i s_j K[index_i, index_j]`: the C-SVC pair of two classes picks
// the rows of its classes, the regression dual repeats K in four blocks with the signs of its two halves), and the
// n x n or 2n x 2n signed copy is never made. A row of a view is made on demand in a scratch array, and a dense symmetric
// matrix hands out its own rows. Every entry read is the double the dense matrix would hold, so the solvers' numbers do
// not depend on which one is used. Not exported from the barrel.

import { OmaiError } from '../base/index.ts'

/** The matrix of a dual, read a row or a column at a time. */
export interface SmoMatrix {
  readonly n: number
  /** `Q(i, i)` for every `i`. */
  readonly diag: Float64Array
  /** `Q(i, j)`. */
  at(i: number, j: number): number
  /** Whether `Q(i, j)` and `Q(j, i)` are the same double for every pair, so that a column is the row of the same index. */
  readonly symmetric: boolean
  /**
   * The row `i`: entry `t` is `Q(i, t)` for the `t` of `list` (every `t` when `list` is `null`), and the others
   * are not defined. Either a view of the storage or `scratch`, filled; read it before the next call with the same
   * `scratch`.
   */
  rowOf(i: number, scratch: Float64Array, list: readonly number[] | null): Float64Array
  /** The column `i`: entry `t` is `Q(t, i)`, under the same rules as {@link SmoMatrix.rowOf}. */
  columnOf(i: number, scratch: Float64Array, list: readonly number[] | null): Float64Array
  /** Throw `value` unless every entry is finite, naming the first that is as `matrixFrom` does. */
  check(name: string): void
  /** The whole matrix, row-major (for the exact message of a view with a non-finite entry, and for tests). */
  materialise(): Float64Array
}

/** Whether two doubles are the same bits, which for finite numbers is `===` and the same sign of zero. */
function same(a: number, b: number): boolean {
  return a === b && (a !== 0 || 1 / a === 1 / b)
}

/** Throw the message of `matrixFrom` for the first entry of a dense matrix that is NaN or infinite. */
function requireFinite(data: Float64Array, name: string): void {
  for (let k = 0; k < data.length; k++) {
    if (!Number.isFinite(data[k])) {
      throw new OmaiError('value', `${name} must be finite, got ${data[k]} at flat index ${k}`)
    }
  }
}

/** A dense row-major `n x n` matrix, read in place (never written); `checked` when its entries are known finite. */
export function denseMatrix(data: Float64Array, n: number, checked = false): SmoMatrix {
  const diag = new Float64Array(n)
  for (let i = 0; i < n; i++) diag[i] = data[i * n + i] ?? 0
  let symmetric = true
  for (let a = 0; symmetric && a < n; a++) {
    for (let b = a + 1; b < n; b++) {
      if (!same(data[a * n + b] ?? 0, data[b * n + a] ?? 0)) {
        symmetric = false
        break
      }
    }
  }
  let finite = checked
  const row = (i: number): Float64Array => data.subarray(i * n, (i + 1) * n)
  return {
    n,
    diag,
    at: (i, j) => data[i * n + j] ?? 0,
    symmetric,
    rowOf: (i) => row(i),
    columnOf: (i, scratch, list) => {
      if (symmetric) return row(i)
      if (list === null) for (let t = 0; t < n; t++) scratch[t] = data[t * n + i] ?? 0
      else for (const t of list) scratch[t] = data[t * n + i] ?? 0
      return scratch
    },
    check: (name) => {
      if (finite) return
      requireFinite(data, name)
      finite = true
    },
    materialise: () => data,
  }
}

/**
 * The matrix `Q(i, j) = (s_i s_j) K[index_i * stride + index_j]` of `m` variables over a Gram matrix `K` with the given
 * row stride: `index` says which row and column of `K` a variable reads and `sign` is +1 or -1 for each.
 */
export function gramView(K: Float64Array, stride: number, index: Int32Array, sign: Float64Array): SmoMatrix {
  const m = index.length
  const entry = (a: number, b: number): number =>
    (sign[a] ?? 1) * (sign[b] ?? 1) * (K[(index[a] ?? 0) * stride + (index[b] ?? 0)] ?? 0)
  const diag = new Float64Array(m)
  for (let i = 0; i < m; i++) diag[i] = entry(i, i)
  // Q is symmetric when K is over the indices it reads (the entry of a pair depends on its two indices alone).
  const used = new Uint8Array(stride)
  for (let a = 0; a < m; a++) used[index[a] ?? 0] = 1
  const distinct = Int32Array.from({ length: stride }, (_, k) => k).filter((k) => used[k] === 1)
  let symmetric = true
  for (let a = 0; symmetric && a < distinct.length; a++) {
    for (let b = a + 1; b < distinct.length; b++) {
      const p = (distinct[a] ?? 0) * stride + (distinct[b] ?? 0)
      const q = (distinct[b] ?? 0) * stride + (distinct[a] ?? 0)
      if (!same(K[p] ?? 0, K[q] ?? 0)) {
        symmetric = false
        break
      }
    }
  }
  // Row i of Q (`rowwise`) or its column i: the same entries when Q is symmetric, each read as the dense matrix holds it.
  // Variables that are the rows of K in order read each row as it lies in K.
  let identity = stride === m
  for (let a = 0; identity && a < m; a++) identity = index[a] === a
  const fill = (i: number, scratch: Float64Array, list: readonly number[] | null, rowwise: boolean): Float64Array => {
    const si = sign[i] ?? 1
    const ki = index[i] ?? 0
    if (rowwise) {
      const base = ki * stride
      if (identity) {
        if (list === null) for (let t = 0; t < m; t++) scratch[t] = si * (sign[t] ?? 1) * (K[base + t] ?? 0)
        else for (const t of list) scratch[t] = si * (sign[t] ?? 1) * (K[base + t] ?? 0)
      } else if (list === null)
        for (let t = 0; t < m; t++) scratch[t] = si * (sign[t] ?? 1) * (K[base + (index[t] ?? 0)] ?? 0)
      else for (const t of list) scratch[t] = si * (sign[t] ?? 1) * (K[base + (index[t] ?? 0)] ?? 0)
    } else if (list === null) {
      for (let t = 0; t < m; t++) scratch[t] = (sign[t] ?? 1) * si * (K[(index[t] ?? 0) * stride + ki] ?? 0)
    } else {
      for (const t of list) scratch[t] = (sign[t] ?? 1) * si * (K[(index[t] ?? 0) * stride + ki] ?? 0)
    }
    return scratch
  }
  const materialise = (): Float64Array => {
    const out = new Float64Array(m * m)
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) out[i * m + j] = entry(i, j)
    return out
  }
  let finite = false
  return {
    n: m,
    diag,
    at: entry,
    symmetric,
    rowOf: (i, scratch, list) => fill(i, scratch, list, true),
    columnOf: (i, scratch, list) => fill(i, scratch, list, symmetric),
    check: (name) => {
      if (finite) return
      // A scan of K is the quick answer; only a Gram with a non-finite entry pays for the exact message of the dense one.
      let ok = true
      for (let k = 0; ok && k < K.length; k++) ok = Number.isFinite(K[k])
      if (!ok) requireFinite(materialise(), name)
      finite = true
    },
    materialise,
  }
}
