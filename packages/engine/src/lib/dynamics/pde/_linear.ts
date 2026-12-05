// Linear-algebra glue for the PDE schemes: operators as triplets, (alpha I + beta A) factorised once.
import { OmaiError } from '../../base/index.ts'
import type { CsrMatrix } from '../../numerics/sparse/index.ts'
import { primalOf, type Tensor } from '../../tensor/index.ts'
import { type SparseLu, sparseLu, sparseLuSolve } from '../ode/_sparse-lu.ts'

/** y = A x on numbers: the arithmetic of `spmv` on concrete values (each row summed in stored order from zero), in one pass. */
export function csrApply(a: CsrMatrix, x: ArrayLike<number>): Float64Array {
  if (x.length !== a.shape[1]) throw new OmaiError('shape', 'spmv: x must have one entry per column')
  const vals = primalOf(a.values).data
  const { indptr, indices } = a
  const m = indptr.length - 1
  const y = new Float64Array(m)
  for (let i = 0; i < m; i++) {
    let s = 0
    for (let e = indptr[i] ?? 0, end = indptr[i + 1] ?? 0; e < end; e++) s += (vals[e] ?? 0) * (x[indices[e] ?? 0] ?? 0)
    y[i] = s
  }
  return y
}

/** Factorise alpha I + beta A, with identity rows at the given (Dirichlet) nodes. */
export function shiftedLu(a: CsrMatrix, alpha: number, beta: number, identityRows: ReadonlySet<number>): SparseLu {
  const n = a.shape[0]
  const vals = (a.values as Tensor).data
  let count = n
  for (let r = 0; r < n; r++) if (!identityRows.has(r)) count += (a.indptr[r + 1] ?? 0) - (a.indptr[r] ?? 0)
  const rows = new Int32Array(count)
  const cols = new Int32Array(count)
  const v = new Float64Array(count)
  let t = 0
  for (let r = 0; r < n; r++) {
    const identity = identityRows.has(r)
    rows[t] = r
    cols[t] = r
    v[t] = identity ? 1 : alpha
    t++
    if (identity) continue
    for (let e = a.indptr[r] ?? 0; e < (a.indptr[r + 1] ?? 0); e++) {
      rows[t] = r
      cols[t] = a.indices[e] ?? 0
      v[t] = beta * (vals[e] ?? 0)
      t++
    }
  }
  return sparseLu(n, rows, cols, v)
}

export { sparseLuSolve }

/** Every entry of a CSR row except the diagonal, and the diagonal. */
export function rowOf(a: CsrMatrix, r: number): { diag: number; off: { c: number; v: number }[] } {
  const vals = (a.values as Tensor).data
  let diag = 0
  const off: { c: number; v: number }[] = []
  for (let e = a.indptr[r] ?? 0; e < (a.indptr[r + 1] ?? 0); e++) {
    const c = a.indices[e] ?? 0
    const v = vals[e] ?? 0
    if (c === r) diag += v
    else off.push({ c, v })
  }
  return { diag, off }
}
