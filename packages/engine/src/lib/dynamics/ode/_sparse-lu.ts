// Sparse Gaussian elimination with partial pivoting for the almost-block-diagonal systems of collocation (scipy's
// solve_bvp uses splu). Rows are kept as maps while factorising, so the fill stays within the blocks and the
// boundary-condition rows; the factor that comes out is packed into typed arrays (the eliminations in the order they ran,
// the upper triangle in compressed rows plus a diagonal), so a solve is two loops over arrays and performs the same
// operations, in the same order, as the maps would.
// TODO(numerics/sparse): a general sparse direct solver belongs in numerics/sparse; this one serves solveBvp.

/**
 * A sparse factorisation, packed: the row interchanges, the eliminations and the upper-triangular rows. A solve first
 * applies the eliminations to the right-hand side in order, `rhs[opTarget[e]] -= opFactor[e] * rhs[opSource[e]]`, then
 * back-substitutes: row k of the upper triangle is `diagonal[k]` and the entries to its right, `upperCol[e]` and `upperVal[e]`
 * for `e` from `upperStart[k]` to `upperStart[k + 1]`, in the order the row stored them.
 */
export interface SparseLu {
  readonly n: number
  readonly pivotRow: Int32Array
  readonly opTarget: Int32Array
  readonly opSource: Int32Array
  readonly opFactor: Float64Array
  readonly upperStart: Int32Array
  readonly upperCol: Int32Array
  readonly upperVal: Float64Array
  readonly diagonal: Float64Array
  readonly singular: boolean
}

/** Room for one more entry: the same array when it has it, else a copy with twice the length. */
function roomForInts(a: Int32Array<ArrayBuffer>, used: number): Int32Array<ArrayBuffer> {
  if (used < a.length) return a
  const bigger = new Int32Array(2 * a.length)
  bigger.set(a)
  return bigger
}

/** Room for one more entry: the same array when it has it, else a copy with twice the length. */
function roomForFloats(a: Float64Array<ArrayBuffer>, used: number): Float64Array<ArrayBuffer> {
  if (used < a.length) return a
  const bigger = new Float64Array(2 * a.length)
  bigger.set(a)
  return bigger
}

/** Factorise an n x n matrix given as triplets (duplicates are summed). */
export function sparseLu(
  n: number,
  rows: ArrayLike<number>,
  cols: ArrayLike<number>,
  values: ArrayLike<number>,
): SparseLu {
  const a: Map<number, number>[] = Array.from({ length: n }, () => new Map<number, number>())
  const colRows: Set<number>[] = Array.from({ length: n }, () => new Set<number>())
  for (let e = 0; e < values.length; e++) {
    const r = rows[e] ?? 0
    const c = cols[e] ?? 0
    const row = a[r] as Map<number, number>
    row.set(c, (row.get(c) ?? 0) + (values[e] ?? 0))
    colRows[c]?.add(r)
  }
  const active = new Uint8Array(n).fill(1)
  const pivotRow = new Int32Array(n)
  let opTarget = new Int32Array(Math.max(16, 2 * values.length))
  let opSource = new Int32Array(opTarget.length)
  let opFactor = new Float64Array(opTarget.length)
  let ops = 0
  const upperStart = new Int32Array(n + 1)
  let upperCol = new Int32Array(Math.max(16, values.length))
  let upperVal = new Float64Array(upperCol.length)
  let kept = 0
  const diagonal = new Float64Array(n)
  let singular = false
  for (let k = 0; k < n; k++) {
    upperStart[k] = kept
    let best = -1
    let bestAbs = 0
    for (const r of colRows[k] ?? []) {
      if (active[r] === 0) continue
      const v = Math.abs(a[r]?.get(k) ?? 0)
      if (v > bestAbs) {
        bestAbs = v
        best = r
      }
    }
    if (best < 0 || bestAbs === 0) {
      singular = true
      continue
    }
    active[best] = 0
    pivotRow[k] = best
    const prow = a[best] as Map<number, number>
    const pv = prow.get(k) ?? 1
    diagonal[k] = pv
    // The pivot row is final from here on (an inactive row is never a target). The first elimination that runs packs it as it
    // reads it, and a pivot with none packs it after the loop, so no row is read twice.
    let packed = false
    for (const r of [...(colRows[k] ?? [])]) {
      if (active[r] === 0 || r === best) continue
      const row = a[r] as Map<number, number>
      const v = row.get(k) ?? 0
      if (v === 0) continue
      const factor = v / pv
      opTarget = roomForInts(opTarget, ops)
      opSource = roomForInts(opSource, ops)
      opFactor = roomForFloats(opFactor, ops)
      opTarget[ops] = r
      opSource[ops] = best
      opFactor[ops] = factor
      ops++
      row.delete(k)
      for (const [c, w] of prow) {
        if (c <= k) continue
        if (!packed) {
          upperCol = roomForInts(upperCol, kept)
          upperVal = roomForFloats(upperVal, kept)
          upperCol[kept] = c
          upperVal[kept] = w
          kept++
        }
        const nv = (row.get(c) ?? 0) - factor * w
        row.set(c, nv)
        colRows[c]?.add(r)
      }
      packed = true
    }
    if (!packed) {
      for (const [c, w] of prow) {
        if (c <= k) continue
        upperCol = roomForInts(upperCol, kept)
        upperVal = roomForFloats(upperVal, kept)
        upperCol[kept] = c
        upperVal[kept] = w
        kept++
      }
    }
  }
  upperStart[n] = kept
  return {
    n,
    pivotRow,
    opTarget: opTarget.slice(0, ops),
    opSource: opSource.slice(0, ops),
    opFactor: opFactor.slice(0, ops),
    upperStart,
    upperCol: upperCol.slice(0, kept),
    upperVal: upperVal.slice(0, kept),
    diagonal,
    singular,
  }
}

/** Solve A x = b with a factorisation from {@link sparseLu}. */
export function sparseLuSolve(lu: SparseLu, b: ArrayLike<number>): Float64Array {
  const { n, pivotRow, opTarget, opSource, opFactor, upperStart, upperCol, upperVal, diagonal } = lu
  const rhs = Float64Array.from(b)
  for (let e = 0; e < opFactor.length; e++) {
    const target = opTarget[e] ?? 0
    rhs[target] = (rhs[target] ?? 0) - (opFactor[e] ?? 0) * (rhs[opSource[e] ?? 0] ?? 0)
  }
  const x = new Float64Array(n)
  for (let k = n - 1; k >= 0; k--) {
    let s = rhs[pivotRow[k] ?? 0] ?? 0
    for (let e = upperStart[k] ?? 0, end = upperStart[k + 1] ?? 0; e < end; e++)
      s -= (upperVal[e] ?? 0) * (x[upperCol[e] ?? 0] ?? 0)
    x[k] = s / (diagonal[k] ?? 1)
  }
  return x
}
