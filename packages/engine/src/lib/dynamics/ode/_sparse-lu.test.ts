// The sparse direct solver (packed into typed arrays) against the map-based solver it replaced: the old factorisation and solve are
// kept here as the reference, and every solution of random systems (duplicate entries, stored zeros, a pivot that has to move, a
// singular column) must come out the same, since both add and subtract in the same order.
import { describe, expect, it } from 'vitest'
import { type Key, key, normal, randint, split } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { sparseLu, sparseLuSolve } from './_sparse-lu.ts'

/** The factorisation as it was: a map per row and one object per elimination (the reference). */
function referenceLu(
  n: number,
  rows: readonly number[],
  cols: readonly number[],
  values: readonly number[],
): {
  readonly n: number
  readonly pivotRow: Int32Array
  readonly ops: { target: number; source: number; factor: number }[]
  readonly upper: Map<number, number>[]
  readonly singular: boolean
} {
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
  const ops: { target: number; source: number; factor: number }[] = []
  const upper: Map<number, number>[] = new Array(n)
  let singular = false
  for (let k = 0; k < n; k++) {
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
      upper[k] = new Map([[k, 0]])
      continue
    }
    active[best] = 0
    pivotRow[k] = best
    const prow = a[best] as Map<number, number>
    const pv = prow.get(k) ?? 1
    upper[k] = prow
    for (const r of [...(colRows[k] ?? [])]) {
      if (active[r] === 0 || r === best) continue
      const row = a[r] as Map<number, number>
      const v = row.get(k) ?? 0
      if (v === 0) continue
      const factor = v / pv
      ops.push({ target: r, source: best, factor })
      row.delete(k)
      for (const [c, w] of prow) {
        if (c <= k) continue
        const nv = (row.get(c) ?? 0) - factor * w
        row.set(c, nv)
        colRows[c]?.add(r)
      }
    }
  }
  return { n, pivotRow, ops, upper, singular }
}

function referenceSolve(lu: ReturnType<typeof referenceLu>, b: ArrayLike<number>): Float64Array {
  const rhs = Float64Array.from(b)
  for (const op of lu.ops) rhs[op.target] = (rhs[op.target] ?? 0) - op.factor * (rhs[op.source] ?? 0)
  const x = new Float64Array(lu.n)
  for (let k = lu.n - 1; k >= 0; k--) {
    const row = lu.upper[k] as Map<number, number>
    let s = rhs[lu.pivotRow[k] ?? 0] ?? 0
    for (const [c, w] of row) if (c > k) s -= w * (x[c] ?? 0)
    x[k] = s / (row.get(k) ?? 1)
  }
  return x
}

/** Triplets of a random system of order n: a dominant diagonal for most columns, scattered entries, duplicates and stored zeros. */
function system(
  seed: number,
  n: number,
  kind: 'dominant' | 'scattered' | 'singular',
): {
  rows: number[]
  cols: number[]
  values: number[]
} {
  const [kr, kc, kv, kd] = split(key(seed), 4) as [Key, Key, Key, Key]
  const m = 4 * n
  const r = Array.from(toFlat(randint(kr, [m], 0, n)))
  const c = Array.from(toFlat(randint(kc, [m], 0, n)))
  const v = Array.from(toFlat(normal(kv, [m])))
  const d = Array.from(toFlat(normal(kd, [n])))
  // Every ninth value is a stored zero, and the first few entries repeat (their values are summed).
  for (let i = 0; i < m; i += 9) v[i] = 0
  for (let i = 0; i < Math.min(5, m); i++) {
    r.push(r[i] as number)
    c.push(c[i] as number)
    v.push(1.5)
  }
  if (kind !== 'scattered') {
    for (let i = 0; i < n; i++) {
      // A singular system leaves one column empty: its diagonal is missing and nothing else touches it.
      if (kind === 'singular' && i === Math.floor(n / 2)) continue
      r.push(i)
      c.push(i)
      v.push(4 + 0.5 * (d[i] as number))
    }
  }
  if (kind === 'singular') {
    for (let e = 0; e < r.length; e++) if (c[e] === Math.floor(n / 2)) c[e] = (Math.floor(n / 2) + 1) % n
  }
  return { rows: r, cols: c, values: v }
}

describe('the packed sparse factor gives the bits of the map-based one', () => {
  it.each(
    [1, 2, 3, 5, 8, 13, 21, 34, 55, 90].flatMap((n) =>
      (['dominant', 'scattered', 'singular'] as const).map((kind) => [n, kind] as const),
    ),
  )('random system of order %i (%s)', (n, kind) => {
    const { rows, cols, values } = system(1000 + n, n, kind)
    const old = referenceLu(n, rows, cols, values)
    const lu = sparseLu(n, rows, cols, values)
    expect(lu.singular).toBe(old.singular)
    expect(lu.opFactor.length).toBe(old.ops.length)
    for (const seed of [1, 2]) {
      const b = toFlat(normal(key(seed), [n]))
      const want = referenceSolve(old, b)
      const got = sparseLuSolve(lu, b)
      expect(got.length).toBe(n)
      for (let i = 0; i < n; i++) expect(Object.is(got[i], want[i])).toBe(true)
    }
  })

  it('takes typed triplets and a plain right-hand side alike', () => {
    const { rows, cols, values } = system(77, 30, 'dominant')
    const b = Array.from(toFlat(normal(key(5), [30])))
    const plain = sparseLuSolve(sparseLu(30, rows, cols, values), b)
    const typed = sparseLuSolve(
      sparseLu(30, Int32Array.from(rows), Int32Array.from(cols), Float64Array.from(values)),
      Float64Array.from(b),
    )
    expect(Array.from(typed)).toEqual(Array.from(plain))
  })
})
