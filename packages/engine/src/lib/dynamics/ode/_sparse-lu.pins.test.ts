// The sparse direct solver after its factor was packed into typed arrays, pinned against the map-based solver it replaced, bit for bit:
// the old factorisation and solve are kept here as the reference and every solution of random systems (duplicate entries, stored
// zeros, a pivot that has to move, a singular column) must have the same bits; and the boundary value problems that use the solver
// are pinned by a hash of their whole solutions, taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { bitsPin, tapePin, trajectoryPin } from '../../../testing/pins.ts'
import { type Key, key, normal, randint, split } from '../../random/index.ts'
import { concat, mul, neg, sliceAxis, sub, type Tensor, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { sparseLu, sparseLuSolve } from './_sparse-lu.ts'
import { solveBvp, solveBvpAlgorithm } from './boundary.ts'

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

const row = (y: Value, i: number): Value => sliceAxis(y, 0, i, i + 1)

/** A hash of whole solutions of boundary value problems (the mesh, the values, the sampled solution), taken before the change. */
const PINS: Record<string, string> = {
  capped: 'ba32a1582c166b52',
  layer: '3414aec01a7be5b2',
  'layer/states': '6 converged 95e2c2e98a332275',
  'layer/tape': '6 converged 05ccc25fc8deb0dd',
  parameter: '486ed3b98d35929b',
  sine: 'f6ad04480c860408',
  'sine/states': '5 converged 596f1e121b128ef2',
  'sine/tape': '5 converged 2b511532a2a5f08a',
}

function bvpPins(): Record<string, string> {
  const out: Record<string, string> = {}
  {
    // y'' = -y on [0, pi/2], y(0) = 0, y(pi/2) = 1.
    const field = (_x: Value, y: Value): Value => concat([row(y, 1), neg(row(y, 0))], 0)
    const bc = (ya: Value, yb: Value): Value => concat([row(ya, 0), sub(row(yb, 0), 1)], 0)
    const x = [0, 0.4, 0.8, 1.2, Math.PI / 2]
    const r = solveBvp(field, bc, x, tensor([x.map(() => 0.5), x.map(() => 1)]), { tol: 1e-8 })
    out['sine'] = bitsPin([
      tensor(Array.from(r.x)),
      r.y,
      r.yp,
      r.sol(1),
      r.sol(1, 1),
      tensor(Array.from(r.rmsResiduals)),
    ])
    out['sine/states'] = trajectoryPin(
      solveBvpAlgorithm(field, bc, x, tensor([x.map(() => 0.5), x.map(() => 1)]), { tol: 1e-8 }),
      40,
    )
    out['sine/tape'] = tapePin(
      solveBvpAlgorithm(field, bc, x, tensor([x.map(() => 0.5), x.map(() => 1)]), { tol: 1e-8 }),
      40,
    )
  }
  {
    // A boundary layer: the mesh refines, and with a node budget the run stops early.
    const eps = 1e-3
    const f = (_x: Value, y: Value): Value => concat([row(y, 1), mul(row(y, 0), 1 / eps)], 0)
    const bc = (ya: Value, yb: Value): Value => concat([sub(row(ya, 0), 1), row(yb, 0)], 0)
    const x = [0, 0.25, 0.5, 0.75, 1]
    const y = tensor([x.map(() => 0), x.map(() => 0)])
    const good = solveBvp(f, bc, x, y, { tol: 1e-5 })
    out['layer'] = bitsPin([tensor(Array.from(good.x)), good.y, good.yp, tensor(Array.from(good.rmsResiduals))])
    out['layer/states'] = trajectoryPin(solveBvpAlgorithm(f, bc, x, y, { tol: 1e-5 }), 60)
    out['layer/tape'] = tapePin(solveBvpAlgorithm(f, bc, x, y, { tol: 1e-5 }), 60)
    const capped = solveBvp(f, bc, x, y, { tol: 1e-8, maxNodes: 10 })
    out['capped'] = bitsPin([tensor(Array.from(capped.x)), capped.y])
  }
  {
    // An unknown parameter: y'' + p^2 y = 0, y(0) = 0, y'(0) = p, y(1) = 0 (p = pi).
    const f = (_x: Value, y: Value, p: Value): Value =>
      concat([row(y, 1), neg(mul(mul(row(p, 0), row(p, 0)), row(y, 0)))], 0)
    const bc = (ya: Value, yb: Value, p: Value): Value =>
      concat([row(ya, 0), sub(row(ya, 1), row(p, 0)), row(yb, 0)], 0)
    const x = [0, 0.25, 0.5, 0.75, 1]
    const y = tensor([x.map((t) => Math.sin(3 * t)), x.map((t) => 3 * Math.cos(3 * t))])
    const r = solveBvp(f, bc, x, y, { tol: 1e-6, p: [3] })
    out['parameter'] = bitsPin([tensor(Array.from(r.x)), r.y, r.yp, r.p as Tensor])
  }
  return out
}

describe('boundary value problems, pinned', () => {
  it('their whole solutions keep their bits', () => {
    expect(bvpPins()).toEqual(PINS)
  })
})
