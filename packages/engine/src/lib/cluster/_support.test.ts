import { describe, expect, it } from 'vitest'
import { key, randint } from '../random/index.ts'
import { div } from '../tensor/index.ts'
import { kthInRow } from './_support.ts'

/** The k-th smallest of a row as it was found before the bounded selection: sort the whole row (stable), read the entry. */
function sortedKth(dist: Float64Array, n: number, i: number, k: number): number {
  const row = Array.from({ length: n }, (_, j) => dist[i * n + j] ?? 0).sort((a, b) => a - b)
  return row[Math.min(Math.max(k, 1), n) - 1] ?? 0
}

describe('kthInRow', () => {
  it('is the entry a stable sort of the row puts k-th, whatever the ties, for every k including out of range', () => {
    const n = 23
    // Entries from a handful of values, so most of a row is ties; each row is a different draw.
    const dist = div(randint(key(3), [n, n], 0, 6), 2).data as Float64Array
    expect(dist).toBeInstanceOf(Float64Array)
    for (let i = 0; i < n; i++)
      for (const k of [-3, 0, 1, 2, 3, 5, 8, 11, 12, 22, 23, 24, 100, 2.5, Number.NaN])
        expect(Object.is(kthInRow(dist, n, i, k), sortedKth(dist, n, i, k)), `row ${i}, k = ${k}`).toBe(true)
  })

  it('keeps the sign of a zero as the stable sort does: the first zero in the row order that is k-th', () => {
    const dist = Float64Array.from([0, -0, 3, -0, 0, 1, 0, 0, 0, 2, 1, 5], (v) => v)
    for (let k = 1; k <= 6; k++) expect(Object.is(kthInRow(dist, 6, 0, k), sortedKth(dist, 6, 0, k))).toBe(true)
    expect(Object.is(kthInRow(dist, 6, 0, 2), -0)).toBe(true)
    expect(Object.is(kthInRow(dist, 6, 0, 1), 0)).toBe(true)
  })

  it('reads the row it is asked for, with infinite entries last', () => {
    const dist = Float64Array.from([0, 4, Number.POSITIVE_INFINITY, 4, 0, 1, 7, 2, 0], (v) => v)
    expect(kthInRow(dist, 3, 0, 2)).toBe(4)
    expect(kthInRow(dist, 3, 0, 3)).toBe(Number.POSITIVE_INFINITY)
    expect(kthInRow(dist, 3, 1, 3)).toBe(4)
    expect(kthInRow(dist, 3, 2, 1)).toBe(0)
  })
})
