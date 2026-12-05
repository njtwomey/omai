import { describe, expect, it } from 'vitest'
import { distanceMatrix } from '../distances/index.ts'
import { key, randint } from '../random/index.ts'
import { concreteRows, kthInRow, matrixMemo } from './_support.ts'

/** The k-th smallest of a row as it was found before the bounded selection: sort the whole row (stable), read the entry. */
function sortedKth(dist: Float64Array, n: number, i: number, k: number): number {
  const row = Array.from(dist.subarray(i * n, (i + 1) * n)).sort((a, b) => a - b)
  return row[Math.min(Math.max(k, 1), n) - 1] ?? 0
}

describe('kthInRow', () => {
  it('is the entry a stable sort of the row puts k-th, whatever the ties, for every k including out of range', () => {
    const n = 23
    // Points on a grid of sixteen places, so most of a row is ties (and there are repeated points, at distance 0).
    const { data: dist } = distanceMatrix(randint(key(3), [n, 2], 0, 4), 'manhattan')
    for (let i = 0; i < n; i++)
      for (const k of [-3, 0, 1, 2, 3, 5, 8, 11, 12, 22, 23, 24, 100, 2.5, Number.NaN])
        expect(Object.is(kthInRow(dist, n, i, k), sortedKth(dist, n, i, k)), `row ${i}, k = ${k}`).toBe(true)
  })

  it('keeps the sign of a zero as the stable sort does: the first zero in the row order that is k-th', () => {
    const dist = Float64Array.of(0, -0, 3, -0, 0, 1)
    for (let k = 1; k <= 6; k++) expect(Object.is(kthInRow(dist, 6, 0, k), sortedKth(dist, 6, 0, k))).toBe(true)
    expect(Object.is(kthInRow(dist, 6, 0, 2), -0)).toBe(true)
    expect(Object.is(kthInRow(dist, 6, 0, 1), 0)).toBe(true)
  })

  it('reads the row it is asked for, with infinite entries last', () => {
    const dist = Float64Array.of(0, 4, Number.POSITIVE_INFINITY, 4, 0, 1, 7, 2, 0)
    expect(kthInRow(dist, 3, 0, 2)).toBe(4)
    expect(kthInRow(dist, 3, 0, 3)).toBe(Number.POSITIVE_INFINITY)
    expect(kthInRow(dist, 3, 1, 3)).toBe(4)
    expect(kthInRow(dist, 3, 2, 1)).toBe(0)
  })
})

describe('matrixMemo', () => {
  const copy = (r: number[]): number[] => [...r]

  it('gives back a copy of what was stored for the same values and settings, and nothing for others', () => {
    const memo = matrixMemo<number[]>(3, copy)
    expect(memo.get([1, 2, 3], 'a')).toBeUndefined()
    memo.set([1, 2, 3], 'a', [10, 20])
    expect(memo.get([1, 2, 3], 'a')).toEqual([10, 20])
    expect(memo.get([1, 2, 3], 'b')).toBeUndefined()
    expect(memo.get([1, 2, 4], 'a')).toBeUndefined()
    expect(memo.get([1, 2], 'a')).toBeUndefined()
  })

  it('compares values bit for bit: a -0 is not a 0 and a NaN finds its NaN', () => {
    const memo = matrixMemo<number[]>(3, copy)
    memo.set([0, Number.NaN], 'a', [1])
    expect(memo.get([0, Number.NaN], 'a')).toEqual([1])
    expect(memo.get([-0, Number.NaN], 'a')).toBeUndefined()
  })

  it('keeps copies: editing the values or a result afterwards changes nothing in the memo', () => {
    const memo = matrixMemo<number[]>(3, copy)
    const values = [1, 2, 3]
    const result = [7, 8]
    memo.set(values, 'a', result)
    values[0] = 99
    result[0] = 99
    expect(memo.get([1, 2, 3], 'a')).toEqual([7, 8])
    expect(memo.get(values, 'a')).toBeUndefined()
    const got = memo.get([1, 2, 3], 'a') as number[]
    got[1] = -1
    expect(memo.get([1, 2, 3], 'a')).toEqual([7, 8])
  })

  it('forgets the least recently used result past its capacity', () => {
    const memo = matrixMemo<number[]>(2, copy)
    memo.set([1], 'a', [1])
    memo.set([2], 'a', [2])
    expect(memo.get([1], 'a')).toEqual([1])
    memo.set([3], 'a', [3])
    expect(memo.get([2], 'a')).toBeUndefined()
    expect(memo.get([1], 'a')).toEqual([1])
    expect(memo.get([3], 'a')).toEqual([3])
  })
})

describe('concreteRows', () => {
  it('reads the values and shape of a matrix, and gives undefined for what is not one', () => {
    const m = concreteRows([
      [1, 2, 3],
      [4, 5, 6],
    ])
    expect([m?.n, m?.d, Array.from(m?.data ?? [])]).toEqual([2, 3, [1, 2, 3, 4, 5, 6]])
    expect(concreteRows([1, 2, 3])).toBeUndefined()
  })
})
