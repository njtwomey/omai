// Descriptor matching against a brute-force reference: every distance measured by its definition, sorted by distance and then train
// index, the nearest few taken from the list. The library keeps the nearest few as it scans, or takes them from a matrix product and
// measures the close ones again; the matches, their order and their distances must be the sorted list's.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

type Norm = 'l2' | 'l1' | 'hamming'
type Match = { queryIdx: number; trainIdx: number; distance: number }

const rows = (seed: number, n: number, d: number, levels: number): number[][] => {
  const u = toFlat(uniform(key(seed), [n, d]))
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: d }, (_, j) => Math.floor((u[i * d + j] ?? 0) * levels)),
  )
}
const Q = rows(1, 40, 16, 4)
// With many ties (four levels), and the first five queries again at the end.
const T = [...rows(2, 55, 16, 4), ...rows(1, 5, 16, 4)]
const bytes = rows(3, 30, 8, 256)
const train = rows(4, 36, 8, 256)

const popcount = (v: number): number => {
  let c = 0
  for (let b = v & 255; b > 0; b >>= 1) c += b & 1
  return c
}

/** The distance by its definition: the square root of the sum of squares, the sum of absolute differences, or the differing bits. */
function distance(a: readonly number[], b: readonly number[], norm: Norm): number {
  let s = 0
  for (const [i, x] of a.entries()) {
    const y = b[i] as number
    s += norm === 'hamming' ? popcount(x ^ y) : norm === 'l1' ? Math.abs(x - y) : (x - y) * (x - y)
  }
  return norm === 'l2' ? Math.sqrt(s) : s
}

/** Every distance, sorted by distance and then train index: the k nearest of each query. */
function reference(q: readonly number[][], t: readonly number[][], k: number, norm: Norm): Match[][] {
  return q.map((a, queryIdx) =>
    t
      .map((b, trainIdx) => ({ queryIdx, trainIdx, distance: distance(a, b, norm) }))
      .sort((m1, m2) => m1.distance - m2.distance || m1.trainIdx - m2.trainIdx)
      .slice(0, k),
  )
}

describe('descriptor matching is the sorted brute-force list', () => {
  it.each(['l2', 'l1', 'hamming'] as const)(
    'the nearest neighbours under %s, with many ties, for several k',
    (norm) => {
      const q = norm === 'hamming' ? bytes : Q
      const t = norm === 'hamming' ? train : T
      for (const k of [1, 2, 3, 5, 100]) expect(V.knnMatch(q, t, k, norm), `k = ${k}`).toEqual(reference(q, t, k, norm))
    },
  )

  it('a few neighbours of many descriptors (the matrix-product road) are the sorted list to the bit', () => {
    const big = rows(5, 90, 24, 7)
    const bigTrain = rows(6, 140, 24, 7)
    for (const k of [1, 4, 9, 32])
      expect(V.knnMatch(big, bigTrain, k), `k = ${k}`).toEqual(reference(big, bigTrain, k, 'l2'))
    // Real-valued descriptors, where a distance is rarely tied.
    const u = toFlat(uniform(key(7), [60 * 20]))
    const v = toFlat(uniform(key(8), [80 * 20]))
    const a = Array.from({ length: 60 }, (_, i) => Array.from(u.slice(i * 20, (i + 1) * 20)))
    const b = Array.from({ length: 80 }, (_, i) => Array.from(v.slice(i * 20, (i + 1) * 20)))
    expect(V.knnMatch(a, b, 5)).toEqual(reference(a, b, 5, 'l2'))
  })

  it('tensors, typed arrays and nested arrays give the same matches', () => {
    const want = reference(Q, T, 2, 'l2')
    expect(
      V.knnMatch(
        fromStorage(Float64Array.from(Q.flat()), [40, 16], 'float64'),
        fromStorage(Float64Array.from(T.flat()), [60, 16], 'float64'),
        2,
      ),
    ).toEqual(want)
    expect(
      V.knnMatch(
        Q.map((r) => Float32Array.from(r)),
        T.map((r) => Uint8Array.from(r)),
        2,
      ),
    ).toEqual(want)
  })

  it('no train descriptors, no queries and k = 0 give empty lists', () => {
    expect(V.knnMatch(Q, [], 3)).toEqual(Q.map(() => []))
    expect(V.knnMatch([], T, 3)).toEqual([])
    expect(V.knnMatch(Q, T, 0)).toEqual(Q.map(() => []))
  })

  it('a descriptor that is in the train set is found at distance 0, at its first copy', () => {
    for (const m of V.knnMatch(Q.slice(0, 5), T, 1).flat()) {
      expect(m.distance).toBe(0)
      expect(T[m.trainIdx]).toEqual(Q[m.queryIdx])
      expect(T.findIndex((r) => r.every((v, j) => v === (Q[m.queryIdx] as number[])[j]))).toBe(m.trainIdx)
    }
  })

  it('matching, the cross-check and the ratio test follow their definitions', () => {
    const best = (q: number[][], t: number[][], norm: Norm): Match[] => reference(q, t, 1, norm).flat()
    expect(V.matchDescriptors(Q, T)).toEqual(best(Q, T, 'l2'))
    const forward = best(Q, T, 'l2')
    const backward = best(T, Q, 'l2')
    expect(V.matchDescriptors(Q, T, { crossCheck: true })).toEqual(
      forward.filter((m) => (backward[m.trainIdx] as Match).trainIdx === m.queryIdx),
    )
    const f1 = best(Q, T, 'l1')
    const b1 = best(T, Q, 'l1')
    expect(V.matchDescriptors(Q, T, { norm: 'l1', crossCheck: true })).toEqual(
      f1.filter((m) => (b1[m.trainIdx] as Match).trainIdx === m.queryIdx),
    )
    const ratio = (q: number[][], t: number[][], norm: Norm, r: number): Match[] =>
      reference(q, t, 2, norm).flatMap(([a, b]) =>
        a !== undefined && (b === undefined || a.distance < r * b.distance) ? [a] : [],
      )
    expect(V.ratioTestMatch(Q, T)).toEqual(ratio(Q, T, 'l2', 0.75))
    expect(V.ratioTestMatch(bytes, train, { norm: 'hamming', ratio: 0.9 })).toEqual(ratio(bytes, train, 'hamming', 0.9))
    // With one train descriptor there is no second nearest: every query keeps its match.
    expect(V.ratioTestMatch(Q, [T[0] as number[]]).length).toBe(Q.length)
  })

  it('the matches of every query are in order of distance, with the train index breaking ties', () => {
    for (const list of V.knnMatch(Q, T, 6))
      for (let i = 1; i < list.length; i++) {
        const [a, b] = [list[i - 1] as Match, list[i] as Match]
        expect(a.distance < b.distance || (a.distance === b.distance && a.trainIdx < b.trainIdx)).toBe(true)
      }
  })

  it('NaN in a descriptor gives k matches per query, and the finite distances are the true ones', () => {
    const withNan = T.map((r, i) => (i % 7 === 3 ? r.map((v, j) => (j === 2 ? Number.NaN : v)) : r))
    const found = V.knnMatch(Q, withNan, 3)
    for (const [qi, list] of found.entries()) {
      expect(list.length).toBe(3)
      for (const m of list) {
        expect(m.queryIdx).toBe(qi)
        const want = distance(Q[qi] as number[], withNan[m.trainIdx] as number[], 'l2')
        if (Number.isNaN(want)) expect(m.distance).toBeNaN()
        else expect(m.distance).toBe(want)
      }
    }
  })

  it('the distances are the definitions, and descriptors of different lengths are refused', () => {
    expect(V.descriptorDistance([1, 2, 3], [4, 6, 3])).toBe(5)
    expect(V.descriptorDistance([1, 2], [4, 6], 'l1')).toBe(7)
    expect(V.descriptorDistance([255, 1], [0, 3], 'hamming')).toBe(9)
    expect(V.descriptorDistance([0b1010], [0b0110], 'hamming')).toBe(2)
    expect(() => V.descriptorDistance([1], [1, 2])).toThrow()
  })
})
