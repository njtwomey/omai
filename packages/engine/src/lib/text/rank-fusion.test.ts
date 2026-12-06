import { describe, expect, it } from 'vitest'
import { toArray } from '../tensor/index.ts'
import { reciprocalRankFusion } from './rank-fusion.ts'

describe('reciprocalRankFusion', () => {
  it('has the hand-computed scores of two opposed lists at k = 60', () => {
    const fused = toArray(reciprocalRankFusion([[[0.9, 0.5, 0.1]], [[0.1, 0.5, 0.9]]])) as number[][]
    expect(fused[0]?.[0]).toBeCloseTo(1 / 61 + 1 / 63, 15)
    expect(fused[0]?.[1]).toBeCloseTo(2 / 62, 15)
    expect(fused[0]?.[2]).toBeCloseTo(1 / 63 + 1 / 61, 15)
  })

  it('ranks equal scores in index order', () => {
    expect(toArray(reciprocalRankFusion([[1, 1, 0]], { k: 0 }))).toEqual([1, 1 / 2, 1 / 3])
  })

  it('weights the lists and takes k as given', () => {
    const fused = toArray(
      reciprocalRankFusion(
        [
          [3, 2, 1],
          [1, 2, 3],
        ],
        { k: 1, weights: [2, 1] },
      ),
    ) as number[]
    expect(fused[0]).toBeCloseTo(2 / 2 + 1 / 4, 15)
    expect(fused[1]).toBeCloseTo(2 / 3 + 1 / 3, 15)
    expect(fused[2]).toBeCloseTo(2 / 4 + 1 / 2, 15)
  })

  it('agrees with a sort-based reference on random score matrices, ties included', () => {
    let state = 12345
    const next = (): number => {
      state = (state * 1103515245 + 12345) % 2147483648
      return state / 2147483648
    }
    const matrix = (q: number, p: number): number[][] =>
      Array.from({ length: q }, () => Array.from({ length: p }, () => Math.floor(next() * 4)))
    const lists = [matrix(5, 9), matrix(5, 9), matrix(5, 9)]
    const k = 10
    const expected = (lists[0] ?? []).map((_, q) => {
      const fused = Array.from({ length: 9 }, () => 0)
      for (const list of lists) {
        const order = (list[q] ?? []).map((s, j) => [s, j] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1])
        order.forEach(([, j], rank) => {
          fused[j] = (fused[j] ?? 0) + 1 / (k + rank + 1)
        })
      }
      return fused
    })
    const got = toArray(reciprocalRankFusion(lists, { k })) as number[][]
    got.forEach((row, q) => {
      row.forEach((v, j) => {
        expect(v).toBeCloseTo(expected[q]?.[j] ?? Number.NaN, 14)
      })
    })
  })

  it('gives nothing for a document a retriever did not return (a non-finite score) and ranks the others among themselves', () => {
    // Document 1 is not returned by the first list (-Infinity) and 3 gets NaN; the second list returns everything.
    const first = [4, Number.NEGATIVE_INFINITY, 2, Number.NaN, 3]
    const second = [1, 5, 2, 3, 4]
    const fused = toArray(reciprocalRankFusion([first, second], { k: 0 })) as number[]
    // First list returns documents 0, 4, 2 (ranks 1, 2, 3); second ranks 1, 4, 3, 2, 0 as 5, 1, 4, 2, 3.
    expect(fused[0]).toBeCloseTo(1 + 1 / 5, 15)
    expect(fused[1]).toBeCloseTo(1, 15)
    expect(fused[2]).toBeCloseTo(1 / 3 + 1 / 4, 15)
    expect(fused[3]).toBeCloseTo(1 / 3, 15)
    expect(fused[4]).toBeCloseTo(1 / 2 + 1 / 2, 15)
    // A document returned by no list scores 0, and a list of nothing but non-returned entries adds nothing.
    expect(
      toArray(
        reciprocalRankFusion([
          [Number.NEGATIVE_INFINITY, 1],
          [Number.NaN, Number.NaN],
        ]),
      ),
    ).toEqual([0, 1 / 61])
  })

  it('agrees with a brute-force sort of the returned documents on random matrices holding -Infinity, NaN and ties', () => {
    let state = 987
    const next = (): number => {
      state = (state * 1103515245 + 12345) % 2147483648
      return state / 2147483648
    }
    const entry = (): number => {
      const u = next()
      if (u < 0.25) return Number.NEGATIVE_INFINITY
      if (u < 0.35) return Number.NaN
      return Math.floor(next() * 5) - 2
    }
    const matrix = (q: number, p: number): number[][] =>
      Array.from({ length: q }, () => Array.from({ length: p }, entry))
    const lists = [matrix(6, 11), matrix(6, 11), matrix(6, 11), matrix(6, 11)]
    const weights = [1, 0.5, 2, 1.5]
    const k = 7
    const expected = (lists[0] ?? []).map((_, q) => {
      const fused = Array.from({ length: 11 }, () => 0)
      lists.forEach((list, l) => {
        const returned = (list[q] ?? []).map((s, j) => [s, j] as const).filter(([s]) => Number.isFinite(s))
        returned.sort((a, b) => b[0] - a[0] || a[1] - b[1])
        returned.forEach(([, j], rank) => {
          fused[j] = (fused[j] ?? 0) + (weights[l] ?? 1) / (k + rank + 1)
        })
      })
      return fused
    })
    const got = toArray(reciprocalRankFusion(lists, { k, weights })) as number[][]
    for (const [q, row] of got.entries())
      for (const [j, v] of row.entries()) expect(v).toBeCloseTo(expected[q]?.[j] ?? Number.NaN, 14)
  })

  it('keeps the order of a single list and handles a vector as one query', () => {
    const scores = [0.2, 0.9, 0.4, 0.7]
    const fused = toArray(reciprocalRankFusion([scores])) as number[]
    const order = (v: number[]): number[] =>
      v
        .map((x, i) => [x, i] as const)
        .sort((a, b) => b[0] - a[0])
        .map(([, i]) => i)
    expect(order(fused)).toEqual(order(scores))
  })

  it('rejects empty input, mismatched shapes and bad weights or k', () => {
    expect(() => reciprocalRankFusion([])).toThrow(/at least one/)
    expect(() =>
      reciprocalRankFusion([
        [1, 2],
        [1, 2, 3],
      ]),
    ).toThrow(/shape/)
    expect(() => reciprocalRankFusion([[1, 2]], { weights: [1, 2] })).toThrow(/one entry/)
    expect(() => reciprocalRankFusion([[1, 2]], { k: -1 })).toThrow(/k/)
  })
})
