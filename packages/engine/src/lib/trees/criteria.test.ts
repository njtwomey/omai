import { describe, expect, it } from 'vitest'
import { matrixView } from '../estimator/validation.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import {
  ALL_PRESENT,
  type Criterion,
  impurityOf,
  isClassificationCriterion,
  type NodeOrders,
  nodeValue,
  partitionRows,
  type SplitProblem,
  searchSplits,
} from './criteria.ts'

function problem(x: number[][], y: number[], criterion: Criterion, extra: Partial<SplitProblem> = {}): SplitProblem {
  const k = isClassificationCriterion(criterion) ? Math.max(...y) + 1 : 0
  return {
    x: matrixView(x, 'test', { allowNaN: true }),
    y: Float64Array.from(y),
    w: new Float64Array(y.length).fill(1),
    k,
    criterion,
    minSamplesLeaf: 1,
    minWeightLeaf: 0,
    totalWeight: y.length,
    ...extra,
  }
}

const rows = (n: number): Int32Array => Int32Array.from({ length: n }, (_, i) => i)

describe('impurities and node values', () => {
  it('Gini and entropy of class proportions, and the variance, absolute deviation and Poisson deviance', () => {
    const c = problem([[0], [1], [2], [3]], [0, 0, 0, 1], 'gini')
    expect(impurityOf(c, rows(4))).toBeCloseTo(1 - 0.75 ** 2 - 0.25 ** 2, 14)
    expect(impurityOf({ ...c, criterion: 'entropy' }, rows(4))).toBeCloseTo(0.8112781244591328, 14)
    expect(impurityOf({ ...c, criterion: 'log_loss' }, rows(4))).toBeCloseTo(0.8112781244591328, 14)
    const r = problem([[0], [1], [2], [3]], [1, 2, 3, 10], 'squared_error')
    expect(impurityOf(r, rows(4))).toBeCloseTo(12.5, 12)
    expect(nodeValue(r, rows(4))).toEqual([4])
    const a = { ...r, criterion: 'absolute_error' as const }
    // The median of 1, 2, 3, 10 is 2.5; the mean absolute deviation from it is 2.5.
    expect(nodeValue(a, rows(4))).toEqual([2.5])
    expect(impurityOf(a, rows(4))).toBeCloseTo(2.5, 12)
    const p = { ...r, criterion: 'poisson' as const }
    const mean = 4
    expect(impurityOf(p, rows(4))).toBeCloseTo([1, 2, 3, 10].reduce((s, v) => s + v * Math.log(v / mean), 0) / 4, 12)
  })

  it('weights count: a heavy row dominates the class counts', () => {
    const c = problem([[0], [1]], [0, 1], 'gini', { w: Float64Array.of(1, 3) })
    expect(nodeValue(c, rows(2))).toEqual([1, 3])
    expect(impurityOf(c, rows(2))).toBeCloseTo(1 - 0.25 ** 2 - 0.75 ** 2, 14)
  })
})

describe('searching splits', () => {
  it('finds the midpoint threshold and records every candidate, or none', () => {
    const p = problem([[0], [1], [2], [3]], [0, 0, 1, 1], 'gini')
    const s = searchSplits(p, rows(4), [0], { splitter: 'best' })
    expect(s.best?.threshold).toBe(1.5)
    expect(s.best?.decrease).toBeCloseTo(0.5, 14)
    expect(s.candidates).toHaveLength(3)
    expect(searchSplits(p, rows(4), [0], { splitter: 'best', record: 1 }).candidates).toHaveLength(1)
    expect(searchSplits(p, rows(4), [0], { splitter: 'best', record: 0 }).candidates).toHaveLength(0)
  })

  it("keeps the best few candidates of each feature as a stable sort would, and 'all' keeps every one", () => {
    // Ties in x and in y, so that several thresholds share a decrease.
    const x = Array.from({ length: 24 }, (_, i) => [i % 6, (i * 5) % 7, Math.floor(i / 3)])
    const y = x.map(([a = 0, b = 0]) => (a + b) % 3)
    const p = problem(x, y, 'gini')
    const every = searchSplits(p, rows(24), [2, 0, 1], { splitter: 'best' })
    expect(searchSplits(p, rows(24), [2, 0, 1], { splitter: 'best', record: 'all' })).toEqual(every)
    for (const k of [1, 2, 3, 50]) {
      const kept = searchSplits(p, rows(24), [2, 0, 1], { splitter: 'best', record: k })
      const expected = [2, 0, 1].flatMap((j) =>
        every.candidates
          .filter((c) => c.feature === j)
          .sort((a, b) => b.decrease - a.decrease)
          .slice(0, k),
      )
      expect(kept.candidates).toEqual(expected)
      expect(kept.best).toEqual(every.best)
    }
  })

  it('orders a node through the ranks of a presort exactly as a sort of its own values', () => {
    const x = Array.from({ length: 40 }, (_, i) => [((i * 7) % 9) / 2, (i * 3) % 11])
    const y = x.map(([a = 0, b = 0]) => a - b / 3 + ((x.length % 7) - 3) / 10)
    const node = Int32Array.of(1, 4, 6, 9, 13, 22, 30, 37)
    // The first problem has sorted every row at its root; the second has sorted nothing, so its node of 8 rows of 40
    // sorts its own values.
    const ranked = problem(x, y, 'squared_error')
    searchSplits(ranked, rows(40), [0, 1], { splitter: 'best', record: 0 })
    const own = problem(x, y, 'squared_error')
    expect(searchSplits(ranked, node, [0, 1], { splitter: 'best' })).toEqual(
      searchSplits(own, node, [0, 1], { splitter: 'best' }),
    )
  })

  it('notices when the values of a matrix it has sorted change', () => {
    const p = problem([[3], [1], [2], [0]], [0, 0, 1, 1], 'gini')
    // Sorted, the labels read 1, 0, 1, 0: the first of the two best cuts is at 0.5.
    expect(searchSplits(p, rows(4), [0], { splitter: 'best' }).best?.threshold).toBe(0.5)
    ;(p.x.data as Float64Array).set([0, 1, 2, 3])
    // A new problem over the same matrix, as the next stage of a booster would make.
    const next = { ...p }
    const best = searchSplits(next, rows(4), [0], { splitter: 'best' }).best
    // A pure split now: an order sorted for the old values would sweep the rows as 3, 1, 2, 0 and find none.
    expect(best?.threshold).toBe(1.5)
    expect(best?.decrease).toBe(0.5)
    expect(best?.leftRows).toEqual(Int32Array.of(0, 1))
  })

  it('respects the minimum leaf size', () => {
    const p = problem([[0], [1], [2], [3]], [0, 1, 1, 1], 'gini', { minSamplesLeaf: 2 })
    expect(searchSplits(p, rows(4), [0], { splitter: 'best' }).best?.threshold).toBe(1.5)
  })

  it('a random split draws one threshold per feature, keyed', () => {
    const p = problem([[0], [1], [2], [3]], [0, 0, 1, 1], 'gini')
    const a = searchSplits(p, rows(4), [0], { splitter: 'random', key: key(1) })
    const b = searchSplits(p, rows(4), [0], { splitter: 'random', key: key(1) })
    expect(a.best?.threshold).toBe(b.best?.threshold)
    expect(a.candidates).toHaveLength(1)
  })

  it('splits a categorical feature by the best subset of codes', () => {
    // Codes 0 and 3 are class 1; 1 and 2 class 0: the best subset separates {0, 3} from {1, 2}.
    const x = [[0], [1], [2], [3], [0], [1], [2], [3]]
    const y = [1, 0, 0, 1, 1, 0, 0, 1]
    const p = problem(x, y, 'gini', { categorical: [true] })
    const best = searchSplits(p, rows(8), [0], { splitter: 'best' }).best
    expect(best?.decrease).toBeCloseTo(0.5, 12)
    expect(best?.categories).toBeDefined()
    const side = best?.categories ?? []
    expect(side.length).toBe(2)
    expect(side.includes(0) === side.includes(3)).toBe(true)
  })

  it('sends missing values to the better side and can split missing from present', () => {
    // Small values are class 0, large class 1; the missing rows are class 1.
    const x = [[0], [1], [2], [8], [9], [Number.NaN], [Number.NaN]]
    const y = [0, 0, 0, 1, 1, 1, 1]
    const p = problem(x, y, 'gini')
    const best = searchSplits(p, rows(7), [0], { splitter: 'best' }).best
    expect(best?.threshold).toBe(5)
    expect(best?.missingLeft).toBe(false)
    expect(best?.rightRows.length).toBe(4)
    const all = problem([[0], [1], [Number.NaN], [Number.NaN]], [0, 0, 1, 1], 'gini')
    const s = searchSplits(all, rows(4), [0], { splitter: 'best' }).best
    expect(s?.threshold).toBe(ALL_PRESENT)
    expect(s?.decrease).toBeCloseTo(0.5, 12)
  })

  it('partitions rows consistently with the split it describes', () => {
    const p = problem([[0], [5], [Number.NaN]], [0, 1, 1], 'gini')
    const { leftRows, rightRows } = partitionRows(p, rows(3), { feature: 0, threshold: 2 }, true)
    expect(Array.from(leftRows)).toEqual([0, 2])
    expect(Array.from(rightRows)).toEqual([1])
  })
})

describe('the sorted rows handed from a node to its children', () => {
  /** Values with many ties and some missing ones, three features, and a target. */
  function data(seed: number, n: number): { x: number[][]; y: number[] } {
    const u = toFlat(uniform(key(seed), [n, 4]))
    const x = Array.from({ length: n }, (_, i) => [
      Math.round(6 * (u[4 * i] ?? 0)),
      (u[4 * i + 1] ?? 0) < 0.15 ? Number.NaN : (u[4 * i + 1] ?? 0),
      (u[4 * i + 2] ?? 0) < 0.1 ? Number.NaN : Math.round(20 * (u[4 * i + 2] ?? 0)) / 4,
    ])
    return { x, y: x.map((row, i) => ((row[0] ?? 0) + (u[4 * i + 3] ?? 0) > 3 ? 1 : 0)) }
  }

  /** The rows of a node that have a value on feature j, by value, ties in row order. */
  const sortedOf = (p: SplitProblem, node: Int32Array, j: number): number[] =>
    Array.from(node)
      .filter((r) => !Number.isNaN(p.x.data[r * p.x.d + j] ?? 0))
      .sort((a, b) => (p.x.data[a * p.x.d + j] ?? 0) - (p.x.data[b * p.x.d + j] ?? 0) || a - b)

  it('are the rows each child would sort for itself, and searching with them changes nothing', () => {
    const { x, y } = data(5, 120)
    for (const criterion of ['gini', 'entropy'] as const) {
      const p = problem(x, y, criterion)
      const features = [0, 1, 2]
      let nodes: { rows: Int32Array; orders?: NodeOrders }[] = [{ rows: rows(120) }]
      let searched = 0
      for (let level = 0; level < 6; level++) {
        const next: typeof nodes = []
        for (const { rows: node, orders } of nodes) {
          const options = { splitter: 'best', record: 'all', inherit: () => true } as const
          const handed = searchSplits(p, node, features, { ...options, ...(orders === undefined ? {} : { orders }) })
          const alone = searchSplits(p, node, features, options)
          expect(handed.candidates).toEqual(alone.candidates)
          expect(handed.best).toEqual(alone.best)
          searched++
          const b = handed.best
          if (b === undefined) continue
          for (const [side, kept, childRows] of [
            ['left', b.leftOrders, b.leftRows],
            ['right', b.rightOrders, b.rightRows],
          ] as const) {
            expect(kept, side).toBeDefined()
            for (const j of features)
              expect(Array.from(kept?.get(j) ?? []), `${side} ${j}`).toEqual(sortedOf(p, childRows, j))
            if (childRows.length > 3) next.push({ rows: childRows, ...(kept === undefined ? {} : { orders: kept }) })
          }
        }
        nodes = next
      }
      expect(searched).toBeGreaterThan(20)
    }
  })

  it('are handed only to the sides asked for, and wrong or missing orders are ignored', () => {
    const { x, y } = data(6, 60)
    const p = problem(x, y, 'gini')
    const root = searchSplits(p, rows(60), [0, 1, 2], { splitter: 'best', inherit: (m) => m > 20 })
    const b = root.best
    expect(b).toBeDefined()
    expect(b?.leftOrders !== undefined).toBe((b?.leftRows.length ?? 0) > 20)
    expect(b?.rightOrders !== undefined).toBe((b?.rightRows.length ?? 0) > 20)
    expect(searchSplits(p, rows(60), [0, 1, 2], { splitter: 'best' }).best).toEqual({
      ...b,
      leftOrders: undefined,
      rightOrders: undefined,
    })
    // Orders of the wrong length for the node are not used; rows out of order are sorted by their values.
    const wrong = new Map([[0, Int32Array.of(0, 1)]])
    const child = b?.leftRows ?? rows(1)
    expect(searchSplits(p, child, [0], { splitter: 'best', orders: wrong }).best).toEqual(
      searchSplits(p, child, [0], { splitter: 'best' }).best,
    )
  })
})
