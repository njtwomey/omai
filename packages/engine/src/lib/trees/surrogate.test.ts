import { describe, expect, it } from 'vitest'
import { matrixView } from '../estimator/index.ts'
import { Generator, keyFromPath } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { growTree, treeData, treeRecordOf } from './grow.ts'
import { collapseTree, decisionTreeClassifier, decisionTreeRegressor, searchSplits, surrogateSplits } from './index.ts'
import { applyTree, decisionPath, predictTree } from './tree.ts'

/** Rows (x0, x1, x2, x3): x1 follows x0, x2 follows its negative with more noise, x3 is noise; u is the first uniform. */
function sample(n: number, seed: number, noise = 0.05): number[][] {
  const g = new Generator(keyFromPath(seed, 7))
  const u = toFlat(g.uniform([n, 2]))
  const z = toFlat(g.normal([n, 2]))
  return Array.from({ length: n }, (_, i) => {
    const x0 = u[2 * i] ?? 0
    return [x0, x0 + noise * (z[2 * i] ?? 0), 1 - x0 + 0.4 * (z[2 * i + 1] ?? 0), u[2 * i + 1] ?? 0]
  })
}

const problemOf = (rows: number[][], w?: number[]): { x: ReturnType<typeof matrixView>; w: Float64Array } => ({
  x: matrixView(rows, 'demo', { allowNaN: true }),
  w: Float64Array.from(w ?? rows.map(() => 1)),
})

/** The weighted share of rows with both values on which a candidate and the primary agree, from the definition. */
function agreementOf(
  rows: number[][],
  w: number[],
  primary: { feature: number; threshold: number },
  s: { feature: number; threshold: number; flip: boolean },
): number {
  let [agree, total] = [0, 0]
  rows.forEach((r, i) => {
    const [a, b] = [r[primary.feature] ?? Number.NaN, r[s.feature] ?? Number.NaN]
    if (Number.isNaN(a) || Number.isNaN(b)) return
    total += w[i] ?? 0
    if (a <= primary.threshold === (b <= s.threshold !== s.flip)) agree += w[i] ?? 0
  })
  return agree / total
}

/** The best agreement of any threshold and direction on a feature, and the majority rule's, by trying them all. */
function bruteBest(
  rows: number[][],
  w: number[],
  primary: { feature: number; threshold: number },
  feature: number,
): { best: number; majority: number } {
  const values = [...new Set(rows.map((r) => r[feature] ?? Number.NaN).filter((v) => !Number.isNaN(v)))].sort(
    (a, b) => a - b,
  )
  let best = 0
  for (let k = 1; k < values.length; k++)
    for (const flip of [false, true])
      best = Math.max(
        best,
        agreementOf(rows, w, primary, { feature, threshold: ((values[k - 1] ?? 0) + (values[k] ?? 0)) / 2, flip }),
      )
  let [left, total] = [0, 0]
  rows.forEach((r, i) => {
    if (Number.isNaN(r[primary.feature] ?? Number.NaN) || Number.isNaN(r[feature] ?? Number.NaN)) return
    total += w[i] ?? 0
    if ((r[primary.feature] ?? 0) <= primary.threshold) left += w[i] ?? 0
  })
  return { best, majority: Math.max(left, total - left) / total }
}

describe('surrogateSplits', () => {
  it('finds the best agreement of every threshold and direction, with missing values and weights, as written out', () => {
    const rows = sample(60, 1).map((r, i) =>
      r.map((v, j) => (i % 7 === 3 && j === 1 ? Number.NaN : i % 11 === 5 && j === 2 ? Number.NaN : v)),
    )
    const w = rows.map((_, i) => 0.5 + (i % 4) * 0.5)
    const primary = { feature: 0, threshold: 0.45 }
    const found = surrogateSplits(
      problemOf(rows, w),
      rows.map((_, i) => i),
      primary,
      { maxSurrogates: 10 },
    )
    const features = found.map((s) => s.feature)
    for (const feature of [1, 2, 3]) {
      const { best, majority } = bruteBest(rows, w, primary, feature)
      const s = found.find((f) => f.feature === feature)
      expect(s !== undefined).toBe(best > majority + 1e-12)
      if (s === undefined) continue
      expect(s.agreement).toBeCloseTo(best, 12)
      // The threshold and direction it reports do give that agreement, and the association is its excess over the majority.
      expect(agreementOf(rows, w, primary, s)).toBeCloseTo(best, 12)
      expect(s.association).toBeCloseTo((best - majority) / (1 - majority), 12)
    }
    expect(features).not.toContain(0)
    // Best association first.
    expect(found.map((s) => s.association)).toEqual([...found.map((s) => s.association)].sort((a, b) => b - a))
    // x1 follows x0 closely; x2 runs against it, so its surrogate is flipped.
    expect(found[0]?.feature).toBe(1)
    expect(found.find((s) => s.feature === 2)?.flip).toBe(true)
    expect(found.find((s) => s.feature === 1)?.flip).toBe(false)
  })

  it('keeps only features that beat the majority rule, at most maxSurrogates of them', () => {
    // The primary split sends nine rows in ten left: noise cannot beat 0.9 by any threshold except by luck, so none is kept.
    const rows = sample(80, 2)
    const primary = { feature: 0, threshold: 0.9 }
    const w = rows.map(() => 1)
    const found = surrogateSplits(
      problemOf(rows),
      rows.map((_, i) => i),
      primary,
      { maxSurrogates: 5 },
    )
    for (const s of found) expect(s.agreement).toBeGreaterThan(bruteBest(rows, w, primary, s.feature).majority)
    const few = surrogateSplits(
      problemOf(sample(80, 2)),
      rows.map((_, i) => i),
      { feature: 0, threshold: 0.5 },
      { maxSurrogates: 1 },
    )
    expect(few.length).toBe(1)
    expect(
      surrogateSplits(
        problemOf(rows),
        rows.map((_, i) => i),
        { feature: 0, threshold: 0.5 },
        { maxSurrogates: 0 },
      ),
    ).toEqual([])
  })

  it('takes the sides of a categorical primary split and skips categorical features as surrogates', () => {
    // Codes 0 and 2 go left; x1 is 5 for rows in those codes and 9 for the others, x2 mirrors the code with a category flag.
    const rows = Array.from({ length: 12 }, (_, i) => [i % 3, (i % 3) % 2 === 0 ? 5 : 9, (i % 3) % 2 === 0 ? 1 : 0])
    const p = { ...problemOf(rows), categorical: [true, false, true] }
    const found = surrogateSplits(
      p,
      rows.map((_, i) => i),
      { feature: 0, threshold: 0, categories: [0, 2] },
    )
    expect(found.map((s) => s.feature)).toEqual([1])
    expect(found[0]?.agreement).toBe(1)
    expect(found[0]?.threshold).toBe(7)
  })

  it('refuses a primary feature outside the data and a negative or fractional count', () => {
    const p = problemOf(sample(10, 3))
    const rows = [0, 1, 2, 3]
    expect(() => surrogateSplits(p, rows, { feature: 4, threshold: 0 })).toThrow(/primary feature/)
    expect(() => surrogateSplits(p, rows, { feature: 0, threshold: 0 }, { maxSurrogates: -1 })).toThrow(/maxSurrogates/)
    expect(() => surrogateSplits(p, rows, { feature: 0, threshold: 0 }, { maxSurrogates: 1.5 })).toThrow(
      /maxSurrogates/,
    )
  })
})

describe("trees grown with missing: 'surrogate'", () => {
  // The class is x0 > 0.5 and x1 is a copy of x0 with noise 0.1. A tenth of the rows lose x0 and a quarter lose x1; of the
  // rows that lose x0 (i % 10 == 0), the half with i % 20 == 10 lose x1 as well.
  const rows = sample(240, 4, 0.1)
  const labels = rows.map((r) => ((r[0] ?? 0) > 0.5 ? 1 : 0))
  const train = rows.map((r, i) => [
    i % 10 === 0 ? Number.NaN : (r[0] ?? 0),
    i % 4 === 1 || i % 20 === 10 ? Number.NaN : (r[1] ?? 0),
    r[2] ?? 0,
    r[3] ?? 0,
  ])

  it('scores a feature on the rows that have it: the root split is the one found on those rows alone', () => {
    const present = train.map((_, i) => i).filter((i) => !Number.isNaN(train[i]?.[0] ?? Number.NaN))
    const full = problemOf(train)
    const base = {
      y: Float64Array.from(labels),
      k: 2,
      criterion: 'gini' as const,
      minSamplesLeaf: 1,
      minWeightLeaf: 0,
      totalWeight: train.length,
    }
    const all = Int32Array.from(train.map((_, i) => i))
    const got = searchSplits({ ...full, ...base }, all, [0], { splitter: 'best', missing: 'surrogate' }).best
    const alone = searchSplits({ ...full, ...base }, Int32Array.from(present), [0], { splitter: 'best' }).best
    expect(got?.threshold).toBe(alone?.threshold)
    // The present rows' impurity decrease weighted by their weight over the whole training weight: the same number whether
    // the search is given the node's rows, or those rows alone.
    expect(got?.decrease).toBeCloseTo(alone?.decrease ?? Number.NaN, 12)
    // The rows missing x0 are placed by x1 first, and every row goes one way or the other.
    expect(got?.surrogates?.[0]?.feature).toBe(1)
    expect((got?.leftRows.length ?? 0) + (got?.rightRows.length ?? 0)).toBe(train.length)
    // The direction mode scores the same feature on all the rows, the missing ones on the side that suits.
    const direction = searchSplits({ ...full, ...base }, all, [0], { splitter: 'best' }).best
    expect(direction?.missingLeft).toBeDefined()
    expect(got?.surrogates).toBeDefined()
    expect(direction?.surrogates).toBeUndefined()
  })

  it('stores the surrogates in the tree and routes missing values by them, then by the larger side', () => {
    const fitted = decisionTreeClassifier({ maxDepth: 1, missing: 'surrogate' }).fit({ x: train, y: labels })
    const tree = fitted.params
    expect(tree.feature[0]).toBe(0)
    const surrogate = tree.surrogates?.[0]?.[0]
    expect(surrogate?.feature).toBe(1)
    expect(surrogate?.agreement).toBeGreaterThan(0.85)
    expect(tree.surrogates?.[1]).toEqual([])
    const [lo, hi] = [0.1, 0.9]
    const queries = [
      [Number.NaN, lo, 0.5, 0.5],
      [Number.NaN, hi, 0.5, 0.5],
      [Number.NaN, Number.NaN, Number.NaN, Number.NaN],
    ]
    const leaves = Array.from(applyTree(tree, queries))
    // Present x1 below the surrogate threshold goes with x0 below the primary threshold, above goes the other way.
    const leftLeaf = Array.from(applyTree(tree, [[0.1, 0, 0, 0]]))[0]
    const rightLeaf = Array.from(applyTree(tree, [[0.9, 0, 0, 0]]))[0]
    expect(leaves[0]).toBe(leftLeaf)
    expect(leaves[1]).toBe(rightLeaf)
    // With both missing, the node's missingLeft: the side with more of the rows that have x0 (the weight of the left or right side).
    expect(leaves[2]).toBe(tree.missingLeft[0] ? leftLeaf : rightLeaf)
    expect(decisionPath(tree, queries).map((p) => p.length)).toEqual([2, 2, 2])
  })

  it('places the rows missing the split feature far better than the learnt direction does', () => {
    const test = sample(400, 5, 0.1)
    const truth = test.map((r) => ((r[0] ?? 0) > 0.5 ? 1 : 0))
    const blind = test.map((r) => [Number.NaN, r[1] ?? 0, r[2] ?? 0, r[3] ?? 0])
    const accuracy = (missing: 'direction' | 'surrogate'): number => {
      const fitted = decisionTreeClassifier({ maxDepth: 1, missing }).fit({ x: train, y: labels })
      const predicted = toFlat(fitted.predict(blind))
      return predicted.reduce((a, p, i) => a + (p === truth[i] ? 1 : 0), 0) / test.length
    }
    // A surrogate on x1 reads the missing x0 almost exactly; one learnt direction sends every such row the same way.
    expect(accuracy('surrogate')).toBeGreaterThan(0.85)
    expect(accuracy('direction')).toBeLessThan(0.65)
  })

  it('keeps the surrogates aligned with the nodes when the tree is pruned, and records them', () => {
    const y = rows.map((r, i) => (r[0] ?? 0) + (i % 5) / 10)
    const options = {
      criterion: 'squared_error' as const,
      splitter: 'best' as const,
      minSamplesSplit: 2,
      minSamplesLeaf: 1,
      minWeightFractionLeaf: 0,
      maxFeatures: 'all' as const,
      minImpurityDecrease: 0,
      maxDepth: 3,
      missing: 'surrogate' as const,
      maxSurrogates: 2,
    }
    const grown = growTree(treeData({ x: train, y }, false, 'demo'), options)
    const tree = grown.tree
    expect(tree.surrogates?.length).toBe(tree.feature.length)
    expect(tree.surrogates?.every((list) => list.length <= 2)).toBe(true)
    const collapsed = collapseTree(
      tree,
      tree.left.map((_, node) => (node === 1 ? 1 : 0)),
    )
    expect(collapsed.surrogates?.length).toBe(collapsed.feature.length)
    expect(collapsed.surrogates?.every((list, node) => (collapsed.left[node] === -1 ? list.length === 0 : true))).toBe(
      true,
    )
    expect(predictTree(collapsed, train).shape[0]).toBe(train.length)
    // The direction mode leaves the field out.
    const plain = decisionTreeRegressor({ maxDepth: 2 }).fit({ x: train, y: rows.map((r) => r[0] ?? 0) })
    expect(plain.params.surrogates).toBeUndefined()
    // The record of the growth lists the surrogates of each split.
    const recorded = treeRecordOf(grown.state, { criterion: 'squared_error', features: ['a', 'b', 'c', 'd'] })
    expect(recorded.nodes[0]?.split?.surrogates?.length).toBe(tree.surrogates?.[0]?.length)
    expect(recorded.nodes[0]?.split?.surrogates?.[0]?.feature).toBe(tree.surrogates?.[0]?.[0]?.feature)
  })
})
