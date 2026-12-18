import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { decisionTreeRegressor } from '../trees/index.ts'
import { randomForestClassifier, randomForestRegressor } from './forest.ts'
import { forestProximity, forestWeights, oobCurve, quantileForest } from './forest-weights.ts'

const n = 40
const x = Array.from({ length: n }, (_, i) => [i / n, ((i * 7) % 11) / 11])
const y = x.map(([a = 0, b = 0], i) => (a < 0.5 ? 0 : 3) + b + 0.1 * Math.sin(5 * i))
const labels = x.map(([a = 0]) => (a < 0.45 ? 0 : 1))

describe('forestWeights', () => {
  const forest = randomForestRegressor({ nEstimators: 12 }).fit({ x, y }, { key: key(3) })
  const query = [
    [0.1, 0.3],
    [0.8, 0.6],
    [0.5, 0.0],
  ]
  it('sums to 1 on every query row and reproduces the forest prediction', () => {
    const w = forestWeights(forest, x, query)
    expect(w.shape).toEqual([3, n])
    for (let i = 0; i < 3; i++) {
      const row = toFlat(w).slice(i * n, (i + 1) * n)
      expect(row.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 12)
      expect(row.every((v) => v >= 0)).toBe(true)
      const mean = row.reduce((a, v, j) => a + v * (y[j] ?? 0), 0)
      expect(mean).toBeCloseTo(toFlat(forest.predict(query))[i] ?? Number.NaN, 10)
    }
  })
  it('equals the definition written out from the leaves each tree sends the rows to', () => {
    const w = forestWeights(forest, x, query)
    const leavesTrain = toFlat(forest.apply(x))
    const leavesNew = toFlat(forest.apply(query))
    const trees = forest.params.trees.length
    query.forEach((_, i) => {
      for (let j = 0; j < n; j++) {
        let expected = 0
        for (let t = 0; t < trees; t++) {
          const leaf = leavesNew[i * trees + t]
          let mass = 0
          for (let k = 0; k < n; k++) if (leavesTrain[k * trees + t] === leaf) mass += forest.params.bags[t]?.[k] ?? 0
          if (leavesTrain[j * trees + t] === leaf) expected += (forest.params.bags[t]?.[j] ?? 0) / mass
        }
        expect(w.data[i * n + j]).toBeCloseTo(expected / trees, 12)
      }
    })
  })
  it('weights every training row in the leaf alike when asked, whether its tree drew it or not', () => {
    const w = forestWeights(forest, x, query, { weights: 'leaf' })
    const leavesTrain = toFlat(forest.apply(x))
    const leavesNew = toFlat(forest.apply(query))
    const trees = forest.params.trees.length
    for (let j = 0; j < n; j++) {
      let expected = 0
      for (let t = 0; t < trees; t++) {
        const leaf = leavesNew[t]
        const inLeaf = Array.from({ length: n }, (_, k) => k).filter((k) => leavesTrain[k * trees + t] === leaf)
        if (inLeaf.includes(j)) expected += 1 / inLeaf.length
      }
      expect(w.data[j]).toBeCloseTo(expected / trees, 12)
    }
    const fitted = quantileForest({ nEstimators: 8, weights: 'leaf' }).fit({ x, y }, { key: key(1) })
    expect(fitted.params.weights).toBe('leaf')
    expect(toFlat(fitted.predictWeights(query))).toEqual(
      toFlat(forestWeights({ params: fitted.params.forest }, x, query, { weights: 'leaf' })),
    )
  })

  it('can use only some of the trees', () => {
    const one = forestWeights(forest, x, query, { trees: [4] })
    const two = forestWeights(forest, x, query, { trees: [4, 5] })
    const five = forestWeights(forest, x, query, { trees: [5] })
    two.data.forEach((v, k) => {
      expect(v).toBeCloseTo(((one.data[k] ?? 0) + (five.data[k] ?? 0)) / 2, 12)
    })
  })
  it('refuses training features of the wrong length', () => {
    expect(() => forestWeights(forest, x.slice(0, 10), query)).toThrow(/fitted on 40/)
  })
})

describe('forestProximity', () => {
  const forest = randomForestRegressor({ nEstimators: 15 }).fit({ x, y }, { key: key(1) })
  it('is symmetric with a unit diagonal and equals the share of trees with a shared leaf', () => {
    const prox = forestProximity(forest, x)
    const leaves = toFlat(forest.apply(x))
    const trees = 15
    for (const [i, j] of [
      [0, 1],
      [3, 30],
      [10, 11],
    ] as const) {
      let same = 0
      for (let t = 0; t < trees; t++) if (leaves[i * trees + t] === leaves[j * trees + t]) same++
      expect(prox.data[i * n + j]).toBeCloseTo(same / trees, 12)
      expect(prox.data[i * n + j]).toBe(prox.data[j * n + i])
    }
    expect(prox.data[5 * n + 5]).toBe(1)
  })
  it('counts only the trees that left both rows out when asked', () => {
    const oob = forestProximity(forest, x, { oobOnly: true })
    const bags = forest.params.bags
    const leaves = toFlat(forest.apply(x))
    const [i, j] = [2, 3]
    let both = 0
    let same = 0
    for (let t = 0; t < 15; t++) {
      if (bags[t]?.[i] === 0 && bags[t]?.[j] === 0) {
        both++
        if (leaves[i * 15 + t] === leaves[j * 15 + t]) same++
      }
    }
    expect(both).toBeGreaterThan(0)
    expect(oob.data[i * n + j]).toBeCloseTo(same / both, 12)
  })
})

describe('oobCurve', () => {
  it("ends at the forest's own out-of-bag error and score, for a classifier", () => {
    const f = randomForestClassifier({ nEstimators: 25 }).fit({ x, y: labels }, { key: key(2) })
    const err = oobCurve(f, { x, y: labels })
    const score = oobCurve(f, { x, y: labels }, { scoring: 'score' })
    expect(err).toHaveLength(25)
    expect(score.at(-1)).toBeCloseTo(f.params.oobScore ?? Number.NaN, 12)
    expect(err.at(-1)).toBeCloseTo(1 - (f.params.oobScore ?? Number.NaN), 12)
  })
  it("ends at the forest's out-of-bag R-squared for a regressor, and has a small error", () => {
    const f = randomForestRegressor({ nEstimators: 25 }).fit({ x, y }, { key: key(2) })
    const score = oobCurve(f, { x, y }, { scoring: 'score' })
    expect(score.at(-1)).toBeCloseTo(f.params.oobScore ?? Number.NaN, 10)
    const mse = oobCurve(f, { x, y })
    expect(mse.at(-1)).toBeLessThan((0.5 * y.reduce((a, v) => a + (v - y.reduce((s, u) => s + u, 0) / n) ** 2, 0)) / n)
  })
})

describe('quantileForest', () => {
  it('with one leaf holding every row, a quantile is the smallest response reaching that share', () => {
    const values = [9, 3, 7, 1, 5, 10, 2, 8, 6, 4]
    const rows = values.map((_, i) => [i])
    const f = quantileForest({ nEstimators: 1, bootstrap: false, minSamplesLeaf: 10, maxFeatures: 'all' }).fit(
      { x: rows, y: values },
      { key: key(0) },
    )
    const q = f.predictQuantiles([[3]], [0, 0.1, 0.5, 0.55, 1])
    expect(Array.from(q.data)).toEqual([1, 1, 5, 6, 10])
    expect(toFlat(f.predict([[3]]))[0]).toBeCloseTo(5.5, 12)
    expect(() => f.predictQuantiles([[3]], [1.5])).toThrow(/levels/)
  })
  it('gives non-crossing quantiles that widen where the noise is larger', () => {
    const xs = Array.from({ length: 80 }, (_, i) => [i / 80])
    const ys = xs.map(([v = 0], i) => (i % 2 === 0 ? 1 : -1) * (0.05 + (v > 0.5 ? 1 : 0)) + v)
    const f = quantileForest({ nEstimators: 20, minSamplesLeaf: 6 }).fit({ x: xs, y: ys }, { key: key(4) })
    const q = f.predictQuantiles([[0.2], [0.8]], [0.1, 0.5, 0.9])
    const d = q.data
    for (const r of [0, 1]) {
      expect(d[r * 3] ?? 0).toBeLessThanOrEqual(d[r * 3 + 1] ?? 0)
      expect(d[r * 3 + 1] ?? 0).toBeLessThanOrEqual(d[r * 3 + 2] ?? 0)
    }
    expect((d[5] ?? 0) - (d[3] ?? 0)).toBeGreaterThan(3 * ((d[2] ?? 0) - (d[0] ?? 0)))
    expect(toFlat(f.predict([[0.2]]))[0]).toBeCloseTo(0.2, 0)
    expect(f.predictWeights([[0.2]]).shape).toEqual([1, 80])
  })
})

describe('the leaf neighbours of a single tree', () => {
  it('shares the weight among the training rows in the query leaf', () => {
    const rows = [[0], [1], [2], [3], [4]]
    const tree = decisionTreeRegressor({ maxDepth: 1 }).fit({ x: rows, y: [0, 0, 5, 5, 5] })
    const third = 1 / 3
    expect(toArray(forestWeights(tree, rows, [[0.4], [9]]))).toEqual([
      [0.5, 0.5, 0, 0, 0],
      [0, 0, third, third, third],
    ])
  })
})
