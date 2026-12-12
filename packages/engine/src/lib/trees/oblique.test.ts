import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { key, normal } from '../random/index.ts'
import { asTensor, matmul, mul, sum, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  applyOblique,
  decisionTreeClassifier,
  exportObliqueText,
  leafCount,
  obliqueDepth,
  obliqueGrowAlgorithm,
  obliquePath,
  obliqueProbabilities,
  obliqueStump,
  obliqueTreeClassifier,
  obliqueTreeDefaults,
  obliqueTreeRegressor,
  treeData,
} from './index.ts'

// Two classes either side of the line 0.6 x0 + 0.8 x1 = -0.2 in a cloud of 300 points.
const points = mul(normal(key(1), [300, 2]), 2)
const normal0 = [0.6, 0.8]
const margin = toFlat(matmul(points, asTensor([[0.6], [0.8]])))
const labels = Array.from(margin, (m) => (m + 0.2 > 0 ? 1 : 0))
const diagonal = { x: points, y: labels }

describe('oblique trees on a slanted boundary', () => {
  it('splits a rotated boundary once where the axis-parallel tree needs many leaves', () => {
    const cart1 = decisionTreeClassifier({ maxDepth: 1 }).fit(diagonal)
    expect(cart1.score?.(diagonal)).toBeLessThan(0.9)
    const cart6 = decisionTreeClassifier({ maxDepth: 6 }).fit(diagonal)
    expect(leafCount(cart6.params)).toBeGreaterThan(10)
    for (const splitter of ['logistic', 'oc1'] as const) {
      const fitted = obliqueTreeClassifier({ maxDepth: 1, splitter }).fit(diagonal)
      expect(fitted.leaves).toBe(2)
      expect(fitted.score?.(diagonal)).toBeGreaterThan(0.98)
    }
  })

  it('finds the direction of the boundary and its offset', () => {
    for (const splitter of ['logistic', 'oc1'] as const) {
      const { direction, threshold } = obliqueTreeClassifier({ maxDepth: 1, splitter }).fit(diagonal).params
      const cosine = (direction[0] as number[]).reduce((a, w, j) => a + w * (normal0[j] as number), 0)
      expect(Math.abs(cosine)).toBeGreaterThan(0.99)
      expect(Math.abs((threshold[0] as number) * Math.sign(cosine) + 0.2)).toBeLessThan(0.25)
    }
  })

  it('has a unit direction at every internal node and leaves without one', () => {
    const { direction, left } = obliqueTreeClassifier({ maxDepth: 3, splitter: 'oc1' }).fit(diagonal).params
    direction.forEach((w, i) => {
      if ((left[i] as number) < 0) expect(w).toEqual([])
      else expect(w.reduce((a, v) => a + v * v, 0)).toBeCloseTo(1, 12)
    })
  })
})

describe('oblique tree verbs', () => {
  const fitted = obliqueTreeClassifier({ maxDepth: 3, minSamplesLeaf: 3 }).fit(diagonal)

  it('has the path end at the leaf apply gives, and each margin say which way the row went', () => {
    const rows = toArray(points) as number[][]
    const leaves = Array.from(fitted.apply(rows))
    const paths = fitted.decisionPath(rows)
    const margins = toArray(fitted.margins(rows)) as number[][]
    paths.forEach((path, i) => {
      expect(path.at(-1)).toBe(leaves[i])
      path.slice(0, -1).forEach((node, step) => {
        const child = path[step + 1]
        const wentLeft = child === fitted.params.left[node]
        expect(((margins[i] as number[])[node] as number) <= 0).toBe(wentLeft)
      })
    })
    expect(obliquePath(fitted.params, rows)).toEqual(paths)
    expect(Array.from(applyOblique(fitted.params, rows))).toEqual(leaves)
  })

  it('gives probabilities that sum to one, predictions that are their argmax, and the depth and leaves asked for', () => {
    const p = obliqueProbabilities(fitted.params, points)
    const sums = toFlat(sum(p, 1))
    expect(Math.max(...Array.from(sums, (v) => Math.abs(v - 1)))).toBeLessThan(1e-12)
    const predicted = toFlat(fitted.predict(points))
    const proba = toArray(fitted.predictProba?.(points) ?? p) as number[][]
    proba.forEach((row, i) => {
      expect(predicted[i]).toBe((row[1] as number) > 0.5 ? 1 : 0)
    })
    expect(fitted.depth).toBe(obliqueDepth(fitted.params))
    expect(fitted.depth).toBeLessThanOrEqual(3)
    expect(fitted.leaves).toBe(fitted.params.left.filter((l) => l < 0).length)
  })

  it('writes the tree as text and keeps its parameters through JSON', () => {
    const text = exportObliqueText(obliqueStump({ direction: [0.6, 0.8], threshold: 1, left: 0, right: 1 }), ['a', 'b'])
    expect(text).toBe('0.6 a + 0.8 b <= 1\n|   class 0\n0.6 a + 0.8 b > 1\n|   class 1')
    const revived = obliqueTreeClassifier({ maxDepth: 3, minSamplesLeaf: 3 }).revive(
      JSON.parse(JSON.stringify(fitted.params)),
    )
    expect(toFlat(revived.predict(points))).toEqual(toFlat(fitted.predict(points)))
  })
})

describe('splitters and tasks', () => {
  it('reaches every class of three blobs with a depth-2 tree', () => {
    const centres = [
      [0, 0],
      [5, 0],
      [0, 5],
    ]
    const noise = toArray(mul(normal(key(2), [90, 2]), 0.6)) as number[][]
    const x = noise.map((row, i) => row.map((v, j) => v + ((centres[i % 3] as number[])[j] as number)))
    const y = noise.map((_, i) => i % 3)
    for (const splitter of ['logistic', 'oc1'] as const) {
      const fitted = obliqueTreeClassifier({ maxDepth: 2, splitter }).fit({ x, y })
      expect(fitted.classes).toEqual([0, 1, 2])
      expect(fitted.score?.({ x, y })).toBeGreaterThan(0.97)
    }
  })

  it('splits a regression target by a hyperplane and averages the leaves', () => {
    const y = labels.map((c) => (c === 1 ? 5 : -1))
    for (const splitter of ['logistic', 'oc1'] as const) {
      const fitted = obliqueTreeRegressor({ maxDepth: 1, splitter }).fit({ x: points, y })
      const means = (fitted.params.value as number[][])
        .filter((_, i) => (fitted.params.left[i] as number) < 0)
        .map((v) => v[0] as number)
      expect(Math.min(...means)).toBeCloseTo(-1, 0)
      expect(Math.max(...means)).toBeCloseTo(5, 0)
      expect(fitted.params.value[1]).toHaveLength(1)
      expect(fitted.score?.({ x: points, y })).toBeGreaterThan(0.93)
    }
  })

  it('never does worse at the root with more OC1 restarts, and repeats exactly for the same key', () => {
    const cost = (restarts: number): number => {
      const t = obliqueTreeClassifier({ maxDepth: 1, splitter: 'oc1', restarts, jumps: 0 }).fit({
        x: points,
        y: labels.map((c, i) => (i % 9 === 0 ? 1 - c : c)),
      }).params
      return (
        (t.nSamples[1] as number) * (t.impurity[1] as number) + (t.nSamples[2] as number) * (t.impurity[2] as number)
      )
    }
    expect(cost(6)).toBeLessThanOrEqual(cost(0) + 1e-12)
    const a = obliqueTreeClassifier({ maxDepth: 2, splitter: 'oc1' }).fit(diagonal).params
    const b = obliqueTreeClassifier({ maxDepth: 2, splitter: 'oc1' }).fit(diagonal).params
    expect(a).toEqual(b)
  })

  it('treats a weight of two like a duplicated row', () => {
    const x = [
      [0, 0],
      [2, 0],
      [0, 2],
      [1, 1.5],
      [3, 3],
      [4, 1],
      [1, 4],
      [3.5, 2],
      [2.4, 2.5],
    ]
    const y = [0, 0, 0, 0, 1, 1, 1, 1, 0]
    const weighted = obliqueTreeClassifier({ maxDepth: 2, splitter: 'logistic' }).fit({
      x,
      y,
      weights: [1, 1, 1, 1, 1, 1, 1, 1, 2],
    })
    const duplicated = obliqueTreeClassifier({ maxDepth: 2, splitter: 'logistic' }).fit({
      x: [...x, x[8] as number[]],
      y: [...y, 0],
    })
    expect(weighted.params.threshold[0]).toBeCloseTo(duplicated.params.threshold[0] as number, 4)
    expect(weighted.params.value[0]).toEqual(duplicated.params.value[0])
  })
})

describe('the grower as an algorithm', () => {
  const data = treeData({ x: points, y: labels }, true, 'test')

  it('decides one node a step, breadth-first, and reports the leaves, depth and impurity', () => {
    const algorithm = obliqueGrowAlgorithm(data, { ...obliqueTreeDefaults, maxDepth: 2 })
    const one = runAlgorithm(algorithm, { maxSteps: 1 })
    expect(one.state.decided).toBe(1)
    expect(one.state.nodes).toHaveLength(3)
    const all = runAlgorithm(algorithm, { maxSteps: 50 })
    expect(all.state.decided).toBe(all.state.nodes.length)
    expect(all.state.nodes.every((node, i) => i < all.state.decided && node.rows.length === 0)).toBe(true)
    const observed = algorithm.observe?.(all.state, all.steps)
    expect(observed?.metrics?.['leaves']).toBe(all.state.nodes.filter((n) => n.left < 0).length)
    expect(observed?.metrics?.['depth']).toBeLessThanOrEqual(2)
  })

  it('refuses a regression criterion on classes, a classification one on numbers, depth 0 and missing values', () => {
    expect(() => obliqueGrowAlgorithm(data, { ...obliqueTreeDefaults, criterion: 'squared_error' })).toThrow(OmaiError)
    expect(() => obliqueGrowAlgorithm(data, { ...obliqueTreeDefaults, maxDepth: 0 })).toThrow(/maxDepth/)
    expect(() => obliqueTreeRegressor({ criterion: 'gini' }).fit({ x: [[0], [1], [2]], y: [0, 1, 2] })).toThrow(
      /criterion/,
    )
    expect(() => obliqueTreeClassifier().fit({ x: [[0], [Number.NaN], [2], [3]], y: [0, 1, 0, 1] })).toThrow(/missing/)
  })
})
