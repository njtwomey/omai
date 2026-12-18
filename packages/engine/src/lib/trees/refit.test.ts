import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { key } from '../random/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from './decision-tree.ts'
import { refitTree } from './refit.ts'
import { applyTree, stumpTree } from './tree.ts'

const code = (f: () => unknown): string | undefined => {
  try {
    f()
  } catch (e) {
    return e instanceof OmaiError ? e.code : 'other'
  }
  return undefined
}

describe('refitTree', () => {
  it('fills a stump from new rows: the mean of what reaches each node, and the counts', () => {
    const stump = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
    const refit = refitTree(stump, { x: [[0], [0.2], [1]], y: [1, 3, 10] })
    expect(refit.value).toEqual([[14 / 3], [2], [10]])
    expect(refit.nSamples).toEqual([3, 2, 1])
    expect(refit.weightedNSamples).toEqual([3, 2, 1])
    // The variance around the mean at each node.
    expect(refit.impurity[0]).toBeCloseTo(((1 - 14 / 3) ** 2 + (3 - 14 / 3) ** 2 + (10 - 14 / 3) ** 2) / 3, 12)
    expect(refit.impurity[1]).toBeCloseTo(1, 12)
    expect(refit.impurity[2]).toBe(0)
    // The splits are untouched.
    expect(refit.feature).toEqual(stump.feature)
    expect(refit.threshold).toEqual(stump.threshold)
  })

  it('weighs the rows', () => {
    const stump = stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 })
    const refit = refitTree(stump, { x: [[0], [0.2], [1]], y: [1, 3, 10], weights: [3, 1, 2] })
    expect(refit.value[1]?.[0]).toBeCloseTo((3 * 1 + 3) / 4, 12)
    expect(refit.weightedNSamples).toEqual([6, 4, 2])
    expect(refit.nSamples).toEqual([3, 2, 1])
  })

  it('gives a grown tree its own values back when fitted to the rows it was grown on', () => {
    const x = Array.from({ length: 30 }, (_, i) => [Math.sin(i * 1.3), Math.cos(i * 0.7)])
    const y = x.map(([a = 0, b = 0]) => a + 0.5 * b)
    const grown = decisionTreeRegressor({ maxDepth: 4 }).fit({ x, y }, { key: key(0) }).params
    const again = refitTree(grown, { x, y })
    again.value.forEach((v, node) => {
      expect(v[0]).toBeCloseTo(grown.value[node]?.[0] ?? Number.NaN, 12)
    })
    expect(again.nSamples).toEqual(grown.nSamples)
    again.impurity.forEach((v, node) => {
      expect(v).toBeCloseTo(grown.impurity[node] ?? Number.NaN, 12)
    })
  })

  it('counts the classes of a classifier, in the order of its classes', () => {
    const x = [[0], [0.1], [0.2], [1], [1.1], [1.2]]
    const grown = decisionTreeClassifier({ maxDepth: 1 }).fit({ x, y: [3, 3, 3, 7, 7, 7] }, { key: key(0) }).params
    expect(grown.classes).toEqual([3, 7])
    // New rows: the left region now holds one of each class and two of the first, the right region only the second.
    const refit = refitTree(grown, { x: [[0], [0.1], [0.2], [1], [1.1]], y: [3, 7, 3, 7, 7] })
    expect(refit.value[0]).toEqual([2, 3])
    const left = applyTree(refit, [[0]])[0] ?? 0
    const right = applyTree(refit, [[1]])[0] ?? 0
    expect(refit.value[left]).toEqual([2, 1])
    expect(refit.value[right]).toEqual([0, 2])
    expect(refit.impurity[right]).toBe(0)
    expect(refit.impurity[left]).toBeCloseTo(1 - (2 / 3) ** 2 - (1 / 3) ** 2, 12)
  })

  it('keeps the old value of a node no new row reaches, or takes that of its ancestor', () => {
    const stump = stumpTree({ feature: 0, threshold: 0.5, left: 5, right: 9 })
    const rows = { x: [[0], [0.1]], y: [1, 3] }
    const kept = refitTree(stump, rows)
    expect(kept.value[2]).toEqual(stump.value[2])
    expect(kept.nSamples[2]).toBe(0)
    expect(kept.impurity[2]).toBe(0)
    const parent = refitTree(stump, rows, { empty: 'parent' })
    expect(parent.value[2]).toEqual([2])
  })

  it('refuses a label the tree has no class for, a criterion for the other task and missing targets', () => {
    const grown = decisionTreeClassifier({ maxDepth: 1 }).fit({ x: [[0], [1]], y: [0, 1] }, { key: key(0) }).params
    expect(code(() => refitTree(grown, { x: [[0]], y: [2] }))).toBe('value')
    expect(code(() => refitTree(grown, { x: [[0]], y: [0] }, { criterion: 'squared_error' }))).toBe('value')
    expect(code(() => refitTree(grown, { x: [[0]] }))).toBe('value')
  })
})
