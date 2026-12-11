import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { decisionTreeClassifier, predictTree, stumpTree } from '../trees/index.ts'
import { boxLiterals, leafBoxes, literalsBox } from './boxes.ts'
import { coverageOf } from './rule.ts'

const x = [
  [0.1, 0.2],
  [0.2, 0.8],
  [0.3, 0.4],
  [0.4, 0.9],
  [0.6, 0.1],
  [0.7, 0.7],
  [0.8, 0.3],
  [0.9, 0.6],
  [0.15, 0.55],
  [0.85, 0.95],
]
const y = [0, 0, 0, 0, 1, 1, 1, 1, 0, 1]
const tree = decisionTreeClassifier({ maxDepth: 3, record: 0 }).fit({ x, y }, { explain: false }).params

describe('leafBoxes', () => {
  it('has one box per leaf, the covers add to one and each box predicts what the tree predicts inside it', () => {
    const boxes = leafBoxes(tree)
    expect(boxes.length).toBe(tree.left.filter((l) => l < 0).length)
    expect(boxes.reduce((s, b) => s + b.cover, 0)).toBeCloseTo(1, 12)
    const grid = Array.from({ length: 11 }, (_, i) => Array.from({ length: 11 }, (_, j) => [i / 10, j / 10])).flat()
    const predicted = toFlat(predictTree(tree, grid))
    for (const [i, point] of grid.entries()) {
      const inside = boxes.filter((b) => coverageOf(boxLiterals(b), Float64Array.from(point), 2)[0] === 1)
      // The boxes tile the space: exactly one holds each point, and it has the tree's class.
      expect(inside).toHaveLength(1)
      expect(inside[0]?.label).toBe(predicted[i])
    }
  })

  it('reads the cover from the training rows of each leaf', () => {
    const stump = decisionTreeClassifier({ maxDepth: 1, record: 0 }).fit(
      { x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] },
      { explain: false },
    ).params
    expect(leafBoxes(stump).map((b) => [b.upper[0], b.lower[0], b.label, b.cover])).toEqual([
      [1.5, Number.NEGATIVE_INFINITY, 0, 0.5],
      [Number.POSITIVE_INFINITY, 1.5, 1, 0.5],
    ])
  })

  it('refuses a regression tree', () => {
    expect(() => leafBoxes(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }))).toThrow(/classification/)
  })
})

describe('boxLiterals and literalsBox', () => {
  it('are inverse on boxes: finite ends become literals and back', () => {
    for (const box of leafBoxes(tree)) {
      const back = literalsBox(boxLiterals(box), 2)
      expect(back.lower).toEqual(box.lower)
      expect(back.upper).toEqual(box.upper)
    }
  })

  it('intersects several bounds on one feature to the tightest', () => {
    const box = literalsBox(
      [
        { feature: 0, op: '>', value: 1 },
        { feature: 0, op: '>', value: 2 },
        { feature: 0, op: '<=', value: 9 },
        { feature: 0, op: '<=', value: 5 },
      ],
      2,
    )
    expect(box.lower).toEqual([2, Number.NEGATIVE_INFINITY])
    expect(box.upper).toEqual([5, Number.POSITIVE_INFINITY])
  })

  it('refuses equality literals and features outside the width', () => {
    expect(() => literalsBox([{ feature: 0, op: '==', value: 1 }], 2)).toThrow(/not a threshold/)
    expect(() => literalsBox([{ feature: 3, op: '>', value: 1 }], 2)).toThrow(/not a threshold/)
  })
})
