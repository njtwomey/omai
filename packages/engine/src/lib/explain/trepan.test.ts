import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { fromStorage, stack, sub, tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm, stateFromJson, stateToJson } from '../trace/index.ts'
import { treePredict } from '../trees/index.ts'
import { type TrepanState, trepan, trepanAlgorithm } from './trepan.ts'

const rows = [
  [0.1, 0.3],
  [0.2, 0.9],
  [0.4, 0.1],
  [0.45, 0.6],
  [0.55, 0.2],
  [0.7, 0.8],
  [0.9, 0.4],
  [0.95, 0.7],
]

/** The black box: class 1 above 0.5 on the first feature. */
const threshold = (x: Tensor): Tensor => {
  const flat = toFlat(x)
  const d = x.shape[1] ?? 1
  return fromStorage(
    Float64Array.from({ length: x.shape[0] ?? 0 }, (_, i) => ((flat[i * d] ?? 0) > 0.5 ? 1 : 0)),
    [x.shape[0] ?? 0],
    'float64',
  )
}

/** Class 1 where both features are above 0.5: a greedy tree finds it, which it cannot for the XOR. */
const both = (x: Tensor): Tensor => {
  const flat = toFlat(x)
  return fromStorage(
    Float64Array.from({ length: x.shape[0] ?? 0 }, (_, i) =>
      (flat[2 * i] ?? 0) > 0.5 && (flat[2 * i + 1] ?? 0) > 0.5 ? 1 : 0,
    ),
    [x.shape[0] ?? 0],
    'float64',
  )
}

/** Class 1 where exactly one of the two features is above 0.5. */
const xor = (x: Tensor): Tensor => {
  const flat = toFlat(x)
  return fromStorage(
    Float64Array.from({ length: x.shape[0] ?? 0 }, (_, i) =>
      (flat[2 * i] ?? 0) > 0.5 !== (flat[2 * i + 1] ?? 0) > 0.5 ? 1 : 0,
    ),
    [x.shape[0] ?? 0],
    'float64',
  )
}

const grid = Array.from({ length: 10 }, (_, i) =>
  Array.from({ length: 10 }, (_, j) => [(i + 0.5) / 10, (j + 0.5) / 10]),
).flat()
const agreement = (tree: Parameters<typeof treePredict>[0], box: (x: Tensor) => Tensor): number => {
  const a = toFlat(treePredict(tree, grid))
  const b = toFlat(box(tensor(grid)))
  return a.filter((v, i) => v === b[i]).length / a.length
}

describe('trepan', () => {
  it('finds the threshold of a black box from eight rows and its queries', () => {
    const tree = trepan(threshold, rows, { sMin: 60, key: key(0) })
    expect(tree.feature[0]).toBe(0)
    expect(tree.threshold[0]).toBeGreaterThan(0.45)
    expect(tree.threshold[0]).toBeLessThan(0.56)
    expect(agreement(tree, threshold)).toBeGreaterThanOrEqual(0.95)
    // The root had eight training rows and was topped up to 60 examples with 52 queries.
    expect(tree.cover[0]).toBe(60)
    expect(tree.queries[0]).toBe(52)
    expect(tree.reach[0]).toBe(1)
  })

  it('draws each node’s queries inside the node’s box, so every example satisfies its path', () => {
    const algorithm = trepanAlgorithm(xor, grid, { sMin: 40, maxInternalNodes: 3, key: key(1) })
    const { state } = runAlgorithm(algorithm, { maxSteps: 3, key: key(1) })
    expect(state.internal).toBe(3)
    for (const node of state.nodes) {
      const flat = toFlat(node.x)
      const m = node.x.shape[0] ?? 0
      expect(m).toBeGreaterThanOrEqual(40)
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < 2; j++) {
          const v = flat[i * 2 + j] ?? Number.NaN
          expect(v).toBeGreaterThan(node.lower[j] ?? Number.NEGATIVE_INFINITY)
          expect(v).toBeLessThanOrEqual(node.upper[j] ?? Number.POSITIVE_INFINITY)
        }
      }
    }
  })

  it('grows the two splits a conjunction needs and stops when the leaves are pure', () => {
    const tree = trepan(both, grid, { sMin: 40, maxInternalNodes: 5, key: key(2) })
    expect(tree.childrenLeft.filter((l) => l >= 0)).toHaveLength(2)
    expect(agreement(tree, both)).toBeGreaterThanOrEqual(0.95)
    // The first split is on one feature, the second below it on the other.
    const [first, second] = [
      tree.feature[0],
      tree.feature[tree.childrenLeft[0] === -1 ? 0 : 1] === -2
        ? tree.feature[tree.childrenRight[0] ?? 0]
        : tree.feature[tree.childrenLeft[0] ?? 0],
    ]
    expect(new Set([first, second]).size).toBe(2)
  })

  it('splits only as often as it is allowed to, and not at all for a constant black box', () => {
    const one = trepan(both, grid, { sMin: 40, maxInternalNodes: 1, key: key(2) })
    expect(one.childrenLeft.filter((l) => l >= 0)).toHaveLength(1)
    const constant = trepan(() => tensor(Array.from({ length: 1 }, () => 1)), rows, { sMin: 20 })
    expect(constant.childrenLeft).toEqual([-1])
  })

  it('is a pure function of the key and reads class scores by their largest column', () => {
    const a = trepan(threshold, rows, { sMin: 40, key: key(3) })
    const b = trepan(threshold, rows, { sMin: 40, key: key(3) })
    expect(a).toEqual(b)
    expect(trepan(threshold, rows, { sMin: 40, key: key(4) }).threshold[0]).not.toBe(a.threshold[0])
    const scores = (x: Tensor): Tensor => {
      const label = threshold(x)
      return stack([sub(1, label) as Tensor, label], 1) as Tensor
    }
    expect(trepan(scores, rows, { sMin: 40, key: key(3) })).toEqual(a)
  })

  it('draws queries from the joint density as well', () => {
    const tree = trepan(threshold, rows, { sMin: 60, inputModel: 'joint', key: key(5) })
    expect(tree.feature[0]).toBe(0)
    expect(agreement(tree, threshold)).toBeGreaterThanOrEqual(0.9)
  })

  it('keeps its state through serialisation, as a stepped algorithm does', () => {
    const algorithm = trepanAlgorithm(threshold, rows, { sMin: 30, key: key(6) })
    const { state } = runAlgorithm(algorithm, { maxSteps: 2, key: key(6) })
    const again = stateFromJson(stateToJson(state)) as TrepanState
    expect(again.internal).toBe(state.internal)
    expect(again.open).toEqual(state.open)
    expect(toFlat(again.nodes[0]?.x as Tensor)).toEqual(toFlat(state.nodes[0]?.x as Tensor))
  })

  it('refuses a single row and options out of range', () => {
    expect(() => trepan(threshold, [[0.1, 0.2]])).toThrow(/at least two/)
    expect(() => trepan(threshold, rows, { sMin: 1 })).toThrow(/sMin/)
    expect(() => trepan(threshold, rows, { delta: 0 })).toThrow(/delta/)
  })
})
