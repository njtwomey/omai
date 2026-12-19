import { describe, expect, it } from 'vitest'
import { toArray } from '../tensor/index.ts'
import { labelPowerset } from './multilabel.ts'
import { kNeighboursClassifier } from './neighbours.ts'

// Ten rows of each of two combinations, and one row each of two rarer ones whose labels include both.
const x = [
  ...Array.from({ length: 10 }, (_, i) => [i * 0.1]),
  ...Array.from({ length: 10 }, (_, i) => [5 + i * 0.1]),
  [2.5],
  [7.5],
]
const y = [
  ...Array.from({ length: 10 }, () => [1, 0, 0]),
  ...Array.from({ length: 10 }, () => [0, 1, 0]),
  [1, 1, 0],
  [1, 1, 1],
]
const base = (): ReturnType<typeof kNeighboursClassifier> => kNeighboursClassifier({ nNeighbors: 1 })

describe('labelPowerset: pruned sets', () => {
  it('keeps every combination by default, as before', () => {
    const f = labelPowerset({ estimator: base() }).fit({ x, y })
    expect(f.params.plan.combinations).toEqual([
      [0, 1, 0],
      [1, 0, 0],
      [1, 1, 0],
      [1, 1, 1],
    ])
    expect(f.params.plan.prunedRows).toBe(0)
    expect(f.params.plan.reintroducedRows).toBe(0)
    expect((f.params.models[0] as { x: number[][] }).x.length).toBe(22)
  })

  it('prunes the combinations with fewer rows than minCount and drops their rows', () => {
    const f = labelPowerset({ estimator: base(), minCount: 3 }).fit({ x, y })
    expect(f.params.plan.combinations).toEqual([
      [0, 1, 0],
      [1, 0, 0],
    ])
    expect(f.params.plan.prunedRows).toBe(2)
    expect(f.params.plan.reintroducedRows).toBe(0)
    const memory = f.params.models[0] as unknown as { x: number[][]; codes: number[] }
    expect(memory.x.length).toBe(20)
    // Only the two kept combinations are ever predicted, even beside the pruned rows.
    expect(toArray(f.predict([[2.5], [7.5]]))).toEqual([
      [1, 0, 0],
      [0, 1, 0],
    ])
    expect(f.predictCombinations([[2.5]]).shape).toEqual([1, 2])
  })

  it('adds a pruned row back as the largest kept subsets of its labels, the most frequent first', () => {
    const one = labelPowerset({ estimator: base(), minCount: 3, reintroduce: 1 }).fit({ x, y })
    // Both rare rows hold both kept combinations (size 1, 10 rows each): the first in lexicographic order is taken.
    expect(one.params.plan.reintroducedRows).toBe(2)
    const memory = one.params.models[0] as unknown as { x: number[][]; codes: number[] }
    expect(memory?.x.length).toBe(22)
    const copies = memory?.x.filter((row) => row[0] === 2.5 || row[0] === 7.5) ?? []
    expect(copies.length).toBe(2)
    const both = labelPowerset({ estimator: base(), minCount: 3, reintroduce: 5 }).fit({ x, y })
    expect(both.params.plan.reintroducedRows).toBe(4)
    expect((both.params.models[0] as { x: number[][] }).x.length).toBe(24)
    // With the row at 2.5 back as combination [0, 1, 0] (the first of the tie), its neighbourhood now predicts it.
    expect(toArray(one.predict([[2.5]]))).toEqual([[0, 1, 0]])
  })

  it('ranks the subsets of a pruned row by size before count', () => {
    // [1, 1, 0] has 3 rows and [1, 0, 0] has 10, both inside the rare row [1, 1, 1]: the larger one is taken back.
    const labels = [
      ...Array.from({ length: 10 }, () => [1, 0, 0]),
      ...Array.from({ length: 3 }, () => [1, 1, 0]),
      [1, 1, 1],
      [0, 0, 1],
    ]
    const xs = labels.map((_, i) => [i])
    const f = labelPowerset({ estimator: base(), minCount: 3, reintroduce: 1 }).fit({ x: xs, y: labels })
    expect(f.params.plan.combinations).toEqual([
      [1, 0, 0],
      [1, 1, 0],
    ])
    expect(f.params.plan.prunedRows).toBe(2)
    // Row 13 ([1, 1, 1]) comes back once, as the class of [1, 1, 0]; row 14 ([0, 0, 1]) has no kept subset and goes.
    expect(f.params.plan.reintroducedRows).toBe(1)
    const memory = f.params.models[0] as unknown as { x: number[][]; codes: number[] }
    const at = memory.x.findIndex((row) => row[0] === 13)
    expect(memory.codes[at]).toBe(1)
    expect(memory.x.some((row) => row[0] === 14)).toBe(false)
  })

  it('refuses a minCount no combination reaches and bad knobs', () => {
    expect(() => labelPowerset({ estimator: base(), minCount: 11 }).fit({ x, y })).toThrow(/fewer than minCount/)
    expect(() => labelPowerset({ estimator: base(), minCount: 0 }).fit({ x, y })).toThrow(/minCount/)
    expect(() => labelPowerset({ estimator: base(), reintroduce: -1 }).fit({ x, y })).toThrow(/reintroduce/)
  })
})
