import { describe, expect, it } from 'vitest'
import { toArray } from '../tensor/index.ts'
import * as M from './index.ts'

const v = (r: { readonly estimate: { readonly value: number } }): number => r.estimate.value

describe('clustering scores', () => {
  it('returns homogeneity, completeness and V-measure together as separately', () => {
    const t = [0, 0, 1, 1, 2, 2, 2]
    const p = [0, 0, 1, 2, 2, 2, 1]
    const all = M.homogeneityCompletenessVMeasure(t, p, { beta: 2 })
    expect(all.homogeneity).toBeCloseTo(v(M.homogeneityScore(t, p)), 15)
    expect(all.completeness).toBeCloseTo(v(M.completenessScore(t, p)), 15)
    expect(all.vMeasure).toBeCloseTo(v(M.vMeasureScore(t, p, { beta: 2 })), 15)
  })
})

describe('purity', () => {
  it('gives purity and inverse purity on known tables', () => {
    expect(M.purity([0, 0, 1, 1, 1], [0, 0, 0, 1, 1])).toEqual({ purity: 0.8, inversePurity: 0.8 })
    // Singleton clusters are perfectly pure and each class's commonest cluster holds half of it.
    expect(M.purity([0, 0, 1, 1], [0, 1, 2, 3])).toEqual({ purity: 1, inversePurity: 0.5 })
    // One cluster holds everything: purity is the share of the biggest class, inverse purity is 1.
    expect(M.purity([0, 0, 0, 1], [7, 7, 7, 7])).toEqual({ purity: 0.75, inversePurity: 1 })
  })

  it('is 1 and 1 for a relabelling of the classes, and swaps with the arguments', () => {
    const t = [0, 1, 2, 0, 1, 2, 2]
    expect(
      M.purity(
        t,
        t.map((c) => 10 - c),
      ),
    ).toEqual({ purity: 1, inversePurity: 1 })
    const p = [0, 0, 1, 1, 2, 2, 2]
    const forward = M.purity(t, p)
    const backward = M.purity(p, t)
    expect(forward.inversePurity).toBe(backward.purity)
    expect(forward.purity).toBe(backward.inversePurity)
  })

  it('matches the column and row maxima of the contingency table', () => {
    const t = [0, 0, 1, 1, 2, 2, 2, 1, 0]
    const p = [1, 1, 0, 2, 2, 0, 1, 1, 0]
    const { matrix } = M.contingencyMatrix(t, p)
    const rows = toArray(matrix) as number[][]
    const total = t.length
    const colMax = (rows[0] as number[]).map((_, j) => Math.max(...rows.map((r) => r[j] as number)))
    const rowMax = rows.map((r) => Math.max(...r))
    const scores = M.purity(t, p)
    expect(scores.purity).toBeCloseTo(colMax.reduce((a, b) => a + b, 0) / total, 12)
    expect(scores.inversePurity).toBeCloseTo(rowMax.reduce((a, b) => a + b, 0) / total, 12)
  })

  it('counts a sample weight as repeated samples', () => {
    const t = [0, 0, 1]
    const p = [0, 1, 1]
    expect(M.purity(t, p, { sampleWeight: [1, 1, 3] })).toEqual(M.purity([0, 0, 1, 1, 1], [0, 1, 1, 1, 1]))
  })
})
