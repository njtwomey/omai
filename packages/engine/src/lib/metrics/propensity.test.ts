import { describe, expect, it } from 'vitest'
import { tensor, toArray, toFlat } from '../tensor/index.ts'
import { jainPropensities, precisionAtK, propensityScoredPrecisionAtK } from './index.ts'

describe('jainPropensities', () => {
  it('follows the formula of the paper, as numpy evaluates it', () => {
    // 1 / (1 + (ln N - 1) (B + 1)^A (N_l + B)^(-A)), values from numpy.
    const p = toFlat(jainPropensities([1000, 10, 0], { n: 1000, a: 0.5, b: 0.5 }))
    const expected = [0.81383573, 0.30931774, 0.08902712]
    expected.forEach((v, i) => {
      expect(p[i]).toBeCloseTo(v, 7)
    })
    const q = toFlat(jainPropensities([100, 10, 1, 0], { n: 100 }))
    ;[0.68020269, 0.39101731, 0.21714724, 0.17317032].forEach((v, i) => {
      expect(q[i]).toBeCloseTo(v, 7)
    })
  })

  it('rises with the label count, stays in (0, 1] and is 1 only in the limit', () => {
    const counts = toArray(tensor([0, 1, 5, 20, 100, 1000, 100000])) as number[]
    const p = toFlat(jainPropensities(counts, { n: 100000 }))
    for (let i = 1; i < p.length; i++) expect(p[i] ?? 0).toBeGreaterThan(p[i - 1] ?? 1)
    expect(p[0] ?? 0).toBeGreaterThan(0)
    expect(p.at(-1) ?? 2).toBeLessThanOrEqual(1)
    expect(p.at(-1) ?? 0).toBeGreaterThan(0.95)
  })

  it('refuses a dataset too small for the model and a negative count', () => {
    expect(() => jainPropensities([1, 2], { n: 2 })).toThrow(/above e/)
    expect(() => jainPropensities([-1, 2], { n: 100 })).toThrow(/non-negative/)
  })
})

describe('propensityScoredPrecisionAtK', () => {
  // Four rows over five labels: truth, scores and propensities written out by hand.
  const truth = [
    [1, 0, 1, 0, 0],
    [0, 1, 0, 0, 1],
    [0, 0, 0, 0, 0],
    [1, 1, 1, 0, 0],
  ]
  const scores = [
    [0.9, 0.1, 0.8, 0.3, 0.2],
    [0.2, 0.9, 0.3, 0.8, 0.1],
    [0.5, 0.4, 0.3, 0.2, 0.1],
    [0.1, 0.2, 0.3, 0.9, 0.8],
  ]
  const propensities = [0.9, 0.5, 0.25, 0.8, 0.1]

  // The definition, written out per row.
  const definition = (k: number): { raw: number; ideal: number } => {
    let raw = 0
    let ideal = 0
    truth.forEach((row, i) => {
      const order = [0, 1, 2, 3, 4].sort((a, b) => (scores[i]?.[b] ?? 0) - (scores[i]?.[a] ?? 0) || a - b)
      raw += order.slice(0, k).reduce((s, l) => s + (row[l] ? 1 / (propensities[l] ?? 1) : 0), 0) / k
      const gains = row.map((v, l) => (v ? 1 / (propensities[l] ?? 1) : 0)).sort((a, b) => b - a)
      ideal += gains.slice(0, k).reduce((s, g) => s + g, 0) / k
    })
    return { raw: raw / truth.length, ideal: ideal / truth.length }
  }

  it('matches the definition for k = 1, 2, 3, raw and normalised', () => {
    for (const k of [1, 2, 3]) {
      const expected = definition(k)
      const raw = propensityScoredPrecisionAtK(truth, scores, { k, propensities, normalise: false })
      expect(raw.estimate.value).toBeCloseTo(expected.raw, 12)
      const normalised = propensityScoredPrecisionAtK(truth, scores, { k, propensities })
      expect(normalised.estimate.value).toBeCloseTo(expected.raw / expected.ideal, 12)
      expect(normalised.breakdown?.['ideal']).toBeCloseTo(expected.ideal, 12)
    }
  })

  it('is precision at k when every propensity is 1', () => {
    const ones = [1, 1, 1, 1, 1]
    for (const k of [1, 2, 3]) {
      const psp = propensityScoredPrecisionAtK(truth, scores, { k, propensities: ones, normalise: false })
      expect(psp.estimate.value).toBeCloseTo(precisionAtK(truth, scores, { k }).estimate.value, 12)
    }
  })

  it('is one for the best ranking and below one for a worse one', () => {
    const gains = truth.map((row) => row.map((v, l) => (v ? 1 / (propensities[l] ?? 1) : 0)))
    expect(propensityScoredPrecisionAtK(truth, gains, { k: 2, propensities }).estimate.value).toBeCloseTo(1, 12)
    expect(propensityScoredPrecisionAtK(truth, scores, { k: 2, propensities }).estimate.value).toBeLessThan(1)
  })

  it('pays more for a hit on a rare label than on a common one, at equal precision', () => {
    const y = [[1, 1, 0, 0]]
    const p = [0.9, 0.1, 0.5, 0.5]
    const commonFirst = propensityScoredPrecisionAtK(y, [[0.9, 0.1, 0.3, 0.2]], {
      k: 1,
      propensities: p,
      normalise: false,
    })
    const rareFirst = propensityScoredPrecisionAtK(y, [[0.1, 0.9, 0.3, 0.2]], {
      k: 1,
      propensities: p,
      normalise: false,
    })
    expect(precisionAtK(y, [[0.9, 0.1, 0.3, 0.2]], { k: 1 }).estimate.value).toBe(1)
    expect(precisionAtK(y, [[0.1, 0.9, 0.3, 0.2]], { k: 1 }).estimate.value).toBe(1)
    expect(commonFirst.estimate.value).toBeCloseTo(1 / 0.9, 12)
    expect(rareFirst.estimate.value).toBeCloseTo(10, 12)
  })

  it('breaks ties by the lower index, weights rows, and reads one row as a vector', () => {
    const tied = propensityScoredPrecisionAtK([[0, 1, 1]], [[0.5, 0.5, 0.5]], {
      k: 1,
      propensities: [1, 0.5, 0.25],
      normalise: false,
    })
    expect(tied.estimate.value).toBe(0)
    const rows = propensityScoredPrecisionAtK(truth, scores, { k: 2, propensities, normalise: false })
    const weighted = propensityScoredPrecisionAtK(truth, scores, {
      k: 2,
      propensities,
      normalise: false,
      sampleWeight: [1, 1, 0, 1],
    })
    const kept = propensityScoredPrecisionAtK(
      [truth[0] ?? [], truth[1] ?? [], truth[3] ?? []],
      [scores[0] ?? [], scores[1] ?? [], scores[3] ?? []],
      { k: 2, propensities, normalise: false },
    )
    expect(weighted.estimate.value).toBeCloseTo(kept.estimate.value, 12)
    expect(rows.n).toBe(4)
    const one = propensityScoredPrecisionAtK(truth[0] ?? [], scores[0] ?? [], { k: 2, propensities, normalise: false })
    const first = propensityScoredPrecisionAtK([truth[0] ?? []], [scores[0] ?? []], {
      k: 2,
      propensities,
      normalise: false,
    })
    expect(one.estimate.value).toBeCloseTo(first.estimate.value, 12)
  })

  it('refuses a bad k, a propensity outside (0, 1] and mismatched shapes', () => {
    expect(() => propensityScoredPrecisionAtK(truth, scores, { k: 0, propensities })).toThrow(/k must be/)
    expect(() => propensityScoredPrecisionAtK(truth, scores, { k: 6, propensities })).toThrow(/k must be/)
    expect(() => propensityScoredPrecisionAtK(truth, scores, { k: 1, propensities: [1, 1, 1, 1, 1.5] })).toThrow(
      /in \(0, 1\]/,
    )
    expect(() => propensityScoredPrecisionAtK(truth, scores, { k: 1, propensities: [1, 1, 1] })).toThrow(
      /one propensity/,
    )
    expect(() => propensityScoredPrecisionAtK(truth, [[1, 2]], { k: 1, propensities })).toThrow(/shapes differ/)
  })
})
