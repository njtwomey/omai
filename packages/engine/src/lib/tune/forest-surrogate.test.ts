import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { mean, toArray, toFlat } from '../tensor/index.ts'
import { fitForestSurrogate, treePredictions } from './forest-surrogate.ts'

const x = toArray(uniform(key(1), [30, 2])) as number[][]
const y = x.map(([a = 0, b = 0]) => Math.sin(5 * a) + b)
const queries = toArray(uniform(key(2), [6, 2])) as number[][]

describe('fitForestSurrogate', () => {
  it('predicts the average of its trees, with their disagreement as the spread', () => {
    const forest = fitForestSurrogate(x, y, key(0), { trees: 12 })
    const each = treePredictions(forest.trees, queries)
    expect(each.shape).toEqual([12, 6])
    const { mean: predicted, std } = forest.predict(queries)
    const want = toFlat(mean(each, 0))
    const rows = toArray(each) as number[][]
    for (const [i, m] of predicted.entries()) {
      expect(m).toBeCloseTo(want[i] ?? 0, 12)
      // One point to a leaf, so the leaves add nothing: the variance is that of the trees' predictions.
      const spread = rows.reduce((s, row) => s + ((row[i] ?? 0) - m) ** 2, 0) / rows.length
      expect(std[i]).toBeCloseTo(Math.sqrt(spread), 6)
    }
  })

  it('adds the variance inside the leaves (the law of total variance)', () => {
    // One tree that may not split: its single leaf has the mean and the variance of everything.
    const one = fitForestSurrogate([[0], [1], [2], [3]], [0, 2, 4, 6], key(0), { trees: 1, minSamplesLeaf: 4 })
    const p = one.predict([[1.5]])
    expect(p.mean[0]).toBeCloseTo(3, 12)
    expect(p.std[0]).toBeCloseTo(Math.sqrt(5), 12)
  })

  it('is near the data where it has been and unsure where the trees disagree', () => {
    const forest = fitForestSurrogate(x, y, key(0))
    const at = forest.predict(x)
    for (const [i, m] of at.mean.entries()) expect(Math.abs(m - (y[i] ?? 0))).toBeLessThan(1e-9)
    expect(Math.max(...forest.predict(queries).std)).toBeGreaterThan(0.05)
  })

  it('gives the same forest for the same key', () => {
    const a = fitForestSurrogate(x, y, key(3), { bootstrap: true }).predict(queries)
    const b = fitForestSurrogate(x, y, key(3), { bootstrap: true }).predict(queries)
    expect(a).toEqual(b)
  })

  it('never claims certainty of exactly zero, and refuses rows without values', () => {
    const flat = fitForestSurrogate([[0], [1]], [2, 2], key(0))
    expect(flat.predict([[0.5]]).std[0]).toBeGreaterThan(0)
    expect(() => fitForestSurrogate([[0]], [], key(0))).toThrow(/one value each/)
    expect(() => treePredictions([], queries)).toThrow(/no trees/)
  })
})
