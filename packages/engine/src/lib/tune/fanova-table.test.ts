import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { fanovaTable } from './fanova-table.ts'

const flat = (t: Tensor | undefined): number[] => (t === undefined ? [] : toFlat(t))
const grid = (t: Tensor | undefined): unknown => (t === undefined ? [] : toArray(t))
const variance = (values: readonly number[]): number => {
  const m = values.reduce((a, b) => a + b, 0) / values.length
  return values.reduce((a, b) => a + (b - m) ** 2, 0) / values.length
}

describe('fanovaTable', () => {
  it('splits a two-by-two table as worked by hand', () => {
    const result = fanovaTable([
      [0, 1],
      [2, 7],
    ])
    expect(result.mean).toBe(2.5)
    expect(result.variance).toBeCloseTo(7.25, 14)
    expect(flat(result.main[0]?.marginal)).toEqual([0.5, 4.5])
    expect(flat(result.main[1]?.marginal)).toEqual([1, 4])
    expect(result.main[0]?.variance).toBeCloseTo(4, 14)
    expect(result.main[1]?.variance).toBeCloseTo(2.25, 14)
    expect(grid(result.pairs[0]?.effect)).toEqual([
      [1, -1],
      [-1, 1],
    ])
    expect(result.pairs[0]?.variance).toBeCloseTo(1, 14)
    expect(result.higher).toBeCloseTo(0, 14)
  })

  it('has no interaction for an additive table and no main effect of an axis the table does not depend on', () => {
    const f = [
      [1, 2, 4],
      [11, 12, 14],
      [101, 102, 104],
      [1001, 1002, 1004],
    ]
    const additive = fanovaTable(f)
    expect(additive.pairs[0]?.fraction).toBeCloseTo(0, 12)
    expect((additive.main[0]?.fraction ?? 0) + (additive.main[1]?.fraction ?? 0)).toBeCloseTo(1, 12)
    const flat = fanovaTable([
      [3, 5, 9],
      [3, 5, 9],
    ])
    expect(flat.main[0]?.fraction).toBeCloseTo(0, 14)
    expect(flat.main[1]?.fraction).toBeCloseTo(1, 14)
    const constant = fanovaTable([
      [2, 2],
      [2, 2],
    ])
    expect(constant.variance).toBe(0)
    expect(constant.main.map((m) => m.fraction)).toEqual([0, 0])
    expect(constant.higher).toBe(0)
  })

  it('has a main effect and an interaction that are what a plain loop gets for a random three-way table, and the shares sum to one', () => {
    const [a, b, c] = [3, 4, 5]
    const f = toArray(normal(key(11), [a, b, c])) as number[][][]
    const cell = (i: number, j: number, k: number): number => f[i]?.[j]?.[k] ?? 0
    const all: number[] = f.flat(2)
    const f0 = all.reduce((x, y) => x + y, 0) / all.length
    const result = fanovaTable(f, { axes: ['depth', 'rate', 'decay'] })
    // The marginal of the middle axis.
    const marginalB = Array.from({ length: b }, (_, j) => {
      let s = 0
      for (let i = 0; i < a; i++) for (let k = 0; k < c; k++) s += cell(i, j, k)
      return s / (a * c)
    })
    flat(result.main[1]?.marginal).forEach((v, j) => {
      expect(v).toBeCloseTo(marginalB[j] ?? Number.NaN, 14)
    })
    expect(result.main[1]?.name).toBe('rate')
    expect(result.main[1]?.variance).toBeCloseTo(variance(marginalB), 14)
    // The interaction of axes 0 and 2, entry (1, 3).
    let joint = 0
    for (let j = 0; j < b; j++) joint += cell(1, j, 3)
    joint /= b
    let rowMean = 0
    for (let j = 0; j < b; j++) for (let k = 0; k < c; k++) rowMean += cell(1, j, k)
    rowMean /= b * c
    let colMean = 0
    for (let i = 0; i < a; i++) for (let j = 0; j < b; j++) colMean += cell(i, j, 3)
    colMean /= a * b
    const pair = result.pairs.find((p) => p.axes[0] === 0 && p.axes[1] === 2)
    expect(grid(pair?.effect)).toBeDefined()
    expect(((grid(pair?.effect) as number[][])[1] ?? [])[3]).toBeCloseTo(joint - rowMean - colMean + f0, 14)
    expect(pair?.names).toEqual(['depth', 'decay'])
    expect(result.pairs).toHaveLength(3)
    // All terms are uncorrelated, so the shares of the main effects, the pairs and the rest are all of the variance.
    const shares =
      result.main.reduce((s, m) => s + m.fraction, 0) + result.pairs.reduce((s, p) => s + p.fraction, 0) + result.higher
    expect(shares).toBeCloseTo(1, 12)
    expect(result.variance).toBeCloseTo(variance(all), 14)
  })

  it('has three-way interaction as the remainder for a table that is a product of three factors', () => {
    const f = [0, 1, 2].map((i) => [0, 1, 2].map((j) => [0, 1, 2].map((k) => (i - 1) * (j - 1) * (k - 1))))
    const result = fanovaTable(f)
    expect(result.main.every((m) => m.fraction < 1e-14)).toBe(true)
    expect(result.pairs.every((p) => p.fraction < 1e-14)).toBe(true)
    expect(result.higher).toBeCloseTo(1, 12)
  })

  it('takes one axis as a vector, and refuses names of the wrong number, an empty table and entries that are not finite', () => {
    const one = fanovaTable([1, 2, 3, 6])
    expect(one.main[0]?.fraction).toBeCloseTo(1, 14)
    expect(one.pairs).toHaveLength(0)
    expect(() => fanovaTable([[1, 2]], { axes: ['a'] })).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => fanovaTable([])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => fanovaTable([[1, Number.NaN]])).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
