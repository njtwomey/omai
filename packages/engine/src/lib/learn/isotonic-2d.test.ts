import { describe, expect, it } from 'vitest'
import { poolAdjacentViolators } from './calibration.ts'
import { isotonicRegression2d } from './isotonic-2d.ts'

const total = (xs: number[][]): number[] => xs.map((r) => r.reduce((a, b) => a + b, 0))
const close = (a: number[][], b: number[][], digits = 8): void => {
  for (const [i, row] of a.entries())
    for (const [j, x] of row.entries()) expect(x).toBeCloseTo(b[i]?.[j] ?? Number.NaN, digits)
}

// Whether a table does not decrease along the given orders (up to rounding).
const monotone = (f: number[][], rows: number[], columns: number[]): boolean => {
  for (const [k, r] of rows.slice(0, -1).entries())
    for (const [j] of (f[r] ?? []).entries())
      if ((f[r]?.[j] ?? 0) > (f[rows[k + 1] ?? 0]?.[j] ?? 0) + 1e-7) return false
  for (const row of f)
    for (const [k, c] of columns.slice(0, -1).entries())
      if ((row[c] ?? 0) > (row[columns[k + 1] ?? 0] ?? 0) + 1e-7) return false
  return true
}

describe('isotonicRegression2d', () => {
  it('leaves a table that is already monotone alone', () => {
    const table = [
      [1, 2, 4],
      [2, 3, 5],
      [3, 3, 6],
    ]
    const r = isotonicRegression2d(table)
    close(r.fit, table)
    expect(r.error).toBeLessThan(1e-9)
    expect(r.rowOrder).toEqual([0, 1, 2])
    expect(r.columnOrder).toEqual([0, 1, 2])
  })

  it('pools a whole 2 x 2 table when its one high cell is at the bottom of both orders: the mean, error 0.75', () => {
    const r = isotonicRegression2d([
      [1, 0],
      [0, 0],
    ])
    close(r.fit, [
      [0.25, 0.25],
      [0.25, 0.25],
    ])
    expect(r.error).toBeCloseTo(0.75, 8)
  })

  it('is the pool-adjacent-violators fit for one row or one column, weighted too', () => {
    const y = [1, 3, 2, 4, 2, 5]
    const w = [1, 1, 3, 1, 2, 1]
    const expected = poolAdjacentViolators(y, w)
    const asRow = isotonicRegression2d([y], { weights: [w] })
    const asColumn = isotonicRegression2d(
      y.map((x) => [x]),
      { weights: w.map((x) => [x]) },
    )
    for (const [i, e] of expected.entries()) {
      expect(asRow.fit[0]?.[i]).toBeCloseTo(e, 8)
      expect(asColumn.fit[i]?.[0]).toBeCloseTo(e, 8)
    }
  })

  it('satisfies the optimality condition of a projection: no monotone table is closer in the weighted sense', () => {
    const values = [
      [2, 0.5, 3, 1],
      [1, 4, 0, 2],
      [3, 1, 2, 5],
    ]
    const weights = [
      [1, 2, 1, 1],
      [1, 1, 3, 1],
      [2, 1, 1, 1],
    ]
    const r = isotonicRegression2d(values, { weights })
    expect(monotone(r.fit, [0, 1, 2], [0, 1, 2, 3])).toBe(true)
    // Monotone tables g: a rising profile of the rows plus one of the columns, constants, and the unweighted fit.
    const rising = [0, 0.3, 1]
    const climbing = [0, 0.4, 1.5, 1.7]
    const candidates: number[][][] = [0, 1, 2, 3].map((c) => values.map((row) => row.map(() => c)))
    for (const scale of [0.5, 1, 2, 5])
      candidates.push(values.map((row, i) => row.map((_, j) => scale * ((rising[i] ?? 0) + (climbing[j] ?? 0)))))
    candidates.push(isotonicRegression2d(values).fit)
    for (const g of candidates) {
      expect(monotone(g, [0, 1, 2], [0, 1, 2, 3])).toBe(true)
      let inner = 0
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 4; j++)
          inner +=
            (weights[i]?.[j] ?? 0) *
            ((values[i]?.[j] ?? 0) - (r.fit[i]?.[j] ?? 0)) *
            ((g[i]?.[j] ?? 0) - (r.fit[i]?.[j] ?? 0))
      expect(inner).toBeLessThan(1e-6)
    }
    // And the fit is no worse than any of them.
    for (const g of candidates) {
      let e = 0
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 4; j++) e += (weights[i]?.[j] ?? 0) * ((values[i]?.[j] ?? 0) - (g[i]?.[j] ?? 0)) ** 2
      expect(r.error).toBeLessThan(e + 1e-9)
    }
  })

  it('searches the orders: a table that falls along its rows is monotone the other way, with no error', () => {
    const r = isotonicRegression2d(
      [
        [3, 3],
        [2, 2],
        [1, 1],
      ],
      { rowOrder: 'search' },
    )
    expect(r.rowOrder).toEqual([2, 1, 0])
    expect(r.error).toBeLessThan(1e-9)
    close(r.fit, [
      [3, 3],
      [2, 2],
      [1, 1],
    ])
    // Given the wrong order the error is that of pooling.
    const wrong = isotonicRegression2d([
      [3, 3],
      [2, 2],
      [1, 1],
    ])
    expect(wrong.error).toBeCloseTo(4, 8)
    const both = isotonicRegression2d(
      [
        [1, 2, 3],
        [3, 4, 5],
      ],
      { rowOrder: 'search', columnOrder: 'search' },
    )
    expect(both.error).toBeLessThan(1e-9)
  })

  it('cannot represent an exclusive-or table: its best monotone fit has error 2/3 whatever the orders', () => {
    const r = isotonicRegression2d(
      [
        [0, 1],
        [1, 0],
      ],
      { rowOrder: 'search', columnOrder: 'search' },
    )
    expect(r.error).toBeCloseTo(2 / 3, 7)
    expect(monotone(r.fit, r.rowOrder, r.columnOrder)).toBe(true)
    expect(total(r.fit).reduce((a, b) => a + b, 0)).toBeCloseTo(2, 7)
  })

  it('weights pull the pooled value towards the heavy cell', () => {
    const r = isotonicRegression2d([[1, 0]], { weights: [[1, 100]] })
    expect(r.fit[0]?.[0]).toBeCloseTo(1 / 101, 8)
    expect(r.fit[0]?.[1]).toBeCloseTo(1 / 101, 8)
  })

  it('refuses malformed tables, weights and orders', () => {
    expect(() => isotonicRegression2d([1, 2, 3])).toThrow(/non-empty matrix/)
    expect(() => isotonicRegression2d([[1, Number.NaN]])).toThrow(/finite/)
    expect(() => isotonicRegression2d([[1, 2]], { weights: [[1]] })).toThrow(/must be 1 x 2/)
    expect(() => isotonicRegression2d([[1, 2]], { weights: [[1, 0]] })).toThrow(/positive/)
    expect(() => isotonicRegression2d([[1, 2]], { columnOrder: [0, 0] })).toThrow(/permutation/)
    expect(() => isotonicRegression2d([[1, 2, 3, 4, 5, 6, 7]], { columnOrder: 'search' })).toThrow(/too many/)
  })
})
