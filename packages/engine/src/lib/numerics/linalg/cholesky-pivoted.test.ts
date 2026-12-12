import { describe, expect, it } from 'vitest'
import { asTensor, matmul, sub, swapaxes, toArray, toFlat } from '../../tensor/index.ts'
import { pivotedCholesky } from './cholesky.ts'

const maxAbs = (a: ArrayLike<number>): number => Math.max(...Array.from(a, Math.abs))

const gram = [
  [4, 2, 0.6, 0.2],
  [2, 3, 0.5, 0.1],
  [0.6, 0.5, 2, 0.3],
  [0.2, 0.1, 0.3, 1],
]

describe('pivotedCholesky', () => {
  it('reproduces a positive-definite matrix exactly at full rank and takes the largest diagonal first', () => {
    const { factor, pivots, residual } = pivotedCholesky(gram)
    expect(pivots[0]).toBe(0)
    expect(pivots).toHaveLength(4)
    const m = asTensor(gram)
    expect(maxAbs(toFlat(sub(matmul(factor, swapaxes(factor, 0, 1)), m)))).toBeLessThan(1e-14)
    expect(maxAbs(toFlat(residual))).toBeLessThan(1e-14)
  })

  it('has a residual diagonal that is the diagonal of A - L L at every rank, never negative, and falls with the rank', () => {
    const m = asTensor(gram)
    let previous = Number.POSITIVE_INFINITY
    for (const rank of [0, 1, 2, 3, 4]) {
      const { factor, residual } = pivotedCholesky(gram, { rank })
      expect(factor.shape).toEqual([4, rank])
      const missed = sub(m, matmul(factor, swapaxes(factor, 0, 1)))
      const d = toArray(missed) as number[][]
      const r = toFlat(residual)
      for (let i = 0; i < 4; i++) expect(r[i]).toBeCloseTo((d[i] as number[])[i] as number, 12)
      const total = Array.from(r).reduce((acc, v) => acc + v, 0)
      expect(Math.min(...r)).toBeGreaterThanOrEqual(0)
      expect(total).toBeLessThanOrEqual(previous + 1e-12)
      previous = total
    }
  })

  it('stops by itself at the rank of a rank-deficient matrix', () => {
    const u = [
      [1, 0],
      [0, 1],
      [1, 1],
      [2, -1],
      [0.5, 0.5],
    ]
    const a = matmul(asTensor(u), swapaxes(asTensor(u), 0, 1))
    const { factor, residual } = pivotedCholesky(a, { tol: 1e-12 })
    expect(factor.shape).toEqual([5, 2])
    expect(maxAbs(toFlat(residual))).toBeLessThan(1e-12)
    expect(maxAbs(toFlat(sub(matmul(factor, swapaxes(factor, 0, 1)), a)))).toBeLessThan(1e-12)
  })

  it('reads only the diagonal and the pivot columns through a column accessor, and gives the same factor', () => {
    const read: number[] = []
    const viaColumns = pivotedCholesky(
      {
        n: 4,
        diagonal: [4, 3, 2, 1],
        column: (j) => {
          read.push(j)
          return (gram[j] as number[]).slice()
        },
      },
      { rank: 2 },
    )
    const direct = pivotedCholesky(gram, { rank: 2 })
    expect(read).toEqual(direct.pivots)
    expect(toArray(viaColumns.factor)).toEqual(toArray(direct.factor))
  })

  it('refuses a matrix that is not square', () => {
    expect(() =>
      pivotedCholesky([
        [1, 2, 3],
        [4, 5, 6],
      ]),
    ).toThrow(/square/)
  })
})
