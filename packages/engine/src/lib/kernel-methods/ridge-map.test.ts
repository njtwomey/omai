import { describe, expect, it } from 'vitest'
import { solve } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { add, eye, matmul, mul, type Tensor, toArray, toFlat, transpose } from '../tensor/index.ts'
import { ridgeMap } from './feature-ridge.ts'

describe('ridgeMap', () => {
  const a = normal(key(1), [20, 5]) as Tensor
  const g = normal(key(2), [5, 3]) as Tensor
  const b = matmul(a, g) as Tensor

  it('is the normal equations (A^T A + alpha I)^-1 A^T B', () => {
    const alpha = 0.3
    const expected = solve(add(matmul(transpose(a), a), mul(alpha, eye(5))), matmul(transpose(a), b))
    const got = ridgeMap(a, b, alpha)
    expect(got.shape).toEqual([5, 3])
    toFlat(got).forEach((v, i) => {
      expect(v).toBeCloseTo(toFlat(expected)[i] ?? Number.NaN, 10)
    })
  })

  it('recovers the map that made the outputs for a tiny ridge and shrinks it to zero for a huge one', () => {
    toFlat(ridgeMap(a, b, 1e-10)).forEach((v, i) => {
      expect(v).toBeCloseTo(toFlat(g)[i] ?? Number.NaN, 6)
    })
    expect(Math.max(...toFlat(ridgeMap(a, b, 1e9)).map(Math.abs))).toBeLessThan(1e-6)
    expect(toArray(ridgeMap([[1], [2]], [[2], [4]], 1e-12))).toEqual([[expect.closeTo(2, 8)]])
  })

  it('refuses vectors for matrices, rows that differ in number and a non-positive ridge', () => {
    expect(() => ridgeMap([1, 2, 3], [1, 2, 3])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => ridgeMap([[1], [2]], [[1]])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => ridgeMap([[1], [2]], [[1], [2]], 0)).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
