import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { tensor, toMatrix, toVector } from './index.ts'

describe('reading a tensor-like once at the boundary', () => {
  it('returns a flat list of numbers as it is and reads tensors and typed arrays', () => {
    const xs = [1, 2, 3]
    expect(toVector(xs, 'test')).toBe(xs)
    expect(toVector(tensor([4, 5]), 'test')).toEqual([4, 5])
    expect(toVector(new Float64Array([6]), 'test')).toEqual([6])
    expect(() => toVector(tensor([[1]]), 'test')).toThrow(OmaiError)
  })

  it('returns a rectangular nested list as it is and reads a rank-2 tensor into rows', () => {
    const rows = [
      [1, 2],
      [3, 4],
    ]
    expect(toMatrix(rows, 'test')).toBe(rows)
    expect(toMatrix([], 'test')).toEqual([])
    expect(toMatrix(tensor([[5, 6, 7]]), 'test')).toEqual([[5, 6, 7]])
    expect(toMatrix([[], []], 'test')).toEqual([[], []])
  })

  it('keeps ragged rows of numbers as they are and refuses tensors of another rank', () => {
    const ragged = [[1, 2], [3]]
    expect(toMatrix(ragged, 'test')).toBe(ragged)
    expect(() => toMatrix(tensor([1, 2]), 'test')).toThrow(/expected a matrix/)
    expect(() => toMatrix([[1, [2]]], 'test')).toThrow(OmaiError)
  })
})
