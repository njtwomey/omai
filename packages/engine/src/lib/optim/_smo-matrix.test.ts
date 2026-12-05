/**
 * The matrix an SMO dual is read through: a dense matrix and the signed, indexed view of a Gram matrix give the doubles
 * the dense signed matrix holds (rows, columns, the diagonal), a Gram matrix that is not symmetric is read column by
 * column as it is stored, and a non-finite entry reads as the dense matrix reports it.
 */

import { describe, expect, it } from 'vitest'
import { denseMatrix, gramView } from './_smo-matrix.ts'

/** The dense matrix a view stands for, entry by entry as the dual builders used to make it. */
function dense(K: Float64Array, stride: number, index: readonly number[], sign: readonly number[]): Float64Array {
  const m = index.length
  const out = new Float64Array(m * m)
  for (let i = 0; i < m; i++)
    for (let j = 0; j < m; j++)
      out[i * m + j] = (sign[i] ?? 1) * (sign[j] ?? 1) * (K[(index[i] ?? 0) * stride + (index[j] ?? 0)] ?? 0)
  return out
}

const bits = (a: ArrayLike<number>): string[] => Array.from(a, (v) => (Object.is(v, -0) ? '-0' : String(v)))

describe('the matrix of an SMO dual', () => {
  const stride = 5
  const K = Float64Array.from({ length: stride * stride }, (_, k) => Math.sin(k) + (k % 7 === 0 ? 0 : 0.25))
  for (let i = 0; i < stride; i++) for (let j = 0; j < i; j++) K[i * stride + j] = K[j * stride + i] as number
  const index = [3, 0, 4, 1, 2, 0, 3]
  const sign = [1, -1, 1, 1, -1, -1, 1]

  it('gives the rows, columns and diagonal of the dense signed matrix from a view, for a list or for every variable', () => {
    const view = gramView(K, stride, Int32Array.from(index), Float64Array.from(sign))
    const want = dense(K, stride, index, sign)
    const m = index.length
    expect(view.symmetric).toBe(true)
    expect(bits(view.diag)).toEqual(bits(Float64Array.from({ length: m }, (_, i) => want[i * m + i] ?? 0)))
    const scratch = new Float64Array(m)
    for (let i = 0; i < m; i++) {
      const row = view.rowOf(i, scratch, null)
      const column = view.columnOf(i, new Float64Array(m), null)
      expect(bits(row)).toEqual(bits(want.subarray(i * m, (i + 1) * m)))
      expect(bits(column)).toEqual(bits(Float64Array.from({ length: m }, (_, t) => want[t * m + i] ?? 0)))
      expect(view.at(i, (i + 2) % m)).toBe(want[i * m + ((i + 2) % m)])
    }
    const list = [0, 2, 5]
    const part = view.rowOf(1, new Float64Array(m).fill(Number.NaN), list)
    expect(list.map((t) => part[t])).toEqual(list.map((t) => want[1 * m + t]))
  })

  it('reads variables that are the rows of K in order (and a list of them) as the dense signed matrix', () => {
    const own = [0, 1, 2, 3, 4]
    const signs = [1, -1, -1, 1, -1]
    const view = gramView(K, stride, Int32Array.from(own), Float64Array.from(signs))
    const want = dense(K, stride, own, signs)
    for (let i = 0; i < stride; i++) {
      expect(bits(view.rowOf(i, new Float64Array(stride), null))).toEqual(
        bits(want.subarray(i * stride, (i + 1) * stride)),
      )
      const list = [4, 1, 2]
      const part = view.rowOf(i, new Float64Array(stride).fill(Number.NaN), list)
      expect(list.map((t) => part[t])).toEqual(list.map((t) => want[i * stride + t]))
    }
  })

  it('reads a Gram matrix that is not symmetric (or whose zeros differ in sign) column by column, as it is stored', () => {
    const odd = Float64Array.from(K)
    odd[0 * stride + 1] = -0
    odd[1 * stride + 0] = 0
    odd[2 * stride + 3] = (odd[2 * stride + 3] ?? 0) + 0.5
    const view = gramView(odd, stride, Int32Array.from(index), Float64Array.from(sign))
    const want = dense(odd, stride, index, sign)
    const m = index.length
    expect(view.symmetric).toBe(false)
    for (let i = 0; i < m; i++) {
      expect(bits(view.columnOf(i, new Float64Array(m), null))).toEqual(
        bits(Float64Array.from({ length: m }, (_, t) => want[t * m + i] ?? 0)),
      )
      expect(bits(view.rowOf(i, new Float64Array(m), null))).toEqual(bits(want.subarray(i * m, (i + 1) * m)))
    }
    const matrix = denseMatrix(want, m)
    expect(matrix.symmetric).toBe(false)
    expect(bits(matrix.columnOf(2, new Float64Array(m), null))).toEqual(
      bits(Float64Array.from({ length: m }, (_, t) => want[t * m + 2] ?? 0)),
    )
  })

  it('hands out the rows of a dense symmetric matrix without a copy', () => {
    const S = Float64Array.of(2, 1, 1, 3)
    const matrix = denseMatrix(S, 2)
    expect(matrix.symmetric).toBe(true)
    const row = matrix.rowOf(1, new Float64Array(2), null)
    expect(row.buffer).toBe(S.buffer)
    expect(Array.from(matrix.diag)).toEqual([2, 3])
  })

  it('reports a non-finite entry as the dense matrix does, and ignores one the view never reads', () => {
    const bad = Float64Array.from(K)
    bad[1 * stride + 4] = Number.NaN
    // The variables read rows 0, 2 and 3 only: the NaN of row 1 is outside the matrix they make.
    const quiet = gramView(bad, stride, Int32Array.from([0, 2, 3]), Float64Array.of(1, 1, 1))
    expect(() => quiet.check('Q')).not.toThrow()
    const loud = gramView(bad, stride, Int32Array.from([0, 1, 4]), Float64Array.of(1, -1, 1))
    expect(() => loud.check('Q')).toThrow(/Q must be finite, got NaN at flat index 5/)
    expect(() => denseMatrix(loud.materialise(), 3).check('Q')).toThrow(/Q must be finite, got NaN at flat index 5/)
  })
})
