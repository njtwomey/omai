// The helpers the linear-algebra primitives share (numerics efficiency review, NE-1, NE-4 and NC-1): operands read as views
// of float64 storage instead of copies, a single result wrapped instead of copied, the columns of a batch of right-hand sides
// laid side by side for one factorisation, and the row check of a right-hand side.
import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../base/index.ts'
import { cast, primalOf, tensor, toArray } from '../../tensor/index.ts'
import { assemble, float64Of, matrices, matrixViews, pairMatrices, requireRows, solveColumns } from './_matrix.ts'
import * as L from './index.ts'

describe('matrixViews and matrices', () => {
  it('views alias float64 storage; other dtypes and matrices() give copies', () => {
    const x = tensor([
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ])
    const views = matrixViews(x)
    expect(views.map((v) => Array.from(v))).toEqual([
      [1, 2, 3, 4],
      [5, 6, 7, 8],
    ])
    expect(views[1]?.buffer).toBe(x.data.buffer)
    expect(matrices(x)[1]?.buffer).not.toBe(x.data.buffer)
    const single = matrixViews(primalOf(cast(x, 'float32')))
    expect(single[1]).toBeInstanceOf(Float64Array)
    expect(Array.from(single[1] ?? [])).toEqual([5, 6, 7, 8])
    expect(float64Of(x.data)).toBe(x.data)
  })

  it('checks finiteness when named', () => {
    expect(() => matrixViews(tensor([[1, Number.NaN]]), 'example')).toThrow(
      'example: input has a non-finite entry (NaN at index 1); the routine needs finite numbers',
    )
  })
})

describe('assemble', () => {
  it('wraps a single float64 part as the storage, and copies otherwise', () => {
    const like = tensor([0])
    const part = new Float64Array([1, 2, 3, 4])
    expect(assemble(like, 'float64', [], [2, 2], [part]).data).toBe(part)
    const two = assemble(like, 'float64', [2], [2], [new Float64Array([1, 2]), new Float64Array([3, 4])])
    expect(toArray(two)).toEqual([
      [1, 2],
      [3, 4],
    ])
    const narrowed = assemble(like, 'float32', [], [2], [new Float64Array([0.1, 0.2])])
    expect(narrowed.data).toBeInstanceOf(Float32Array)
  })
})

describe('solveColumns', () => {
  it('lays the members side by side for one solve and back out member by member', () => {
    // Two members of 2 x 2; the "solve" doubles every entry and records the layout it was given.
    let seen: number[] = []
    const out = solveColumns(
      [new Float64Array([1, 2, 3, 4]), new Float64Array([5, 6, 7, 8])],
      2,
      2,
      'float64',
      (c, width) => {
        seen = [...Array.from(c), width]
        return c.map((v) => 2 * v)
      },
    )
    expect(seen).toEqual([1, 2, 5, 6, 3, 4, 7, 8, 4])
    expect(Array.from(out)).toEqual([2, 4, 6, 8, 10, 12, 14, 16])
  })

  it('pairs one matrix with many right-hand sides, and refuses other counts', () => {
    expect(pairMatrices('solve', 3, 3)).toBe('each')
    expect(pairMatrices('solve', 1, 4)).toBe('shared')
    expect(() => pairMatrices('solve', 2, 4)).toThrow(/2 matrices against 4 right-hand sides/)
  })
})

describe('requireRows', () => {
  it('accepts one row per column of a square matrix, and leaves a matrix that is not square alone', () => {
    expect(() => requireRows('solve', [2, 2], [2])).not.toThrow()
    expect(() => requireRows('solve', [5, 2, 2], [5, 2, 1])).not.toThrow()
    expect(() => requireRows('solve', [2, 3], [7])).not.toThrow()
    expect(() => requireRows('solve', [2, 2], [3])).toThrow(OmaiError)
    expect(() => requireRows('solve', [2, 2], [1, 2])).toThrow(
      'solve: the right-hand side of shape [1, 2] has 1 row, but the matrix of shape [2, 2] needs 2; a batch of vectors goes as [..., n, 1], or through vmap',
    )
  })
})

describe('the routines that read their operands as views leave them unchanged', () => {
  it('cholesky, the solves, the determinants, eigh, qr, svd, lu and the structured solves', () => {
    const spd = [
      [4, 2, 0.5],
      [2, 3, -1],
      [0.5, -1, 5],
    ]
    const general = [
      [1, 2, 0],
      [3, -1, 2],
      [0.5, 0, 4],
    ]
    const a = tensor(spd)
    const g = tensor(general)
    const b = tensor([
      [[1], [2], [3]],
      [[-1], [0], [4]],
    ])
    const band = tensor([
      [0, 1, 2],
      [4, 5, 6],
      [1, 1, 0],
    ])
    const v = tensor([1, 2, 3])
    const inputs = [a, g, b, band, v]
    const before = inputs.map((x) => Array.from(x.data))
    L.cholesky(a)
    L.cholesky(a, { symmetrise: true })
    L.solve(g, b)
    L.choSolve(L.cholesky(a), b)
    L.solveTriangular(a, b, { lower: true })
    L.slogdet(g)
    L.det(g)
    L.eigh(a)
    L.eigh(a, { method: 'jacobi' })
    L.qr(g)
    L.svd(g)
    L.svd(g, { method: 'golub-kahan' })
    L.lu(g)
    L.luSolve(L.luFactor(g), v)
    L.luSolve(L.luFactor(g), v, { transpose: true })
    L.solveBanded([1, 1], band, b)
    L.solveToeplitz(tensor([4, 1, 0.5]), tensor([4, 2, 1]), v)
    expect(inputs.map((x) => Array.from(x.data))).toEqual(before)
  })
})
