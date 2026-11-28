// The triangular solve against a batch of right-hand sides with one shared triangle (numerics efficiency review, NE-4): the
// columns of every member are solved together, and each column gets the operations, and so the bits, it gets alone. And the
// check of the right-hand side's rows (NC-1): a right-hand side without one row per column of the matrix is a `shape` error.
import { describe, expect, it } from 'vitest'
import { grad, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { reshape, square, stack, sum, tensor, toArray, transpose, type Value } from '../../tensor/index.ts'
import * as L from './index.ts'

const lower = tensor([
  [2, 0, 0],
  [1, 3, 0],
  [-1, 0.5, 4],
])

/** The members of a batch `[B, n, k]` solved one at a time: the route of a single right-hand side. */
function memberByMember(solveOne: (b: Value) => Value, b: Value): number[][][] {
  const members = toArray(b) as number[][][]
  return members.map((m) => toArray(solveOne(tensor(m))) as number[][])
}

/** Every entry equal as by Object.is (the same bits, the sign of zero included). */
function expectSameBits(actual: unknown, expected: unknown): void {
  const a = (actual as unknown[]).flat(3) as number[]
  const e = (expected as unknown[]).flat(3) as number[]
  expect(a.length).toBe(e.length)
  for (const [i, v] of a.entries()) expect(Object.is(v, e[i]), `entry ${i}: ${v} against ${e[i]}`).toBe(true)
}

describe('solveTriangular with one triangle for a batch of right-hand sides', () => {
  const b = tensor([
    [
      [1, -2],
      [0.25, 3],
      [7, 0],
    ],
    [
      [0, 1],
      [-1, -0.5],
      [2, 2],
    ],
    [
      [1e-3, 5],
      [6, 1e3],
      [-4, 0.125],
    ],
    [
      [-0, 0],
      [1, 1],
      [1, -1],
    ],
  ])

  it('gives the bits of solving the members one by one, for every triangle option', () => {
    const options = [
      { lower: true },
      { lower: true, transpose: true },
      { lower: true, unitDiagonal: true },
      { lower: false, transpose: true },
    ] as const
    for (const o of options) {
      const t = o.lower ? lower : transpose(lower)
      const batched = toArray(L.solveTriangular(t, b, o))
      expectSameBits(
        batched,
        memberByMember((m) => L.solveTriangular(t, m, o), b),
      )
    }
  })

  it('solves the closed form: L x = b for L = [[2, 0, 0], [1, 3, 0], [-1, 0.5, 4]]', () => {
    // x1 = b1 / 2, x2 = (b2 - x1) / 3, x3 = (b3 + x1 - x2 / 2) / 4 for b = [1, 0.25, 7].
    const x = toArray(L.solveTriangular(lower, b, { lower: true })) as number[][][]
    const x1 = 0.5
    const x2 = (0.25 - x1) / 3
    const x3 = (7 + x1 - x2 / 2) / 4
    expect(x[0]?.map((row) => row[0])).toEqual([x1, x2, x3].map((v) => expect.closeTo(v, 14)))
  })

  it('is the same under vmap over vectors and over matrices, and for a batch given with extra leading axes', () => {
    const vectors = reshape(b, [8, 3])
    const mapped = toArray(vmap((v: Value) => L.solveTriangular(lower, v, { lower: true }))(vectors))
    const one = (toArray(vectors) as number[][]).map((v) => toArray(L.solveTriangular(lower, v, { lower: true })))
    expectSameBits(mapped, one)
    const matrices = toArray(vmap((m: Value) => L.solveTriangular(lower, m, { lower: true }))(b))
    expectSameBits(matrices, toArray(L.solveTriangular(lower, b, { lower: true })))
    const leading = L.solveTriangular(reshape(lower, [1, 1, 3, 3]), b, { lower: true })
    expect(leading.shape).toEqual([1, 4, 3, 2])
    expectSameBits(toArray(leading), toArray(L.solveTriangular(lower, b, { lower: true })))
  })

  it('has the gradient in the right-hand side of the member-by-member solves', () => {
    const loss = (x: Value): Value => sum(square(L.solveTriangular(lower, x, { lower: true })))
    const batched = toArray(grad(loss)(b))
    const members = (toArray(b) as number[][][]).map((m) => toArray(grad(loss)(tensor(m))))
    expectSameBits(batched, members)
  })

  it('judges an overflow member by member: a NaN in one right-hand side does not excuse an overflow in another', () => {
    // A pivot of 1e-300 overflows a right-hand side of 1e10 from finite inputs: an error, as when that member is solved alone.
    const t = tensor([
      [1, 0, 0],
      [0, 1e-300, 0],
      [0, 0, 1],
    ])
    const overflowing = tensor([
      [[Number.NaN], [0], [0]],
      [[0], [1e10], [0]],
    ])
    expect(() => L.solveTriangular(t, overflowing, { lower: true })).toThrow(/overflows the double range/)
    const wide = tensor([
      [
        [Number.NaN, 0],
        [0, 0],
        [0, 0],
      ],
      [
        [0, 0],
        [1e10, 0],
        [0, 0],
      ],
    ])
    expect(() => L.solveTriangular(t, wide, { lower: true })).toThrow(/overflows the double range/)
    // A member whose own input holds the NaN passes it through.
    const passing = toArray(
      L.solveTriangular(
        t,
        tensor([
          [[Number.NaN], [1], [0]],
          [[1], [1], [0]],
        ]),
        { lower: true },
      ),
    )
    expect(Number.isNaN((passing as number[][][])[0]?.[0]?.[0])).toBe(true)
    expect(((passing as number[][][])[1]?.[1]?.[0] ?? 0) / 1e300).toBeCloseTo(1, 12)
  })
})

describe('solveTriangular checks the rows of the right-hand side (NC-1)', () => {
  const t = tensor([
    [2, 0],
    [1, 1],
  ])

  it('throws shape for a right-hand side with too many or too few rows, naming both shapes', () => {
    expect(() => L.solveTriangular(t, [1, 2, 3], { lower: true })).toThrow(
      'solveTriangular: the right-hand side of shape [3] has 3 rows, but the matrix of shape [2, 2] needs 2',
    )
    expect(() => L.solveTriangular(t, [[1, 2]], { lower: true })).toThrow(
      /has 1 row, but the matrix of shape \[2, 2\] needs 2/,
    )
    expect(() => L.solveTriangular(t, [[1], [2], [3]], { lower: true })).toThrow(OmaiError)
    try {
      L.solveTriangular(t, [[1], [2], [3]], { lower: true })
    } catch (error) {
      expect((error as OmaiError).code).toBe('shape')
    }
  })

  it('names the batch-of-vectors habit: [B, n] is one B x n matrix, a batch of vectors is [..., n, 1]', () => {
    expect(() =>
      L.solveTriangular(
        t,
        [
          [1, 2],
          [3, 4],
          [5, 6],
        ],
        { lower: true },
      ),
    ).toThrow(/shape \[3, 2\] has 3 rows.*a batch of vectors goes as \[\.\.\., n, 1\]/)
    const batch = L.solveTriangular(
      t,
      [
        [[1], [2]],
        [[3], [4]],
        [[5], [6]],
      ],
      { lower: true },
    )
    expect(batch.shape).toEqual([3, 2, 1])
  })

  it('checks in the primitive as well, and inside vmap', () => {
    const options = { lower: true, transpose: false, unitDiagonal: false }
    expect(() => L.triangularSolve(t, tensor([[1], [2], [3]]), options)).toThrow(/has 3 rows/)
    const solveEach = vmap((v: Value) => L.solveTriangular(t, v, { lower: true }))
    expect(() => solveEach(tensor([[1, 2, 3]]))).toThrow(/has 3 rows/)
    expect(toArray(solveEach(stack([tensor([2, 3]), tensor([4, 2])])))).toEqual([
      [1, 2],
      [2, 0],
    ])
  })
})
