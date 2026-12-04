// `solve` with an `assume` option (numerics review, structure-aware routes): the structure is taken as known and the matching route runs.
// Each route is checked against the general LU route to 1e-12, on well-conditioned and on graded matrices, and its violations.
import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import {
  add,
  eye,
  fromStorage,
  item,
  matmul,
  mul,
  reshape,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import * as L from './index.ts'
import type { SolveAssumption } from './lu.ts'

/** A deterministic pseudo-random sequence in [-0.5, 0.5). */
function sequence(seed: number): () => number {
  let state = seed
  return () => {
    state = (state * 1103515245 + 12345) % 2147483648
    return state / 2147483648 - 0.5
  }
}

const matrixOf = (n: number, f: (i: number, j: number) => number): number[][] =>
  Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => f(i, j)))

/** Largest |x - y| / (1 + |y|). */
function relativeGap(x: readonly number[], y: readonly number[]): number {
  let worst = 0
  for (const [i, v] of x.entries()) worst = Math.max(worst, Math.abs(v - (y[i] ?? 0)) / (1 + Math.abs(y[i] ?? 0)))
  return worst
}

describe('solve with assume', () => {
  const rnd = sequence(11)
  const structures = {
    diagonal: (n: number) => matrixOf(n, (i, j) => (i === j ? 2 + rnd() : 0)),
    lower: (n: number) => matrixOf(n, (i, j) => (i === j ? 3 + rnd() : j < i ? rnd() : 0)),
    upper: (n: number) => matrixOf(n, (i, j) => (i === j ? 3 + rnd() : j > i ? rnd() : 0)),
    spd: (n: number) => {
      const g = matrixOf(n, () => rnd())
      return matrixOf(n, (i, j) => (i === j ? 1 : 0) + (g[i] ?? []).reduce((s, v, k) => s + v * (g[j]?.[k] ?? 0), 0))
    },
  } as const
  for (const assume of ['diagonal', 'lower', 'upper', 'spd'] as const) {
    it.each([1, 2, 5, 20, 60])(
      `assume '${assume}' agrees with the general route to 1e-12 at n = %i, for a vector and for columns`,
      (n) => {
        const a = structures[assume](n)
        const b = Array.from({ length: n }, rnd)
        const cols = Array.from({ length: n }, () => [rnd(), rnd(), rnd()])
        expect(relativeGap(toFlat(L.solve(a, b, { assume }) as Value), toFlat(L.solve(a, b) as Value))).toBeLessThan(
          1e-12,
        )
        expect(
          relativeGap(toFlat(L.solve(a, cols, { assume }) as Value), toFlat(L.solve(a, cols) as Value)),
        ).toBeLessThan(1e-12)
      },
    )
  }

  for (const assume of ['diagonal', 'lower', 'upper', 'spd'] as const) {
    it.each([1, 2, 5, 20])(
      `inv and slogdet with assume '${assume}' agree with the general route to 1e-12 at n = %i`,
      (n) => {
        const a = structures[assume](n)
        expect(relativeGap(toFlat(L.inv(a, { assume })), toFlat(L.inv(a)))).toBeLessThan(1e-12)
        const routed = L.slogdet(a, { assume })
        const lu = L.slogdet(a)
        expect(toFlat(routed.sign)).toEqual(toFlat(lu.sign))
        expect(relativeGap(toFlat(routed.logabsdet), toFlat(lu.logabsdet))).toBeLessThan(1e-12)
      },
    )
  }

  it('inv and slogdet are differentiable on every route, and read only what the route reads', () => {
    const cases: [SolveAssumption, number[][]][] = [
      [
        'diagonal',
        [
          [2, 0, 0],
          [0, -3, 0],
          [0, 0, 1.5],
        ],
      ],
      [
        'lower',
        [
          [2, 0, 0],
          [0.5, 3, 0],
          [0.2, -0.4, 1.5],
        ],
      ],
      [
        'upper',
        [
          [2, 0.5, 0.2],
          [0, -3, -0.4],
          [0, 0, 1.5],
        ],
      ],
      [
        'spd',
        [
          [4, 1, 0.5],
          [1, 3, 0.2],
          [0.5, 0.2, 2],
        ],
      ],
    ]
    for (const [assume, a] of cases) {
      const options = { rtol: 1e-5, atol: 1e-7 }
      expect(checkPrimitive((x) => L.inv(x as Value, { assume }), [tensor(a)], options).failures).toEqual([])
      expect(checkPrimitive((x) => L.slogdet(x as Value, { assume }).logabsdet, [tensor(a)], options).failures).toEqual(
        [],
      )
    }
    // A triangle's log-determinant reads its diagonal: the sign is that of the product of the diagonal.
    const { sign, logabsdet } = L.slogdet(
      [
        [-2, 99],
        [0, 3],
      ],
      { assume: 'upper' },
    )
    expect([toArray(sign), toArray(logabsdet)]).toEqual([-1, Math.log(6)])
    expect(
      toArray(
        L.inv(
          [
            [2, 99],
            [1, 4],
          ],
          { assume: 'lower' },
        ),
      ),
    ).toEqual([
      [0.5, 0],
      [-0.125, 0.25],
    ])
  })

  it("'general' and no option are the same route", () => {
    const a = [
      [3, 1],
      [1, 2],
    ]
    expect(toArray(L.solve(a, [9, 8], { assume: 'general' }))).toEqual(toArray(L.solve(a, [9, 8])))
  })

  it('reads only what the route reads: the other triangle, or the off-diagonal, is ignored', () => {
    expect(
      toArray(
        L.solve(
          [
            [2, 99],
            [1, 1],
          ],
          [2, 3],
          { assume: 'lower' },
        ),
      ),
    ).toEqual([1, 2])
    expect(
      toArray(
        L.solve(
          [
            [2, 1],
            [99, 1],
          ],
          [3, 1],
          { assume: 'upper' },
        ),
      ),
    ).toEqual([1, 1])
    expect(
      toArray(
        L.solve(
          [
            [2, 99],
            [-7, 4],
          ],
          [2, 8],
          { assume: 'diagonal' },
        ),
      ),
    ).toEqual([1, 2])
  })

  it('takes a batch of matrices, with a shared or a batched right-hand side', () => {
    const a = tensor([
      [
        [2, 0],
        [0, 4],
      ],
      [
        [1, 0],
        [0, 5],
      ],
    ])
    expect(toArray(L.solve(a, [2, 10], { assume: 'diagonal' }))).toEqual([
      [1, 2.5],
      [2, 2],
    ])
    const b = tensor([
      [[2], [8]],
      [[1], [10]],
    ])
    expect(toArray(L.solve(a, b, { assume: 'diagonal' }))).toEqual([
      [[1], [2]],
      [[1], [2]],
    ])
    const spd = tensor([
      [
        [4, 2],
        [2, 3],
      ],
      [
        [2, 1],
        [1, 2],
      ],
    ])
    const general = toFlat(L.solve(spd, b) as Value)
    expect(relativeGap(toFlat(L.solve(spd, b, { assume: 'spd' }) as Value), general)).toBeLessThan(1e-14)
  })

  it('graded diagonal and triangular systems scaled by 1e200 and 1e-200 keep their relative accuracy', () => {
    for (const scale of [1e200, 1e-200]) {
      const a = [
        [scale, 0],
        [0, 1e-10 * scale],
      ]
      const d = toArray(L.solve(a, [scale, scale], { assume: 'diagonal' })) as number[]
      expect(d[0]).toBe(1)
      expect((d[1] ?? 0) / 1e10).toBeCloseTo(1, 14)
      const lower = [
        [scale, 0],
        [scale, 1e-10 * scale],
      ]
      const x = toArray(L.solve(lower, [scale, 2 * scale], { assume: 'lower' })) as number[]
      expect(x[0]).toBe(1)
      expect(x[1]).toBeCloseTo(1e10, 5)
    }
  })

  it('reports a violated assumption', () => {
    expect(() =>
      L.solve(
        [
          [1, 0],
          [0, 0],
        ],
        [1, 1],
        { assume: 'diagonal' },
      ),
    ).toThrow(/singular.*diagonal.*row 1/)
    expect(() =>
      L.solve(
        [
          [1, 0],
          [1, 0],
        ],
        [1, 1],
        { assume: 'lower' },
      ),
    ).toThrow(/singular/)
    expect(() =>
      L.solve(
        [
          [0, 1],
          [0, 1],
        ],
        [1, 1],
        { assume: 'upper' },
      ),
    ).toThrow(/singular/)
    expect(() =>
      L.solve(
        [
          [1, 2],
          [2, 1],
        ],
        [1, 1],
        { assume: 'spd' },
      ),
    ).toThrow(/not positive definite/)
    expect(() =>
      L.solve(
        [
          [1, 0],
          [0, 1],
        ],
        [Number.NaN, 1],
        { assume: 'diagonal' },
      ),
    ).not.toThrow()
    expect(() =>
      L.solve(
        [
          [Number.NaN, 0],
          [0, 1],
        ],
        [1, 1],
        { assume: 'diagonal' },
      ),
    ).toThrow(OmaiError)
  })

  it('is differentiable in both arguments on every route', () => {
    const b = tensor([1, -1, 0.5])
    const cases: [string, number[][]][] = [
      [
        'diagonal',
        [
          [2, 0, 0],
          [0, 3, 0],
          [0, 0, 1.5],
        ],
      ],
      [
        'lower',
        [
          [2, 0, 0],
          [0.5, 3, 0],
          [0.2, -0.4, 1.5],
        ],
      ],
      [
        'upper',
        [
          [2, 0.5, 0.2],
          [0, 3, -0.4],
          [0, 0, 1.5],
        ],
      ],
      [
        'spd',
        [
          [4, 1, 0.5],
          [1, 3, 0.2],
          [0.5, 0.2, 2],
        ],
      ],
    ]
    for (const [assume, a] of cases) {
      const report = checkPrimitive(
        (x, y) => L.solve(x as Value, y as Value, { assume: assume as 'spd' }),
        [tensor(a), b],
        { rtol: 1e-5, atol: 1e-7 },
      )
      expect(report.failures).toEqual([])
    }
  })
})

/** Every entry equal as by Object.is (the same bits, the sign of zero included). */
function expectSameBits(actual: unknown, expected: unknown): void {
  const a = [actual].flat(4) as number[]
  const e = [expected].flat(4) as number[]
  expect(a.length).toBe(e.length)
  for (const [i, v] of a.entries()) expect(Object.is(v, e[i]), `entry ${i}: ${v} against ${e[i]}`).toBe(true)
}

describe('solve with one matrix for a batch of right-hand sides (numerics efficiency review, NE-4)', () => {
  // One LU for the whole batch, and the triangular passes over all the members' columns: each column gets the operations it
  // gets alone, so the result has the bits of the member-by-member solves.
  const rnd = sequence(23)
  const n = 6
  const a = tensor(matrixOf(n, (i, j) => (i === j ? 3 : 0) + rnd()))
  const b = tensor(Array.from({ length: 5 }, () => matrixOf(n, () => rnd()).map((row) => row.slice(0, 2))))
  const members = (toArray(b) as number[][][]).map((m) => tensor(m))

  it('gives the bits of the member-by-member solves, directly and under vmap', () => {
    const batched = toArray(L.solve(a, b))
    expectSameBits(
      batched,
      members.map((m) => toArray(L.solve(a, m))),
    )
    expectSameBits(toArray(vmap((m: Value) => L.solve(a, m))(b)), batched)
    const vectors = reshape(transpose(b, [0, 2, 1]), [10, n])
    const one = (toArray(vectors) as number[][]).map((v) => toArray(L.solve(a, v)))
    expectSameBits(toArray(vmap((v: Value) => L.solve(a, v))(vectors)), one)
  })

  it('solves A x = b to 1e-12 of the residual, and keeps the leading axes of a matrix of batch shape [1]', () => {
    const x = L.solve(a, b)
    const residual = toFlat(sub(matmul(a, x), b))
    expect(Math.max(...residual.map(Math.abs))).toBeLessThan(1e-12)
    const leading = L.solve(reshape(a, [1, n, n]), b)
    expect(leading.shape).toEqual([5, n, 2])
    expectSameBits(toArray(leading), toArray(x))
  })

  it('has the gradients of the member-by-member solves in the right-hand side and in the matrix', () => {
    const inB = (x: Value): Value => sum(square(L.solve(a, x)))
    expectSameBits(
      toArray(grad(inB)(b)),
      members.map((m) => toArray(grad(inB)(m))),
    )
    // A matrix that is differentiated takes the same route, factored once, and its cotangent is the sum over the batch.
    const inA = (m: Value): Value => sum(square(L.solve(m, b)))
    const g = toFlat(grad(inA)(a))
    const summed = members.map((m) => toFlat(grad((mm: Value) => sum(square(L.solve(mm, m))))(a)))
    expect(
      relativeGap(
        g,
        summed.reduce((s, v) => s.map((x, i) => x + (v[i] ?? 0))),
      ),
    ).toBeLessThan(1e-12)
  })
})

describe('solve checks the rows of the right-hand side (NC-1)', () => {
  const a = [
    [2, 0.5],
    [0.5, 2],
  ]

  it('throws shape where it used to answer: extra rows, missing rows, a longer vector (numpy.linalg.solve raises too)', () => {
    const calls: [unknown, RegExp][] = [
      [
        [
          [1, 2],
          [3, 4],
          [5, 6],
        ],
        /solve: the right-hand side of shape \[3, 2\] has 3 rows, but the matrix of shape \[2, 2\] needs 2/,
      ],
      [[[1, 2]], /shape \[1, 2\] has 1 row,/],
      [[1, 2, 3], /shape \[3\] has 3 rows/],
    ]
    for (const [b, message] of calls) {
      expect(() => L.solve(a, b as number[])).toThrow(message)
      try {
        L.solve(a, b as number[])
      } catch (error) {
        expect((error as OmaiError).code).toBe('shape')
      }
    }
  })

  it('throws for a batch of vectors given as [B, n] instead of broadcasting it to [B, B, n]', () => {
    const stackOfMatrices = tensor([a, a, a])
    expect(() =>
      L.solve(stackOfMatrices, [
        [1, 2],
        [3, 4],
        [5, 6],
      ]),
    ).toThrow(
      /shape \[3, 2\] has 3 rows, but the matrix of shape \[3, 2, 2\] needs 2; a batch of vectors goes as \[\.\.\., n, 1\]/,
    )
    expect(
      L.solve(stackOfMatrices, [
        [[1], [2]],
        [[3], [4]],
        [[5], [6]],
      ]).shape,
    ).toEqual([3, 2, 1])
  })

  it('checks every route of assume, under the name solve', () => {
    for (const assume of ['general', 'spd', 'lower', 'upper', 'diagonal'] as const)
      expect(() => L.solve(a, [1, 2, 3], { assume })).toThrow(/^solve: the right-hand side of shape \[3\] has 3 rows/)
  })

  it('checks inside vmap and in the primitive, and leaves a matrix that is not square to its own error', () => {
    expect(() => vmap((v: Value) => L.solve(a, v))(tensor([[1, 2, 3]]))).toThrow(/has 3 rows/)
    expect(() =>
      L.choSolve(
        [
          [2, 0],
          [1, 1],
        ],
        [[1], [2], [3]],
      ),
    ).toThrow(/choSolve: the right-hand side of shape \[3, 1\]/)
    expect(() =>
      L.solve(
        [
          [1, 2, 3],
          [4, 5, 6],
        ],
        [1, 2],
      ),
    ).toThrow('solve: expected a square matrix, got 2 x 3')
  })
})

describe('inv by the LU factors, as LAPACK getri (the general route)', () => {
  const rnd = sequence(23)
  const general = (n: number): number[][] => matrixOf(n, (i, j) => rnd() + (i === j ? 1.5 : 0))

  it('agrees with the solve against the identity to 1e-12, for every size to 30', () => {
    for (let n = 1; n <= 30; n++) {
      const a = general(n)
      expect(relativeGap(toFlat(L.inv(a)), toFlat(L.solve(a, eye(n))))).toBeLessThan(1e-12)
    }
  })

  it('inverts a graded matrix as accurately as the solve does', () => {
    const graded = matrixOf(8, (i, j) => (i === j ? 10 ** -i : 0.1 * rnd() * 10 ** -Math.min(i, j)))
    expect(relativeGap(toFlat(L.inv(graded)), toFlat(L.solve(graded, eye(8))))).toBeLessThan(1e-9)
  })

  it('takes a batch, a 1 x 1 matrix, an empty matrix and float32 input', () => {
    const matrices = [general(4), general(4), general(4)]
    const batch = L.inv(tensor(matrices))
    expect(batch.shape).toEqual([3, 4, 4])
    matrices.forEach((a, i) => {
      expect(toFlat(L.inv(a))).toEqual(toFlat(batch).slice(i * 16, (i + 1) * 16))
    })
    expect(toFlat(L.inv([[4]]))).toEqual([0.25])
    expect(L.inv(zeros([0, 0])).shape).toEqual([0, 0])
    const f32 = L.inv(fromStorage(Float32Array.from([2, 1, 1, 2]), [2, 2], 'float32'))
    expect(f32.dtype).toBe('float32')
    toFlat(f32).forEach((x, i) => {
      expect(x).toBeCloseTo([2 / 3, -1 / 3, -1 / 3, 2 / 3][i] ?? 0, 6)
    })
  })

  it('throws for a singular matrix and names a non-finite entry, as the solve route did', () => {
    expect(() =>
      L.inv([
        [1, 2],
        [2, 4],
      ]),
    ).toThrow(/singular/)
    expect(() =>
      L.inv([
        [1, Number.NaN],
        [0, 1],
      ]),
    ).toThrow(/^inv: .*non-finite/)
  })

  it('differentiates through the factored route: the gradient of sum(W inv(A)) is -A^-T W A^-T', () => {
    const a = tensor(general(4))
    const w = tensor(general(4))
    const inverse = L.inv(a)
    const expected = toFlat(mul(matmul(matmul(transpose(inverse), w), transpose(inverse)), -1))
    const got = toFlat(grad((x: Value) => sum(mul(L.inv(x), w)))(a))
    expect(relativeGap(got, expected)).toBeLessThan(1e-12)
  })

  it('differentiates to second order: the gradient of a gradient against a central difference', () => {
    const a = tensor(general(3))
    const w = tensor(general(3))
    const v = tensor(general(3))
    const direction = tensor(general(3))
    const h = (x: Value): Value => sum(mul(grad((y: Value) => sum(mul(L.inv(y), w)))(x), v))
    const dh = toFlat(grad(h)(a))
    const along = toFlat(direction).reduce((s, d, i) => s + d * (dh[i] ?? 0), 0)
    const eps = 1e-5
    const plus = item(h(add(a, mul(direction, eps))))
    const minus = item(h(sub(a, mul(direction, eps))))
    expect(Math.abs(along - (plus - minus) / (2 * eps))).toBeLessThan(1e-7)
  })
})
