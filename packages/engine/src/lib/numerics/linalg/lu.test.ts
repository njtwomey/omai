// `solve` with an `assume` option (numerics review, structure-aware routes): the structure is taken as known and the matching route runs.
// Each route is checked against the general LU route to 1e-12, on well-conditioned and on graded matrices, and its violations.
import { describe, expect, it } from 'vitest'
import { checkPrimitive } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { tensor, toArray, toFlat, type Value } from '../../tensor/index.ts'
import * as L from './index.ts'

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
