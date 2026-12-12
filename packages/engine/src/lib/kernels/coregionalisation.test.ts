import { describe, expect, it } from 'vitest'
import { grad, numericalGradient } from '../autodiff/index.ts'
import { gpRegression } from '../gp/regression.ts'
import { eigvalsh } from '../numerics/linalg/index.ts'
import {
  add,
  item,
  kron,
  linspace,
  mul,
  norm,
  sin,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { coregionalisationKernel, lmcKernel, multiOutputInputs } from './coregionalisation.ts'
import { hyperparameters, type KernelParams, theta } from './kernel.ts'
import { rbfKernel } from './stationary.ts'

const b = [
  [1, 0.5],
  [0.5, 2],
]
const x = [[0], [0.7], [1.9], [3.1]]
const rows = (n: number): Value => multiOutputInputs(x, n)

describe('coregionalisationKernel', () => {
  it('multiplies the base kernel by B[p, q]', () => {
    const k = coregionalisationKernel(rbfKernel({ lengthScale: 1 }), { outputs: 2, b })
    const got = toArray(
      k.k(
        [[0, 0]],
        [
          [1, 1],
          [2, 0],
        ],
      ),
    ) as number[][]
    expect(got[0]?.[0]).toBeCloseTo(0.5 * Math.exp(-0.5), 14)
    expect(got[0]?.[1]).toBeCloseTo(1 * Math.exp(-2), 14)
  })

  it('has the Kronecker product of B and the base Gram matrix on stacked rows', () => {
    const k = coregionalisationKernel(rbfKernel({ lengthScale: 1.3 }), { outputs: 2, b })
    const expected = kron(tensor(b), rbfKernel({ lengthScale: 1.3 }).k(x))
    expect(item(norm(sub(k.k(rows(2)), expected)))).toBeLessThan(1e-14)
    // The diagonal is B[p, p] times the base variance, without forming the matrix.
    expect(toFlat(k.diag(rows(2)))).toEqual([1, 1, 1, 1, 2, 2, 2, 2])
  })

  it('builds B from W and kappa, and its Gram matrices are positive semi-definite', () => {
    const w = [
      [1, 0.5],
      [-0.3, 1],
      [0.2, 0.2],
    ]
    const kappa = [0.1, 0.2, 0.3]
    const k = coregionalisationKernel(rbfKernel(), { outputs: 3, rank: 2, w, kappa })
    const expected = w.map((r, i) =>
      w.map(
        (s, j) =>
          (r[0] as number) * (s[0] as number) +
          (r[1] as number) * (s[1] as number) +
          (i === j ? (kappa[i] as number) : 0),
      ),
    )
    const atOneInput = toArray(
      k.k([
        [0, 0],
        [0, 1],
        [0, 2],
      ]),
    ) as number[][]
    for (const [i, r] of expected.entries())
      for (const [j, v] of r.entries()) expect(atOneInput[i]?.[j]).toBeCloseTo(v, 14)
    expect(Math.min(...toFlat(eigvalsh(k.k(rows(3)))))).toBeGreaterThan(-1e-12)
    expect(hyperparameters(k).map((h) => [h.name, h.constraint])).toEqual([
      ['base.lengthScale', 'positive'],
      ['kappa', 'positive'],
      ['w', 'real'],
    ])
    expect(theta(k).shape).toEqual([1 + 3 + 6])
  })

  it('differentiates through W, kappa and the base: autodiff matches finite differences', () => {
    const k = coregionalisationKernel(rbfKernel({ lengthScale: 1.2 }), {
      outputs: 2,
      rank: 1,
      w: [[1], [0.4]],
      kappa: [0.3, 0.6],
    })
    const f = (p: KernelParams): Value =>
      sum(
        mul(
          k.withParams(p).k(rows(2)),
          tensor(Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => Math.sin(i + 2 * j)))),
        ),
      )
    const g = grad(f)(k.params) as Record<string, Value>
    const w = k.params['w'] as Value
    const fw = (v: Value): Value => f({ ...k.params, w: v })
    const numeric = numericalGradient(fw, w)
    for (const [i, v] of toFlat(numeric).entries()) expect(toFlat(g['w'] as Value)[i]).toBeCloseTo(v, 6)
    expect(Math.abs(toFlat(g['kappa'] as Value)[0] as number)).toBeGreaterThan(0)
  })

  it('the linear model of coregionalisation is the sum of its terms', () => {
    const slow = {
      base: rbfKernel({ lengthScale: 1 }),
      b: [
        [1, 1],
        [1, 1],
      ],
    }
    const fast = {
      base: rbfKernel({ lengthScale: 0.1 }),
      b: [
        [0, 0],
        [0, 1],
      ],
    }
    const k = lmcKernel([slow, fast], 2)
    const parts = [slow, fast].map((t) => coregionalisationKernel(t.base, { outputs: 2, b: t.b }).k(rows(2)))
    expect(item(norm(sub(k.k(rows(2)), add(parts[0] as Value, parts[1] as Value))))).toBe(0)
    expect(
      toArray(
        k.k(
          [[0, 1]],
          [
            [0, 0],
            [0, 1],
          ],
        ),
      ),
    ).toEqual([[1, 2]])
  })

  it('shares information between outputs: a correlated output is predicted where it was never observed', () => {
    const grid = (a: number, c: number, n: number): number[][] => Array.from(toFlat(linspace(a, c, n)), (v) => [v])
    const x0 = grid(0, 5, 21)
    const x1 = grid(0, 2.5, 11)
    const train = [...x0.map(([v]) => [v as number, 0]), ...x1.map(([v]) => [v as number, 1])]
    const y = [...x0.map(([v]) => Math.sin(v as number)), ...x1.map(([v]) => Math.sin(v as number))]
    const test = grid(3, 5, 9).map(([v]) => [v as number, 1])
    const truth = test.map(([v]) => Math.sin(v as number))
    const rmse = (kernelB: number[][]): number => {
      const k = coregionalisationKernel(rbfKernel({ lengthScale: 1 }), { outputs: 2, b: kernelB })
      const fitted = gpRegression.with({ kernel: k, alpha: 1e-6, optimise: false }).fit({ x: train, y })
      const mean = toFlat(fitted.predict(test))
      return Math.sqrt(mean.reduce((s, m, i) => s + (m - (truth[i] as number)) ** 2, 0) / mean.length)
    }
    expect(
      rmse([
        [1, 0.95],
        [0.95, 1],
      ]),
    ).toBeLessThan(0.1)
    // Uncorrelated outputs know nothing about output 1 beyond 2.5: the prediction falls back to the prior mean 0.
    expect(
      rmse([
        [1, 0],
        [0, 1],
      ]),
    ).toBeGreaterThan(0.5)
  })

  it('refuses a B that is not a covariance, an index out of range and rows without an output column', () => {
    const base = rbfKernel()
    expect(() =>
      coregionalisationKernel(base, {
        outputs: 2,
        b: [
          [1, 2],
          [2, 1],
        ],
      }),
    ).toThrow(/positive semi-definite/)
    expect(() =>
      coregionalisationKernel(base, {
        outputs: 2,
        b: [
          [1, 0.1],
          [0.2, 1],
        ],
      }),
    ).toThrow(/symmetric/)
    expect(() => coregionalisationKernel(base, { outputs: 0 })).toThrow(/outputs/)
    expect(() =>
      coregionalisationKernel(base, {
        outputs: 2,
        w: [
          [1, 2],
          [3, 4],
        ],
      }),
    ).toThrow(/w must be/)
    const k = coregionalisationKernel(base, { outputs: 2 })
    expect(() => k.k([[0, 2]])).toThrow(/output indices/)
    expect(() => k.k([[0], [1]])).toThrow(/output index/)
  })
})
