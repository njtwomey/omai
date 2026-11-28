import { describe, expect, it } from 'vitest'
import { linearSmootherLoo } from '../learn/model-selection/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import { add, arange, cos, eye, full, matmul, mean, mul, sin, stack, sub, transpose } from '../tensor/index.ts'
import { ridgeLoo } from './paths.ts'

// x_ij = sin(0.7 i (j + 1)), y_i = cos(i) + 0.1 i for i < 15: the same rows in scikit-learn.
const i = arange(0, 15)
const x = stack([sin(mul(i, 0.7)), sin(mul(i, 1.4)), sin(mul(i, 2.1))], 1)
const y = add(cos(i), mul(i, 0.1))
const alphas = [0.01, 0.1, 1, 10]

describe('ridgeLoo', () => {
  it('matches scikit-learn RidgeCV leave-one-out errors, with and without an intercept', () => {
    // RidgeCV(alphas, store_cv_results=True).fit(X, y).cv_results_.mean(0)
    const sklearn = [1.089631545895895, 1.0830681344781452, 1.0315702854569062, 0.8913466934054907]
    const fit = ridgeLoo({ x, y }, alphas)
    expect(fit.loo).toEqual(sklearn.map((v) => expect.closeTo(v, 10)))
    expect(fit.bestLoo).toBe(10)
    const noIntercept = [2.080482786922759, 2.067492629914607, 1.9593421526216892, 1.5939694271322922]
    expect(ridgeLoo({ x, y }, alphas, { fitIntercept: false }).loo).toEqual(
      noIntercept.map((v) => expect.closeTo(v, 10)),
    )
  })

  it('agrees with the explicit hat matrix: leave-one-out, GCV and degrees of freedom', () => {
    const fit = ridgeLoo({ x, y }, alphas)
    const xc = sub(x, mean(x, 0))
    const n = 15
    for (const [k, alpha] of alphas.entries()) {
      const inner = solve(add(matmul(transpose(xc), xc), mul(eye(3), alpha)), transpose(xc))
      const hat = add(matmul(xc, inner), full([n, n], 1 / n))
      const ref = linearSmootherLoo(hat, y)
      expect(fit.loo[k]).toBeCloseTo(ref.mse, 10)
      expect(fit.gcv[k]).toBeCloseTo(ref.gcv, 10)
      expect(fit.df[k]).toBeCloseTo(ref.df, 10)
    }
    expect(() => ridgeLoo({ x, y }, [])).toThrow(/non-empty/)
  })
})
