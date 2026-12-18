import { describe, expect, it } from 'vitest'
import { qr } from '../numerics/linalg/index.ts'
import { type Key, key, normal, split } from '../random/index.ts'
import { add, matmul, mul, reshape, tensor, toFlat } from '../tensor/index.ts'
import { coefficientsAt, larsPath } from './lars.ts'
import { forwardStagewise, forwardStagewisePath } from './stagewise.ts'

const [first, second] = split(key(11), 2) as [Key, Key]
// Orthonormal columns, where the stagewise path is the lasso path to within one step.
const x = qr(normal(first, [40, 4])).q
const y = add(reshape(matmul(x, tensor([[5], [-3], [1], [0]])), [40]), mul(normal(second, [40]), 0.1))

describe('forward stagewise regression', () => {
  it('follows the lasso path on an orthonormal design', () => {
    const epsilon = 0.02
    const path = forwardStagewisePath({ x, y }, { epsilon, fitIntercept: false })
    const lasso = larsPath({ x, y }, { fitIntercept: false })
    const n = 40
    for (const t of [50, 150, 300]) {
      const coef = path.coefs[t] as number[]
      // At the penalty of the lasso solution with the same largest inner product with the residual.
      const residual = toFlat(y).map(
        (v, i) =>
          v - (toFlat(x).slice(i * 4, i * 4 + 4) as number[]).reduce((a, w, j) => a + w * (coef[j] as number), 0),
      )
      const corr = [0, 1, 2, 3].map((j) =>
        Math.abs(residual.reduce((a, r, i) => a + r * (toFlat(x)[i * 4 + j] as number), 0)),
      )
      const at = coefficientsAt(lasso, Math.max(...corr) / n)
      for (let j = 0; j < 4; j++) expect(Math.abs((coef[j] as number) - (at[j] as number))).toBeLessThan(1.5 * epsilon)
    }
  })

  it('ends within a step of least squares, and early stopping shrinks', () => {
    const full = forwardStagewise({ epsilon: 0.01, fitIntercept: false }).fit({ x, y })
    expect(full.params.converged).toBe(true)
    const truth = [5, -3, 1, 0]
    for (let j = 0; j < 4; j++)
      expect(Math.abs((full.params.coef[j] as number) - (truth[j] as number))).toBeLessThan(0.3)
    const early = forwardStagewise({ epsilon: 0.01, maxSteps: 200, fitIntercept: false }).fit({ x, y })
    expect(early.params.coef[2]).toBe(0)
    expect(early.params.converged).toBe(false)
  })

  it('records a residual sum of squares that falls at every step', () => {
    const f = forwardStagewise({ epsilon: 0.1 })
      .withObservables({ fit: { 'solver/rss': true, 'solver/coefficients': true } })
      .fit({ x, y })
    const rss = toFlat(f.observed['solver/rss'].values)
    expect(rss.every((v, t) => t === 0 || v < (rss[t - 1] as number))).toBe(true)
    expect(f.observed['solver/coefficients'].values).toHaveLength(rss.length)
  })
})
