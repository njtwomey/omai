import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { abs, item, max, mean, mul, sub, tensor, toFlat, type Value } from '../tensor/index.ts'
import { linearRegressionPrompts, promptGradientDescent, promptRidge } from './in-context-regression.ts'

const arr = (v: unknown): number[] => Array.from(toFlat(v as Value))

describe('linearRegressionPrompts', () => {
  it('lays out context rows (x_i, y_i) and a query row (x_q, 0)', () => {
    const p = linearRegressionPrompts({ d: 3, n: 5, batch: 4, key: key(0) })
    expect(p.tokens.shape).toEqual([4, 6, 4])
    expect(p.targets.shape).toEqual([4])
    expect(p.weights.shape).toEqual([4, 3])
    const t = arr(p.tokens)
    const x = arr(p.x)
    const y = arr(p.y)
    for (let b = 0; b < 4; b++) {
      for (let i = 0; i < 6; i++) {
        for (let c = 0; c < 3; c++) expect(t[(b * 6 + i) * 4 + c]).toBe(x[(b * 6 + i) * 3 + c])
        expect(t[(b * 6 + i) * 4 + 3]).toBe(i < 5 ? y[b * 6 + i] : 0)
      }
    }
  })

  it('has y = w . x exactly without noise, and the query target equal to the noiseless value', () => {
    const p = linearRegressionPrompts({ d: 2, n: 4, batch: 3, key: key(1) })
    const w = arr(p.weights)
    const x = arr(p.x)
    arr(p.y).forEach((y, k) => {
      const b = Math.floor(k / 5)
      expect(y).toBeCloseTo((x[k * 2] ?? 0) * (w[b * 2] ?? 0) + (x[k * 2 + 1] ?? 0) * (w[b * 2 + 1] ?? 0), 12)
    })
    expect(arr(p.targets)).toEqual(arr(p.noiseless))
  })

  it('adds noise of the stated size and is reproducible from the key', () => {
    const p = linearRegressionPrompts({ d: 2, n: 99, batch: 40, sigma: 0.5, key: key(2) })
    const residual = sub(p.targets, p.noiseless)
    expect(Math.abs(item(mean(residual)))).toBeLessThan(0.3)
    expect(Math.sqrt(item(mean(mul(sub(p.y, einsumLike(p)), sub(p.y, einsumLike(p))))))).toBeCloseTo(0.5, 1)
    expect(arr(linearRegressionPrompts({ d: 2, n: 3, key: key(3) }).tokens)).toEqual(
      arr(linearRegressionPrompts({ d: 2, n: 3, key: key(3) }).tokens),
    )
  })
})

// The noiseless y of every row, [batch, n + 1], from the tasks.
function einsumLike(p: ReturnType<typeof linearRegressionPrompts>): Value {
  const [b, T, d] = p.x.shape as [number, number, number]
  const x = arr(p.x)
  const w = arr(p.weights)
  return tensor(
    Array.from({ length: b }, (_, i) =>
      Array.from({ length: T }, (_, j) =>
        Array.from({ length: d }, (_, c) => (x[(i * T + j) * d + c] ?? 0) * (w[i * d + c] ?? 0)).reduce(
          (s, v) => s + v,
          0,
        ),
      ),
    ),
  )
}

describe('baselines', () => {
  it('ridge regression on one coordinate is sum x y / (sum x^2 + lambda), and least squares recovers a noiseless task', () => {
    const tokens = tensor([
      [
        [1, 2],
        [2, 3],
        [3, 0],
      ],
    ])
    // x = (1, 2), y = (2, 3): sum xy = 8, sum x^2 = 5; lambda 1 gives w = 8 / 6, prediction at x = 3 is 4.
    expect(arr(promptRidge(tokens, 1))[0]).toBeCloseTo(4, 12)
    const p = linearRegressionPrompts({ d: 3, n: 12, batch: 6, key: key(4) })
    expect(item(max(abs(sub(promptRidge(p.tokens, 1e-10), p.noiseless))))).toBeLessThan(1e-6)
  })

  it('ridge at the Bayes penalty beats least squares on noisy prompts with few examples', () => {
    const sigma = 1
    const p = linearRegressionPrompts({ d: 3, n: 6, batch: 600, sigma, key: key(5) })
    const mse = (pred: Value): number => item(mean(mul(sub(pred, p.targets), sub(pred, p.targets))))
    const bayes = mse(promptRidge(p.tokens, sigma * sigma))
    const ls = mse(promptRidge(p.tokens, 1e-8))
    expect(bayes).toBeLessThan(ls - 0.3)
    // The Bayes error is sigma^2 plus the posterior variance of w . x_q, above sigma^2 by well under d / n times it.
    expect(bayes).toBeGreaterThan(sigma * sigma)
  })

  it('gradient descent approaches the least-squares fit with many steps and matches one step in closed form', () => {
    const p = linearRegressionPrompts({ d: 2, n: 20, batch: 3, key: key(6) })
    expect(
      item(max(abs(sub(promptGradientDescent(p.tokens, { rate: 0.5, steps: 400 }), promptRidge(p.tokens, 1e-10))))),
    ).toBeLessThan(1e-6)
    // One step from zero: w = (rate / n) X^T y.
    const tokens = tensor([
      [
        [1, 2],
        [2, 3],
        [3, 0],
      ],
    ])
    expect(arr(promptGradientDescent(tokens, { rate: 0.5 }))[0]).toBeCloseTo(3 * (0.5 / 2) * 8, 12)
  })

  it('rejects tokens of the wrong rank', () => {
    expect(() => promptRidge(tensor([[1, 2]]))).toThrow(/expected tokens/)
  })
})
