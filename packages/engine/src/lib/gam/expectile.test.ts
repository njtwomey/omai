import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { additiveData } from '../datasets/index.ts'
import { expectileRegressor } from '../linear/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  arange,
  fromStorage,
  matmul,
  mul,
  reshape,
  stack,
  sub,
  sum,
  type Tensor,
  toFlat,
  transpose,
} from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { gam } from './estimators.ts'
import { expectileGam, expectileGamAlgorithm } from './expectile.ts'
import { assemblePenalty, penaltyStructure } from './penalised.ts'
import { buildDesign, linear, s } from './terms.ts'

const x = reshape(mul(arange(80), 1 / 79), [80, 1]) as Tensor
const u = reshape(x, [80]) as Tensor
// The spread grows along x.
const y = add(mul(u, 2), mul(normal(key(3), [80]), add(mul(u, 0.8), 0.1))) as Tensor
const numbers = (t: unknown): number[] => toFlat(t as Tensor) as number[]

describe('expectile additive model', () => {
  it('stops where the gradient of the asymmetric loss and the penalty is zero', () => {
    const terms = [s(0, { k: 8 })]
    const result = runAlgorithm(expectileGamAlgorithm({ x, y }, { terms, tau: 0.85, lambda: 3 }), { maxSteps: 60 })
    expect(result.status).toBe('converged')
    const design = buildDesign(x, terms)
    const X = fromStorage(design.X, [80, design.p], 'float64') as Tensor
    const S = fromStorage(assemblePenalty(penaltyStructure(design), [Math.log(3)]), [design.p, design.p], 'float64')
    const { coef, weights } = result.state
    const r = sub(y, result.state.fitted) as Tensor
    const fit = reshape(matmul(transpose(X), reshape(mul(weights, r), [80, 1])), [design.p]) as Tensor
    const penalty = reshape(matmul(S as Tensor, reshape(coef, [design.p, 1])), [design.p]) as Tensor
    const gradient = sub(fit, penalty) as Tensor
    expect(Math.max(...numbers(gradient).map(Math.abs))).toBeLessThan(1e-8)
    // The weights are those of the side each row is on.
    const sides = numbers(r).map((v) => (v > 0 ? 1.7 : 0.3))
    numbers(weights).forEach((w, i) => {
      expect(w).toBeCloseTo(sides[i] as number, 12)
    })
  })

  it('is the Gaussian additive model at tau = 0.5', () => {
    const terms = [s(0, { k: 8 })]
    const mine = expectileGam.with({ terms, lambda: 2 }).fit({ x, y })
    const theirs = gam.with({ terms, method: 'fixed', sp: [2] }).fit({ x, y })
    numbers(mine.predict(x)).forEach((v, i) => {
      expect(v).toBeCloseTo(numbers(theirs.predict(x))[i] as number, 8)
    })
  })

  it('is linear expectile regression for one unpenalised linear term', () => {
    const mine = expectileGam.with({ terms: [linear(0)], tau: 0.9, lambda: [] }).fit({ x, y })
    const theirs = expectileRegressor({ tau: 0.9 }).fit({ x, y: numbers(y) })
    numbers(mine.predict(x)).forEach((v, i) => {
      expect(v).toBeCloseTo(numbers(theirs.predict(x))[i] as number, 7)
    })
  })

  it('puts higher levels above lower ones and follows the growing spread', () => {
    const at = (tau: number): number[] =>
      numbers(
        expectileGam
          .with({ tau })
          .fit({ x, y })
          .predict([[0.05], [0.95]]),
      )
    const [lowStart = 0, lowEnd = 0] = at(0.1)
    const [highStart = 0, highEnd = 0] = at(0.9)
    expect(highStart).toBeGreaterThan(lowStart)
    expect(highEnd - lowEnd).toBeGreaterThan(3 * (highStart - lowStart))
  })

  it('refuses a level outside (0, 1) and a wrong number of smoothing parameters', () => {
    expect(() => expectileGamAlgorithm({ x, y }, { tau: 1 })).toThrow(/tau/)
    expect(() => expectileGamAlgorithm({ x, y }, { lambda: [1, 2] })).toThrow(/smoothing parameters/)
  })
})

describe('additiveData', () => {
  it('carries the components that made each response', () => {
    for (const family of ['gaussian', 'poisson', 'bernoulli'] as const) {
      const { data, truth } = generate(additiveData, { key: key(1), knobs: { n: 4000, family, noise: 1 } })
      const eta = truth.latents?.['eta'] as Tensor
      const components = truth.latents?.['components'] as Tensor
      numbers(sum(components, 1)).forEach((v, i) => {
        expect(v).toBeCloseTo(numbers(eta)[i] as number, 12)
      })
      const mean = truth.regressionFunction?.(data.x) as Tensor
      const residual = numbers(sub(data.y as Tensor, mean))
      expect(Math.abs(residual.reduce((a, b) => a + b, 0) / residual.length)).toBeLessThan(0.12)
      expect(stack([eta, mean], 1).shape).toEqual([4000, 2])
    }
  })

  it('has components an additive model recovers', () => {
    const { data, truth } = generate(additiveData, { key: key(2), knobs: { n: 500, noise: 1 } })
    const fitted = gam.fit({ x: data.x, y: data.y as Tensor })
    const got = numbers(fitted.predict(data.x))
    const want = numbers(truth.latents?.['eta'])
    const rmse = Math.sqrt(got.reduce((a, v, i) => a + (v - (want[i] as number)) ** 2, 0) / got.length)
    expect(rmse).toBeLessThan(0.5)
  })
})
