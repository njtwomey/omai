import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { add, mul, reshape, square, sub, sum, toFlat } from '../tensor/index.ts'
import { dic, pseudoBmaPlusWeights, pseudoBmaWeights, stackingWeights } from './criticism.ts'

describe('stackingWeights', () => {
  it('refuses a log density that is not a number instead of answering with equal weights', () => {
    expect(() =>
      stackingWeights([
        [0, Number.NaN],
        [-1, -2],
      ]),
    ).toThrow(/NaN or \+Infinity/)
  })
})

describe('dic', () => {
  it('a normal mean with a flat prior has p_D = n mean((mu - ybar)^2) - n (mu_bar - ybar)^2, near 1', () => {
    // y_i ~ N(mu, 1), i < 50; the posterior of mu is N(ybar, 1 / n). The deviance is n (mu - ybar)^2 + const.
    const n = 50
    const y = normal(key(1), [n])
    const ybar = toFlat(sum(y))[0] ?? 0
    const draws = 4000
    const mu = add(mul(normal(key(2), [draws]), 1 / Math.sqrt(n)), ybar / n)
    const resid = sub(reshape(y, [1, n]), reshape(mu, [draws, 1]))
    const logLik = mul(add(square(resid), Math.log(2 * Math.PI)), -0.5)
    const muBar = toFlat(sum(mu))[0] ?? 0
    const atMean = toFlat(sum(mul(add(square(sub(y, muBar / draws)), Math.log(2 * Math.PI)), -0.5)))[0] ?? 0
    const r = dic(logLik, atMean)
    const m = toFlat(mu)
    const exact = n * (m.reduce((a, v) => a + (v - ybar / n) ** 2, 0) / draws) - n * (muBar / draws - ybar / n) ** 2
    expect(r.pD).toBeCloseTo(exact, 8)
    // Both effective sizes are 1 in expectation (one parameter); their Monte Carlo error is about 0.03 and 0.05.
    expect(Math.abs(r.pD - 1)).toBeLessThan(0.1)
    expect(Math.abs(r.pV - 1)).toBeLessThan(0.2)
    expect(r.dic).toBeCloseTo(r.devianceAtMean + 2 * r.pD, 10)
    expect(dic(sum(logLik, 1), atMean).pD).toBeCloseTo(r.pD, 10)
  })
})

describe('pseudoBmaPlusWeights', () => {
  it('share the weight between equal models and shrink pseudo-BMA towards equal weights', () => {
    const a = toFlat(mul(normal(key(3), [40]), 0.5))
    const b = a.map((v, i) => v - (i % 4 === 0 ? 0.4 : -0.05))
    const plus = pseudoBmaPlusWeights([a, b], { key: key(4) })
    const plain = pseudoBmaWeights([a.reduce((p, q) => p + q, 0), b.reduce((p, q) => p + q, 0)])
    expect(plus.weights.reduce((p, q) => p + q, 0)).toBeCloseTo(1, 12)
    // The better model by total elpd keeps the larger weight, but less of it than plain pseudo-BMA gives.
    const better = (plain[0] ?? 0) > 0.5 ? 0 : 1
    expect(plus.weights[better] ?? 0).toBeGreaterThan(0.5)
    expect(plus.weights[better] ?? 0).toBeLessThan(plain[better] ?? 0)
    expect(plus.se.every((s) => s > 0)).toBe(true)
    // Each model's elpd is the sum of its pointwise values.
    expect(plus.elpd[0]).toBeCloseTo(
      a.reduce((p, q) => p + q, 0),
      12,
    )
    expect(plus.elpd[1]).toBeCloseTo(
      b.reduce((p, q) => p + q, 0),
      12,
    )
    expect(() => pseudoBmaPlusWeights([a, [1]], { key: key(0) })).toThrow(/one non-zero length/)
  })
})
