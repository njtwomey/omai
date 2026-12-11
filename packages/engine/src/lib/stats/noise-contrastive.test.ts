import { describe, expect, it } from 'vitest'
import { normal } from '../dists/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { key } from '../random/index.ts'
import { exp, mul, neg, sliceAxis, square, sub, type TensorLike, toFlat, type Value } from '../tensor/index.ts'
import * as S from './index.ts'

// Normal quantiles at equally spaced probabilities: a smooth deterministic sample.
const normalSample = (n: number): number[] =>
  Array.from(toFlat(ndtri(Array.from({ length: n }, (_, i) => (i + 0.5) / n))))

// A Gaussian with unknown mean and precision, unnormalised: log p = -t (x - m)^2 / 2.
const gaussianModel = (theta: Value, x: TensorLike): Value =>
  mul(neg(square(sub(x, sliceAxis(theta, 0, 0, 1)))), mul(sliceAxis(theta, 0, 1, 2), 0.5))

describe('noiseContrastiveEstimation', () => {
  // N(1, 0.5^2): mean 1, precision 4, so the log normaliser is -log(sqrt(2 pi / 4)).
  const data = normalSample(200).map((v) => 1 + 0.5 * v)
  const truth = { mean: 1, precision: 4, c: -Math.log(Math.sqrt((2 * Math.PI) / 4)) }

  it('recovers the mean, the precision and the normaliser of a Gaussian from noise draws alone', () => {
    const fit = S.noiseContrastiveEstimation({
      data,
      logModel: gaussianModel,
      theta0: [0.5, 2],
      noise: normal(0, 2),
      nu: 10,
      key: key(1),
    })
    expect(fit.converged).toBe(true)
    const [mean = 0, precision = 0] = toFlat(fit.theta)
    expect(mean).toBeCloseTo(truth.mean, 0)
    expect(Math.abs(mean - truth.mean)).toBeLessThan(0.1)
    expect(Math.abs(precision / truth.precision - 1)).toBeLessThan(0.2)
    expect(Math.abs(fit.c - truth.c)).toBeLessThan(0.15)
  })

  it('is a function of the key and the same with the same key', () => {
    const run = (k: number) =>
      S.noiseContrastiveEstimation({
        data,
        logModel: gaussianModel,
        theta0: [0.5, 2],
        noise: normal(0, 2),
        key: key(k),
      })
    expect(toFlat(run(3).theta)).toEqual(toFlat(run(3).theta))
    expect(toFlat(run(3).theta)).not.toEqual(toFlat(run(4).theta))
  })

  it('leaves the normaliser out for a model that is normalised itself', () => {
    // N(0, 1 / t) with t = exp(a): log p = a / 2 - log(2 pi) / 2 - exp(a) x^2 / 2. The data has precision 4.
    const fit = S.noiseContrastiveEstimation({
      data: normalSample(150).map((v) => v * 0.5),
      logModel: (theta, x) => {
        const a = sliceAxis(theta, 0, 0, 1)
        return sub(sub(mul(a, 0.5), 0.5 * Math.log(2 * Math.PI)), mul(mul(square(x), exp(a)), 0.5))
      },
      theta0: [0.5],
      noise: normal(0, 2),
      normaliser: 'none',
      key: key(2),
    })
    expect(fit.c).toBe(0)
    expect(Math.abs(Math.exp(toFlat(fit.theta)[0] ?? 0) / 4 - 1)).toBeLessThan(0.2)
  })

  it('takes a generic solver in the solver slot and reaches the same fit', () => {
    const base = S.noiseContrastiveEstimation({
      data,
      logModel: gaussianModel,
      theta0: [0.5, 2],
      noise: normal(0, 2),
      key: key(1),
    })
    const lbfgs = S.noiseContrastiveEstimation({
      data,
      logModel: gaussianModel,
      theta0: [0.5, 2],
      noise: normal(0, 2),
      key: key(1),
      solver: { kind: 'lbfgs' },
      maxIterations: 300,
    })
    expect(toFlat(lbfgs.theta)[0]).toBeCloseTo(toFlat(base.theta)[0] ?? 0, 2)
    expect(lbfgs.c).toBeCloseTo(base.c, 1)
  })

  it('refuses a noise ratio that is not positive', () => {
    expect(() =>
      S.noiseContrastiveEstimation({
        data,
        logModel: gaussianModel,
        theta0: [0, 1],
        noise: normal(0, 2),
        nu: 0,
        key: key(0),
      }),
    ).toThrow(/nu/)
  })
})

describe('rankingNce', () => {
  // y | c ~ N(2 c, 1): the model log p(y | c; beta) = -(y - beta c)^2 / 2, the normaliser depending on nothing.
  const context = normalSample(150).map((v) => v * 1.5)
  // The residuals are the normal quantiles in a scrambled order (37 is coprime with 150), so they do not follow the context.
  const noiseY = normalSample(150).map((_, i, all) => all[(i * 37) % 150] ?? 0)
  const y = context.map((c, i) => 2 * c + (noiseY[i] ?? 0))
  const model = (theta: Value, x: TensorLike, c?: TensorLike): Value =>
    neg(mul(square(sub(x, mul(c ?? 0, sliceAxis(theta, 0, 0, 1)))), 0.5))

  it('recovers the slope of a conditional Gaussian without ever normalising it', () => {
    const fit = S.rankingNce({
      data: y,
      context,
      logModel: model,
      theta0: [0.5],
      noise: normal(0, 4),
      k: 10,
      key: key(5),
    })
    expect(fit.converged).toBe(true)
    expect(Math.abs((toFlat(fit.theta)[0] ?? 0) - 2)).toBeLessThan(0.15)
    expect(fit.c).toBe(0)
  })

  it('validates k and the context length', () => {
    expect(() =>
      S.rankingNce({ data: y, context, logModel: model, theta0: [1], noise: normal(0, 4), k: 0, key: key(0) }),
    ).toThrow(/k must/)
    expect(() =>
      S.rankingNce({ data: y, context: [1, 2], logModel: model, theta0: [1], noise: normal(0, 4), key: key(0) }),
    ).toThrow(/one row/)
  })
})
