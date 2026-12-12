import { describe, expect, it } from 'vitest'
import { maternKernel, maternStateSpace, scaleKernel } from '../kernels/index.ts'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { gpRegression } from './regression.ts'
import { stateSpaceGp } from './state-space.ts'

// Eight irregular inputs, unsorted, with a close pair (0.5 and 0.55) and a repeated one (2.0).
const x = [3.1, 0.1, 2.0, 0.5, 4.0, 0.55, 2.0, 1.4]
const y = x.map((v, i) => Math.sin(2 * v) + 0.05 * (i % 3))
const at = [5, 0, 0.3, 1.0, 2.1, 3.5, 2.0]

const dense = (nu: 0.5 | 1.5 | 2.5, noise: number) =>
  gpRegression
    .with({
      kernel: scaleKernel(maternKernel({ nu, lengthScale: 1.3 }), 1.5),
      alpha: noise,
      optimise: false,
      normalizeY: false,
    })
    .fit({ x: x.map((v) => [v]), y })

describe('stateSpaceGp', () => {
  for (const nu of [0.5, 1.5, 2.5] as const) {
    it(
      'matches the dense Gaussian process of the Matérn kernel with nu ' +
        nu +
        ': mean, variance and marginal likelihood',
      () => {
        const fit = stateSpaceGp(maternStateSpace({ nu, lengthScale: 1.3, variance: 1.5 }), x, y, 0.05, { at })
        const reference = dense(nu, 0.05)
        const predicted = reference.predictWithStd(at.map((v) => [v]))
        const mean = toFlat(fit.mean)
        const variance = toFlat(fit.variance)
        for (const [i, m] of toFlat(predicted.mean).entries()) {
          expect(mean[i]).toBeCloseTo(m, 9)
          expect(variance[i]).toBeCloseTo((toFlat(predicted.std)[i] as number) ** 2, 9)
        }
        expect(fit.logMarginalLikelihood).toBeCloseTo(reference.logMarginalLikelihood, 8)
      },
    )
  }

  it('predicts at the observation inputs in their own order by default', () => {
    const fit = stateSpaceGp(maternStateSpace({ nu: 1.5, lengthScale: 1.3, variance: 1.5 }), x, y, 0.05)
    const reference = dense(1.5, 0.05).predict(x.map((v) => [v]))
    expect(fit.mean.shape).toEqual([8])
    for (const [i, m] of toFlat(reference).entries()) expect(toFlat(fit.mean)[i]).toBeCloseTo(m, 9)
  })

  it('stays exact over a longer series: 200 sorted points of a rougher process', () => {
    const t = Array.from({ length: 200 }, (_, i) => i * 0.05 + 0.01 * Math.sin(i))
    const noise = toFlat(normal(key(4), [200]))
    const obs = t.map((v, i) => Math.sin(v) + 0.2 * (noise[i] as number))
    const fit = stateSpaceGp(maternStateSpace({ nu: 2.5, lengthScale: 1, variance: 1 }), t, obs, 0.04)
    const reference = gpRegression
      .with({ kernel: maternKernel({ nu: 2.5, lengthScale: 1 }), alpha: 0.04, optimise: false, normalizeY: false })
      .fit({ x: t.map((v) => [v]), y: obs })
    const dm = toFlat(reference.predict(t.map((v) => [v])))
    expect(Math.max(...toFlat(fit.mean).map((m, i) => Math.abs(m - (dm[i] as number))))).toBeLessThan(1e-7)
    expect(fit.logMarginalLikelihood).toBeCloseTo(reference.logMarginalLikelihood, 6)
  })

  it('interpolates when the noise is nil, and the variance there is zero', () => {
    const fit = stateSpaceGp(maternStateSpace({ nu: 1.5 }), [0, 1, 2], [1, -1, 0.5], 0)
    expect(toFlat(fit.mean).map((v) => Math.round(v * 1e8) / 1e8)).toEqual([1, -1, 0.5])
    expect(Math.max(...toFlat(fit.variance))).toBeLessThan(1e-9)
  })

  it('refuses mismatched lengths and a negative noise variance', () => {
    const model = maternStateSpace({ nu: 0.5 })
    expect(() => stateSpaceGp(model, [0, 1], [1], 0.1)).toThrow(/observations/)
    expect(() => stateSpaceGp(model, [0, 1], [1, 2], -1)).toThrow(/noise variance/)
  })
})
