import { describe, expect, it } from 'vitest'
import { normal } from '../dists/index.ts'
import { normal as draws, key } from '../random/index.ts'
import { noiseContrastiveEstimation, rankingNce } from '../stats/index.ts'
import { mul, neg, square, sub, type TensorLike, toFlat, type Value } from '../tensor/index.ts'
import { nceEstimator, rankingNceEstimator } from './noise-contrastive.ts'

const x = draws(key(1), [200])
const logModel = (theta: Value, at: TensorLike): Value => mul(neg(square(at as Value)), mul(theta, 0.5))
const spec = { logModel, theta0: [2], noise: normal(0, 2) }

describe('nceEstimator', () => {
  it('fits what noiseContrastiveEstimation fits, and records every step when asked', () => {
    const plain = noiseContrastiveEstimation({ ...spec, data: x, key: key(3) })
    const estimator = nceEstimator(spec)
    const fitted = estimator.withObservables({ fit: 'all', predict: 'all' }).fit({ x }, { key: key(3) })
    expect(fitted.params.theta).toEqual(toFlat(plain.theta))
    expect(fitted.params.c).toBe(plain.c)
    const ll = toFlat(fitted.observed['solver/logLikelihood'].values)
    expect(ll.at(-1)).toBe(plain.logLikelihood)
    expect(toFlat(fitted.observed['solver/gradientNorm'].values).length).toBeGreaterThan(0)
    const q = fitted.query([0, 1])
    expect(toFlat(q.logDensity)).toEqual(toFlat(q.observed['query/logModel']).map((v) => v + plain.c))
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.logDensity([0, 1]))).toEqual(toFlat(q.logDensity))
  })

  it('records the same quantities under a generic solver', () => {
    const on = nceEstimator({ ...spec, solver: { kind: 'bfgs' } }).withObservables({ fit: 'all' })
    const fitted = on.fit({ x })
    const ll = toFlat(fitted.observed['solver/logLikelihood'].values)
    expect(ll.at(-1)).toBeCloseTo(fitted.params.logLikelihood, 8)
  })
})

describe('rankingNceEstimator', () => {
  it('fits what rankingNce fits and scores observations', () => {
    const plain = rankingNce({ ...spec, data: x, key: key(4) })
    const fitted = rankingNceEstimator(spec)
      .withObservables({ predict: 'all' })
      .fit({ x }, { key: key(4) })
    expect(fitted.params.theta).toEqual(toFlat(plain.theta))
    const q = fitted.query([0, 1])
    const expected = sub(q.observed['query/logModel'], q.observed['query/logNoise'])
    expect(toFlat(fitted.scores([0, 1]))).toEqual(toFlat(expected))
  })
})
