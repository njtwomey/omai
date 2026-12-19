import { describe, expect, it } from 'vitest'
import { categoricalLikelihood, gaussianLikelihood, lastLayerLaplace, mlp } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { lastLayerLaplaceEstimator } from './laplace.ts'

const network = mlp([1, 4, 1], { key: key(0) })
const likelihood = gaussianLikelihood({ noise: 0.1 })
const data = { x: [[0], [1], [2], [3]], y: [0, 1, 2, 3] }
const query = [[0.5], [5]]

describe('lastLayerLaplaceEstimator', () => {
  it('predicts as lastLayerLaplace does, and again when revived from its parameters', () => {
    const plain = lastLayerLaplace(network, network.params, data, { likelihood })
    const estimator = lastLayerLaplaceEstimator({ network, params: network.params, likelihood })
    const fitted = estimator.fit(data)
    const expected = plain.predictive(query)
    expect(toFlat(fitted.predict(query))).toEqual(toFlat(expected.mean))
    expect(toFlat(fitted.predictive(query).variance)).toEqual(toFlat(expected.variance))
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.predictive(query).variance)).toEqual(toFlat(expected.variance))
    expect(fitted.params.logMarginalLikelihood).toBe(plain.logMarginalLikelihood())
  })

  it('records the curvature and, for a query, the features and the variance of the weights', () => {
    const on = lastLayerLaplaceEstimator({ network, params: network.params, likelihood, optimisePrior: true })
      .withObservables({ fit: 'all', predict: 'all' })
      .fit(data)
    expect(on.observed['solver/hessian'].shape).toEqual([5, 5])
    expect(on.observed['solver/priorPrecision']).toBe(on.params.priorPrecision)
    const q = on.query(query)
    expect(q.observed['query/features'].shape).toEqual([2, 5])
    expect(q.observed['query/epistemic'].shape).toEqual([2, 1])
  })

  // A planted structure: rows far from the training inputs are where the last layer is least pinned down.
  it('is less sure of a row far from the data than of one among it', () => {
    const fitted = lastLayerLaplaceEstimator({ network, params: network.params, likelihood }).fit(data)
    const [near, far] = toFlat(fitted.predictive([[1.5], [8]]).variance)
    expect(far).toBeGreaterThan(near ?? 0)
  })

  it('classifies with a categorical likelihood', () => {
    const net = mlp([2, 3, 3], { key: key(1) })
    const fitted = lastLayerLaplaceEstimator({
      network: net,
      params: net.params,
      likelihood: categoricalLikelihood(),
    }).fit({
      x: [
        [0, 1],
        [1, 0],
        [1, 1],
      ],
      y: [0, 1, 2],
    })
    expect(fitted.classes).toEqual([0, 1, 2])
    expect(fitted.predictProba?.([[0, 1]]).shape).toEqual([1, 3])
    expect(fitted.predict([[0, 1]]).shape).toEqual([1])
  })
})
