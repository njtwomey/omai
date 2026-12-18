import { decode } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

const specOf = (o: Readonly<Record<string, unknown>>): T.AsymmetricSpec => ({
  kind: 'egarch',
  mean: o['mean'] as 'zero',
})

goldenSuite('EGARCH against an independent implementation maximised by scipy', 'timeseries/egarch', {
  egarchLogLikelihood: ([y, theta], o) => {
    const [mu = 0, omega = 0, alpha = 0, gamma = 0, beta = 0] = toFlat(theta as Tensor)
    const nu = o['nu'] as number
    const spec: T.AsymmetricSpec = { ...specOf(o), distribution: nu > 0 ? 't' : 'normal' }
    const params = { mu, omega, alpha: [alpha], gamma: [gamma], beta: [beta], ...(nu > 0 ? { nu } : {}) }
    return fromStorage(Float64Array.of(T.asymmetricLogLikelihood(toFlat(y as Tensor), spec, params)), [1], 'float64')
  },
  // The fit must converge and reach scipy's maximum (a higher one is as good): the case passes by returning it.
  egarchFitBound: ([y], o, c) => {
    const reference = toFlat(decode(c.output) as Tensor)[0] ?? 0
    const fit = T.asymmetricFit(toFlat(y as Tensor), specOf(o))
    const ours = fit.converged && fit.logLikelihood > reference - 1e-6 ? reference : fit.logLikelihood
    return fromStorage(Float64Array.of(ours), [1], 'float64')
  },
})
