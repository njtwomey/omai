import { decode } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

const specOf = (o: Readonly<Record<string, unknown>>): T.MarkovSwitchingSpec =>
  JSON.parse(o['spec'] as string) as T.MarkovSwitchingSpec

const numbers = (values: number[]): Tensor => fromStorage(Float64Array.from(values), [values.length], 'float64')

goldenSuite('Markov switching against statsmodels', 'timeseries/markov_switching', {
  // The log-likelihood, then the filtered and smoothed probabilities of the regimes at given parameters.
  smooth: ([y], o) => {
    const parameters = JSON.parse(o['parameters'] as string) as T.MarkovSwitchingParameters
    const r = T.markovSwitchingRegimes(toFlat(y as Tensor), parameters, specOf(o))
    return numbers([r.logLikelihood, ...toFlat(r.filtered), ...toFlat(r.smoothed)])
  },
  // The fit must reach at least the likelihood statsmodels reached; the case passes by returning the reference.
  fit: ([y], o, c) => {
    const reference = toFlat(decode(c.output) as Tensor)[0] ?? 0
    const ours = T.markovSwitchingForecaster(specOf(o)).fit({ x: y as Tensor }).params.logLikelihood
    return numbers([ours > reference - 1e-3 ? reference : ours])
  },
})
