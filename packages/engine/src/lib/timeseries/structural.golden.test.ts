import { decode } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

const specOf = (o: Readonly<Record<string, unknown>>): T.StructuralSpec => {
  const s = o['structure'] as { trend: T.StructuralTrend; seasonal: T.StructuralSeasonal; period: number }
  return { trend: s.trend, seasonal: s.seasonal, ...(s.period > 0 ? { period: s.period } : {}) }
}

goldenSuite('structural time series against statsmodels UnobservedComponents', 'timeseries/structural', {
  // Log-likelihood, smoothed level, slope and season, then the forecast means and variances.
  structuralAt: ([y], o) => {
    const spec = specOf(o)
    const variances = o['variances'] as T.StructuralVariances
    const steps = o['steps'] as number
    const series = toFlat(y as Tensor)
    const c = T.structuralComponents(spec, variances, series)
    const f = T.structuralForecast(spec, variances, series, steps)
    const all = [
      T.structuralLogLikelihood(spec, variances, series),
      ...toFlat(c.level),
      ...toFlat(c.slope),
      ...toFlat(c.seasonal),
      ...toFlat(f.mean),
      ...toFlat(f.variance),
    ]
    return fromStorage(Float64Array.from(all), [all.length], 'float64')
  },
  // The fit must reach at least statsmodels' likelihood (within half a unit: the surface can be flat or have more than
  // one mode); the case passes by returning the reference.
  structuralFitBound: ([y], o, c) => {
    const reference = toFlat(decode(c.output) as Tensor)[0] ?? 0
    const ours = T.structuralForecaster(specOf(o)).fit({ x: y as Tensor }).params.logLikelihood
    return fromStorage(Float64Array.of(ours > reference - 0.5 ? reference : ours), [1], 'float64')
  },
})
