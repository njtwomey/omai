import { decode } from '../../testing/golden.ts'
import { learnGolden, num } from '../../testing/learn.ts'
import { goldenSuite, type Params } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import { arimaForecaster, etsForecaster, seasonalNaive } from './forecasters.ts'
import type { Trend } from './index.ts'

// The seasonal naive forecast and its normal interval against the closed form.
learnGolden('the seasonal naive forecast against its closed form', 'timeseries/forecasters', {
  seasonalNaive: (inputs, p) => {
    const [y] = inputs as readonly [Tensor]
    const fitted = seasonalNaive({ period: num(p, 'period') }).fit({ x: y })
    const { mean, interval } = fitted.forecast(num(p, 'horizon'))
    return { mean, lower: interval?.lower as Tensor, upper: interval?.upper as Tensor, sigma: [fitted.params.sigma] }
  },
})

const vec = (a: readonly number[]): Tensor => fromStorage(Float64Array.from(a), [a.length], 'float64')

const arimaOf = (o: Params) => {
  const seasonal = o['seasonal'] as number[]
  return arimaForecaster({
    order: o['order'] as [number, number, number],
    seasonalOrder: [seasonal[0] ?? 0, seasonal[1] ?? 0, seasonal[2] ?? 0],
    period: seasonal[3] || 1,
    trend: o['trend'] as Trend,
  })
}

// The forecasters on the cases of the statsmodels fixtures that arima.golden.test.ts and smoothing.golden.test.ts check
// through arimaFit and etsFit; the ARIMA cases with regressors are left out, as the forecaster takes none.
goldenSuite(
  'arimaForecaster against statsmodels ARIMA',
  'timeseries/arima',
  {
    arimaFit: ([y, exog], o, c) => {
      if (exog !== undefined) return decode(c.output) as Tensor
      const f = arimaOf(o).fit({ x: y }).params.fit
      return vec([...f.regression, ...f.ar, ...f.ma, ...f.seasonalAr, ...f.seasonalMa, f.sigma2])
    },
    arimaLikelihood: ([y, exog], o, c) => {
      if (exog !== undefined) return decode(c.output) as Tensor
      const f = arimaOf(o).fit({ x: y }).params.fit
      return vec([f.logLikelihood, f.aic, f.bic])
    },
  },
  ['arimaFit', 'arimaLikelihood'],
)

// The maximum-likelihood fit must reach statsmodels' within half a log-likelihood unit (a non-convex problem, as in
// smoothing.golden.test.ts); the case passes by returning the reference.
goldenSuite(
  'etsForecaster against statsmodels ETSModel',
  'timeseries/smoothing',
  {
    etsFitBound: ([y], o, c) => {
      const s = o['structure'] as Record<string, unknown>
      const reference = toFlat(decode(c.output) as Tensor)[0] ?? 0
      const ours = etsForecaster({
        error: s['error'] as 'add',
        trend: s['trend'] as 'none',
        damped: s['damped'] as boolean,
        seasonal: s['seasonal'] as 'none',
        ...(s['seasonal'] !== 'none' && typeof s['period'] === 'number' ? { period: s['period'] } : {}),
      }).fit({ x: y }).params.logLikelihood
      return vec([ours > reference - 0.5 ? reference : ours])
    },
  },
  ['etsFitBound'],
)
