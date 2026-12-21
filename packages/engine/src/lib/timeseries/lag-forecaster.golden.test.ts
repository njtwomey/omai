import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { lagForecaster } from './lag-forecaster.ts'

learnGolden("the lag forecaster against statsmodels' AutoReg", 'timeseries/lag_forecaster', {
  lag: ([y], p) => {
    const fitted = lagForecaster({
      lags: p['lags'] as number[],
      difference: num(p, 'difference'),
    })
      .withObservables({ fit: { 'forecast/residuals': true } })
      .fit({ x: y as Tensor })
    return {
      forecast: fitted.forecast(num(p, 'horizon')).mean,
      residuals: fitted.observed['forecast/residuals'],
    }
  },
})
