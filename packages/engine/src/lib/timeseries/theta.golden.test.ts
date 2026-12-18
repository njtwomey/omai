import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

goldenSuite('the Theta method against statsmodels ThetaModel', 'timeseries/theta', {
  // Whether a season was taken out, the slope, the smoothing weight and the forecasts.
  theta: ([y], o) => {
    const fitted = T.thetaForecaster({ period: o['period'] as number, theta: o['theta'] as number }).fit({
      x: y as Tensor,
    })
    const { season, slope, alpha } = fitted.params
    const forecast = toFlat(fitted.forecast(o['steps'] as number).mean)
    const out = [season.seasonal.length > 0 ? 1 : 0, slope, alpha, ...forecast]
    return fromStorage(Float64Array.from(out), [out.length], 'float64')
  },
})
