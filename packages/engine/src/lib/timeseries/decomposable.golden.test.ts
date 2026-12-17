import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

goldenSuite('the trend, season and holiday model against SciPy', 'timeseries/decomposable', {
  // The slope, the noise, the changes of slope, the holiday effects and the fitted and forecast values.
  decomposable: ([y], o) => {
    const period = o['period'] as number
    const days = o['holidays'] as number[]
    const fitted = T.decomposableForecaster({
      changepoints: o['changepoints'] as number,
      seasonalities: period > 0 ? [{ period, order: o['order'] as number }] : [],
      holidays: days.length > 0 ? { fair: days } : {},
      holidayWindow: o['window'] as [number, number],
      seasonality: o['multiplicative'] ? 'multiplicative' : 'additive',
    }).fit({ x: y as Tensor })
    const p = fitted.params
    const out = [
      p.slope,
      p.sigma,
      ...p.slopeChanges,
      ...Object.values(p.holidayEffects).flat(),
      ...toFlat(fitted.components(o['steps'] as number).fitted),
    ]
    return fromStorage(Float64Array.from(out), [out.length], 'float64')
  },
})
