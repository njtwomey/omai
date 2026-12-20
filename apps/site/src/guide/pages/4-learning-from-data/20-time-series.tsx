import { generate } from 'omai-engine/data'
import { seasonalSeries } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { arange, slice, toFlat } from 'omai-engine/tensor'
import { etsForecaster } from 'omai-engine/timeseries'
import { band, cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Time series',
  lede: 'Forecasts with intervals, decompositions, change points and the tools to check them over time.',
  body: [
    '`omai-engine/timeseries` has the classical models (ARIMA and automatic ARIMA, exponential smoothing, structural and state-space models, GARCH), decompositions (`seasonalDecompose`, STL), dynamic time warping, matrix profiles and change-point detection. A forecaster is an estimator: `fit` on a series, then `forecast(h)` gives the mean and an interval.',
    '`backtest` refits a forecaster at successive origins and scores each forecast on what came next, which is how a forecast is validated without looking ahead.',
    'Below, exponential smoothing with an additive trend and a seasonal period of twelve is fitted to ten years of a monthly series and forecasts the next two.',
  ],
  reading: [
    'The forecast repeats the seasonal shape and continues the trend; the band is the 95 percent interval, which widens with the horizon. The held-out values (dashed) mostly stay inside it.',
  ],
  api: ['timeseries'],
  examples: ['timeseries/forecast', 'timeseries/changepoints'],
  next: [
    'Fit `autoArima` to the same series and compare the intervals.',
    "Set `seasonal` to `'mul'` on a series whose swing grows with its level.",
    'Run `backtest` with twelve origins and draw the error by horizon.',
  ],
}

// region
export function figure(mode: ColourMode) {
  // Twelve years of a monthly series with a trend and a yearly pattern.
  const knobs = { n: 144, period: 12 }
  const { data } = generate(seasonalSeries, { knobs, key: key(0) })
  const values = toFlat(data.values)
  // Fit on the first ten years; hold out the last two.
  const history = slice(data.values, [0, 0], [120, 1])
  const model = etsForecaster({ trend: 'add', seasonal: 'add', period: 12 })
  const forecast = model.fit({ x: history }).forecast(24)
  const past = arange(120)
  const future = arange(120, 144)
  const interval = forecast.interval ?? { lower: forecast.mean, upper: forecast.mean }
  const area = { x: future, lower: interval.lower, upper: interval.upper, name: '95% interval' }
  const curves = [
    { x: past, y: values.slice(0, 120), name: 'history' },
    { x: future, y: values.slice(120), name: 'held out', dash: 'dashed' as const },
    { x: future, y: forecast.mean, name: 'forecast' },
  ]
  return cartesian([band([area], { mode, colourOffset: 2 }), lines(curves, { mode })], {
    mode,
    x: { label: 'month' },
    y: { label: 'value' },
  })
}
// endregion
