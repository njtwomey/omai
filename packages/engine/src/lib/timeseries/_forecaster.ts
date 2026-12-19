// What the forecasters share: the checks of the horizon and the series, the answers about new rows (none), and the
// normal prediction interval.
import { OmaiError } from '../base/index.ts'
import type { Chain, LearnData, NoAnswers, NoChannels } from '../estimator/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { add, asTensor, item, mul, sub, type Tensor, type TensorLike } from '../tensor/index.ts'
import { asSeries } from './_series.ts'
import { type ArimaFit, arimaForecast } from './arima.ts'
import { etsPredictionIntervals, etsPredictionVariance } from './ets-intervals.ts'
import type {
  ArimaForecasterParams,
  EtsForecasterParams,
  Forecast,
  ForecastInterval,
  ForecastOptions,
} from './forecasters.ts'
import { type EtsFit, etsForecast } from './smoothing.ts'

/** The horizon, refused unless a positive whole number. */
export function horizonOf(horizon: number, who: string): number {
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `${who}: the horizon must be a positive whole number, got ${horizon}`)
  return horizon
}

/** The series of the data of a fit, refused unless every value is finite. */
export function seriesOf(data: LearnData, who: string): Float64Array {
  const y = asSeries(data.x, who)
  if (!y.every((v) => Number.isFinite(v))) throw new OmaiError('value', `${who}: the series must be finite`)
  return y
}

/** Numbers as a float64 column. */
export const column = (values: TensorLike): Tensor<'float64'> => asTensor(values, 'float64') as Tensor<'float64'>

/** A forecaster answers nothing about new rows: what it says is of the steps after the series it was fitted to. */
export const noRows: Chain<NoAnswers, NoChannels> = () => ({ answers: {}, channels: {} })

/** The central normal interval of the forecasts `mean` with standard deviations `spread`. */
export function normalInterval(mean: Tensor, spread: Tensor, level: number): ForecastInterval {
  const half = mul(spread, item(ndtri((1 + level) / 2)))
  return { level, lower: sub(mean, half) as Tensor<'float64'>, upper: add(mean, half) as Tensor<'float64'> }
}

/** The forecasts of a fitted ETS model, with the interval in closed form or, given a key, simulated. */
export function etsAhead(p: EtsForecasterParams, horizon: number, options: ForecastOptions): Forecast {
  const h = horizonOf(horizon, 'etsForecaster')
  // The forecasts read no count of iterations.
  const fit: EtsFit = { ...p, iterations: 0 }
  const mean = column(etsForecast(fit, h).mean)
  if (etsPredictionVariance(fit, h) === undefined && options.key === undefined) return { mean }
  const level = options.level ?? 0.95
  const given = options.key === undefined ? {} : { key: options.key }
  const [first] = etsPredictionIntervals(fit, h, { levels: [level], ...given }).intervals
  if (first === undefined) return { mean }
  return { mean, interval: { level, lower: column(first.lower), upper: column(first.upper) } }
}

/** The forecasts of a fitted ARIMA model with the interval. */
export function arimaAhead(p: ArimaForecasterParams, horizon: number, options: ForecastOptions): Forecast {
  const level = options.level ?? 0.95
  // The forecasts read no count of iterations.
  const fit: ArimaFit = { ...p.fit, iterations: 0 }
  const f = arimaForecast(fit, p.series, horizonOf(horizon, 'arimaForecaster'), { levels: [level] })
  const mean = column(f.mean)
  const [first] = f.intervals
  if (first === undefined) return { mean }
  return { mean, interval: { level, lower: column(first.lower), upper: column(first.upper) } }
}
