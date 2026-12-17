// What the forecasters share: the checks of the horizon and the series, the answers about new rows (none), and the
// normal prediction interval.
import { OmaiError } from '../base/index.ts'
import type { Chain, LearnData, NoAnswers, NoChannels } from '../learn/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { add, asTensor, item, mul, sub, type Tensor, type TensorLike } from '../tensor/index.ts'
import { asSeries } from './_series.ts'
import type { ForecastInterval } from './forecasters.ts'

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
