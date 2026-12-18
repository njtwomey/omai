/**
 * A backtest of forecasters on one series: at each fold of a time-ordered splitter every forecaster is fitted to the past
 * alone and asked for the steps that follow, and its errors there are averaged over the folds. No fit sees a value it is
 * scored on: a fold whose training rows do not all come before its test rows is refused.
 */

import { OmaiError } from '../base/index.ts'
import type { TimeSeriesData } from '../data/index.ts'
import type { FitOptions, LearnData } from '../learn/index.ts'
import { type Splitter, splitIndices, timeSeriesSplit } from '../learn/model-selection/index.ts'
import { meanAbsoluteError, meanAbsoluteScaledError, rootMeanSquaredError } from '../metrics/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import { arange, asTensor, item, mean, sub, type Tensor, take } from '../tensor/index.ts'
import { asSeries } from './_series.ts'
import type { ForecastVerbs } from './forecasters.ts'

/** Anything a backtest can compare: it is fitted to a series and then forecasts. */
export interface Forecaster {
  fit(data: LearnData, options?: FitOptions): ForecastVerbs
}

/** The errors of one forecaster, lower being better. */
export interface BacktestScore {
  /** The name the forecaster was given. */
  readonly name: string
  /** Mean absolute error. */
  readonly mae: number
  /** Root mean squared error. */
  readonly rmse: number
  /**
   * Mean absolute scaled error: the absolute error over that of the seasonal naive forecast one step ahead within the
   * training rows.
   */
  readonly mase: number
}

/** One forecaster on one fold. */
export interface BacktestFold extends BacktestScore {
  readonly fold: number
  /** How many values it was fitted to; its training rows are the ones before `trainEnd`. */
  readonly trainSize: number
  /** The first row after the training rows. */
  readonly trainEnd: number
  /** The rows it was scored on. */
  readonly test: number[]
  /** What it forecast for them. */
  readonly forecast: Tensor<'float64'>
}

/** What {@link backtest} found. */
export interface Backtest {
  /** One line per forecaster: each error averaged over the folds, in the order the forecasters were given. */
  readonly scores: readonly BacktestScore[]
  /** Every fold of every forecaster. */
  readonly folds: readonly BacktestFold[]
}

/** Options of {@link backtest}. */
export interface BacktestOptions {
  /** The season of the naive forecast that scales MASE (default the series' period, else 1). */
  readonly seasonality?: number
  /** Randomness for forecasters that draw; each fold has its own key. */
  readonly key?: Key
}

const average = (values: number[]): number => item(mean(asTensor(values, 'float64')))

/**
 * Compare forecasters on a series by rolling the origin forwards (sktime's `evaluate` with an expanding window): for
 * each fold of the splitter, each forecaster is fitted to the training rows only, asked to forecast as far as the last
 * test row, and scored on the test rows. A gap between training and test (`timeSeriesSplit(n, { gap })`) is forecast
 * across and not scored.
 *
 * @param forecasters - The forecasters by name.
 * @param series - The values in time order, or a single-channel time series.
 * @param splitter - How the folds are cut (default `timeSeriesSplit(5)`).
 * @param options - The season for MASE and a key.
 * @returns The scores and every fold.
 * @throws OmaiError with code `value` for a fold that would train on a value at or after one it is scored on, or whose
 *   training rows are not consecutive.
 * @index function Backtest forecasters on a series without leaking the future.
 * @example
 * ```ts
 * import { timeSeriesSplit } from 'omai-engine/learn/model-selection'
 * import { backtest, seasonalNaive } from 'omai-engine/timeseries'
 * const x = [1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15]
 * const { scores } = backtest({ last: seasonalNaive(), season: seasonalNaive({ period: 2 }) }, x, timeSeriesSplit(2))
 * scores.map((s) => [s.name, s.mae]) // => [['last', 4.5], ['season', 1.5]]
 * ```
 */
export function backtest(
  forecasters: Readonly<Record<string, Forecaster>>,
  series: readonly number[] | Tensor | TimeSeriesData,
  splitter: Splitter = timeSeriesSplit(5),
  options: BacktestOptions = {},
): Backtest {
  const timed = 'kind' in series && series.kind === 'timeseries' ? (series as TimeSeriesData) : undefined
  const y = asTensor(
    Array.from(asSeries(timed === undefined ? (series as Tensor) : timed.values, 'backtest')),
    'float64',
  )
  const n = y.shape[0] ?? 0
  const seasonality = options.seasonality ?? timed?.period ?? 1
  const names = Object.keys(forecasters)
  if (names.length === 0) throw new OmaiError('value', 'backtest: no forecaster to compare')
  const folds = splitIndices(splitter, { n }, options.key).flatMap((split, fold) => {
    const train = Array.from(split.train)
    const test = Array.from(split.test)
    const start = train[0] ?? 0
    const end = start + train.length
    if (train.length === 0 || train.some((row, i) => row !== start + i))
      throw new OmaiError(
        'value',
        'backtest: the training rows of a fold must be consecutive, as a time split cuts them',
      )
    if (test.length === 0 || test.some((row) => row < end))
      throw new OmaiError('value', 'backtest: a fold trains on rows at or after the ones it is scored on')
    const past = take(y, arange(start, end)) as Tensor<'float64'>
    const rows = asTensor(test, 'int32')
    const actual = take(y, rows) as Tensor<'float64'>
    const ahead = asTensor(sub(rows, end), 'int32')
    return names.map((name): BacktestFold => {
      const fitted = (forecasters[name] as Forecaster).fit(
        { x: past },
        options.key === undefined ? {} : { key: foldIn(options.key, fold) },
      )
      const forecast = take(fitted.forecast(Math.max(...test) - end + 1).mean, ahead) as Tensor<'float64'>
      return {
        name,
        fold,
        trainSize: train.length,
        trainEnd: end,
        test,
        forecast,
        mae: meanAbsoluteError(actual, forecast).estimate.value,
        rmse: rootMeanSquaredError(actual, forecast).estimate.value,
        mase: meanAbsoluteScaledError(actual, forecast, { yTrain: past, seasonality }).estimate.value,
      }
    })
  })
  const scores = names.map((name): BacktestScore => {
    const own = folds.filter((f) => f.name === name)
    return {
      name,
      mae: average(own.map((f) => f.mae)),
      rmse: average(own.map((f) => f.rmse)),
      mase: average(own.map((f) => f.mase)),
    }
  })
  return { scores, folds }
}
