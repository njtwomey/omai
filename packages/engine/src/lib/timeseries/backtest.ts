/**
 * A backtest of forecasters on one series: at each fold of a time-ordered splitter every forecaster is fitted to the past
 * alone and asked for the steps that follow, and its errors there are averaged over the folds. No fit sees a value it is
 * scored on: a fold whose training rows do not all come before its test rows is refused. It runs as an algorithm, one
 * forecaster on one fold per step, so a backtest can be stepped and watched.
 */

import { OmaiError } from '../base/index.ts'
import type { TimeSeriesData } from '../data/index.ts'
import type { FitOptions, LearnData } from '../learn/index.ts'
import { type Splitter, splitIndices, timeSeriesSplit } from '../learn/model-selection/index.ts'
import { meanAbsoluteError, meanAbsoluteScaledError, rootMeanSquaredError } from '../metrics/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import { arange, asTensor, item, mean, sub, type Tensor, take, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  message,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  tensor,
  traceTarget,
  valueTypes,
  withContract,
} from '../trace/index.ts'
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

/** Options of {@link backtest}: the season of MASE, a key, and where to record. */
export interface BacktestOptions extends TraceTarget {
  /** The season of the naive forecast that scales MASE (default the series' period, else 1). */
  readonly seasonality?: number
  /** Randomness for forecasters that draw; each fold has its own key. */
  readonly key?: Key
}

/** One fit of {@link backtestAlgorithm} as plain data: a {@link BacktestFold} with the forecast as numbers. */
export type BacktestRecord = Omit<BacktestFold, 'forecast' | 'test'> & {
  readonly test: readonly number[]
  readonly forecast: readonly number[]
}

/** The state of {@link backtestAlgorithm}: the fits made so far. It serialises. */
export interface BacktestState {
  /** The forecasters in the order they were given. */
  readonly names: readonly string[]
  /** One record per step taken. */
  readonly records: readonly BacktestRecord[]
}

/** The paths {@link backtestAlgorithm} logs. */
export type BacktestPath =
  | 'backtest/fold'
  | 'backtest/forecaster'
  | 'backtest/trainSize'
  | 'backtest/mae'
  | 'backtest/rmse'
  | 'backtest/mase'
  | 'backtest/actual'
  | 'backtest/forecast'
  | 'backtest/meanAbsoluteError/*'

/** What a stepped backtest logs, by path. */
export const backtestContract: Contract<unknown, BacktestPath> = defineContract({
  'backtest/fold': scalar({ description: 'the fold just fitted and scored (from 0)', quantity: 'progress' }),
  'backtest/forecaster': message({ description: 'the name of the forecaster just fitted' }),
  'backtest/trainSize': scalar({ description: 'how many values it was fitted to' }),
  'backtest/mae': scalar({ description: 'its mean absolute error on the fold', direction: 'lower' }),
  'backtest/rmse': scalar({ description: 'its root mean squared error on the fold', direction: 'lower' }),
  'backtest/mase': scalar({ description: 'its mean absolute scaled error on the fold', direction: 'lower' }),
  'backtest/actual': tensor({ role: 'output', shape: ['test'], description: 'the values the fold was scored on' }),
  'backtest/forecast': tensor({ role: 'output', shape: ['test'], description: 'what it forecast for them' }),
  'backtest/meanAbsoluteError/*': scalar({
    description: 'the mean absolute error of the forecaster just fitted over its folds so far, by name',
    direction: 'lower',
  }),
})

/** What {@link backtestAlgorithm} writes. */
export interface BacktestChannels {
  readonly 'backtest/fold': CountSteps
  readonly 'backtest/forecaster': Stepped<readonly string[]>
  readonly 'backtest/trainSize': CountSteps
  readonly 'backtest/mae': RealSteps
  readonly 'backtest/rmse': RealSteps
  readonly 'backtest/mase': RealSteps
  readonly 'backtest/actual': TensorSteps<'float64'>
  readonly 'backtest/forecast': TensorSteps<'float64'>
  readonly 'backtest/meanAbsoluteError/*': Stepped<readonly Readonly<Record<string, number>>[]>
}

/**
 * The channels of {@link backtestAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { backtestChannels } from 'omai-engine/timeseries'
 * Object.keys(backtestChannels).slice(0, 3) // => ['backtest/fold', 'backtest/forecaster', 'backtest/trainSize']
 * ```
 */
export const backtestChannels: ChannelTable<BacktestChannels> = {
  'backtest/fold': stepChannels.integer(backtestContract['backtest/fold'].description),
  'backtest/forecaster': stepChannel(backtestContract['backtest/forecaster'].description, valueTypes.text()),
  'backtest/trainSize': stepChannels.integer(backtestContract['backtest/trainSize'].description),
  'backtest/mae': stepChannels.real(backtestContract['backtest/mae'].description, 'lower'),
  'backtest/rmse': stepChannels.real(backtestContract['backtest/rmse'].description, 'lower'),
  'backtest/mase': stepChannels.real(backtestContract['backtest/mase'].description, 'lower'),
  'backtest/actual': stepChannels.float64(backtestContract['backtest/actual'].description, 'test'),
  'backtest/forecast': stepChannels.float64(backtestContract['backtest/forecast'].description, 'test'),
  'backtest/meanAbsoluteError/*': stepChannel(
    backtestContract['backtest/meanAbsoluteError/*'].description,
    valueTypes.map(valueTypes.real()),
    'lower',
  ),
}

const average = (values: number[]): number => item(mean(asTensor(values, 'float64')))

/** The splits of a backtest, each refused unless it trains on consecutive values that all come before the test rows. */
function foldsOf(
  splitter: Splitter,
  n: number,
  key: Key | undefined,
): { start: number; end: number; test: number[] }[] {
  return splitIndices(splitter, { n }, key).map((split) => {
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
    return { start, end, test }
  })
}

/**
 * A backtest as a stepped algorithm: each step fits one forecaster to the training rows of one fold, forecasts the test
 * rows and scores them (fold by fold, the forecasters in turn). The fit of the step is a child run, so whatever the
 * forecaster was told to record nests under the backtest's tape. It records the fold, the forecaster, the forecast, the
 * values it was scored on, the errors and the running mean absolute error of each forecaster. The state serialises;
 * read it with {@link backtestResult}.
 *
 * @param forecasters - The forecasters by name.
 * @param series - The values in time order, or a single-channel time series.
 * @param splitter - How the folds are cut (default `timeSeriesSplit(5)`).
 * @param options - The season for MASE and a key.
 * @returns The algorithm; it is done when every forecaster has been scored on every fold.
 * @throws OmaiError with code `value` for no forecaster, or a fold that would train on a value at or after one it is
 *   scored on, or whose training rows are not consecutive.
 * @index algorithm Backtest of forecasters, one fit per step.
 * @example
 * ```ts
 * import { timeSeriesSplit } from 'omai-engine/learn/model-selection'
 * import { backtestAlgorithm, seasonalNaive } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15]
 * const run = runAlgorithm(backtestAlgorithm({ last: seasonalNaive() }, x, timeSeriesSplit(2)), { maxSteps: 10 })
 * [run.status, run.steps, run.state.records.map((r) => r.mae)] // => ['completed', 2, [4.5, 4.5]]
 * ```
 */
export function backtestAlgorithm(
  forecasters: Readonly<Record<string, Forecaster>>,
  series: readonly number[] | Tensor | TimeSeriesData,
  splitter: Splitter = timeSeriesSplit(5),
  options: Pick<BacktestOptions, 'seasonality' | 'key'> = {},
): Algorithm<BacktestState, BacktestPath> {
  const timed = 'kind' in series && series.kind === 'timeseries' ? (series as TimeSeriesData) : undefined
  const y = asTensor(
    Array.from(asSeries(timed === undefined ? (series as Tensor) : timed.values, 'backtest')),
    'float64',
  )
  const n = y.shape[0] ?? 0
  const seasonality = options.seasonality ?? timed?.period ?? 1
  const names = Object.keys(forecasters)
  if (names.length === 0) throw new OmaiError('value', 'backtest: no forecaster to compare')
  const folds = foldsOf(splitter, n, options.key)
  const total = folds.length * names.length
  const { 'backtest/meanAbsoluteError/*': running, ...fixed } = backtestContract
  const written = {
    ...fixed,
    ...Object.fromEntries(names.map((name) => [`backtest/meanAbsoluteError/${name}`, running])),
  } as Contract<unknown>

  const fitOne = (state: BacktestState, parent: FitOptions['parent']): BacktestRecord => {
    const at = state.records.length
    const fold = Math.floor(at / names.length)
    const name = names[at % names.length] as string
    const { start, end, test } = folds[fold] as (typeof folds)[number]
    const past = take(y, arange(start, end)) as Tensor<'float64'>
    const rows = asTensor(test, 'int32')
    const actual = take(y, rows) as Tensor<'float64'>
    const ahead = asTensor(sub(rows, end), 'int32')
    const fitted = (forecasters[name] as Forecaster).fit(
      { x: past },
      {
        explain: false,
        ...(parent === undefined ? {} : { parent }),
        ...(options.key === undefined ? {} : { key: foldIn(options.key, fold) }),
      },
    )
    const forecast = take(fitted.forecast(Math.max(...test) - end + 1).mean, ahead) as Tensor<'float64'>
    return {
      name,
      fold,
      trainSize: end - start,
      trainEnd: end,
      test,
      forecast: toFlat(forecast),
      mae: meanAbsoluteError(actual, forecast).estimate.value,
      rmse: rootMeanSquaredError(actual, forecast).estimate.value,
      mase: meanAbsoluteScaledError(actual, forecast, { yTrain: past, seasonality }).estimate.value,
    }
  }

  return {
    name: 'timeseries/backtest',
    config: { forecasters: names, splitter: splitter.name, folds: folds.length, seasonality },
    schema: withContract(channels({}), written),
    init: () => ({ names, records: [] }),
    step: (s, ctx) => {
      const record = fitOne(s, ctx.run)
      const records = [...s.records, record]
      const logged = ctx.log as (path: string, value: unknown) => void
      logged('backtest/fold', record.fold)
      logged('backtest/forecaster', record.name)
      logged('backtest/trainSize', record.trainSize)
      logged('backtest/mae', record.mae)
      logged('backtest/rmse', record.rmse)
      logged('backtest/mase', record.mase)
      if (ctx.wants('backtest/actual'))
        logged('backtest/actual', take(y, asTensor([...record.test], 'int32')) as Tensor<'float64'>)
      logged('backtest/forecast', asTensor([...record.forecast], 'float64'))
      const own = records.filter((r) => r.name === record.name)
      logged(`backtest/meanAbsoluteError/${record.name}`, average(own.map((r) => r.mae)))
      return { names: s.names, records }
    },
    done: (s) => (s.records.length >= total ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'completed' ? `each of ${names.length} forecasters scored on ${folds.length} folds` : undefined,
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as BacktestState,
  }
}

/**
 * The scores and folds of a backtest from a state of {@link backtestAlgorithm}, finished or not: a forecaster with no
 * fit yet has scores of NaN.
 *
 * @param state - A state of the algorithm.
 * @returns What {@link backtest} returns.
 * @example
 * ```ts
 * import { backtestResult } from 'omai-engine/timeseries'
 * const record = { name: 'a', fold: 0, trainSize: 4, trainEnd: 4, test: [4], forecast: [2], mae: 1, rmse: 1, mase: 0.5 }
 * backtestResult({ names: ['a'], records: [record] }).scores // => [{ name: 'a', mae: 1, rmse: 1, mase: 0.5 }]
 * ```
 */
export function backtestResult(state: BacktestState): Backtest {
  const folds = state.records.map(
    (r): BacktestFold => ({
      ...r,
      test: [...r.test],
      forecast: asTensor([...r.forecast], 'float64') as Tensor<'float64'>,
    }),
  )
  const scores = state.names.map((name): BacktestScore => {
    const own = folds.filter((f) => f.name === name)
    const over = (pick: (f: BacktestFold) => number): number => (own.length === 0 ? Number.NaN : average(own.map(pick)))
    return { name, mae: over((f) => f.mae), rmse: over((f) => f.rmse), mase: over((f) => f.mase) }
  })
  return { scores, folds }
}

/**
 * Compare forecasters on a series by rolling the origin forwards (sktime's `evaluate` with an expanding window): for
 * each fold of the splitter, each forecaster is fitted to the training rows only, asked to forecast as far as the last
 * test row, and scored on the test rows. A gap between training and test (`timeSeriesSplit(n, { gap })`) is forecast
 * across and not scored. It is {@link backtestAlgorithm} run to the end.
 *
 * @param forecasters - The forecasters by name.
 * @param series - The values in time order, or a single-channel time series.
 * @param splitter - How the folds are cut (default `timeSeriesSplit(5)`).
 * @param options - The season for MASE, a key, and a tracer to record the run.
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
  const algorithm = backtestAlgorithm(forecasters, series, splitter, options)
  const run = runAlgorithm(algorithm, {
    maxSteps: Number.MAX_SAFE_INTEGER,
    ...traceTarget(options),
    ...(options.key === undefined ? {} : { key: options.key }),
  })
  return backtestResult(run.state)
}
