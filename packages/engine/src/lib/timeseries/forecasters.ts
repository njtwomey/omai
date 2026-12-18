/**
 * Forecasters as estimators: `fit` takes a series (`data.x`, one value per step) and the fitted value forecasts the
 * steps after it. The seasonal naive forecast, which repeats the last season, is the baseline a model has to beat;
 * `etsForecaster` and `arimaForecaster` put the maximum-likelihood fits of `smoothing.ts` and `arima.ts` behind the
 * same verb, their `session` stepping through the fit. `backtest.ts` compares forecasters on one series.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type Fitted,
  type FittedFacts,
  type LearnData,
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableDirectEstimator,
  type ObservableEstimator,
  observable,
  observableEstimator,
  type Verbs,
} from '../learn/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import type { BfgsState } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { choice, dict, int } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  div,
  floor,
  item,
  mean,
  mod,
  mul,
  sqrt,
  square,
  sub,
  type Tensor,
  take,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  type Contract,
  derived,
  onceChannel,
  type RealSteps,
  type Run,
  stepChannels,
  valueTypes,
} from '../trace/index.ts'
import { resolveSpec } from './_arima-model.ts'
import { NO_LIKELIHOOD } from './_ml.ts'
import { asSeries } from './_series.ts'
import { type ArimaFit, type ArimaSpec, arimaFitAlgorithm, arimaForecast, type Trend } from './arima.ts'
import { etsPredictionIntervals, etsPredictionVariance } from './ets-intervals.ts'
import { type EtsFit, type EtsParameters, type EtsSpec, etsFitAlgorithm, etsForecast } from './smoothing.ts'

/** A central prediction interval, one end per step ahead. */
export interface ForecastInterval {
  /** The probability the interval should hold the value. */
  readonly level: number
  readonly lower: Tensor<'float64'>
  readonly upper: Tensor<'float64'>
}

/** Forecasts of the steps after a series. */
export interface Forecast {
  /** The point forecasts `[horizon]`. */
  readonly mean: Tensor<'float64'>
  /** The prediction interval, when the model gives one. */
  readonly interval?: ForecastInterval
}

/** Options of a forecast. */
export interface ForecastOptions {
  /** The level of the prediction interval (default 0.95). */
  readonly level?: number
  /** For an ETS model whose interval has no closed form (multiplicative parts): simulate it from this key. */
  readonly key?: Key
}

/** What a fitted forecaster does. */
export interface ForecastVerbs extends Verbs, FittedFacts {
  /** The `horizon` steps after the fitted series. */
  forecast(horizon: number, options?: ForecastOptions): Forecast
}

/** The parameters of an interface as JSON holds them. */
type Plain<T> = { readonly [K in keyof T]: T[K] }

function steps(horizon: number, who: string): number {
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `${who}: the horizon must be a positive whole number, got ${horizon}`)
  return horizon
}

function seriesOf(data: LearnData, who: string): number[] {
  const y = Array.from(asSeries(data.x, who))
  if (!y.every((v) => Number.isFinite(v))) throw new OmaiError('value', `${who}: the series must be finite`)
  return y
}

const column = (values: readonly number[]): Tensor<'float64'> => asTensor(values, 'float64') as Tensor<'float64'>

/** The hyperparameters of {@link seasonalNaive}. */
export interface SeasonalNaiveHyper {
  /** The length of a season (default 1: the last value is repeated). */
  readonly period: number
}

/** A forecaster answers nothing about new rows: what it says is of the steps after the series it was fitted to. */
const noRows: Chain<NoAnswers, NoChannels> = () => ({ answers: {}, channels: {} })

/** The fitted parameters of {@link seasonalNaive}. */
export type SeasonalNaiveParams = {
  readonly period: number
  /** The last season of the series, oldest first. */
  readonly season: number[]
  /** The root mean square of `y[t] - y[t - period]` over the series. */
  readonly sigma: number
}

/** What the fit of {@link seasonalNaive} can report. */
export interface SeasonalNaiveFitChannels {
  /** `y[t] - y[t - period]` over the series: what the interval is as wide as. */
  readonly 'solver/residuals': Tensor<'float64'>
}

/**
 * The fit channels of {@link seasonalNaive}.
 *
 * @example
 * ```ts
 * import { SEASONAL_NAIVE_FIT } from 'omai-engine/timeseries'
 * Object.keys(SEASONAL_NAIVE_FIT) // => ['solver/residuals']
 * ```
 */
export const SEASONAL_NAIVE_FIT: ChannelTable<SeasonalNaiveFitChannels> = {
  'solver/residuals': onceChannel('each value less the one a season before it', valueTypes.float64(['rows'])),
}

/** The type of {@link seasonalNaive}. */
export type SeasonalNaive = ObservableDirectEstimator<
  SeasonalNaiveHyper,
  Fitted<SeasonalNaiveParams> & ForecastVerbs & { readonly run: Run },
  NoAnswers,
  SeasonalNaiveFitChannels,
  NoChannels
>

function seasonAhead(p: SeasonalNaiveParams, horizon: number, options: ForecastOptions): Forecast {
  const ahead = arange(0, steps(horizon, 'seasonalNaive'))
  const mean = take(column(p.season), asTensor(mod(ahead, p.period), 'int32')) as Tensor<'float64'>
  // The variance grows by sigma^2 for each whole season ahead.
  const spread = mul(sqrt(add(floor(div(ahead, p.period)), 1)), p.sigma)
  const level = options.level ?? 0.95
  const half = mul(spread, item(ndtri((1 + level) / 2)))
  return {
    mean,
    interval: { level, lower: sub(mean, half) as Tensor<'float64'>, upper: add(mean, half) as Tensor<'float64'> },
  }
}

/**
 * The seasonal naive forecast: each step ahead takes the value one season before it in the last season seen
 * (`period: 1`, the naive forecast, repeats the last value). The interval is normal with variance
 * `sigma^2 (floor((h - 1) / period) + 1)` (Hyndman and Athanasopoulos, Forecasting: principles and practice, 5.5).
 *
 * @param hyper - The period.
 * @returns The estimator: `fit({ x: series })` gives `forecast(horizon)`.
 * @index estimator Seasonal naive forecast, the baseline for a series.
 * @example
 * ```ts
 * import { seasonalNaive } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * const fitted = seasonalNaive({ period: 2 }).fit({ x: [1, 10, 2, 11, 3, 12] })
 * toFlat(fitted.forecast(4).mean) // => [3, 12, 3, 12]
 * ```
 */
export function seasonalNaive(hyper: Partial<SeasonalNaiveHyper> = {}): SeasonalNaive {
  const defaults: SeasonalNaiveHyper = { period: 1 }
  return observableEstimator<
    SeasonalNaiveHyper,
    SeasonalNaiveParams,
    ForecastVerbs,
    NoAnswers,
    SeasonalNaiveFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/seasonal-naive',
      kind: 'other',
      defaults,
      hyperSpace: (h) => dict({ period: int(1, 366, { default: h.period, label: 'season length' }) }),
      channels: { fit: SEASONAL_NAIVE_FIT, predict: NO_CHANNELS },
      fit: (data, { period }, _options, report) => {
        const y = seriesOf(data, 'seasonalNaive')
        if (!(Number.isInteger(period) && period >= 1 && y.length > period))
          throw new OmaiError(
            'value',
            'seasonalNaive: the period must be a positive whole number shorter than the series',
          )
        const series = column(Array.from(y))
        const residuals = sub(take(series, arange(period, y.length)), take(series, arange(0, y.length - period)))
        report.at(0)('solver/residuals', () => residuals as Tensor<'float64'>)
        return {
          period,
          season: Array.from(y.slice(y.length - period)),
          sigma: Math.sqrt(item(mean(square(residuals)))),
        }
      },
      chain: () => noRows,
      verbs: (p) => ({ forecast: (horizon, options = {}) => seasonAhead(p, horizon, options) }),
    },
    { ...defaults, ...hyper },
  )
}

/** What the fit of a likelihood forecaster can report. */
export interface ForecasterFitChannels {
  /** The log-likelihood of the series at the parameters of the step. */
  readonly 'solver/logLikelihood': RealSteps
}

/**
 * The fit channels of {@link etsForecaster} and {@link arimaForecaster}.
 *
 * @example
 * ```ts
 * import { FORECASTER_FIT } from 'omai-engine/timeseries'
 * Object.keys(FORECASTER_FIT) // => ['solver/logLikelihood']
 * ```
 */
export const FORECASTER_FIT: ChannelTable<ForecasterFitChannels> = {
  'solver/logLikelihood': stepChannels.real('the log-likelihood of the series at the iterate', 'higher'),
}

/** The log-likelihood at the iterate of a likelihood fit over `nobs` observations, followed while it is fitted. */
const likelihoodOf = (nobs: number): Contract<BfgsState> => ({
  'solver/logLikelihood': derived<BfgsState>({
    description: 'the log-likelihood of the series at the iterate',
    compute: (s) => (s.value < NO_LIKELIHOOD ? -s.value * nobs : Number.NaN),
  }),
})

/** The hyperparameters of {@link etsForecaster}: the parts of an ETS model (see `EtsSpec`). */
export interface EtsForecasterHyper {
  /** How the errors enter (default `add`). */
  readonly error: EtsSpec['error']
  /** The trend (default `add`). */
  readonly trend: EtsSpec['trend']
  /** Damp the trend (default false). */
  readonly damped: boolean
  /** The seasonal part (default `none`). */
  readonly seasonal: EtsSpec['seasonal']
  /** The length of a season, read with a seasonal part (default 12). */
  readonly period: number
  /** The most BFGS iterations (default 300). */
  readonly maxIterations: number
}

/** The fitted parameters of {@link etsForecaster}: the fitted model of `etsFit`. */
export type EtsForecasterParams = Plain<Omit<EtsFit, 'spec' | 'params' | 'iterations'>> & {
  readonly spec: Plain<EtsSpec>
  readonly params: Plain<EtsParameters>
}

/** The type of {@link etsForecaster}. */
export type EtsForecaster = ObservableEstimator<
  EtsForecasterHyper,
  BfgsState,
  EtsForecasterParams,
  ForecastVerbs,
  string,
  NoAnswers,
  ForecasterFitChannels,
  NoChannels
>

const etsSpecOf = (h: EtsForecasterHyper): EtsSpec => ({
  error: h.error,
  trend: h.trend,
  seasonal: h.seasonal,
  ...(h.damped ? { damped: true } : {}),
  ...(h.seasonal === 'none' ? {} : { period: h.period }),
})

function etsAhead(p: EtsForecasterParams, horizon: number, options: ForecastOptions): Forecast {
  const h = steps(horizon, 'etsForecaster')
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

/**
 * Exponential smoothing (ETS) as a forecaster: the structure is the hyperparameters, the smoothing parameters and initial
 * states are fitted by maximum likelihood as `etsFit` does it (statsmodels' `ETSModel`). `session` steps through the
 * BFGS iterations; a fit records nothing unless asked (`withObservables`, channels of `FORECASTER_FIT`). The interval
 * is the closed form for additive models; for multiplicative parts it needs a `key` and is simulated.
 *
 * @param hyper - The parts of the model.
 * @returns The estimator: `fit({ x: series })` gives `forecast(horizon)`.
 * @index estimator Exponential smoothing (ETS) as a forecaster.
 * @example
 * ```ts
 * import { etsForecaster } from 'omai-engine/timeseries'
 * const fitted = etsForecaster().fit({ x: [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10] })
 * fitted.forecast(3).mean.shape // => [3]
 * fitted.params.converged // => true
 * ```
 */
export function etsForecaster(hyper: Partial<EtsForecasterHyper> = {}): EtsForecaster {
  const defaults: EtsForecasterHyper = {
    error: 'add',
    trend: 'add',
    damped: false,
    seasonal: 'none',
    period: 12,
    maxIterations: 300,
  }
  const problem = (data: LearnData, h: EtsForecasterHyper) =>
    etsFitAlgorithm(seriesOf(data, 'etsForecaster'), etsSpecOf(h))
  return observable<
    EtsForecasterHyper,
    BfgsState,
    EtsForecasterParams,
    ForecastVerbs,
    string,
    NoAnswers,
    ForecasterFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/ets-forecaster',
      kind: 'other',
      channels: { fit: FORECASTER_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          error: choice(['add', 'mul'], { default: h.error, label: 'error' }),
          trend: choice(['none', 'add', 'mul'], { default: h.trend, label: 'trend' }),
          seasonal: choice(['none', 'add', 'mul'], { default: h.seasonal, label: 'season' }),
          period: int(2, 366, { default: h.period, label: 'season length' }),
        }),
      algorithm: (data, h) => problem(data, h).algorithm,
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const { iterations: _, ...fit } = problem(data, h).fit(s, 0, s.stop?.status === 'converged')
        return fit
      },
      verbs: (p) => ({ forecast: (horizon, options = {}) => etsAhead(p, horizon, options) }),
      contract: (data) => likelihoodOf(seriesOf(data, 'etsForecaster').length),
      records: () => [],
    },
    { ...defaults, ...hyper },
  )
}

/** The hyperparameters of {@link arimaForecaster}: the orders of an ARIMA(p, d, q)(P, D, Q)_s model. */
export interface ArimaForecasterHyper {
  /** (p, d, q) (default `[1, 1, 1]`). */
  readonly order: readonly [number, number, number]
  /** (P, D, Q), read with a period above 1 (default `[0, 0, 0]`). */
  readonly seasonalOrder: readonly [number, number, number]
  /** The length of a season (default 1, no seasonal part). */
  readonly period: number
  /** The trend (default: a constant when nothing is differenced, none otherwise). */
  readonly trend?: Trend
  /** Exact likelihood (default) or the conditional sum of squares. */
  readonly method: 'mle' | 'css'
  /** The most BFGS iterations (default 200). */
  readonly maxIterations: number
}

/** The fitted parameters of {@link arimaForecaster}: the fitted model of `arimaFit` and the series it forecasts from. */
export type ArimaForecasterParams = {
  readonly fit: Plain<Omit<ArimaFit, 'iterations'>>
  readonly series: number[]
}

/** The type of {@link arimaForecaster}. */
export type ArimaForecaster = ObservableEstimator<
  ArimaForecasterHyper,
  BfgsState,
  ArimaForecasterParams,
  ForecastVerbs,
  string,
  NoAnswers,
  ForecasterFitChannels,
  NoChannels
>

function arimaSpecOf(h: ArimaForecasterHyper): ArimaSpec {
  if (h.period <= 1 && h.seasonalOrder.some((k) => k !== 0))
    throw new OmaiError('value', 'arimaForecaster: a seasonal order needs a period above 1')
  return {
    order: h.order,
    ...(h.period > 1 ? { seasonal: { order: h.seasonalOrder, period: h.period } } : {}),
    ...(h.trend === undefined ? {} : { trend: h.trend }),
  }
}

function arimaAhead(p: ArimaForecasterParams, horizon: number, options: ForecastOptions): Forecast {
  const level = options.level ?? 0.95
  // The forecasts read no count of iterations.
  const fit: ArimaFit = { ...p.fit, iterations: 0 }
  const f = arimaForecast(fit, p.series, steps(horizon, 'arimaForecaster'), { levels: [level] })
  const mean = column(f.mean)
  const [first] = f.intervals
  if (first === undefined) return { mean }
  return { mean, interval: { level, lower: column(first.lower), upper: column(first.upper) } }
}

/**
 * ARIMA and seasonal ARIMA as a forecaster: the orders are the hyperparameters and the coefficients are fitted by maximum
 * likelihood as `arimaFit` does it (statsmodels' `ARIMA`). `session` steps through the BFGS iterations; a fit records
 * nothing unless asked (`withObservables`, channels of `FORECASTER_FIT`).
 *
 * @param hyper - The orders.
 * @returns The estimator: `fit({ x: series })` gives `forecast(horizon)`.
 * @index estimator ARIMA and seasonal ARIMA as a forecaster.
 * @example
 * ```ts
 * import { arimaForecaster } from 'omai-engine/timeseries'
 * const x = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9, 11]
 * const fitted = arimaForecaster({ order: [1, 1, 0] }).fit({ x })
 * fitted.forecast(3).mean.shape // => [3]
 * fitted.params.fit.ar.length // => 1
 * ```
 */
export function arimaForecaster(hyper: Partial<ArimaForecasterHyper> = {}): ArimaForecaster {
  const defaults: ArimaForecasterHyper = {
    order: [1, 1, 1],
    seasonalOrder: [0, 0, 0],
    period: 1,
    method: 'mle',
    maxIterations: 200,
  }
  const problem = (data: LearnData, h: ArimaForecasterHyper) =>
    arimaFitAlgorithm(seriesOf(data, 'arimaForecaster'), arimaSpecOf(h), { method: h.method })
  return observable<
    ArimaForecasterHyper,
    BfgsState,
    ArimaForecasterParams,
    ForecastVerbs,
    string,
    NoAnswers,
    ForecasterFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/arima-forecaster',
      kind: 'other',
      channels: { fit: FORECASTER_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      algorithm: (data, h) => problem(data, h).algorithm,
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const { iterations: _, ...fit } = problem(data, h).fit(s, 0, s.stop?.status === 'converged')
        return { fit, series: Array.from(seriesOf(data, 'arimaForecaster')) }
      },
      verbs: (p) => ({ forecast: (horizon, options = {}) => arimaAhead(p, horizon, options) }),
      contract: (data, h) => {
        const rs = resolveSpec(arimaSpecOf(h))
        return likelihoodOf(seriesOf(data, 'arimaForecaster').length - rs.d - rs.D * rs.s)
      },
      records: () => [],
    },
    { ...defaults, ...hyper },
  )
}
