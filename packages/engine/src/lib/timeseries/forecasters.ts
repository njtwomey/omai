/**
 * Forecasters as estimators: `fit` takes a series (`data.x`, one value per step) and the fitted value forecasts the
 * steps after it. The seasonal naive forecast, which repeats the last season, is the baseline a model has to beat;
 * `etsForecaster` and `arimaForecaster` put the maximum-likelihood fits of `smoothing.ts` and `arima.ts` behind the
 * same verb, their `session` stepping through the fit. `backtest.ts` compares forecasters on one series.
 */

import { OmaiError } from '../base/index.ts'
import {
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
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { type SolverStepChannels, smoothSolverConfig, smoothSolvers, solverStepChannels } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { choice, dict, int, type SpaceValue } from '../space/index.ts'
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
  onlyWhen,
  type RealSteps,
  type Run,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { resolveSpec } from './_arima-model.ts'
import { arimaAhead, column, etsAhead, horizonOf, noRows, normalInterval, seriesOf } from './_forecaster.ts'
import { type LikelihoodState, NO_LIKELIHOOD } from './_ml.ts'
import { type ArimaFit, type ArimaModelAt, type ArimaSpec, arimaFitAlgorithm, type Trend } from './arima.ts'
import { type EtsFit, type EtsParameters, type EtsSpec, etsFilter, etsFitAlgorithm } from './smoothing.ts'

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

/** The hyperparameters of {@link seasonalNaive}. */
export interface SeasonalNaiveHyper {
  /** The length of a season (default 1: the last value is repeated). */
  readonly period: number
}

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
  readonly 'forecast/residuals': Tensor<'float64'>
}

/**
 * The fit channels of {@link seasonalNaive}.
 *
 * @example
 * ```ts
 * import { SEASONAL_NAIVE_FIT } from 'omai-engine/timeseries'
 * Object.keys(SEASONAL_NAIVE_FIT) // => ['forecast/residuals']
 * ```
 */
export const SEASONAL_NAIVE_FIT: ChannelTable<SeasonalNaiveFitChannels> = {
  'forecast/residuals': onceChannel('each value less the one a season before it', valueTypes.float64(['rows'])),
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
  const ahead = arange(0, horizonOf(horizon, 'seasonalNaive'))
  const mean = take(column(p.season), asTensor(mod(ahead, p.period), 'int32')) as Tensor<'float64'>
  // The variance grows by sigma^2 for each whole season ahead.
  const spread = mul(sqrt(add(floor(div(ahead, p.period)), 1)), p.sigma) as Tensor
  return { mean, interval: normalInterval(mean, spread, options.level ?? 0.95) }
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
  checkOptions('timeseries/seasonal-naive', hyper, { period: 'number' })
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
        report.at(0)('forecast/residuals', () => residuals as Tensor<'float64'>)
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
const likelihoodOf = (nobs: number) => ({
  'solver/logLikelihood': derived<LikelihoodState>({
    description: 'the log-likelihood of the series at the iterate',
    compute: (s) => (s.objective < NO_LIKELIHOOD ? -s.objective * nobs : Number.NaN),
  }),
})

/** The smoothing parameters of an ETS model at a step (those of the parts it has). */
export interface EtsSmoothing {
  readonly alpha: number
  readonly beta?: number
  readonly gamma?: number
  readonly phi?: number
}

/** What the fit of {@link etsForecaster} can report. */
export interface EtsFitChannels extends ForecasterFitChannels, SolverStepChannels {
  /** The negative log-likelihood per observation that the solver minimises. */
  readonly 'solver/objective': RealSteps
  /** The smoothing parameters at the iterate. */
  readonly 'ets/smoothing': Stepped<readonly EtsSmoothing[]>
  /** The level and the trend after each observation, at the iterate. */
  readonly 'ets/level': TensorSteps<'float64'>
  readonly 'ets/trend': TensorSteps<'float64'>
  /** The one-step forecasts and their errors, at the iterate. */
  readonly 'ets/fitted': TensorSteps<'float64'>
  readonly 'ets/residuals': TensorSteps<'float64'>
}

/**
 * The fit channels of {@link etsForecaster}: the solver's, and the model's smoothing parameters and states at each
 * iterate.
 *
 * @example
 * ```ts
 * import { ETS_FIT } from 'omai-engine/timeseries'
 * Object.keys(ETS_FIT).includes('ets/level') // => true
 * ```
 */
export const ETS_FIT: ChannelTable<EtsFitChannels> = {
  ...FORECASTER_FIT,
  ...solverStepChannels,
  'solver/objective': stepChannels.real('the negative log-likelihood per observation at the iterate', 'lower'),
  'ets/smoothing': stepChannel(
    'the smoothing parameters at the iterate',
    valueTypes.record({
      alpha: valueTypes.real('of the level'),
      beta: valueTypes.optional(valueTypes.real('of the trend')),
      gamma: valueTypes.optional(valueTypes.real('of the season')),
      phi: valueTypes.optional(valueTypes.real('the damping of the trend')),
    }),
  ),
  'ets/level': stepChannels.float64('the level after each observation', 'rows'),
  'ets/trend': onlyWhen('a trend', stepChannels.float64('the trend after each observation', 'rows')),
  'ets/fitted': stepChannels.float64('the one-step forecast of each observation', 'rows'),
  'ets/residuals': stepChannels.float64('the error of each one-step forecast', 'rows'),
}

/** What the fit of {@link arimaForecaster} can report. */
export interface ArimaFitChannels extends ForecasterFitChannels, SolverStepChannels {
  /** The negative log-likelihood per observation that the solver minimises. */
  readonly 'solver/objective': RealSteps
  /** The coefficients at the iterate: regression, AR, MA, seasonal AR, seasonal MA. */
  readonly 'arima/coefficients': TensorSteps<'float64'>
  /** The variance of the innovations at the iterate. */
  readonly 'arima/sigma2': RealSteps
  /** The one-step errors of the differenced series at the iterate. */
  readonly 'arima/innovations': TensorSteps<'float64'>
}

/**
 * The fit channels of {@link arimaForecaster}: the solver's, and the model's coefficients, variance and one-step errors
 * at each iterate.
 *
 * @example
 * ```ts
 * import { ARIMA_FIT } from 'omai-engine/timeseries'
 * Object.keys(ARIMA_FIT).includes('arima/coefficients') // => true
 * ```
 */
export const ARIMA_FIT: ChannelTable<ArimaFitChannels> = {
  ...FORECASTER_FIT,
  ...solverStepChannels,
  'solver/objective': stepChannels.real('the negative log-likelihood per observation at the iterate', 'lower'),
  'arima/coefficients': stepChannels.float64('the coefficients at the iterate', 'coefficients'),
  'arima/sigma2': stepChannels.real('the variance of the innovations at the iterate'),
  'arima/innovations': stepChannels.float64('the one-step error of each value of the differenced series', 'rows'),
}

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
  /** How the likelihood is maximised: a value of `smoothSolvers.space` (default BFGS to a gradient of 1e-6). */
  readonly solver: SpaceValue
  /** The most solver iterations (default 300). */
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
  LikelihoodState,
  EtsForecasterParams,
  ForecastVerbs,
  string,
  NoAnswers,
  EtsFitChannels,
  NoChannels
>

const etsSpecOf = (h: EtsForecasterHyper): EtsSpec => ({
  error: h.error,
  trend: h.trend,
  seasonal: h.seasonal,
  ...(h.damped ? { damped: true } : {}),
  ...(h.seasonal === 'none' ? {} : { period: h.period }),
})

/**
 * Exponential smoothing (ETS) as a forecaster: the structure is the hyperparameters, the smoothing parameters and initial
 * states are fitted by maximum likelihood as `etsFit` does it (statsmodels' `ETSModel`), by the solver of the `solver`
 * slot (BFGS by default). `session` steps through the solver's iterations; a fit records nothing unless asked
 * (`withObservables`, channels of `ETS_FIT`: the smoothing parameters, the level and trend, the one-step forecasts
 * and their errors at each iterate). The interval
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
  checkOptions('timeseries/ets-forecaster', hyper, {
    error: ['add', 'mul'],
    trend: ['none', 'add', 'mul'],
    damped: 'boolean',
    seasonal: ['none', 'add', 'mul'],
    period: 'number',
    solver: 'any',
    maxIterations: 'number',
  })
  const defaults: EtsForecasterHyper = {
    error: 'add',
    trend: 'add',
    damped: false,
    seasonal: 'none',
    period: 12,
    solver: smoothSolverConfig({ kind: 'bfgs', gradTol: 1e-6 }),
    maxIterations: 300,
  }
  // A solver given in part (`{ kind: 'lbfgs' }`) takes the defaults of its other knobs.
  const complete = (h: EtsForecasterHyper): EtsForecasterHyper => ({ ...h, solver: smoothSolverConfig(h.solver) })
  const problem = (data: LearnData, h: EtsForecasterHyper) =>
    etsFitAlgorithm(seriesOf(data, 'etsForecaster'), etsSpecOf(h), { solver: h.solver })
  return observable<
    EtsForecasterHyper,
    LikelihoodState,
    EtsForecasterParams,
    ForecastVerbs,
    string,
    NoAnswers,
    EtsFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/ets-forecaster',
      kind: 'other',
      channels: { fit: ETS_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          error: choice(['add', 'mul'], { default: h.error, label: 'error' }),
          trend: choice(['none', 'add', 'mul'], { default: h.trend, label: 'trend' }),
          seasonal: choice(['none', 'add', 'mul'], { default: h.seasonal, label: 'season' }),
          period: int(2, 366, { default: h.period, label: 'season length' }),
          solver: smoothSolvers.space,
        }),
      algorithm: (data, h) => problem(data, h).algorithm,
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const { algorithm, fit } = problem(data, h)
        // The run's own verdict: converged only when the solver's own test passed.
        const converged = algorithm.done?.(s, Number.MAX_SAFE_INTEGER) === 'converged'
        const { iterations: _, ...fitted } = fit(s, 0, converged)
        return fitted
      },
      verbs: (p) => ({ forecast: (horizon, options = {}) => etsAhead(p, horizon, options) }),
      contract: (data, h): Contract<LikelihoodState> => {
        const y = seriesOf(data, 'etsForecaster')
        const spec = etsSpecOf(h)
        const { paramsAt } = problem(data, h)
        // The filter serves four paths: once per state.
        const cache = new WeakMap<LikelihoodState, ReturnType<typeof etsFilter>>()
        const filtered = (s: LikelihoodState): ReturnType<typeof etsFilter> => {
          let found = cache.get(s)
          if (found === undefined) {
            found = etsFilter(y, spec, paramsAt(s.u))
            cache.set(s, found)
          }
          return found
        }
        const states = (description: string, pick: (f: ReturnType<typeof etsFilter>) => Float64Array) =>
          derived<LikelihoodState>({
            description,
            cost: 'dear',
            compute: (s) => asTensor(pick(filtered(s)), 'float64'),
          })
        return {
          ...likelihoodOf(y.length),
          'ets/smoothing': derived<LikelihoodState>({
            description: 'the smoothing parameters at the iterate',
            compute: (s) => {
              const { alpha, beta, gamma, phi } = paramsAt(s.u)
              return {
                alpha,
                ...(beta === undefined ? {} : { beta }),
                ...(gamma === undefined ? {} : { gamma }),
                ...(phi === undefined ? {} : { phi }),
              }
            },
          }),
          'ets/level': states('the level after each observation', (f) => f.level),
          'ets/trend': states('the trend after each observation', (f) => f.trend),
          'ets/fitted': states('the one-step forecast of each observation', (f) => f.fitted),
          'ets/residuals': states('the error of each one-step forecast', (f) => f.residuals),
        } as unknown as Contract<LikelihoodState>
      },
      records: () => [],
      update: (h, changes) => complete({ ...h, ...changes }),
    },
    complete({ ...defaults, ...hyper }),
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
  /** How the likelihood is maximised: a value of `smoothSolvers.space` (default BFGS to a gradient of 1e-6). */
  readonly solver: SpaceValue
  /** The most solver iterations (default 200). */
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
  LikelihoodState,
  ArimaForecasterParams,
  ForecastVerbs,
  string,
  NoAnswers,
  ArimaFitChannels,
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

/**
 * ARIMA and seasonal ARIMA as a forecaster: the orders are the hyperparameters and the coefficients are fitted by maximum
 * likelihood as `arimaFit` does it (statsmodels' `ARIMA`), by the solver of the `solver` slot (BFGS by default).
 * `session` steps through the solver's iterations; a fit records nothing unless asked (`withObservables`, channels of
 * `ARIMA_FIT`: the coefficients, the innovation variance and the one-step errors at each iterate).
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
  checkOptions('timeseries/arima-forecaster', hyper, {
    order: 'any',
    seasonalOrder: 'any',
    period: 'number',
    trend: ['c', 'n', 't', 'ct'],
    method: ['mle', 'css'],
    solver: 'any',
    maxIterations: 'number',
  })
  const defaults: ArimaForecasterHyper = {
    order: [1, 1, 1],
    seasonalOrder: [0, 0, 0],
    period: 1,
    method: 'mle',
    solver: smoothSolverConfig({ kind: 'bfgs', gradTol: 1e-6 }),
    maxIterations: 200,
  }
  // A solver given in part (`{ kind: 'lbfgs' }`) takes the defaults of its other knobs.
  const complete = (h: ArimaForecasterHyper): ArimaForecasterHyper => ({ ...h, solver: smoothSolverConfig(h.solver) })
  const problem = (data: LearnData, h: ArimaForecasterHyper) =>
    arimaFitAlgorithm(seriesOf(data, 'arimaForecaster'), arimaSpecOf(h), { method: h.method, solver: h.solver })
  return observable<
    ArimaForecasterHyper,
    LikelihoodState,
    ArimaForecasterParams,
    ForecastVerbs,
    string,
    NoAnswers,
    ArimaFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/arima-forecaster',
      kind: 'other',
      channels: { fit: ARIMA_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: () => dict({ solver: smoothSolvers.space }),
      algorithm: (data, h) => problem(data, h).algorithm,
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const { algorithm, fit } = problem(data, h)
        // The run's own verdict: converged only when the solver's own test passed.
        const converged = algorithm.done?.(s, Number.MAX_SAFE_INTEGER) === 'converged'
        const { iterations: _, ...fitted } = fit(s, 0, converged)
        return { fit: fitted, series: Array.from(seriesOf(data, 'arimaForecaster')) }
      },
      verbs: (p) => ({ forecast: (horizon, options = {}) => arimaAhead(p, horizon, options) }),
      contract: (data, h): Contract<LikelihoodState> => {
        const rs = resolveSpec(arimaSpecOf(h))
        const { modelAt } = problem(data, h)
        const cache = new WeakMap<LikelihoodState, ArimaModelAt>()
        const model = (s: LikelihoodState): ArimaModelAt => {
          let found = cache.get(s)
          if (found === undefined) {
            found = modelAt(s.u)
            cache.set(s, found)
          }
          return found
        }
        return {
          ...likelihoodOf(seriesOf(data, 'arimaForecaster').length - rs.d - rs.D * rs.s),
          'arima/coefficients': derived<LikelihoodState>({
            description: 'the coefficients at the iterate',
            compute: (s) => asTensor(model(s).coefficients, 'float64'),
          }),
          'arima/sigma2': derived<LikelihoodState>({
            description: 'the variance of the innovations at the iterate',
            compute: (s) => model(s).sigma2,
          }),
          'arima/innovations': derived<LikelihoodState>({
            description: 'the one-step error of each value of the differenced series',
            cost: 'dear',
            compute: (s) => asTensor(model(s).innovations, 'float64'),
          }),
        } as unknown as Contract<LikelihoodState>
      },
      records: () => [],
      update: (h, changes) => complete({ ...h, ...changes }),
    },
    complete({ ...defaults, ...hyper }),
  )
}
