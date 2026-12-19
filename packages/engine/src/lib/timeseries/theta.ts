/**
 * The Theta method (Assimakopoulos and Nikolopoulos), in the form Hyndman and Billah showed it to be and as
 * statsmodels' `ThetaModel` computes it: the season is taken out when a test finds one, the forecast is that of simple
 * exponential smoothing plus a share of the slope of a straight line through the series, and the season is put back.
 * The smoothing weight is fitted by a solver of `smoothSolvers`, stepped and watched like its neighbours.
 */

import { OmaiError } from '../base/index.ts'
import {
  type LearnData,
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { type SolverStepChannels, smoothSolverConfig, smoothSolvers, solverStepChannels } from '../optim/index.ts'
import { choice, dict, int, real, type SpaceValue } from '../space/index.ts'
import { add, arange, asTensor, full, mod, mul, sqrt, type Tensor, take } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  derived,
  type RealSteps,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { column, horizonOf, noRows, normalInterval, seriesOf } from './_forecaster.ts'
import { type LikelihoodState, likelihoodSlot, NO_LIKELIHOOD } from './_ml.ts'
import { acf } from './acf.ts'
import { seasonalDecompose } from './decomposition.ts'
import {
  FORECASTER_FIT,
  type Forecast,
  type ForecasterFitChannels,
  type ForecastOptions,
  type ForecastVerbs,
} from './forecasters.ts'

/** When the season is taken out: when the test finds one, always, or never. */
export type ThetaDeseasonalise = 'test' | 'always' | 'never'

/** A series with its season taken out. */
export type ThetaSeason = {
  /** The series without the season (the series itself when there is none). */
  readonly adjusted: number[]
  /** The season of each position in a period (empty when there is none). */
  readonly seasonal: number[]
  /** Whether the season multiplies the level (a positive series) rather than adds to it. */
  readonly multiplicative: boolean
  /** The statistic of the test for a season, compared with 2.71 (with `test` and a period above 1). */
  readonly statistic?: number
}

/** The 90 % point of a chi-squared with one degree of freedom, the threshold of the test for a season. */
const SEASON_THRESHOLD = 2.705543454095404

/**
 * The first step of the Theta method: whether the series has a season of the period (the autocorrelation at that lag is
 * large against the ones before it), and the series without it, by a classical decomposition.
 *
 * @param y - The series.
 * @param period - The length of a season (1 for none).
 * @param deseasonalise - When to take the season out (default `test`).
 * @returns The adjusted series, the season and the test.
 * @index function Test for a season and take it out, as Theta does.
 * @example
 * ```ts
 * import { thetaSeason } from 'omai-engine/timeseries'
 * const y = [10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20]
 * thetaSeason(y, 2).seasonal.map((s) => Math.round(s * 100) / 100) // => [0.67, 1.33]
 * ```
 */
export function thetaSeason(
  y: ArrayLike<number>,
  period: number,
  deseasonalise: ThetaDeseasonalise = 'test',
): ThetaSeason {
  if (!(Number.isInteger(period) && period >= 1))
    throw new OmaiError('value', 'theta: the period must be a positive whole number')
  const series = Array.from(y)
  const plain = { adjusted: series, seasonal: [], multiplicative: series.every((v) => v > 0) }
  if (period === 1 || deseasonalise === 'never') return plain
  // The test reads the autocorrelations up to a season and the decomposition two seasons: on a shorter series there is
  // no season to find (R's thetaf tests only when n > 2 * period), and one cannot be taken out.
  if (series.length <= 2 * period) {
    if (deseasonalise === 'test') return plain
    throw new OmaiError('value', `theta: taking out a season of ${period} needs more than ${2 * period} values`)
  }
  let statistic: number | undefined
  if (deseasonalise === 'test') {
    const rho = acf(series, period).acf
    let below = 0
    for (let k = 0; k < period; k++) below += (rho[k] ?? 0) ** 2
    statistic = (series.length * (rho[period] ?? 0) ** 2) / below
    if (!(statistic > SEASON_THRESHOLD)) return { ...plain, statistic }
  }
  let multiplicative = plain.multiplicative
  let parts = seasonalDecompose(series, period, { model: multiplicative ? 'multiplicative' : 'additive' })
  // A season with a factor at or below zero cannot divide: fall back to adding it.
  if (multiplicative && parts.seasonal.some((s) => !(s > 0))) {
    multiplicative = false
    parts = seasonalDecompose(series, period)
  }
  return {
    adjusted: series.map((v, t) => (multiplicative ? v / (parts.seasonal[t] ?? 1) : v - (parts.seasonal[t] ?? 0))),
    seasonal: parts.seasonal.slice(0, period),
    multiplicative,
    ...(statistic === undefined ? {} : { statistic }),
  }
}

/** The slope of the least-squares line through a series against 0, 1, 2, ... */
function slopeOf(y: readonly number[]): number {
  const n = y.length
  const middle = (n - 1) / 2
  let top = 0
  let bottom = 0
  for (let t = 0; t < n; t++) {
    top += (t - middle) * (y[t] ?? 0)
    bottom += (t - middle) ** 2
  }
  return top / bottom
}

/** Simple exponential smoothing from the first value: the forecast of each value and the level after the last. */
function smoothingOf(y: readonly number[], alpha: number): { fitted: number[]; level: number; sse: number } {
  let level = y[0] ?? 0
  let sse = 0
  const fitted: number[] = []
  for (const v of y) {
    fitted.push(level)
    sse += (v - level) ** 2
    level += alpha * (v - level)
  }
  return { fitted, level, sse }
}

const logistic = (u: number): number => 1 / (1 + Math.exp(-u))

/** The hyperparameters of {@link thetaForecaster}. */
export interface ThetaForecasterHyper {
  /** The length of a season (default 1, none). */
  readonly period: number
  /** When the season is taken out (default `test`). */
  readonly deseasonalise: ThetaDeseasonalise
  /** The theta of the second line, at least 1: the slope is weighed by `(theta - 1) / theta` (default 2: a half). */
  readonly theta: number
  /** How the smoothing weight is fitted: a value of `smoothSolvers.space` (default BFGS). */
  readonly solver: SpaceValue
  /** The most solver iterations (default 100). */
  readonly maxIterations: number
}

/** The fitted parameters of {@link thetaForecaster}. */
export type ThetaForecasterParams = {
  /** The smoothing weight. */
  readonly alpha: number
  /** The slope of the line through the adjusted series. */
  readonly slope: number
  /** The smoothed level after the last value. */
  readonly level: number
  readonly theta: number
  /** The variance of the one-step errors of the smoothing. */
  readonly sigma2: number
  readonly season: {
    readonly adjusted: number[]
    readonly seasonal: number[]
    readonly multiplicative: boolean
    readonly statistic?: number
  }
  readonly nobs: number
  readonly logLikelihood: number
  readonly converged: boolean
}

/** A Theta forecast with its parts: the smoothed level, what the slope adds, and the season. */
export interface ThetaForecast extends Forecast {
  readonly components: {
    readonly level: Tensor<'float64'>
    readonly trend: Tensor<'float64'>
    /** The factors (multiplicative) or terms (additive) of the season (empty without one). */
    readonly seasonal: Tensor<'float64'>
  }
}

/** What a fitted {@link thetaForecaster} does. */
export interface ThetaVerbs extends ForecastVerbs {
  forecast(horizon: number, options?: ForecastOptions): ThetaForecast
}

/** What the fit of {@link thetaForecaster} can report. */
export interface ThetaFitChannels extends ForecasterFitChannels, SolverStepChannels {
  readonly 'solver/objective': RealSteps
  /** The smoothing weight at the iterate. */
  readonly 'theta/alpha': RealSteps
  /** The forecast of each value from the ones before it, with the season, at the iterate. */
  readonly 'theta/fitted': TensorSteps<'float64'>
}

/**
 * The fit channels of {@link thetaForecaster}.
 *
 * @example
 * ```ts
 * import { THETA_FIT } from 'omai-engine/timeseries'
 * Object.keys(THETA_FIT).includes('theta/alpha') // => true
 * ```
 */
export const THETA_FIT: ChannelTable<ThetaFitChannels> = {
  ...FORECASTER_FIT,
  ...solverStepChannels,
  'solver/objective': stepChannel('the negative log-likelihood per value at the iterate', valueTypes.real(), 'lower'),
  'theta/alpha': stepChannels.real('the smoothing weight at the iterate'),
  'theta/fitted': stepChannels.float64('each value forecast from the ones before it', 'rows'),
}

/** The type of {@link thetaForecaster}. */
export type ThetaForecaster = ObservableEstimator<
  ThetaForecasterHyper,
  LikelihoodState,
  ThetaForecasterParams,
  ThetaVerbs,
  string,
  NoAnswers,
  ThetaFitChannels,
  NoChannels
>

function thetaProblem(data: LearnData, h: ThetaForecasterHyper) {
  const y = Array.from(seriesOf(data, 'thetaForecaster'))
  if (y.length < 3) throw new OmaiError('value', 'thetaForecaster: needs at least three values')
  if (!(h.theta >= 1)) throw new OmaiError('value', 'thetaForecaster: theta must be at least 1')
  const season = thetaSeason(y, h.period, h.deseasonalise)
  const n = y.length
  return {
    y,
    n,
    season,
    slope: slopeOf(season.adjusted),
    at: (u: ArrayLike<number>) => {
      const alpha = logistic(Math.min(30, Math.max(-30, u[0] ?? 0)))
      return { alpha, ...smoothingOf(season.adjusted, alpha) }
    },
    objective: (u: ArrayLike<number>): number => {
      const { sse } = smoothingOf(season.adjusted, logistic(Math.min(30, Math.max(-30, u[0] ?? 0))))
      const value = 0.5 * (Math.log((2 * Math.PI * sse) / n) + 1)
      return Number.isFinite(value) ? value : NO_LIKELIHOOD
    },
  }
}

/** The fit of the smoothing weight: the likelihood of the adjusted series under the chosen solver. */
function thetaFitAlgorithm(data: LearnData, h: ThetaForecasterHyper): Algorithm<LikelihoodState> {
  const problem = thetaProblem(data, h)
  return likelihoodSlot('theta-fit', { period: h.period, theta: h.theta }, problem.objective, [0], problem.n, {
    solver: h.solver,
  })
}

/** The season of the steps after a series of `n` values, repeated. */
const seasonAt = (p: ThetaForecasterParams, horizon: number): Tensor<'float64'> => {
  const seasonal = column(p.season.seasonal)
  const length = seasonal.shape[0] ?? 0
  return length === 0 ? seasonal : take(seasonal, mod(add(arange(horizon), p.nobs), length))
}

function thetaAhead(p: ThetaForecasterParams, horizon: number, options: ForecastOptions): ThetaForecast {
  const h = horizonOf(horizon, 'thetaForecaster')
  // The slope acts from where the smoothing's memory of its start ends.
  const lag = -Math.expm1(p.nobs * Math.log1p(-p.alpha)) / p.alpha
  const weight = (p.theta - 1) / p.theta
  const ahead = arange(h)
  const trend = column(mul(add(ahead, lag), weight * p.slope))
  const level = full([h], p.level)
  const spread = sqrt(mul(add(1, mul(ahead, p.alpha ** 2)), p.sigma2)) as Tensor
  const seasonal = seasonAt(p, h)
  const base = add(level, trend) as Tensor<'float64'>
  const interval = normalInterval(base, spread, options.level ?? 0.95)
  if (p.season.seasonal.length === 0) return { mean: base, interval, components: { level, trend, seasonal } }
  const season = (t: Tensor): Tensor<'float64'> =>
    (p.season.multiplicative ? mul(t, seasonal) : add(t, seasonal)) as Tensor<'float64'>
  return {
    mean: season(base),
    interval: { level: interval.level, lower: season(interval.lower), upper: season(interval.upper) },
    components: { level, trend, seasonal },
  }
}

/**
 * The Theta method as a forecaster: simple exponential smoothing of the series, its season taken out, plus a share of
 * the slope of a straight line through it (statsmodels' `ThetaModel`, which Hyndman and Billah showed the method to
 * be). `forecast` gives the level, the trend and the season apart, with an interval from the errors of the smoothing.
 * `session` steps through the fit of the smoothing weight.
 *
 * @param hyper - The period, when to take the season out, theta and the solver.
 * @returns The estimator: `fit({ x: series })` gives `forecast(horizon)`.
 * @index estimator The Theta method: smoothing plus half the slope.
 * @example
 * ```ts
 * import { thetaForecaster } from 'omai-engine/timeseries'
 * const x = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10]
 * const fitted = thetaForecaster().fit({ x })
 * fitted.forecast(3).mean.shape // => [3]
 * Math.round(fitted.params.slope * 100) / 100 // => 0.53
 * ```
 */
export function thetaForecaster(hyper: Partial<ThetaForecasterHyper> = {}): ThetaForecaster {
  checkOptions('timeseries/theta-forecaster', hyper, {
    period: 'number',
    deseasonalise: ['test', 'always', 'never'],
    theta: 'number',
    solver: 'any',
    maxIterations: 'number',
  })
  const defaults: ThetaForecasterHyper = {
    period: 1,
    deseasonalise: 'test',
    theta: 2,
    solver: smoothSolverConfig({ kind: 'bfgs', gradTol: 1e-6 }),
    maxIterations: 100,
  }
  const complete = (h: ThetaForecasterHyper): ThetaForecasterHyper => ({ ...h, solver: smoothSolverConfig(h.solver) })
  return observable<
    ThetaForecasterHyper,
    LikelihoodState,
    ThetaForecasterParams,
    ThetaVerbs,
    string,
    NoAnswers,
    ThetaFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/theta-forecaster',
      kind: 'other',
      channels: { fit: THETA_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          period: int(1, 366, { default: h.period, label: 'season length' }),
          deseasonalise: choice(['test', 'always', 'never'], {
            default: h.deseasonalise,
            label: 'take the season out',
          }),
          theta: real(1, 10, { default: h.theta, label: 'theta' }),
          solver: smoothSolvers.space,
        }),
      algorithm: (data, h) => thetaFitAlgorithm(data, h),
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const problem = thetaProblem(data, h)
        const { alpha, level, sse } = problem.at(s.u)
        return {
          alpha,
          slope: problem.slope,
          level,
          theta: h.theta,
          // The first value is the start: its error is zero by construction.
          sigma2: sse / (problem.n - 1),
          season: problem.season,
          nobs: problem.n,
          logLikelihood: -problem.objective(s.u) * problem.n,
          // The run's own verdict on the state it ended at, so the parameters agree with the tape.
          converged: thetaFitAlgorithm(data, h).done?.(s, Number.MAX_SAFE_INTEGER) === 'converged',
        }
      },
      verbs: (p) => ({ forecast: (horizon, options = {}) => thetaAhead(p, horizon, options) }),
      contract: (data, h) => {
        const problem = thetaProblem(data, h)
        const { seasonal, multiplicative } = problem.season
        const index = asTensor(
          problem.y.map((_, t) => t % Math.max(1, seasonal.length)),
          'int32',
        )
        const season = seasonal.length === 0 ? undefined : (take(column(seasonal), index) as Tensor)
        return {
          'solver/logLikelihood': derived<LikelihoodState>({
            description: 'the log-likelihood of the adjusted series at the iterate',
            compute: (s) => (s.objective < NO_LIKELIHOOD ? -s.objective * problem.n : Number.NaN),
          }),
          'theta/alpha': derived<LikelihoodState>({
            description: 'the smoothing weight at the iterate',
            compute: (s) => problem.at(s.u).alpha,
          }),
          'theta/fitted': derived<LikelihoodState>({
            description: 'each value forecast from the ones before it',
            compute: (s) => {
              const fitted = column(problem.at(s.u).fitted)
              if (season === undefined) return fitted
              return (multiplicative ? mul(fitted, season) : add(fitted, season)) as Tensor
            },
          }),
        }
      },
      records: () => [],
      update: (h, changes) => complete({ ...h, ...changes }),
    },
    complete({ ...defaults, ...hyper }),
  )
}
