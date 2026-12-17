/**
 * Structural time series (Harvey): the series is a level, a slope and a season that each move by their own noise, plus
 * an irregular left over, written as a linear Gaussian state-space model and fitted by maximum likelihood on its
 * variances, as statsmodels' `UnobservedComponents`. The components come from the Kalman filter and the
 * Rauch-Tung-Striebel smoother of `dynamics/filtering`, and `structuralForecaster` puts the fit behind `fit` and
 * `forecast`, its `session` stepping through the maximisation with the components at every iterate.
 */

import { OmaiError } from '../base/index.ts'
import { filtering } from '../dynamics/index.ts'
import {
  type LearnData,
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from '../learn/index.ts'
import { blockDiag } from '../numerics/linalg/index.ts'
import { type SolverStepChannels, smoothSolverConfig, smoothSolvers, solverStepChannels } from '../optim/index.ts'
import { choice, dict, int, type SpaceValue } from '../space/index.ts'
import {
  asTensor,
  concat,
  diag,
  eye,
  matmul,
  mul,
  ones,
  reshape,
  sliceAxis,
  sqrt,
  sum,
  type Tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  derived,
  onlyWhen,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { column, horizonOf, noRows, normalInterval } from './_forecaster.ts'
import { type LikelihoodState, likelihoodSlot, NO_LIKELIHOOD } from './_ml.ts'
import { asSeries } from './_series.ts'
import {
  FORECASTER_FIT,
  type Forecast,
  type ForecasterFitChannels,
  type ForecastOptions,
  type ForecastVerbs,
} from './forecasters.ts'
import { type ScalarFilterResult, scalarKalmanFilter } from './state-space.ts'

type LinearGaussianModel = filtering.LinearGaussianModel

/** How the level moves: a random walk, a random walk with a moving slope, or a slope alone (the smooth trend). */
export type StructuralTrend = 'level' | 'local-linear' | 'smooth'

/** How the season is written: none, `period - 1` dummy states, or pairs of sines and cosines. */
export type StructuralSeasonal = 'none' | 'dummy' | 'trigonometric'

/** Which components a structural model has. */
export interface StructuralSpec {
  /** `level` (local level), `local-linear` (level and slope) or `smooth` (only the slope moves). */
  readonly trend: StructuralTrend
  readonly seasonal: StructuralSeasonal
  /** The length of a season, read with a seasonal part. */
  readonly period?: number
  /** The number of harmonics of a trigonometric season (default `floor(period / 2)`, all of them). */
  readonly harmonics?: number
}

/** The variances of a structural model; a part the model does not have, or holds fixed, has 0. */
export interface StructuralVariances {
  /** Of the noise of one observation. */
  readonly irregular: number
  /** Of the steps of the level. */
  readonly level: number
  /** Of the steps of the slope. */
  readonly slope: number
  /** Of the noise of the season. */
  readonly seasonal: number
}

/** The estimated components at each step, given the whole series. */
export interface StructuralComponents {
  readonly level: Tensor<'float64'>
  /** The slope per step (zeros without one). */
  readonly slope: Tensor<'float64'>
  /** The season (zeros without one). */
  readonly seasonal: Tensor<'float64'>
  /** The series less the level and the season (NaN where the series is missing). */
  readonly irregular: Tensor<'float64'>
  /** The posterior variance of the level and of the season. */
  readonly levelVariance: Tensor<'float64'>
  readonly seasonalVariance: Tensor<'float64'>
}

/** The names of the variances, in the order of the noise indices below. */
const PARTS = ['irregular', 'level', 'slope', 'seasonal'] as const

/** The states of a model: which is the level, which the slope, which the observed season, and each one's noise. */
interface Layout {
  readonly n: number
  readonly F: Tensor
  /** The observation vector. */
  readonly H: Tensor
  /** The same as numbers. */
  readonly h: number[]
  readonly hasSlope: boolean
  /** The states the season is read from. */
  readonly season: readonly number[]
  /** For each state the variance of its noise, an index into {@link PARTS}, or -1 for none. */
  readonly noise: readonly number[]
}

function layoutOf(spec: StructuralSpec): Layout {
  const hasSlope = spec.trend !== 'level'
  const trend = hasSlope
    ? asTensor(
        [
          [1, 1],
          [0, 1],
        ],
        'float64',
      )
    : ones([1, 1])
  const trendStates = hasSlope ? 2 : 1
  const blocks: Value[] = [trend]
  const season: number[] = []
  const observed: number[] = hasSlope ? [1, 0] : [1]
  const noise: number[] = hasSlope ? [1, 2] : [1]
  if (spec.seasonal !== 'none') {
    const s = spec.period ?? 0
    if (!(Number.isInteger(s) && s >= 2))
      throw new OmaiError('value', 'structural: a seasonal component needs a period of at least 2')
    if (spec.seasonal === 'dummy') {
      const top = mul(ones([1, s - 1]), -1) as Tensor
      blocks.push(s === 2 ? top : (concat([top, eye(s - 2, s - 1)], 0) as Tensor))
      season.push(trendStates)
      for (let i = 0; i < s - 1; i++) {
        observed.push(i === 0 ? 1 : 0)
        noise.push(i === 0 ? 3 : -1)
      }
    } else {
      const most = Math.floor(s / 2)
      const harmonics = spec.harmonics === undefined || spec.harmonics === 0 ? most : spec.harmonics
      if (!(Number.isInteger(harmonics) && harmonics >= 1 && harmonics <= most))
        throw new OmaiError('value', `structural: a season of ${s} has 1 to ${most} harmonics`)
      for (let j = 1; j <= harmonics; j++) {
        const angle = (2 * Math.PI * j) / s
        blocks.push(
          asTensor(
            [
              [Math.cos(angle), Math.sin(angle)],
              [-Math.sin(angle), Math.cos(angle)],
            ],
            'float64',
          ),
        )
        season.push(trendStates + 2 * (j - 1))
        observed.push(1, 0)
        noise.push(3, 3)
      }
    }
  }
  const h = observed
  const n = h.length
  return { n, F: blockDiag(...blocks) as Tensor, H: asTensor([h], 'float64') as Tensor, h, hasSlope, season, noise }
}

/** The fast filter of a structural model over a series. */
function filterOf(layout: Layout, v: StructuralVariances, y: ArrayLike<number>): ScalarFilterResult {
  const x0 = new Float64Array(layout.n)
  const p0 = toFlat(mul(eye(layout.n), DIFFUSE) as Tensor)
  const q = toFlat(diag(noiseDiagonal(layout, v)) as Tensor)
  return scalarKalmanFilter(toFlat(layout.F as Tensor), layout.h, q, v.irregular, x0, p0, y, layout.n)
}

/** The variances the fit is free to choose, as indices into {@link PARTS}. */
function freeParts(spec: StructuralSpec): number[] {
  return [
    0,
    ...(spec.trend === 'smooth' ? [] : [1]),
    ...(spec.trend === 'level' ? [] : [2]),
    ...(spec.seasonal === 'none' ? [] : [3]),
  ]
}

const variancesOf = (values: readonly number[]): StructuralVariances => ({
  irregular: values[0] ?? 0,
  level: values[1] ?? 0,
  slope: values[2] ?? 0,
  seasonal: values[3] ?? 0,
})

const noiseDiagonal = (layout: Layout, v: StructuralVariances): number[] =>
  layout.noise.map((k) => (k < 0 ? 0 : v[PARTS[k] as (typeof PARTS)[number]]))

/** The variance of the start: large, so that the first values decide the states (statsmodels' approximate diffuse). */
const DIFFUSE = 1e6

/**
 * A structural model as a {@link LinearGaussianModel}, ready for the Kalman filter of `dynamics` (stepped by
 * `filtering.kalmanFilterAlgorithm`, one observation at a time) and its smoother. The states are the level, the slope
 * when there is one and the season, from an approximately diffuse start.
 *
 * @param spec - The components.
 * @param variances - Their variances.
 * @returns The model.
 * @example
 * ```ts
 * import { structuralModel } from 'omai-engine/timeseries'
 * import { toArray } from 'omai-engine/tensor'
 * const m = structuralModel({ trend: 'local-linear', seasonal: 'none' }, { irregular: 1, level: 0.1, slope: 0.01, seasonal: 0 })
 * toArray(m.F) // => [[1, 1], [0, 1]]
 * ```
 */
export function structuralModel(spec: StructuralSpec, variances: StructuralVariances): LinearGaussianModel {
  const layout = layoutOf(spec)
  return {
    F: layout.F,
    H: layout.H,
    Q: diag(noiseDiagonal(layout, variances)),
    R: [[variances.irregular]],
    x0: zeros([layout.n]),
    P0: mul(eye(layout.n), DIFFUSE),
  }
}

/**
 * The components of a series under given variances: the posterior of the level, the slope and the season at each step
 * given every observation (the Kalman filter and the smoother of `dynamics`), and what is left over.
 *
 * @param spec - The components.
 * @param variances - Their variances.
 * @param y - The series; NaN marks a missing value.
 * @returns The components.
 * @index function Level, slope and season of a series under a structural model.
 * @example
 * ```ts
 * import { structuralComponents } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * const flat = { irregular: 1, level: 0, slope: 0, seasonal: 0 }
 * const c = structuralComponents({ trend: 'level', seasonal: 'none' }, flat, [1, 2, 3])
 * toFlat(c.level).map((v) => Math.round(v * 100) / 100) // => [2, 2, 2]
 * ```
 */
export function structuralComponents(
  spec: StructuralSpec,
  variances: StructuralVariances,
  y: ArrayLike<number>,
): StructuralComponents {
  const layout = layoutOf(spec)
  const series = column(Array.from(y))
  const steps = series.shape[0] ?? 0
  const model = structuralModel(spec, variances)
  const smoothed = filtering.rtsSmoother(model, filtering.kalmanFilter(model, reshape(series, [-1, 1])))
  const state = (i: number): Tensor<'float64'> =>
    reshape(sliceAxis(smoothed.means, 1, i, i + 1), [steps]) as Tensor<'float64'>
  const loadings = asTensor(
    layout.h.map((v, i) => (layout.season.includes(i) ? v : 0)),
    'float64',
  )
  const hasSeason = layout.season.length > 0
  const seasonal = (
    hasSeason ? reshape(matmul(smoothed.means, reshape(loadings, [-1, 1])), [steps]) : zeros([steps])
  ) as Tensor<'float64'>
  const level = state(0)
  const levelVariance = reshape(sliceAxis(sliceAxis(smoothed.covariances, 1, 0, 1), 2, 0, 1), [
    steps,
  ]) as Tensor<'float64'>
  const spread = reshape(loadings, [-1, 1])
  const seasonalVariance = (
    hasSeason ? sum(mul(matmul(smoothed.covariances, spread), spread), [1, 2]) : zeros([steps])
  ) as Tensor<'float64'>
  return {
    level,
    slope: layout.hasSlope ? state(1) : (zeros([steps]) as Tensor<'float64'>),
    seasonal,
    irregular: column(toFlat(series).map((v, t) => v - (toFlat(level)[t] ?? 0) - (toFlat(seasonal)[t] ?? 0))),
    levelVariance,
    seasonalVariance,
  }
}

/**
 * The log-likelihood of a series under given variances, leaving out the first values, those that fix the start (one a
 * state), as statsmodels reports it.
 *
 * @param spec - The components.
 * @param variances - Their variances.
 * @param y - The series; NaN marks a missing value.
 * @returns The log-likelihood.
 * @index function Log-likelihood of a series under a structural model.
 * @example
 * ```ts
 * import { structuralLogLikelihood } from 'omai-engine/timeseries'
 * const v = { irregular: 1, level: 1, slope: 0, seasonal: 0 }
 * structuralLogLikelihood({ trend: 'level', seasonal: 'none' }, v, [1, 2, 3]) < 0 // => true
 * ```
 */
export function structuralLogLikelihood(
  spec: StructuralSpec,
  variances: StructuralVariances,
  y: ArrayLike<number>,
): number {
  return filterOf(layoutOf(spec), variances, y).logLikelihood
}

/** The forecasts of a structural model under given variances. */
export interface StructuralAhead {
  /** The forecasts, the level plus the season. */
  readonly mean: Tensor<'float64'>
  /** Their variances, the noise of an observation included. */
  readonly variance: Tensor<'float64'>
  readonly level: Tensor<'float64'>
  readonly slope: Tensor<'float64'>
  readonly seasonal: Tensor<'float64'>
}

/**
 * Forecasts of a series under given variances: the state after the last value carried forward, with the variance of each
 * forecast and its level, slope and season apart.
 *
 * @param spec - The components.
 * @param variances - Their variances.
 * @param y - The series; NaN marks a missing value.
 * @param horizon - How many steps ahead.
 * @returns The forecasts.
 * @example
 * ```ts
 * import { structuralForecast } from 'omai-engine/timeseries'
 * const v = { irregular: 1, level: 1, slope: 0, seasonal: 0 }
 * const f = structuralForecast({ trend: 'level', seasonal: 'none' }, v, [4, 4, 4], 2)
 * f.mean.shape // => [2]
 * ```
 */
export function structuralForecast(
  spec: StructuralSpec,
  variances: StructuralVariances,
  y: ArrayLike<number>,
  horizon: number,
): StructuralAhead {
  const h = horizonOf(horizon, 'structuralForecast')
  const layout = layoutOf(spec)
  const end = filterOf(layout, variances, y)
  const q = diag(noiseDiagonal(layout, variances))
  const h_ = reshape(layout.H, [-1, 1])
  let state: Value = asTensor(end.state, 'float64')
  let cov: Value = reshape(asTensor(end.covariance, 'float64'), [layout.n, layout.n])
  const states: number[][] = []
  const variance: number[] = []
  for (let k = 0; k < h; k++) {
    states.push(toFlat(state as Tensor))
    variance.push((toFlat(matmul(layout.H, matmul(cov, h_)) as Tensor)[0] ?? 0) + variances.irregular)
    const next = filtering.kalmanPredict(state, cov, layout.F, q)
    state = next.x
    cov = next.P
  }
  const season = (s: number[]): number => layout.season.reduce((a, i) => a + (layout.h[i] ?? 0) * (s[i] ?? 0), 0)
  return {
    mean: column(states.map((s) => (s[0] ?? 0) + season(s))),
    variance: column(variance),
    level: column(states.map((s) => s[0] ?? 0)),
    slope: column(states.map((s) => (layout.hasSlope ? (s[1] ?? 0) : 0))),
    seasonal: column(states.map(season)),
  }
}

/** The hyperparameters of {@link structuralForecaster}. */
export interface StructuralForecasterHyper {
  /** How the level moves (default `local-linear`). */
  readonly trend: StructuralTrend
  /** How the season is written (default `none`). */
  readonly seasonal: StructuralSeasonal
  /** The length of a season (default 12). */
  readonly period: number
  /** The harmonics of a trigonometric season (default 0: all of them). */
  readonly harmonics: number
  /** How the likelihood is maximised: a value of `smoothSolvers.space` (default BFGS). */
  readonly solver: SpaceValue
  /** The most solver iterations (default 200). */
  readonly maxIterations: number
}

/** The fitted parameters of {@link structuralForecaster}. */
export type StructuralForecasterParams = {
  readonly spec: {
    readonly trend: StructuralTrend
    readonly seasonal: StructuralSeasonal
    readonly period: number
    readonly harmonics: number
  }
  readonly variances: {
    readonly irregular: number
    readonly level: number
    readonly slope: number
    readonly seasonal: number
  }
  /** The series fitted, null where it is missing. */
  readonly series: (number | null)[]
  /** The log-likelihood past the steps that fix the start, as statsmodels reports it. */
  readonly logLikelihood: number
  /** `2 k - 2 logLikelihood` with k the number of variances fitted. */
  readonly aic: number
  readonly converged: boolean
}

/** A forecast of a structural model: the level, the slope and the season of each step ahead beside their sum. */
export interface StructuralForecast extends Forecast {
  readonly components: {
    readonly level: Tensor<'float64'>
    readonly slope: Tensor<'float64'>
    readonly seasonal: Tensor<'float64'>
  }
}

/** What a fitted {@link structuralForecaster} does. */
export interface StructuralVerbs extends ForecastVerbs {
  forecast(horizon: number, options?: ForecastOptions): StructuralForecast
  /** The components of the series fitted, given every observation. */
  components(): StructuralComponents
}

/** What the fit of {@link structuralForecaster} can report. */
export interface StructuralFitChannels extends ForecasterFitChannels, SolverStepChannels {
  /** The negative log-likelihood per observation that the solver minimises. */
  readonly 'solver/objective': Stepped<Tensor<'float64'>>
  /** The variances at the iterate. */
  readonly 'structural/variances': Stepped<readonly StructuralVariances[]>
  /** The level, slope, season and irregular given every observation, at the iterate. */
  readonly 'structural/level': TensorSteps<'float64'>
  readonly 'structural/slope': TensorSteps<'float64'>
  readonly 'structural/seasonal': TensorSteps<'float64'>
  readonly 'structural/irregular': TensorSteps<'float64'>
  /** The forecast of each value from the ones before it, at the iterate. */
  readonly 'structural/predicted': TensorSteps<'float64'>
  /** The errors of those forecasts and the variances the model gives them. */
  readonly 'structural/innovations': TensorSteps<'float64'>
  readonly 'structural/innovationVariances': TensorSteps<'float64'>
}

/**
 * The fit channels of {@link structuralForecaster}.
 *
 * @example
 * ```ts
 * import { STRUCTURAL_FIT } from 'omai-engine/timeseries'
 * Object.keys(STRUCTURAL_FIT).includes('structural/level') // => true
 * ```
 */
export const STRUCTURAL_FIT: ChannelTable<StructuralFitChannels> = {
  ...FORECASTER_FIT,
  ...solverStepChannels,
  'solver/objective': stepChannel(
    'the negative log-likelihood per observation at the iterate',
    valueTypes.real(),
    'lower',
  ),
  'structural/variances': stepChannel(
    'the variances at the iterate',
    valueTypes.record({
      irregular: valueTypes.real('of one observation'),
      level: valueTypes.real('of the steps of the level'),
      slope: valueTypes.real('of the steps of the slope'),
      seasonal: valueTypes.real('of the noise of the season'),
    }),
  ),
  'structural/level': stepChannels.float64('the level at each step, given the whole series', 'rows'),
  'structural/slope': onlyWhen('a trend with a slope', stepChannels.float64('the slope at each step', 'rows')),
  'structural/seasonal': onlyWhen('a seasonal part', stepChannels.float64('the season at each step', 'rows')),
  'structural/irregular': stepChannels.float64('the series less the level and the season', 'rows'),
  'structural/predicted': stepChannels.float64('each value forecast from the ones before it', 'rows'),
  'structural/innovations': stepChannels.float64('the error of each of those forecasts', 'rows'),
  'structural/innovationVariances': stepChannels.float64('the variance the model gives each error', 'rows'),
}

/** The type of {@link structuralForecaster}. */
export type StructuralForecaster = ObservableEstimator<
  StructuralForecasterHyper,
  LikelihoodState,
  StructuralForecasterParams,
  StructuralVerbs,
  string,
  NoAnswers,
  StructuralFitChannels,
  NoChannels
>

/** The series of a structural fit: missing values are allowed, the infinite are not. */
function structuralSeries(data: LearnData): Float64Array {
  const y = asSeries(data.x, 'structuralForecaster')
  if (y.some((v) => !Number.isFinite(v) && !Number.isNaN(v)))
    throw new OmaiError('value', 'structuralForecaster: the series must hold numbers or NaN for missing')
  return y
}

/** The scale of the variances: that of the steps of the series. */
function scaleOf(y: Float64Array): number {
  const steps: number[] = []
  for (let t = 1; t < y.length; t++) {
    const d = (y[t] ?? Number.NaN) - (y[t - 1] ?? Number.NaN)
    if (Number.isFinite(d)) steps.push(d)
  }
  const mean = steps.reduce((a, b) => a + b, 0) / Math.max(steps.length, 1)
  const variance = steps.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(steps.length, 1)
  return variance > 0 ? variance : 1
}

/** The largest gradient entry at which a fit counts as converged. */
const CONVERGED = 1e-4

/** The start of the search, as shares of the variance of the steps. */
const START = [0.5, 0.1, 0.01, 0.05] as const

/** The problem of a fit: the filter at unconstrained parameters, the logs of the variances over the scale. */
function problemOf(y: Float64Array, spec: StructuralSpec) {
  const layout = layoutOf(spec)
  const free = freeParts(spec)
  const scale = scaleOf(y)
  const observedCount = y.reduce((a, v) => a + (Number.isFinite(v) ? 1 : 0), 0)
  if (observedCount < layout.n + free.length + 1)
    throw new OmaiError('value', 'structuralForecaster: the series is too short for the model')
  const variancesAt = (u: ArrayLike<number>): StructuralVariances => {
    const v = [0, 0, 0, 0]
    free.forEach((part, i) => {
      v[part] = scale * Math.exp(Math.min(30, Math.max(-30, u[i] ?? 0)))
    })
    return variancesOf(v)
  }
  // The matrices that do not move with the variances are read once: the objective is called hundreds of times.
  const F = toFlat(layout.F as Tensor)
  const p0 = toFlat(mul(eye(layout.n), DIFFUSE) as Tensor)
  const x0 = new Float64Array(layout.n)
  const filterAt = (v: StructuralVariances) =>
    scalarKalmanFilter(F, layout.h, toFlat(diag(noiseDiagonal(layout, v)) as Tensor), v.irregular, x0, p0, y, layout.n)
  const nobs = Math.max(1, observedCount - layout.n)
  return {
    layout,
    nparams: free.length,
    nobs,
    variancesAt,
    filterAt,
    objective: (u: Float64Array): number => {
      const value = -filterAt(variancesAt(u)).logLikelihood / nobs
      return Number.isFinite(value) ? value : NO_LIKELIHOOD
    },
    x0: free.map((part) => Math.log(START[part] ?? 0.1)),
  }
}

const specOf = (h: StructuralForecasterHyper): StructuralSpec => ({
  trend: h.trend,
  seasonal: h.seasonal,
  ...(h.seasonal === 'none' ? {} : { period: h.period, harmonics: h.harmonics }),
})

const seriesOfParams = (p: StructuralForecasterParams): Float64Array =>
  Float64Array.from(p.series, (v) => v ?? Number.NaN)

function structuralVerb(p: StructuralForecasterParams, horizon: number, options: ForecastOptions): StructuralForecast {
  const f = structuralForecast(p.spec, p.variances, seriesOfParams(p), horizon)
  return {
    mean: f.mean,
    interval: normalInterval(f.mean, sqrt(f.variance) as Tensor, options.level ?? 0.95),
    components: { level: f.level, slope: f.slope, seasonal: f.seasonal },
  }
}

/**
 * A structural time series as a forecaster: a level (and slope) and a season that move by their own noise, fitted by
 * maximum likelihood on the variances (statsmodels' `UnobservedComponents`). The fitted value forecasts with intervals
 * and each component apart, and `components()` gives the components of the series itself. Missing values (NaN) are
 * filtered over. `session` steps through the solver's iterations; the channels of `STRUCTURAL_FIT` record the
 * variances, the components and the one-step errors at every iterate.
 *
 * @param hyper - The components and the solver.
 * @returns The estimator: `fit({ x: series })` gives `forecast(horizon)` and `components()`.
 * @index estimator Structural time series: level, slope and season on the Kalman filter.
 * @example
 * ```ts
 * import { structuralForecaster } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [1, 5, 2, 6, 3, 7, 4, 8, 5, 9, 6, 10, 7, 11]
 * const fitted = structuralForecaster({ seasonal: 'dummy', period: 2 }).fit({ x })
 * toFlat(fitted.forecast(2).mean).map(Math.round) // => [8, 12]
 * ```
 */
export function structuralForecaster(hyper: Partial<StructuralForecasterHyper> = {}): StructuralForecaster {
  const defaults: StructuralForecasterHyper = {
    trend: 'local-linear',
    seasonal: 'none',
    period: 12,
    harmonics: 0,
    solver: smoothSolverConfig({ kind: 'bfgs' }),
    maxIterations: 200,
  }
  // A solver given in part (`{ kind: 'lbfgs' }`) takes the defaults of its other knobs.
  const complete = (h: StructuralForecasterHyper): StructuralForecasterHyper => ({
    ...h,
    solver: smoothSolverConfig(h.solver),
  })
  const prepare = (data: LearnData, h: StructuralForecasterHyper) => problemOf(structuralSeries(data), specOf(h))
  return observable<
    StructuralForecasterHyper,
    LikelihoodState,
    StructuralForecasterParams,
    StructuralVerbs,
    string,
    NoAnswers,
    StructuralFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/structural-forecaster',
      kind: 'other',
      channels: { fit: STRUCTURAL_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          trend: choice(['level', 'local-linear', 'smooth'], { default: h.trend, label: 'trend' }),
          seasonal: choice(['none', 'dummy', 'trigonometric'], { default: h.seasonal, label: 'season' }),
          period: int(2, 366, { default: h.period, label: 'season length' }),
          harmonics: int(0, 183, { default: h.harmonics, label: 'harmonics (0: all)' }),
          solver: smoothSolvers.space,
        }),
      algorithm: (data, h) => {
        const prepared = prepare(data, h)
        return likelihoodSlot('structural-fit', { spec: specOf(h) }, prepared.objective, prepared.x0, prepared.nobs, {
          solver: h.solver,
        })
      },
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const prepared = prepare(data, h)
        const variances = prepared.variancesAt(s.u)
        const { logLikelihood } = prepared.filterAt(variances)
        return {
          spec: { trend: h.trend, seasonal: h.seasonal, period: h.period, harmonics: h.harmonics },
          variances: { ...variances },
          series: Array.from(structuralSeries(data), (v) => (Number.isNaN(v) ? null : v)),
          logLikelihood,
          aic: 2 * prepared.nparams - 2 * logLikelihood,
          // The largest entry of the gradient of the objective at the end.
          converged: s.gradient <= CONVERGED,
        }
      },
      verbs: (p) => ({
        forecast: (horizon, options = {}) => structuralVerb(p, horizon, options),
        components: () => structuralComponents(p.spec, p.variances, seriesOfParams(p)),
      }),
      contract: (data, h) => {
        const prepared = prepare(data, h)
        const y = structuralSeries(data)
        const spec = specOf(h)
        const at = (s: LikelihoodState): StructuralVariances => prepared.variancesAt(s.u)
        // The smoother serves four paths: once per state.
        const cache = new WeakMap<LikelihoodState, StructuralComponents>()
        const components = (s: LikelihoodState): StructuralComponents => {
          let found = cache.get(s)
          if (found === undefined) {
            found = structuralComponents(spec, at(s), y)
            cache.set(s, found)
          }
          return found
        }
        const part = (description: string, pick: (c: StructuralComponents) => Tensor<'float64'>) =>
          derived<LikelihoodState>({ description, cost: 'dear', compute: (s) => pick(components(s)) })
        const errors = (description: string, pick: (s: LikelihoodState) => Float64Array) =>
          derived<LikelihoodState>({ description, compute: (s) => column(Array.from(pick(s))) })
        return {
          'solver/logLikelihood': derived<LikelihoodState>({
            description: 'the log-likelihood of the series at the iterate',
            compute: (s) => (s.objective < NO_LIKELIHOOD ? -s.objective * prepared.nobs : Number.NaN),
          }),
          'structural/variances': derived<LikelihoodState>({
            description: 'the variances at the iterate',
            compute: (s) => ({ ...at(s) }),
          }),
          'structural/level': part('the level at each step', (c) => c.level),
          'structural/slope': part('the slope at each step', (c) => c.slope),
          'structural/seasonal': part('the season at each step', (c) => c.seasonal),
          'structural/irregular': part('the series less the level and the season', (c) => c.irregular),
          'structural/predicted': errors('each value forecast from the ones before it', (s) => {
            const run = prepared.filterAt(at(s))
            return Float64Array.from(run.innovations, (v, t) => (y[t] ?? Number.NaN) - v)
          }),
          'structural/innovations': errors('the error of each forecast', (s) => prepared.filterAt(at(s)).innovations),
          'structural/innovationVariances': errors(
            'the variance the model gives each error',
            (s) => prepared.filterAt(at(s)).variances,
          ),
        }
      },
      records: () => [],
      update: (h, changes) => complete({ ...h, ...changes }),
    },
    complete({ ...defaults, ...hyper }),
  )
}
