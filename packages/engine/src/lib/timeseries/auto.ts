/**
 * Automatic choice of a model. `autoArima` decides how often to difference by tests (the strength of the season for
 * the seasonal difference, the KPSS test for the others) and searches the other orders by an information criterion,
 * stepwise as Hyndman and Khandakar or over the whole grid; `autoEts` tries every admissible structure of exponential
 * smoothing. Both fit one candidate a step, so the search can be watched, and both are forecasters.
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
import { smoothSolverConfig, smoothSolvers } from '../optim/index.ts'
import { bool, choice, dict, int, type SpaceValue } from '../space/index.ts'
import { kpss } from '../stats/tests/index.ts'
import type { TensorLike } from '../tensor/index.ts'
import { type Algorithm, runAlgorithm, type TraceTarget, traceTarget } from '../trace/index.ts'
import { arimaAhead, etsAhead, noRows, seriesOf } from './_forecaster.ts'
import { asSeries } from './_series.ts'
import { type ArimaFit, type ArimaSpec, arimaFit } from './arima.ts'
import { difference } from './differencing.ts'
import type { ArimaForecasterParams, EtsForecasterParams, ForecastVerbs } from './forecasters.ts'
import {
  MODEL_SEARCH_CHANNELS,
  type ModelSearchChannels,
  type ModelSearchPath,
  type ModelSearchState,
  modelSearchAlgorithm,
  type SearchedModel,
  searchCriterion,
} from './model-search.ts'
import { type EtsFit, type EtsSpec, etsFit } from './smoothing.ts'
import { stl } from './stl.ts'

/** How candidates are compared: Akaike's criterion, the same corrected for small samples, or Schwarz's. */
export type SearchCriterion = 'aic' | 'aicc' | 'bic'

/** How often a series is differenced, and what said so. */
export interface ArimaDifferences {
  /** The ordinary differences. */
  readonly d: number
  /** The seasonal differences (0 or 1). */
  readonly D: number
  /** The strength of the season, 1 - var(remainder) / var(season + remainder) (with a period). */
  readonly seasonalStrength?: number
  /** The KPSS test after each difference: `d` differences gave this statistic and p-value. */
  readonly kpss: readonly { readonly d: number; readonly statistic: number; readonly pValue: number }[]
}

/** The options of {@link arimaDifferences}. */
export interface DifferencesOptions {
  /** The length of a season (default 1, none). */
  readonly period?: number
  /** The most ordinary differences (default 2). */
  readonly maxD?: number
  /** The level of the KPSS test: a smaller p-value differences once more (default 0.05). */
  readonly alpha?: number
}

/** A season as strong as this is differenced (Wang, Smith and Hyndman, as R's `forecast::nsdiffs`). */
const STRONG_SEASON = 0.64

function variance(x: ArrayLike<number>): number {
  let mean = 0
  for (let i = 0; i < x.length; i++) mean += (x[i] ?? 0) / x.length
  let s = 0
  for (let i = 0; i < x.length; i++) s += ((x[i] ?? 0) - mean) ** 2
  return s / Math.max(1, x.length - 1)
}

/**
 * How often to difference a series before fitting an ARIMA, as R's `auto.arima` decides it: once over the season when
 * the season of an STL decomposition is strong (above 0.64), then once more for as long as the KPSS test rejects that
 * the series is stationary about a level.
 *
 * @param y - The series.
 * @param options - The period, the most differences and the level of the test.
 * @returns The differences and the tests that chose them.
 * @index function How often to difference a series: seasonal strength and KPSS.
 * @example
 * ```ts
 * import { arimaDifferences } from 'omai-engine/timeseries'
 * // A straight line is differenced once.
 * arimaDifferences([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).d // => 1
 * ```
 */
export function arimaDifferences(y: TensorLike, options: DifferencesOptions = {}): ArimaDifferences {
  const x = asSeries(y, 'arimaDifferences')
  const period = options.period ?? 1
  let z = Array.from(x)
  let D = 0
  let seasonalStrength: number | undefined
  if (period >= 2 && x.length > 2 * period) {
    const parts = stl(x, { period, seasonal: 11 })
    const both = parts.seasonal.map((s, t) => s + (parts.resid[t] ?? 0))
    const total = variance(both)
    seasonalStrength = total > 0 ? Math.max(0, 1 - variance(parts.resid) / total) : 0
    if (seasonalStrength > STRONG_SEASON) {
      D = 1
      z = difference(z, 1, period)
    }
  }
  const tests: { d: number; statistic: number; pValue: number }[] = []
  let d = 0
  while (z.length > 3 && z.some((v) => v !== z[0])) {
    // The number of lags of R's forecast::ndiffs.
    const test = kpss(z, { nlags: Math.floor((3 * Math.sqrt(z.length)) / 13) })
    tests.push({ d, statistic: test.statistic, pValue: test.pValue })
    if (!(test.pValue < (options.alpha ?? 0.05)) || d >= (options.maxD ?? 2)) break
    z = difference(z, 1, 1)
    d += 1
  }
  return { d, D, ...(seasonalStrength === undefined ? {} : { seasonalStrength }), kpss: tests }
}

/** The options of {@link autoArima}. */
export interface AutoArimaOptions extends DifferencesOptions {
  /** The differences, when they are not to be chosen by test. */
  readonly d?: number
  readonly D?: number
  /** The largest p and q (default 5) and P and Q (default 2). */
  readonly maxP?: number
  readonly maxQ?: number
  readonly maxSeasonalP?: number
  readonly maxSeasonalQ?: number
  /** Compared by (default `aicc`; `aicc` becomes `aic` on a series of three values or fewer, as in R). */
  readonly criterion?: SearchCriterion
  /** `stepwise` (default) looks around the best model so far; `grid` fits every combination. */
  readonly search?: 'stepwise' | 'grid'
  /** The most models fitted (default 94). */
  readonly maxModels?: number
  /** Exact likelihood (default) or the conditional sum of squares. */
  readonly method?: 'mle' | 'css'
  /** How each candidate's likelihood is maximised: a value of `smoothSolvers.space` (default BFGS to a gradient of 1e-6). */
  readonly solver?: SpaceValue
}

/** The orders of a candidate. */
interface Orders {
  readonly p: number
  readonly q: number
  readonly P: number
  readonly Q: number
  /** A mean (nothing differenced) or a drift (differenced once). */
  readonly constant: boolean
}

function arimaProblem(x: Float64Array, options: AutoArimaOptions) {
  // Under three values no model with a mean can be fitted, so the zero-mean model would win by default and forecast 0.
  if (x.length < 3)
    throw new OmaiError(
      'value',
      `autoArima: no model could be fitted to the series: a model with a mean needs at least 3 values, got ${x.length}`,
    )
  const period = options.period ?? 1
  if (!(Number.isInteger(period) && period >= 1))
    throw new OmaiError('value', 'autoArima: the period must be a positive whole number')
  const tested =
    options.d === undefined || options.D === undefined
      ? arimaDifferences(x, options)
      : ({ d: options.d, D: options.D, kpss: [] } satisfies ArimaDifferences)
  const differences: ArimaDifferences = {
    ...tested,
    d: options.d ?? tested.d,
    D: period > 1 ? (options.D ?? tested.D) : 0,
  }
  const { d, D } = differences
  const seasonal = period > 1
  const most = {
    p: options.maxP ?? 5,
    q: options.maxQ ?? 5,
    P: seasonal ? (options.maxSeasonalP ?? 2) : 0,
    Q: seasonal ? (options.maxSeasonalQ ?? 2) : 0,
  }
  // A mean without differences, a drift with one; twice differenced, neither.
  const constants = d + D <= 1 ? [true, false] : [false]
  const specOf = (o: Orders): ArimaSpec => ({
    order: [o.p, d, o.q],
    ...(seasonal ? { seasonal: { order: [o.P, D, o.Q] as const, period } } : {}),
    trend: o.constant ? (d + D === 0 ? 'c' : 't') : 'n',
  })
  const ordersOf = (spec: ArimaSpec): Orders => ({
    p: spec.order[0],
    q: spec.order[2],
    P: spec.seasonal?.order[0] ?? 0,
    Q: spec.seasonal?.order[2] ?? 0,
    constant: spec.trend !== 'n',
  })
  const allowed = (o: Orders): boolean =>
    o.p >= 0 && o.q >= 0 && o.P >= 0 && o.Q >= 0 && o.p <= most.p && o.q <= most.q && o.P <= most.P && o.Q <= most.Q
  const clip = (p: number, q: number, P: number, Q: number, constant: boolean): Orders => ({
    p: Math.min(p, most.p),
    q: Math.min(q, most.q),
    P: Math.min(P, most.P),
    Q: Math.min(Q, most.Q),
    constant,
  })
  const grid = (): Orders[] => {
    const all: Orders[] = []
    for (let p = 0; p <= most.p; p++)
      for (let q = 0; q <= most.q; q++)
        for (let P = 0; P <= most.P; P++)
          for (let Q = 0; Q <= most.Q; Q++) for (const constant of constants) all.push({ p, q, P, Q, constant })
    return all
  }
  const c = constants[0] ?? false
  // Hyndman and Khandakar's first round.
  const opening = [
    clip(2, 2, 1, 1, c),
    clip(0, 0, 0, 0, c),
    clip(1, 0, 1, 0, c),
    clip(0, 1, 0, 1, c),
    ...(c ? [clip(0, 0, 0, 0, false)] : []),
  ]
  const around = (spec: ArimaSpec): ArimaSpec[] => {
    const o = ordersOf(spec)
    const moves: [number, number, number, number][] = [
      [0, 0, -1, 0],
      [0, 0, 0, -1],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
      [0, 0, -1, -1],
      [0, 0, 1, 1],
      [-1, 0, 0, 0],
      [0, -1, 0, 0],
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [-1, -1, 0, 0],
      [1, 1, 0, 0],
    ]
    const near = moves.map(([p, q, P, Q]) => ({ p: o.p + p, q: o.q + q, P: o.P + P, Q: o.Q + Q, constant: o.constant }))
    if (constants.length > 1) near.push({ ...o, constant: !o.constant })
    return near.filter(allowed).map(specOf)
  }
  const label = (spec: ArimaSpec): string => {
    const o = ordersOf(spec)
    const season = seasonal ? `(${o.P},${D},${o.Q})[${period}]` : ''
    const constant = o.constant ? (d + D === 0 ? ' with mean' : ' with drift') : ''
    return `ARIMA(${o.p},${d},${o.q})${season}${constant}`
  }
  // A series of three values or fewer leaves AICc no observations to correct with for any model with a mean (it is
  // Infinity), so the zero-mean model would always win: AIC compares them instead, as R's forecast::auto.arima does.
  const asked = options.criterion ?? 'aicc'
  const criterion: SearchCriterion = asked === 'aicc' && x.length <= 3 ? 'aic' : asked
  const search = options.search ?? 'stepwise'
  const maxModels = options.maxModels ?? 94
  const algorithm = modelSearchAlgorithm<ArimaSpec, ArimaFit>({
    name: 'auto-arima',
    config: { d, D, period, criterion, search, maxModels },
    start: (search === 'grid' ? grid() : opening).map(specOf),
    label,
    fit: (spec, child) => {
      const fit = arimaFit(x, spec, {
        method: options.method ?? 'mle',
        parent: child.parent,
        key: child.key,
        ...(options.solver === undefined ? {} : { solver: options.solver }),
      })
      const o = ordersOf(spec)
      const k = fit.regression.length + o.p + o.q + o.P + o.Q + 1
      return {
        fit,
        logLikelihood: fit.logLikelihood,
        criterion: searchCriterion(criterion, fit.logLikelihood, k, fit.nobs),
      }
    },
    ...(search === 'grid' ? {} : { neighbours: around }),
    maxModels,
  })
  const simplest = (): { label: string; fit: ArimaFit } => {
    const spec = specOf({ p: 0, q: 0, P: 0, Q: 0, constant: false })
    return {
      label: label(spec),
      fit: arimaFit(x, spec, options.solver === undefined ? {} : { solver: options.solver }),
    }
  }
  return { algorithm, differences, simplest }
}

/** What {@link autoArima} returns. */
export interface AutoArimaResult {
  /** The model chosen. */
  readonly spec: ArimaSpec
  readonly fit: ArimaFit
  /** Every model fitted, in the order fitted. */
  readonly models: readonly SearchedModel<ArimaSpec>[]
  readonly differences: ArimaDifferences
}

/** The state of {@link autoArimaAlgorithm}. */
export type AutoArimaState = ModelSearchState<ArimaSpec, ArimaFit>

/** The state of {@link autoEtsAlgorithm}. */
export type AutoEtsState = ModelSearchState<EtsSpec, EtsFit>

/**
 * The choice of ARIMA orders as an algorithm, one model a step (`search/model`, `search/criterion`, `search/best`);
 * each candidate's fit is a child run. The differences are chosen before the first step, by
 * {@link arimaDifferences}.
 *
 * @param y - The series.
 * @param options - The period, the bounds, the criterion and the kind of search.
 * @returns The algorithm; its state holds every model tried and the fit of the best.
 * @index algorithm Choose ARIMA orders, one candidate a step.
 * @example
 * ```ts
 * import { autoArimaAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const y = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9, 11, 10, 12]
 * runAlgorithm(autoArimaAlgorithm(y, { maxModels: 3 }), { maxSteps: 3 }).state.tried.length // => 3
 * ```
 */
export function autoArimaAlgorithm(
  y: TensorLike,
  options: AutoArimaOptions = {},
): Algorithm<AutoArimaState, ModelSearchPath> {
  return arimaProblem(asSeries(y, 'autoArima'), options).algorithm
}

/**
 * The best model of a search so far. Before any candidate is fitted it is the simplest model, so that the fit can be
 * looked at from its start; a finished search that could fit nothing is refused.
 */
function winner<S, F>(
  s: ModelSearchState<S, F>,
  who: string,
  simplest: () => { label: string; fit: F },
): { label: string; fit: F } {
  const model = s.tried[s.best]
  if (model !== undefined && s.fit !== null) return { label: model.label, fit: s.fit }
  if (s.queue.length > 0) return simplest()
  throw new OmaiError('value', `${who}: no model could be fitted to the series`)
}

/**
 * ARIMA with its orders chosen: the differences by test, the rest by an information criterion over a stepwise search or
 * a grid ({@link autoArimaAlgorithm} run to the end).
 *
 * @param y - The series.
 * @param options - As for {@link autoArimaAlgorithm}, with where to write the tape.
 * @returns The chosen model, its fit, every model tried and the differences.
 * @index function Fit ARIMA with the orders chosen automatically.
 * @example
 * ```ts
 * import { autoArima } from 'omai-engine/timeseries'
 * const y = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9, 11, 10, 12]
 * autoArima(y, { maxP: 1, maxQ: 1 }).spec.order.length // => 3
 * ```
 */
export function autoArima(y: TensorLike, options: AutoArimaOptions & TraceTarget = {}): AutoArimaResult {
  const { algorithm, differences } = arimaProblem(asSeries(y, 'autoArima'), options)
  const { state } = runAlgorithm(algorithm, { maxSteps: options.maxModels ?? 94, ...traceTarget(options) })
  const model = state.tried[state.best]
  if (model === undefined || state.fit === null)
    throw new OmaiError('value', 'autoArima: no model could be fitted to the series')
  return { spec: model.spec, fit: state.fit, models: state.tried, differences }
}

/** The options of {@link autoEts}. */
export interface AutoEtsOptions {
  /** The length of a season (default 1: no seasonal models). */
  readonly period?: number
  /** Compared by (default `aicc`). */
  readonly criterion?: SearchCriterion
  /** Try multiplicative errors and seasons, on a positive series (default true). */
  readonly multiplicative?: boolean
  /** Try multiplicative trends too (default false: they forecast badly more often than not). */
  readonly multiplicativeTrend?: boolean
  /** How each candidate's likelihood is maximised: a value of `smoothSolvers.space` (default BFGS to a gradient of 1e-6). */
  readonly solver?: SpaceValue
}

/** The short name of an ETS structure, such as `ETS(A,Ad,N)`. */
function etsLabel(spec: EtsSpec): string {
  const letter = { add: 'A', mul: 'M', none: 'N' } as const
  return `ETS(${letter[spec.error]},${letter[spec.trend]}${spec.damped === true ? 'd' : ''},${letter[spec.seasonal]})`
}

function etsProblem(x: Float64Array, options: AutoEtsOptions) {
  const period = options.period ?? 1
  if (!(Number.isInteger(period) && period >= 1))
    throw new OmaiError('value', 'autoEts: the period must be a positive whole number')
  const positive = x.every((v) => v > 0)
  const times = positive && (options.multiplicative ?? true)
  const errors: EtsSpec['error'][] = times ? ['add', 'mul'] : ['add']
  const trends: { trend: EtsSpec['trend']; damped: boolean }[] = [
    { trend: 'none', damped: false },
    { trend: 'add', damped: false },
    { trend: 'add', damped: true },
    ...(positive && options.multiplicativeTrend === true
      ? [
          { trend: 'mul' as const, damped: false },
          { trend: 'mul' as const, damped: true },
        ]
      : []),
  ]
  const seasonals: EtsSpec['seasonal'][] =
    period >= 2 && x.length >= 2 * period ? (times ? ['none', 'add', 'mul'] : ['none', 'add']) : ['none']
  const specs: EtsSpec[] = []
  for (const error of errors)
    for (const { trend, damped } of trends)
      for (const seasonal of seasonals) {
        // Additive errors with multiplicative parts divide by values near zero: unstable, and left out as R does.
        if (error === 'add' && (seasonal === 'mul' || trend === 'mul')) continue
        specs.push({ error, trend, damped, seasonal, ...(seasonal === 'none' ? {} : { period }) })
      }
  const criterion = options.criterion ?? 'aicc'
  const algorithm = modelSearchAlgorithm<EtsSpec, EtsFit>({
    name: 'auto-ets',
    config: { period, criterion, candidates: specs.length },
    start: specs,
    label: etsLabel,
    fit: (spec, child) => {
      const fit = etsFit(x, spec, {
        parent: child.parent,
        key: child.key,
        ...(options.solver === undefined ? {} : { solver: options.solver }),
      })
      return {
        fit,
        logLikelihood: fit.logLikelihood,
        // The variance of the errors is a parameter too.
        criterion: searchCriterion(criterion, fit.logLikelihood, fit.nparams + 1, fit.nobs),
      }
    },
    maxModels: specs.length,
  })
  const simplest = (): { label: string; fit: EtsFit } => {
    const spec: EtsSpec = { error: 'add', trend: 'none', seasonal: 'none' }
    return {
      label: etsLabel(spec),
      fit: etsFit(x, spec, options.solver === undefined ? {} : { solver: options.solver }),
    }
  }
  return { algorithm, candidates: specs.length, simplest }
}

/**
 * The choice of an ETS structure as an algorithm, one candidate a step (`search/model`, `search/criterion`,
 * `search/best`); each candidate's fit is a child run.
 *
 * @param y - The series.
 * @param options - The period, the criterion and which multiplicative parts to try.
 * @returns The algorithm; its state holds every model tried and the fit of the best.
 * @index algorithm Choose an ETS structure, one candidate a step.
 * @example
 * ```ts
 * import { autoEtsAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const y = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10]
 * runAlgorithm(autoEtsAlgorithm(y), { maxSteps: 6 }).state.tried[0]?.label // => 'ETS(A,N,N)'
 * ```
 */
export function autoEtsAlgorithm(
  y: TensorLike,
  options: AutoEtsOptions = {},
): Algorithm<AutoEtsState, ModelSearchPath> {
  return etsProblem(asSeries(y, 'autoEts'), options).algorithm
}

/** What {@link autoEts} returns. */
export interface AutoEtsResult {
  /** The structure chosen. */
  readonly spec: EtsSpec
  readonly fit: EtsFit
  /** Every structure fitted, in the order fitted. */
  readonly models: readonly SearchedModel<EtsSpec>[]
}

/**
 * Exponential smoothing with its structure chosen by an information criterion over every admissible combination of
 * error, trend and season ({@link autoEtsAlgorithm} run to the end).
 *
 * @param y - The series.
 * @param options - As for {@link autoEtsAlgorithm}, with where to write the tape.
 * @returns The chosen structure, its fit and every one tried.
 * @index function Fit exponential smoothing with the structure chosen automatically.
 * @example
 * ```ts
 * import { autoEts } from 'omai-engine/timeseries'
 * const y = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10]
 * autoEts(y).models.length // => 6
 * ```
 */
export function autoEts(y: TensorLike, options: AutoEtsOptions & TraceTarget = {}): AutoEtsResult {
  const { algorithm, candidates } = etsProblem(asSeries(y, 'autoEts'), options)
  const { state } = runAlgorithm(algorithm, { maxSteps: candidates, ...traceTarget(options) })
  const model = state.tried[state.best]
  if (model === undefined || state.fit === null)
    throw new OmaiError('value', 'autoEts: no model could be fitted to the series')
  return { spec: model.spec, fit: state.fit, models: state.tried }
}

/** A model the search fitted, without its specification. */
export type SearchRecord = {
  readonly label: string
  readonly criterion: number
  readonly logLikelihood: number
}

const recordsOf = <S>(tried: readonly SearchedModel<S>[]): SearchRecord[] =>
  tried.map(({ label, criterion, logLikelihood }) => ({ label, criterion, logLikelihood }))

/** The hyperparameters of {@link autoArimaForecaster} (see {@link AutoArimaOptions}). */
export interface AutoArimaForecasterHyper {
  /** The length of a season (default 1, none). */
  readonly period: number
  readonly maxP: number
  readonly maxQ: number
  readonly maxSeasonalP: number
  readonly maxSeasonalQ: number
  /** Compared by (default `aicc`). */
  readonly criterion: SearchCriterion
  /** `stepwise` (default) or `grid`. */
  readonly search: 'stepwise' | 'grid'
  /** The most models fitted (default 94). */
  readonly maxModels: number
  /** How each candidate's likelihood is maximised: a value of `smoothSolvers.space` (default BFGS to a gradient of 1e-6). */
  readonly solver: SpaceValue
}

/** The fitted parameters of {@link autoArimaForecaster}. */
export type AutoArimaForecasterParams = ArimaForecasterParams & {
  /** The model chosen, in words. */
  readonly chosen: string
  readonly models: SearchRecord[]
  readonly differences: {
    readonly d: number
    readonly D: number
    readonly seasonalStrength?: number
    readonly kpss: { readonly d: number; readonly statistic: number; readonly pValue: number }[]
  }
}

/** The type of {@link autoArimaForecaster}. */
export type AutoArimaForecaster = ObservableEstimator<
  AutoArimaForecasterHyper,
  AutoArimaState,
  AutoArimaForecasterParams,
  ForecastVerbs,
  string,
  NoAnswers,
  ModelSearchChannels,
  NoChannels
>

/**
 * ARIMA with its orders chosen, as a forecaster: `fit` searches ({@link autoArima}) and `forecast` is that of the model
 * chosen, named in `params.chosen` beside every model tried. `session` steps through the search one model at a time.
 *
 * @param hyper - The period, the bounds, the criterion and the kind of search.
 * @returns The estimator: `fit({ x: series })` gives `forecast(horizon)`.
 * @index estimator ARIMA with automatically chosen orders, as a forecaster.
 * @example
 * ```ts
 * import { autoArimaForecaster } from 'omai-engine/timeseries'
 * const x = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9, 11, 10, 12]
 * const fitted = autoArimaForecaster({ maxP: 1, maxQ: 1 }).fit({ x })
 * fitted.params.chosen.startsWith('ARIMA(') // => true
 * fitted.forecast(3).mean.shape // => [3]
 * ```
 */
export function autoArimaForecaster(hyper: Partial<AutoArimaForecasterHyper> = {}): AutoArimaForecaster {
  checkOptions('timeseries/auto-arima-forecaster', hyper, {
    period: 'number',
    maxP: 'number',
    maxQ: 'number',
    maxSeasonalP: 'number',
    maxSeasonalQ: 'number',
    criterion: ['aic', 'bic', 'aicc'],
    search: ['grid', 'stepwise'],
    maxModels: 'number',
    solver: 'any',
  })
  const defaults: AutoArimaForecasterHyper = {
    period: 1,
    maxP: 5,
    maxQ: 5,
    maxSeasonalP: 2,
    maxSeasonalQ: 2,
    criterion: 'aicc',
    search: 'stepwise',
    maxModels: 94,
    solver: smoothSolverConfig({ kind: 'bfgs', gradTol: 1e-6 }),
  }
  const problem = (data: LearnData, h: AutoArimaForecasterHyper) =>
    arimaProblem(seriesOf(data, 'autoArimaForecaster'), h)
  return observable<
    AutoArimaForecasterHyper,
    AutoArimaState,
    AutoArimaForecasterParams,
    ForecastVerbs,
    string,
    NoAnswers,
    ModelSearchChannels,
    NoChannels
  >(
    {
      name: 'timeseries/auto-arima-forecaster',
      kind: 'other',
      channels: { fit: MODEL_SEARCH_CHANNELS, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          period: int(1, 366, { default: h.period, label: 'season length' }),
          maxP: int(0, 8, { default: h.maxP, label: 'largest p' }),
          maxQ: int(0, 8, { default: h.maxQ, label: 'largest q' }),
          maxSeasonalP: int(0, 3, { default: h.maxSeasonalP, label: 'largest seasonal P' }),
          maxSeasonalQ: int(0, 3, { default: h.maxSeasonalQ, label: 'largest seasonal Q' }),
          criterion: choice(['aic', 'aicc', 'bic'], { default: h.criterion, label: 'criterion' }),
          search: choice(['stepwise', 'grid'], { default: h.search, label: 'search' }),
          maxModels: int(1, 2000, { default: h.maxModels, label: 'most models' }),
          solver: smoothSolvers.space,
        }),
      algorithm: (data, h) => problem(data, h).algorithm,
      maxSteps: (h) => h.maxModels,
      params: (s, data, h) => {
        const { differences, simplest } = problem(data, h)
        const best = winner(s, 'autoArimaForecaster', simplest)
        const { iterations: _, ...kept } = best.fit
        return {
          fit: kept,
          series: Array.from(seriesOf(data, 'autoArimaForecaster')),
          chosen: best.label,
          models: recordsOf(s.tried),
          differences: { ...differences, kpss: differences.kpss.map((t) => ({ ...t })) },
        }
      },
      verbs: (p) => ({ forecast: (horizon, options = {}) => arimaAhead(p, horizon, options) }),
      records: () => [],
      update: (h, changes) => ({ ...h, ...changes, solver: smoothSolverConfig(changes.solver ?? h.solver) }),
    },
    { ...defaults, ...hyper, solver: smoothSolverConfig(hyper.solver ?? defaults.solver) },
  )
}

/** The hyperparameters of {@link autoEtsForecaster} (see {@link AutoEtsOptions}). */
export interface AutoEtsForecasterHyper {
  /** The length of a season (default 1: no seasonal models). */
  readonly period: number
  readonly criterion: SearchCriterion
  readonly multiplicative: boolean
  readonly multiplicativeTrend: boolean
  /** How each candidate's likelihood is maximised: a value of `smoothSolvers.space` (default BFGS to a gradient of 1e-6). */
  readonly solver: SpaceValue
}

/**
 * The fitted parameters of {@link autoEtsForecaster}: those of the structure chosen, with whether its optimiser
 * converged as `chosenConverged`. The fit is a search, and its end status is the search's (every candidate fitted, or
 * the budget spent), so the chosen candidate's verdict is not the fit's `converged`.
 */
export type AutoEtsForecasterParams = Omit<EtsForecasterParams, 'converged'> & {
  /** The structure chosen, such as `ETS(A,Ad,N)`. */
  readonly chosen: string
  /** Whether the optimiser of the structure chosen converged. */
  readonly chosenConverged: boolean
  readonly models: SearchRecord[]
}

/** The type of {@link autoEtsForecaster}. */
export type AutoEtsForecaster = ObservableEstimator<
  AutoEtsForecasterHyper,
  AutoEtsState,
  AutoEtsForecasterParams,
  ForecastVerbs,
  string,
  NoAnswers,
  ModelSearchChannels,
  NoChannels
>

/**
 * Exponential smoothing with its structure chosen, as a forecaster: `fit` tries every admissible structure
 * ({@link autoEts}) and `forecast` is that of the one chosen, named in `params.chosen`. `session` steps through the
 * search one structure at a time.
 *
 * @param hyper - The period, the criterion and which multiplicative parts to try.
 * @returns The estimator: `fit({ x: series })` gives `forecast(horizon)`.
 * @index estimator Exponential smoothing with an automatically chosen structure.
 * @example
 * ```ts
 * import { autoEtsForecaster } from 'omai-engine/timeseries'
 * const x = [3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10]
 * const fitted = autoEtsForecaster().fit({ x })
 * fitted.params.models.length // => 6
 * fitted.forecast(3).mean.shape // => [3]
 * ```
 */
export function autoEtsForecaster(hyper: Partial<AutoEtsForecasterHyper> = {}): AutoEtsForecaster {
  checkOptions('timeseries/auto-ets-forecaster', hyper, {
    period: 'number',
    criterion: ['aic', 'bic', 'aicc'],
    multiplicative: 'boolean',
    multiplicativeTrend: 'boolean',
    solver: 'any',
  })
  const defaults: AutoEtsForecasterHyper = {
    period: 1,
    criterion: 'aicc',
    multiplicative: true,
    multiplicativeTrend: false,
    solver: smoothSolverConfig({ kind: 'bfgs', gradTol: 1e-6 }),
  }
  const problem = (data: LearnData, h: AutoEtsForecasterHyper) => etsProblem(seriesOf(data, 'autoEtsForecaster'), h)
  return observable<
    AutoEtsForecasterHyper,
    AutoEtsState,
    AutoEtsForecasterParams,
    ForecastVerbs,
    string,
    NoAnswers,
    ModelSearchChannels,
    NoChannels
  >(
    {
      name: 'timeseries/auto-ets-forecaster',
      kind: 'other',
      channels: { fit: MODEL_SEARCH_CHANNELS, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          period: int(1, 366, { default: h.period, label: 'season length' }),
          criterion: choice(['aic', 'aicc', 'bic'], { default: h.criterion, label: 'criterion' }),
          multiplicative: bool({ default: h.multiplicative, label: 'multiplicative errors and seasons' }),
          multiplicativeTrend: bool({ default: h.multiplicativeTrend, label: 'multiplicative trends' }),
          solver: smoothSolvers.space,
        }),
      algorithm: (data, h) => problem(data, h).algorithm,
      maxSteps: () => 30,
      params: (s, data, h) => {
        const best = winner(s, 'autoEtsForecaster', problem(data, h).simplest)
        const { iterations: _, converged, ...kept } = best.fit
        return { ...kept, chosen: best.label, chosenConverged: converged, models: recordsOf(s.tried) }
      },
      verbs: (p) => ({
        forecast: (horizon, options = {}) => etsAhead({ ...p, converged: p.chosenConverged }, horizon, options),
      }),
      records: () => [],
      update: (h, changes) => ({ ...h, ...changes, solver: smoothSolverConfig(changes.solver ?? h.solver) }),
    },
    { ...defaults, ...hyper, solver: smoothSolverConfig(hyper.solver ?? defaults.solver) },
  )
}
