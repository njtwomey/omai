/**
 * Forecasting intermittent demand, series that are mostly zero: Croston's method smooths the sizes of the demands and
 * the intervals between them apart and forecasts their ratio per period; the Syntetos-Boylan approximation takes out
 * most of its upward bias; Teunter, Syntetos and Babai's smooths the probability of a demand instead of the interval, so
 * the forecast falls through a run of zeros. Each reads the series once, a value a step.
 */

import { OmaiError } from '../base/index.ts'
import {
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { choice, dict, real } from '../space/index.ts'
import { asTensor, full, sizeOf, type TensorLike } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  onlyWhen,
  type RealSteps,
  runAlgorithm,
  scalar,
  stepChannels,
  withContract,
} from '../trace/index.ts'
import { horizonOf, noRows, seriesOf } from './_forecaster.ts'
import { asSeries } from './_series.ts'
import type { ForecastVerbs } from './forecasters.ts'

/** `croston`, the Syntetos-Boylan approximation `sba`, or Teunter, Syntetos and Babai's `tsb`. */
export type IntermittentMethod = 'croston' | 'sba' | 'tsb'

/** The options of {@link intermittentAlgorithm}. */
export interface IntermittentOptions {
  /** The method (default `croston`). */
  readonly method?: IntermittentMethod
  /** The smoothing weight of the demand sizes (default 0.1). */
  readonly alpha?: number
  /** The smoothing weight of the intervals, or of the probability of a demand with `tsb` (default: `alpha`). */
  readonly beta?: number
}

/** The state of {@link intermittentAlgorithm}: the two smoothed quantities and the forecast per period. */
export type IntermittentState = {
  /** How many values have been read. */
  readonly t: number
  /** How many of them were demands (not zero). */
  readonly demands: number
  /** The smoothed size of a demand (0 before the first). */
  readonly size: number
  /** The smoothed interval between demands (0 before the first, and with `tsb`). */
  readonly interval: number
  /** The smoothed probability of a demand in a period (`tsb`; 0 otherwise). */
  readonly probability: number
  /** Periods since the last demand. */
  readonly since: number
  /** The forecast of the demand per period. */
  readonly forecast: number
}

/** The paths {@link intermittentAlgorithm} logs. */
export type IntermittentPath =
  | 'intermittent/size'
  | 'intermittent/interval'
  | 'intermittent/probability'
  | 'intermittent/forecast'

/** What a stepped intermittent forecaster logs, by path. */
export const intermittentContract: Contract<unknown, IntermittentPath> = defineContract({
  'intermittent/size': scalar({ description: 'the smoothed size of a demand' }),
  'intermittent/interval': scalar({ description: 'the smoothed interval between demands' }),
  'intermittent/probability': scalar({ description: 'the smoothed probability of a demand in a period' }),
  'intermittent/forecast': scalar({ description: 'the forecast of the demand per period' }),
})

/** What {@link intermittentAlgorithm} writes. */
export interface IntermittentChannels {
  readonly 'intermittent/size': RealSteps
  readonly 'intermittent/interval': RealSteps
  readonly 'intermittent/probability': RealSteps
  readonly 'intermittent/forecast': RealSteps
}

/**
 * The channels of {@link intermittentAlgorithm} and of the fit of {@link crostonForecaster}.
 *
 * @example
 * ```ts
 * import { INTERMITTENT_CHANNELS } from 'omai-engine/timeseries'
 * Object.keys(INTERMITTENT_CHANNELS).at(-1) // => 'intermittent/forecast'
 * ```
 */
export const INTERMITTENT_CHANNELS: ChannelTable<IntermittentChannels> = {
  'intermittent/size': stepChannels.real(intermittentContract['intermittent/size'].description),
  'intermittent/interval': onlyWhen(
    'croston or sba',
    stepChannels.real(intermittentContract['intermittent/interval'].description),
  ),
  'intermittent/probability': onlyWhen(
    'tsb',
    stepChannels.real(intermittentContract['intermittent/probability'].description),
  ),
  'intermittent/forecast': stepChannels.real(intermittentContract['intermittent/forecast'].description),
}

function settingsOf(options: IntermittentOptions): Required<IntermittentOptions> {
  const method = options.method ?? 'croston'
  const alpha = options.alpha ?? 0.1
  const beta = options.beta ?? alpha
  for (const w of [alpha, beta])
    if (!(w > 0 && w <= 1)) throw new OmaiError('value', `intermittent: a smoothing weight is in (0, 1], got ${w}`)
  return { method, alpha, beta }
}

function demandSeries(y: TensorLike, who: string): Float64Array {
  const x = asSeries(y, who)
  if (!x.every((v) => Number.isFinite(v) && v >= 0))
    throw new OmaiError('value', `${who}: demands must be finite and not negative`)
  return x
}

const EMPTY: IntermittentState = { t: 0, demands: 0, size: 0, interval: 0, probability: 0, since: 0, forecast: 0 }

/** Read one value. */
function update(s: IntermittentState, y: number, o: Required<IntermittentOptions>): IntermittentState {
  const occurred = y > 0
  const since = s.since + 1
  const first = occurred && s.demands === 0
  const size = !occurred ? s.size : first ? y : s.size + o.alpha * (y - s.size)
  let interval = s.interval
  let probability = s.probability
  if (o.method === 'tsb')
    probability = s.t === 0 ? Number(occurred) : probability + o.beta * (Number(occurred) - probability)
  else if (occurred) interval = first ? since : interval + o.beta * (since - interval)
  const demands = s.demands + Number(occurred)
  const bias = o.method === 'sba' ? 1 - o.beta / 2 : 1
  const forecast = demands === 0 ? 0 : o.method === 'tsb' ? probability * size : (bias * size) / interval
  return { t: s.t + 1, demands, size, interval, probability, since: occurred ? 0 : since, forecast }
}

/**
 * Croston's method and its two corrections as an algorithm, one value of the series a step: the smoothed size, the
 * interval or the probability, and the forecast per period after each value. The smoothing starts at the first demand
 * and the number of periods up to it.
 *
 * @param y - The demands per period, not negative.
 * @param options - The method and the smoothing weights.
 * @returns The algorithm; it is done after the last value.
 * @index algorithm Croston, SBA and TSB, one period a step.
 * @example
 * ```ts
 * import { intermittentAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const end = runAlgorithm(intermittentAlgorithm([0, 0, 3, 0, 0, 0, 5], { alpha: 0.5 }), { maxSteps: 7 }).state
 * [end.size, end.interval] // => [4, 3.5]
 * ```
 */
export function intermittentAlgorithm(
  y: TensorLike,
  options: IntermittentOptions = {},
): Algorithm<IntermittentState, IntermittentPath> {
  const x = demandSeries(y, 'intermittentAlgorithm')
  const settings = settingsOf(options)
  return {
    name: 'intermittent-demand',
    config: { ...settings, n: x.length },
    // The interval or the probability, whichever the method smooths.
    schema: withContract(channels({}), {
      'intermittent/size': intermittentContract['intermittent/size'],
      ...(settings.method === 'tsb'
        ? { 'intermittent/probability': intermittentContract['intermittent/probability'] }
        : { 'intermittent/interval': intermittentContract['intermittent/interval'] }),
      'intermittent/forecast': intermittentContract['intermittent/forecast'],
    } as Contract<unknown, IntermittentPath>),
    init: () => EMPTY,
    step: (s, ctx) => {
      const next = update(s, x[s.t] ?? 0, settings)
      if (ctx.wants('intermittent/size')) ctx.log('intermittent/size', next.size)
      if (settings.method === 'tsb') {
        if (ctx.wants('intermittent/probability')) ctx.log('intermittent/probability', next.probability)
      } else if (ctx.wants('intermittent/interval')) ctx.log('intermittent/interval', next.interval)
      if (ctx.wants('intermittent/forecast')) ctx.log('intermittent/forecast', next.forecast)
      return next
    },
    done: (s) => (s.t >= x.length ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? 'every period is read' : undefined),
  }
}

/** The hyperparameters of {@link crostonForecaster}: those of {@link intermittentAlgorithm}. */
export interface CrostonForecasterHyper {
  readonly method: IntermittentMethod
  readonly alpha: number
  /** Default: `alpha`. */
  readonly beta?: number
}

/** The fitted parameters of {@link crostonForecaster}. */
export type CrostonForecasterParams = {
  readonly method: IntermittentMethod
  readonly size: number
  readonly interval: number
  readonly probability: number
  /** The forecast of the demand per period, the same at every step ahead. */
  readonly rate: number
  /** The forecast of each period from the ones before it. */
  readonly fitted: number[]
  readonly demands: number
  readonly nobs: number
}

/** The type of {@link crostonForecaster}. */
export type CrostonForecaster = ObservableEstimator<
  CrostonForecasterHyper,
  IntermittentState,
  CrostonForecasterParams,
  ForecastVerbs,
  string,
  NoAnswers,
  IntermittentChannels,
  NoChannels
>

/**
 * Croston's method (or SBA, or TSB) as a forecaster of intermittent demand: the forecast is the same demand per period
 * at every step ahead. It gives no interval: the method has no model of the noise. `session` steps through the series a
 * period at a time.
 *
 * @param hyper - The method and the smoothing weights.
 * @returns The estimator: `fit({ x: demands })` gives `forecast(horizon)`.
 * @index estimator Croston, SBA and TSB forecasts of intermittent demand.
 * @example
 * ```ts
 * import { crostonForecaster } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * // A demand of 6 every third period is 2 a period.
 * const fitted = crostonForecaster().fit({ x: [0, 0, 6, 0, 0, 6, 0, 0, 6] })
 * toFlat(fitted.forecast(2).mean) // => [2, 2]
 * ```
 */
export function crostonForecaster(hyper: Partial<CrostonForecasterHyper> = {}): CrostonForecaster {
  checkOptions('timeseries/croston-forecaster', hyper, {
    method: ['croston', 'sba', 'tsb'],
    alpha: 'number',
    beta: 'number',
  })
  const defaults: CrostonForecasterHyper = { method: 'croston', alpha: 0.1 }
  return observable<
    CrostonForecasterHyper,
    IntermittentState,
    CrostonForecasterParams,
    ForecastVerbs,
    string,
    NoAnswers,
    IntermittentChannels,
    NoChannels
  >(
    {
      name: 'timeseries/croston-forecaster',
      kind: 'other',
      channels: { fit: INTERMITTENT_CHANNELS, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          method: choice(['croston', 'sba', 'tsb'], { default: h.method, label: 'method' }),
          alpha: real(0.01, 1, { default: h.alpha, label: 'weight of the sizes' }),
        }),
      algorithm: (data, h) => intermittentAlgorithm(seriesOf(data, 'crostonForecaster'), h),
      // One step a period: the algorithm stops at the end of the series.
      maxSteps: () => Number.MAX_SAFE_INTEGER,
      params: (s, data, h) => {
        const settings = settingsOf(h)
        const fitted: number[] = []
        let state = EMPTY
        for (const v of demandSeries(seriesOf(data, 'crostonForecaster'), 'crostonForecaster')) {
          fitted.push(state.forecast)
          state = update(state, v, settings)
        }
        return {
          method: settings.method,
          size: s.size,
          interval: s.interval,
          probability: s.probability,
          rate: s.forecast,
          fitted,
          demands: s.demands,
          nobs: s.t,
        }
      },
      verbs: (p) => ({
        forecast: (horizon) => ({ mean: full([horizonOf(horizon, 'crostonForecaster')], p.rate) }),
      }),
      records: () => [],
    },
    { ...defaults, ...hyper },
  )
}

/**
 * The forecast of the demand per period after a series, by Croston's method or one of its corrections
 * ({@link intermittentAlgorithm} run to the end).
 *
 * @param y - The demands per period.
 * @param options - The method and the smoothing weights.
 * @returns The state after the last value, its `forecast` among it.
 * @example
 * ```ts
 * import { intermittentDemand } from 'omai-engine/timeseries'
 * intermittentDemand([0, 4, 0, 4, 0, 4], { method: 'sba', alpha: 0.2 }).forecast // => 1.8
 * ```
 */
export function intermittentDemand(y: TensorLike, options: IntermittentOptions = {}): IntermittentState {
  return runAlgorithm(intermittentAlgorithm(y, options), { maxSteps: sizeOf(asTensor(y).shape) }).state
}
