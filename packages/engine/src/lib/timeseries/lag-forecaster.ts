/**
 * Forecasting with a regressor: each value is predicted from a few before it (its lags), by any regression estimator, and
 * a horizon is filled one step at a time, each prediction becoming a lag of the next. Differencing the series first lets a
 * model that cannot go beyond the values it has seen (a tree, neighbours) follow a trend. The intervals are conformal
 * quantiles of the errors it made at each number of steps ahead on the last part of the series, held back from the fit
 * that made them, so nothing is measured on rows the model learnt from.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  type Chain,
  type Estimator,
  type FitOptions,
  type Fitted,
  type LearnData,
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableDirectEstimator,
  observableEstimator,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { conformalQuantile } from '../learn/conformal.ts'
import { lagFeatures } from '../learn/preprocessing/index.ts'
import { linearModel } from '../linear/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  concat,
  item,
  mean,
  reshape,
  sliceAxis,
  sub,
  type Tensor,
  take,
  toFlat,
} from '../tensor/index.ts'
import { type ChannelTable, onceChannel, type Run, valueTypes } from '../trace/index.ts'
import { asSeries } from './_series.ts'
import type { ForecastOptions, ForecastVerbs } from './forecasters.ts'

/** The hyperparameters of {@link lagForecaster}. */
export interface LagForecasterHyper {
  /** The regressor that predicts a value from the ones before it (default linear regression). */
  readonly estimator: Estimator
  /** How many steps back each predictor looks (default `[1, 2, 3]`). */
  readonly lags: readonly number[]
  /**
   * Model the changes over this many steps in place of the values: 1 for first differences, the season length for
   * seasonal ones (default 0, the values themselves).
   */
  readonly difference: number
  /** The share at the end of the series held back to measure the errors the intervals are made of (default 0.25). */
  readonly calibration: number
}

/** The fitted parameters of {@link lagForecaster}. */
export type LagForecasterParams = {
  readonly lags: number[]
  readonly difference: number
  /** The end of the series, as much of it as the next forecast is made from. */
  readonly tail: number[]
  /** The parameters of the fitted regressor. */
  readonly model: Json
  /** The absolute errors on the part held back, by the number of steps ahead less one. */
  readonly errors: number[][]
}

/** What the fit of {@link lagForecaster} can report. */
export interface LagForecasterFitChannels {
  /** The errors one step ahead on the rows the regressor was fitted to, in what it models. */
  readonly 'forecast/residuals': Tensor<'float64'>
  /** The mean absolute error at each number of steps ahead on the part held back `[steps]`. */
  readonly 'calibration/error': Tensor<'float64'>
}

/** The fit channels of {@link lagForecaster}. */
export const LAG_FORECASTER_FIT: ChannelTable<LagForecasterFitChannels> = {
  'forecast/residuals': onceChannel('the errors one step ahead on the fitted rows', valueTypes.float64(['rows'])),
  'calibration/error': onceChannel('mean absolute error at each step ahead', valueTypes.float64(['steps'])),
}

/** What a fitted {@link lagForecaster} does. */
export interface LagForecastVerbs extends ForecastVerbs {
  /** The fitted regressor on the lags, to look inside. */
  readonly regressor: Fitted
}

/** The type of {@link lagForecaster}. */
export type LagForecaster = ObservableDirectEstimator<
  LagForecasterHyper,
  Fitted<LagForecasterParams> & LagForecastVerbs & { readonly run: Run },
  NoAnswers,
  LagForecasterFitChannels,
  NoChannels
>

const WHO = 'lagForecaster'

const column = (t: Tensor): Tensor<'float64'> => asTensor(t, 'float64') as Tensor<'float64'>

/** The rows `[m, width]` of `values` that end just before each of the positions `[m]`. */
function before(values: Tensor, positions: Tensor, width: number): Tensor {
  const m = positions.shape[0] ?? 0
  const at = add(reshape(positions, [m, 1]), arange(-width, 0, 1, { dtype: 'int32' }))
  return take(values, asTensor(at, 'int32'), 0) as Tensor
}

const predictWith = (model: Fitted): ((x: Tensor) => Tensor) => {
  const predict = model.predict
  if (predict === undefined) throw new OmaiError('value', `${WHO}: the estimator has no predict`)
  return (x) => predict(x) as Tensor
}

/**
 * Forecast `horizon` steps from several starting points at once, one step at a time: `window` holds the last
 * modelled values of each `[m, width]` and `level` the last values of the series that differences are added back to
 * `[m, difference]` (absent when the values are modelled). Gives the forecasts `[m, horizon]`.
 */
function recurse(
  predict: (x: Tensor) => Tensor,
  lags: readonly number[],
  window: Tensor,
  level: Tensor | undefined,
  horizon: number,
): Tensor {
  const [m, width] = window.shape as unknown as [number, number]
  const at = asTensor(
    lags.map((l) => width - l),
    'int32',
  )
  const out: Tensor[] = []
  let recent = window
  let base = level
  for (let step = 0; step < horizon; step++) {
    const next = reshape(predict(take(recent, at, 1) as Tensor), [m, 1]) as Tensor
    recent = concat([sliceAxis(recent, 1, 1, width), next], 1) as Tensor
    if (base === undefined) out.push(next)
    else {
      const d = base.shape[1] ?? 1
      const value = add(next, sliceAxis(base, 1, 0, 1)) as Tensor
      base = concat([sliceAxis(base, 1, 1, d), value], 1) as Tensor
      out.push(value)
    }
  }
  return concat(out, 1) as Tensor
}

/** The series in what is modelled: its values, or its changes over `difference` steps. */
function modelled(y: Tensor, difference: number): Tensor {
  const n = y.shape[0] ?? 0
  return difference === 0 ? y : (sub(sliceAxis(y, 0, difference, n), sliceAxis(y, 0, 0, n - difference)) as Tensor)
}

/** The regressor's rows from a modelled series: the lags of each value that has all of them, and the value. */
function rowsOfLags(z: Tensor, lags: readonly number[]): { readonly x: Tensor; readonly y: Tensor } {
  const n = z.shape[0] ?? 0
  const width = Math.max(...lags)
  return {
    x: sliceAxis(lagFeatures(toFlat(z), lags), 0, width, n) as Tensor,
    y: sliceAxis(z, 0, width, n) as Tensor,
  }
}

/** Forecast from each of the positions of the series, `[m, horizon]`. */
function from(
  predict: (x: Tensor) => Tensor,
  y: Tensor,
  positions: Tensor,
  lags: readonly number[],
  difference: number,
  horizon: number,
): Tensor {
  const window = before(modelled(y, difference), sub(positions, difference) as Tensor, Math.max(...lags))
  const level = difference === 0 ? undefined : before(y, positions, difference)
  return recurse(predict, lags, window, level, horizon)
}

function forecastOf(model: Fitted, p: LagForecasterParams, horizon: number, options: ForecastOptions) {
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `${WHO}: the horizon must be a positive whole number, got ${horizon}`)
  const y = asTensor(p.tail, 'float64') as Tensor
  const end = asTensor([p.tail.length], 'int32') as Tensor
  const ahead = from(predictWith(model), y, end, p.lags, p.difference, horizon)
  const point = column(reshape(ahead, [horizon]) as Tensor)
  const level = options.level ?? 0.95
  const radius = p.errors.slice(0, horizon).map((e) => conformalQuantile(e, 1 - level))
  if (radius.length < horizon || !radius.every(Number.isFinite)) return { mean: point }
  const half = asTensor(radius, 'float64')
  return {
    mean: point,
    interval: { level, lower: column(sub(point, half) as Tensor), upper: column(add(point, half) as Tensor) },
  }
}

/**
 * A forecaster that regresses each value on earlier ones. `fit` takes a series (`x`, one value a step) and `forecast`
 * gives the steps after it. The interval at a level is there when the part held back is long enough to give one at
 * every step asked for (at 0.95, a step needs 19 errors); its coverage is approximate, as successive errors of a series
 * are not exchangeable. Compare with `seasonalNaive` by `backtest`.
 *
 * @param hyper - The regressor, the lags, the differencing and the share held back.
 * @returns The estimator.
 * @index estimator Forecaster that regresses on lagged values, with conformal intervals.
 * @example
 * ```ts
 * import { lagForecaster } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * // A straight line: each value is the one before plus 2.
 * const fitted = lagForecaster({ lags: [1], calibration: 0 }).fit({ x: [1, 3, 5, 7, 9, 11] })
 * toFlat(fitted.forecast(3).mean).map(Math.round) // => [13, 15, 17]
 * ```
 */
export function lagForecaster(hyper: Partial<LagForecasterHyper> = {}): LagForecaster {
  checkOptions('timeseries/lag-forecaster', hyper, {
    estimator: 'any',
    lags: 'any',
    difference: 'number',
    calibration: 'number',
  })
  const defaults: LagForecasterHyper = {
    estimator: linearModel(),
    lags: [1, 2, 3],
    difference: 0,
    calibration: 0.25,
  }
  const built = new WeakMap<LagForecasterParams, Fitted>()
  return observableEstimator<
    LagForecasterHyper,
    LagForecasterParams,
    LagForecastVerbs,
    NoAnswers,
    LagForecasterFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/lag-forecaster',
      kind: 'other',
      defaults,
      hyperSpace: (h) =>
        dict({
          difference: int(0, 366, { default: h.difference, label: 'differencing' }),
          calibration: real(0, 0.5, { default: h.calibration, label: 'share held back' }),
        }),
      channels: { fit: LAG_FORECASTER_FIT, predict: NO_CHANNELS },
      fit: (data: LearnData, h, options: FitOptions, report) => {
        const { estimator, lags, difference, calibration } = h
        if (estimator.kind !== 'regressor')
          throw new OmaiError('value', `${WHO}: the estimator must be a regressor, got a ${estimator.kind}`)
        if (lags.length === 0 || !lags.every((l) => Number.isInteger(l) && l >= 1))
          throw new OmaiError('value', `${WHO}: the lags must be positive whole numbers`)
        if (!(Number.isInteger(difference) && difference >= 0))
          throw new OmaiError('value', `${WHO}: the differencing must be a whole number of steps, 0 for none`)
        if (!(calibration >= 0 && calibration < 1))
          throw new OmaiError('value', `${WHO}: the share held back must be in [0, 1)`)
        const series = asSeries(data.x, WHO)
        if (!series.every((v) => Number.isFinite(v))) throw new OmaiError('value', `${WHO}: the series must be finite`)
        const y = asTensor(series, 'float64') as Tensor
        const n = series.length
        const width = Math.max(...lags)
        const cut = n - Math.round(calibration * n)
        if (cut - difference - width < 2)
          throw new OmaiError('value', `${WHO}: too short a series for these lags, differencing and share held back`)
        const key = options.key === undefined ? {} : { key: options.key }
        const train = (end: number): { readonly model: Fitted; readonly residuals: () => Tensor } => {
          const rows = rowsOfLags(modelled(sliceAxis(y, 0, 0, end) as Tensor, difference), lags)
          const model = estimator.fit({ x: rows.x, y: rows.y }, key)
          return { model, residuals: () => sub(rows.y, predictWith(model)(rows.x)) as Tensor }
        }
        const errors: number[][] = []
        const held = n - cut
        if (held > 0) {
          const early = train(cut)
          const positions = arange(cut, n, 1, { dtype: 'int32' })
          const ahead = from(predictWith(early.model), y, positions, lags, difference, held)
          for (let step = 0; step < held; step++) {
            const known = held - step
            const actual = take(y, arange(cut + step, n, 1, { dtype: 'int32' }), 0)
            const forecast = reshape(sliceAxis(sliceAxis(ahead, 1, step, step + 1), 0, 0, known), [known])
            errors.push(Array.from(toFlat(abs(sub(actual, forecast)) as Tensor)))
          }
          report.at(0)('calibration/error', () =>
            column(
              asTensor(
                errors.map((e) => item(mean(asTensor(e, 'float64')) as Tensor)),
                'float64',
              ) as Tensor,
            ),
          )
        }
        const final = train(n)
        report.at(0)('forecast/residuals', () => column(final.residuals()))
        const params: LagForecasterParams = {
          lags: [...lags],
          difference,
          tail: Array.from(series.slice(n - width - difference)),
          model: final.model.params as Json,
          errors,
        }
        built.set(params, final.model)
        return params
      },
      chain: (): Chain<NoAnswers, NoChannels> => () => ({ answers: {}, channels: {} }),
      verbs: (p, h) => {
        const model = built.get(p) ?? h.estimator.revive(p.model)
        return { regressor: model, forecast: (horizon, options = {}) => forecastOf(model, p, horizon, options) }
      },
    },
    { ...defaults, ...hyper },
  )
}
