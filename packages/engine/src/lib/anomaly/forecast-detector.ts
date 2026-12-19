/**
 * Anomalies in a series as surprises to a forecaster: a model of the series predicts each value from the ones before it,
 * and a value far from its prediction, against the spread the model or the other errors lead one to expect, is flagged.
 * `forecastResidualDetector` puts a forecaster of `timeseries` behind the detector verbs: the structural model (its
 * Kalman filter gives the forecasts and their spreads), ARIMA, exponential smoothing, or the seasonal naive rule as the
 * baseline. The fit is the forecaster's own, stepped and watched as it is there.
 */

import { type Json, OmaiError } from '../base/index.ts'
import type { LearnData } from '../estimator/index.ts'
import { choice, dict, real } from '../space/index.ts'
import { quantile } from '../stats/index.ts'
import {
  abs,
  arange,
  asTensor,
  concat,
  div,
  equal,
  full,
  greater,
  greaterEqual,
  isnan,
  logicalAnd,
  logicalNot,
  mul,
  ones,
  reshape,
  slice,
  sqrt,
  sub,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type ArimaFit,
  type ArimaForecaster,
  type ArimaForecasterParams,
  arimaResiduals,
  type EtsForecaster,
  type EtsForecasterParams,
  etsFilter,
  FORECASTER_FIT,
  type ForecasterFitChannels,
  type SeasonalNaive,
  type SeasonalNaiveParams,
  STRUCTURAL_FIT,
  type StructuralForecaster,
  type StructuralForecasterParams,
  scalarKalmanFilter,
  structuralModel,
} from '../timeseries/index.ts'
import type { ChannelTable, Config, Contract, Method, Steps } from '../trace/index.ts'
import { type DetectorFit, fittedDetector, fromMethod, inOneStep } from './_fitted-detector.ts'
import { FORECAST_RESIDUAL_PREDICT, type ForecastResidualPredictChannels } from './channels.ts'
import { contaminationThreshold, type FittedDetector } from './combine.ts'

/** The forecasters whose one-step errors `forecastResidualDetector` can read. */
export type ResidualForecaster = StructuralForecaster | ArimaForecaster | EtsForecaster | SeasonalNaive

/** The fitted forecaster inside the detector: which one, and its parameters. */
export type ForecastModel = {
  readonly forecaster: string
  readonly params: Json
}

/** How the errors of the training series are read: standardised errors are `(z - centre) / scale`. */
export type ForecastCalibration = {
  readonly centre: number
  readonly scale: number
  /** The leading rows the model cannot forecast, which are not scored. */
  readonly burnIn: number
}

/** The hyperparameters of {@link forecastResidualDetector}. */
export interface ForecastResidualHyper {
  /** The fraction of values flagged, which sets the threshold (default 0.05). */
  readonly contamination: number
  /**
   * `robust` (default) centres the standardised errors on their median and scales them by 1.4826 times their median
   * absolute deviation, which the anomalies themselves do not inflate; `model` takes the model's spread as it is.
   */
  readonly scale: 'robust' | 'model'
  /** Flag every score above this, however many, in place of the contamination fraction. */
  readonly limit?: number
  /**
   * A value scoring above this is replaced by its forecast before the next one is made, so that a spike does not raise
   * an echo after itself and does not pull the model to it (default: every value is taken in).
   */
  readonly gate?: number
  /** Leading rows not scored (default what the model needs: its states, lags or season). */
  readonly burnIn?: number
}

/** One-step forecasts of a series under a fitted model, the spread of each, and the rows before the first of them. */
interface OneStep {
  readonly forecast: Value
  readonly spread: Value
  readonly first: number
}

/** The one-step forecasts of `y` `[n]` under a fitted forecaster. A missing value (NaN) still gets a forecast. */
function oneStep(model: ForecastModel, y: Value): OneStep {
  const n = y.shape[0] as number
  const values = toFlat(y)
  switch (model.forecaster) {
    case 'timeseries/structural-forecaster': {
      const p = model.params as unknown as StructuralForecasterParams
      const m = structuralModel(p.spec, p.variances)
      const f = scalarKalmanFilter(
        toFlat(asTensor(m.F)),
        toFlat(asTensor(m.H)),
        toFlat(asTensor(m.Q)),
        toFlat(asTensor(m.R))[0] as number,
        toFlat(asTensor(m.x0)),
        toFlat(asTensor(m.P0)),
        values,
      )
      return {
        forecast: asTensor(f.predictions),
        spread: sqrt(asTensor(f.variances)),
        first: toFlat(asTensor(m.x0)).length,
      }
    }
    case 'timeseries/arima-forecaster': {
      const { fit } = model.params as unknown as ArimaForecasterParams
      const f = arimaResiduals(fit as unknown as ArimaFit, values)
      const first = n - f.innovations.length
      // The innovations start at row `first`; before it the value is its own forecast, with the spread of one error.
      const forecast = concat([slice(y, [0], [first]), sub(slice(y, [first]), asTensor(f.innovations as TensorLike))])
      const relative = concat([ones([first]), asTensor(f.relativeVariances as TensorLike)])
      return { forecast, spread: sqrt(mul(relative, fit.sigma2)), first }
    }
    case 'timeseries/ets-forecaster': {
      const p = model.params as unknown as EtsForecasterParams
      const forecast = asTensor(etsFilter(values, p.spec, p.params).fitted)
      const sigma = Math.sqrt(p.sigma2)
      return { forecast, spread: p.spec.error === 'mul' ? mul(abs(forecast), sigma) : full([n], sigma), first: 0 }
    }
    case 'timeseries/seasonal-naive': {
      const p = model.params as unknown as SeasonalNaiveParams
      // The value one season back, and the value itself in the first season.
      const forecast = concat([slice(y, [0], [Math.min(p.period, n)]), slice(y, [0], [Math.max(0, n - p.period)])])
      return { forecast, spread: full([n], p.sigma), first: p.period }
    }
    default:
      throw new OmaiError('value', `forecastResidualDetector: no one-step forecasts for ${model.forecaster}`)
  }
}

/** Whether each row is one a score is read from: past the burn-in, and not missing `[n]`. */
const counted = (y: Value, burnIn: number): Value =>
  logicalAnd(greaterEqual(arange(y.shape[0] as number), burnIn), logicalNot(isnan(y)))

/** The error of each value in model spreads: 0 before the first forecast and where the value is missing. */
function standardised(y: Value, o: OneStep, burnIn: number): Value {
  return where(logicalAnd(counted(y, burnIn), greater(o.spread, 0)), div(sub(y, o.forecast), o.spread), 0)
}

/** How far each standardised error is from the centre, in scales. */
const scoreOf = (z: Value, c: ForecastCalibration): Value => div(abs(sub(z, c.centre)), c.scale)

/** The forecasts when a value past the gate is replaced by its forecast before the next one is made. */
function gated(model: ForecastModel, y: Value, c: ForecastCalibration, gate: number): OneStep {
  const n = y.shape[0] as number
  const at = arange(n)
  let taken = y
  let out = oneStep(model, taken)
  // Each replacement changes every forecast after it, so the series is filtered again from the first value past the gate.
  for (let from = c.burnIn; from < n; ) {
    const over = logicalAnd(
      logicalAnd(greaterEqual(at, from), logicalNot(isnan(y))),
      greater(scoreOf(standardised(taken, out, c.burnIn), c), gate),
    )
    const t = toFlat(where(over, 1, 0)).indexOf(1)
    if (t < 0) break
    taken = where(equal(at, t), out.forecast, taken)
    out = oneStep(model, taken)
    from = t + 1
  }
  return out
}

/** The series of a data set or a query `[n]`, from `[n]` or `[n, 1]`: missing values are NaN. */
function seriesValues(x: TensorLike): Value {
  const t = asTensor(x, 'float64')
  if (!(t.shape.length === 1 || (t.shape.length === 2 && t.shape[1] === 1)))
    throw new OmaiError('shape', `forecastResidualDetector: expected a series, got shape [${t.shape.join(', ')}]`)
  return reshape(t, [-1])
}

/** Where the standardised errors of the training series sit and how far they spread. */
function calibrationOf(model: ForecastModel, data: LearnData, h: ForecastResidualHyper): ForecastCalibration {
  const y = seriesValues(data.x)
  const o = oneStep(model, y)
  const burnIn = h.burnIn ?? o.first
  if (h.scale === 'model' || burnIn >= (y.shape[0] as number)) return { centre: 0, scale: 1, burnIn }
  const z = slice(standardised(y, o, burnIn), [burnIn])
  const centre = quantile(z, 0.5)
  const spread = 1.4826 * quantile(abs(sub(z, centre)), 0.5)
  return { centre, scale: spread > 0 ? spread : 1, burnIn }
}

/** The scores of a series and what they were measured from. */
function scored(model: ForecastModel, c: ForecastCalibration, h: ForecastResidualHyper, y: Value) {
  const o = h.gate === undefined ? oneStep(model, y) : gated(model, y, c, h.gate)
  const scores = where(counted(y, c.burnIn), scoreOf(standardised(y, o, c.burnIn), c), 0)
  return { scores, ...o }
}

/** The fit of a forecaster, as a fit a detector can stand on. */
function fitOf(forecaster: ResidualForecaster, data: LearnData): DetectorFit<unknown, ForecastModel> {
  const name = forecaster.name
  const method =
    'method' in forecaster
      ? (forecaster.method as (data: LearnData) => Method<unknown, Config, string>)(data)
      : undefined
  // A forecaster fitted in one call is fitted in one step here too.
  if (method === undefined || method.oneCall === true)
    return inOneStep(name, () => ({
      forecaster: name,
      params: (forecaster.fit(data) as { readonly params: Json }).params,
    })) as unknown as DetectorFit<unknown, ForecastModel>
  return fromMethod(
    method,
    (s, contract: Contract<unknown>) => {
      const params = contract['model/params'] as unknown as { readonly compute: (s: unknown) => Json }
      return { forecaster: name, params: params.compute(s) }
    },
    { keepSchema: true },
  )
}

/** The channels a forecaster's own fit declares. */
const FIT_CHANNELS: Readonly<Record<string, ChannelTable<object>>> = {
  'timeseries/structural-forecaster': STRUCTURAL_FIT as ChannelTable<object>,
  'timeseries/arima-forecaster': FORECASTER_FIT as ChannelTable<object>,
  'timeseries/ets-forecaster': FORECASTER_FIT as ChannelTable<object>,
  'timeseries/seasonal-naive': {},
}

/** The type of {@link forecastResidualDetector}. */
export type ForecastResidualDetector = FittedDetector<
  ForecastResidualHyper,
  unknown,
  ForecastModel,
  ForecastCalibration,
  object,
  ForecasterFitChannels,
  ForecastResidualPredictChannels
>

/**
 * Anomaly detection by forecast errors. `fit` fits the forecaster to the series; a row's score is how many spreads its
 * value is from the forecast made before it. A query is a series from its start, filtered with the fitted parameters:
 * pass the history along with the new values.
 *
 * The anomalies are in the series the model is fitted to, and they widen the spread it learns: `scale: 'robust'` reads
 * the spread from the median error instead. A level shift raises one surprise (or, with `gate`, several) and is then
 * the new normal; for the place where the series changes, see `changePointDetector`.
 *
 * @param forecaster - A `structuralForecaster`, `arimaForecaster`, `etsForecaster` or `seasonalNaive`, unfitted.
 * @param hyper - `contamination`, `scale`, `limit`, `gate`, `burnIn`.
 * @returns The estimator, of kind `outlier`, over a series.
 * @throws OmaiError `value` for another forecaster or a bad knob.
 * @index estimator Anomalies in a series from forecast or filter errors.
 * @example
 * ```ts
 * import { forecastResidualDetector } from 'omai-engine/anomaly'
 * import { seasonalNaive } from 'omai-engine/timeseries'
 * // A weekly pattern with one value out of it.
 * const x = [1, 2, 3, 1, 2, 3, 1, 2, 9, 1, 2, 3, 1, 2, 3, 1, 2, 3]
 * const fitted = forecastResidualDetector(seasonalNaive({ period: 3 }), { limit: 2, gate: 2, scale: 'model' }).fit({ x })
 * Array.from(fitted.predict(x).data).indexOf(-1) // => 8
 * ```
 */
export function forecastResidualDetector(
  forecaster: ResidualForecaster,
  hyper: Partial<ForecastResidualHyper> = {},
): ForecastResidualDetector {
  if (FIT_CHANNELS[forecaster.name] === undefined)
    throw new OmaiError('value', `forecastResidualDetector: no one-step forecasts for ${forecaster.name}`)
  const full: ForecastResidualHyper = { contamination: 0.05, scale: 'robust', ...hyper }
  for (const knob of ['limit', 'gate'] as const) {
    const v = full[knob]
    if (v !== undefined && !(v > 0))
      throw new OmaiError('value', `forecastResidualDetector: ${knob} must be positive, got ${v}`)
  }
  return fittedDetector<
    ForecastResidualHyper,
    unknown,
    ForecastModel,
    ForecastCalibration,
    object,
    ForecasterFitChannels,
    ForecastResidualPredictChannels
  >(
    {
      name: 'forecast-residual-detector',
      defaults: full,
      hyperSpace: (h) =>
        dict({
          contamination: real(0.001, 0.5, { default: h.contamination }),
          scale: choice(['robust', 'model'], { default: h.scale, label: 'error scale' }),
        }),
      channels: {
        fit: FIT_CHANNELS[forecaster.name] as ChannelTable<ForecasterFitChannels>,
        predict: FORECAST_RESIDUAL_PREDICT,
      },
      fit: (data) => fitOf(forecaster, data),
      // The cap the forecaster's own fit runs under.
      maxSteps: () =>
        (forecaster as { readonly hyper?: { readonly maxIterations?: number } }).hyper?.maxIterations ?? 100,
      features: () => 1,
      calibrate: calibrationOf,
      score: (model, calibration, h) => (x: TensorLike, step: Steps) => {
        const read = step('filter', () => {
          const y = seriesValues(x)
          return { y, ...scored(model, calibration, h, y) }
        })
        const scores = step('score', () => toFlat(read().scores))
        return {
          scores,
          channels: {
            'query/forecast': step('forecast', () => read().forecast as Tensor<'float64'>),
            'query/spread': step('spread', () => read().spread as Tensor<'float64'>),
            'query/residual': step('residual', () => {
              const { y, forecast } = read()
              return where(isnan(y), 0, sub(y, forecast)) as Tensor<'float64'>
            }),
          },
        }
      },
      threshold: (_model, calibration, scores, h) =>
        h.limit ?? contaminationThreshold(scores.slice(calibration.burnIn), h.contamination),
      evidence: (model, calibration, data, h) => ({
        name: 'forecast',
        values: toFlat(scored(model, calibration, h, seriesValues(data.x)).forecast),
      }),
    },
    full,
  )
}
