/**
 * Anomalies in a series as surprises to a forecaster: a model of the series predicts each value from the ones before it,
 * and a value far from its prediction, against the spread the model or the other errors lead one to expect, is flagged.
 * `forecastResidualDetector` puts a forecaster of `timeseries` behind the detector verbs: the structural model (its
 * Kalman filter gives the forecasts and their spreads), ARIMA, exponential smoothing, or the seasonal naive rule as the
 * baseline. The fit is the forecaster's own, stepped and watched as it is there.
 */

import { type Json, OmaiError } from '../base/index.ts'
import type { LearnData } from '../learn/index.ts'
import { choice, dict, real } from '../space/index.ts'
import { quantile } from '../stats/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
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
import { vector } from './_chains.ts'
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
  readonly forecast: Float64Array
  readonly spread: Float64Array
  readonly first: number
}

/** The one-step forecasts of `y` under a fitted forecaster. A missing value (NaN) still gets a forecast. */
function oneStep(model: ForecastModel, y: Float64Array): OneStep {
  const n = y.length
  const forecast = new Float64Array(n)
  const spread = new Float64Array(n)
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
        y,
      )
      forecast.set(f.predictions)
      for (let t = 0; t < n; t++) spread[t] = Math.sqrt(f.variances[t] as number)
      return { forecast, spread, first: toFlat(asTensor(m.x0)).length }
    }
    case 'timeseries/arima-forecaster': {
      const { fit } = model.params as unknown as ArimaForecasterParams
      const f = arimaResiduals(fit as unknown as ArimaFit, y)
      const first = n - f.innovations.length
      for (let t = 0; t < n; t++) {
        const i = t - first
        forecast[t] = i < 0 ? (y[t] as number) : (y[t] as number) - (f.innovations[i] as number)
        spread[t] = Math.sqrt(fit.sigma2 * (i < 0 ? 1 : (f.relativeVariances[i] as number)))
      }
      return { forecast, spread, first }
    }
    case 'timeseries/ets-forecaster': {
      const p = model.params as unknown as EtsForecasterParams
      const f = etsFilter(y, p.spec, p.params)
      forecast.set(f.fitted)
      const sigma = Math.sqrt(p.sigma2)
      for (let t = 0; t < n; t++) spread[t] = p.spec.error === 'mul' ? sigma * Math.abs(f.fitted[t] as number) : sigma
      return { forecast, spread, first: 0 }
    }
    case 'timeseries/seasonal-naive': {
      const p = model.params as unknown as SeasonalNaiveParams
      for (let t = 0; t < n; t++) forecast[t] = y[t < p.period ? t : t - p.period] as number
      spread.fill(p.sigma)
      return { forecast, spread, first: p.period }
    }
    default:
      throw new OmaiError('value', `forecastResidualDetector: no one-step forecasts for ${model.forecaster}`)
  }
}

/** The error of each value in model spreads: 0 before the first forecast and where the value is missing. */
function standardised(y: Float64Array, o: OneStep, burnIn: number): Float64Array {
  return y.map((v, t) => {
    const s = o.spread[t] as number
    return t < burnIn || Number.isNaN(v) || !(s > 0) ? 0 : (v - (o.forecast[t] as number)) / s
  })
}

const scoreOf = (z: number, c: ForecastCalibration): number => Math.abs(z - c.centre) / c.scale

/** The forecasts when a value past the gate is replaced by its forecast before the next one is made. */
function gated(model: ForecastModel, y: Float64Array, c: ForecastCalibration, gate: number): OneStep {
  const taken = y.slice()
  let out = oneStep(model, taken)
  // Each replacement changes every forecast after it, so the series is filtered again from the first value past the gate.
  for (let from = c.burnIn; from < y.length; ) {
    const z = standardised(taken, out, c.burnIn)
    let t = from
    while (t < y.length && (Number.isNaN(y[t] as number) || scoreOf(z[t] as number, c) <= gate)) t++
    if (t === y.length) break
    taken[t] = out.forecast[t] as number
    out = oneStep(model, taken)
    from = t + 1
  }
  return out
}

/** The series of a data set or a query: `[n]` or `[n, 1]`, missing values as NaN. */
function seriesValues(x: TensorLike): Float64Array {
  const t = asTensor(x, 'float64')
  if (!(t.shape.length === 1 || (t.shape.length === 2 && t.shape[1] === 1)))
    throw new OmaiError('shape', `forecastResidualDetector: expected a series, got shape [${t.shape.join(', ')}]`)
  return Float64Array.from(toFlat(t))
}

const median = (values: ArrayLike<number>): number => quantile(vector(values), 0.5)

/** Where the standardised errors of the training series sit and how far they spread. */
function calibrationOf(model: ForecastModel, data: LearnData, h: ForecastResidualHyper): ForecastCalibration {
  const y = seriesValues(data.x)
  const o = oneStep(model, y)
  const burnIn = h.burnIn ?? o.first
  if (h.scale === 'model') return { centre: 0, scale: 1, burnIn }
  const z = standardised(y, o, burnIn).subarray(burnIn)
  if (z.length === 0) return { centre: 0, scale: 1, burnIn }
  const centre = median(z)
  const spread = 1.4826 * median(z.map((v) => Math.abs(v - centre)))
  return { centre, scale: spread > 0 ? spread : 1, burnIn }
}

/** The scores of a series and what they were measured from. */
function scored(model: ForecastModel, c: ForecastCalibration, h: ForecastResidualHyper, y: Float64Array) {
  const o = h.gate === undefined ? oneStep(model, y) : gated(model, y, c, h.gate)
  const z = standardised(y, o, c.burnIn)
  const scores = Array.from(z, (v, t) => (t < c.burnIn || Number.isNaN(y[t] as number) ? 0 : scoreOf(v, c)))
  return { scores, ...o }
}

/** The fit of a forecaster, as a fit a detector can stand on. */
function fitOf(forecaster: ResidualForecaster, data: LearnData): DetectorFit<unknown, ForecastModel> {
  const name = forecaster.name
  if (!('method' in forecaster))
    return inOneStep(name, () => ({
      forecaster: name,
      params: (forecaster.fit(data) as { readonly params: Json }).params,
    })) as unknown as DetectorFit<unknown, ForecastModel>
  const method = (forecaster.method as (data: LearnData) => Method<unknown, Config, string>)(data)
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
        const scores = step('score', () => read().scores)
        return {
          scores,
          channels: {
            'query/forecast': step('forecast', () => vector(read().forecast)),
            'query/spread': step('spread', () => vector(read().spread)),
            'query/residual': step('residual', () => {
              const { y, forecast } = read()
              return vector(y.map((v, t) => (Number.isNaN(v) ? 0 : v - (forecast[t] as number))))
            }),
          },
        }
      },
      threshold: (_model, calibration, scores, h) =>
        h.limit ?? contaminationThreshold(scores.slice(calibration.burnIn), h.contamination),
      evidence: (model, calibration, data, h) => ({
        name: 'forecast',
        values: Array.from(scored(model, calibration, h, seriesValues(data.x)).forecast),
      }),
    },
    full,
  )
}
