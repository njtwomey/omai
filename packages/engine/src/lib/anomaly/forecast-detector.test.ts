import { describe, expect, it } from 'vitest'
import { filtering } from '../dynamics/index.ts'
import { averagePrecisionScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { asTensor, type Tensor, toFlat } from '../tensor/index.ts'
import {
  arimaForecaster,
  arimaResiduals,
  etsFilter,
  etsForecaster,
  seasonalNaive,
  structuralForecaster,
  structuralModel,
} from '../timeseries/index.ts'
import { forecastResidualDetector } from './forecast-detector.ts'

const SPIKES: readonly (readonly [number, number])[] = [
  [40, 3],
  [77, -2.5],
  [110, 2.2],
  [151, -3],
  [190, 2],
  [215, -2],
]

/** Twenty years of months with a trend and a season, and six values pushed out of line. */
function series(): { readonly x: number[]; readonly y: number[] } {
  const noise = toFlat(normal(key(1), [240]))
  const x = Array.from(noise, (e, t) => 10 + 0.02 * t + 3 * Math.sin((2 * Math.PI * t) / 12) + 0.3 * e)
  for (const [t, size] of SPIKES) x[t] = (x[t] as number) + size
  return { x, y: x.map((_, t) => (SPIKES.some(([s]) => s === t) ? 1 : 0)) }
}

const forecasters = {
  structural: () => structuralForecaster({ trend: 'local-linear', seasonal: 'dummy', period: 12 }),
  arima: () => arimaForecaster({ order: [1, 0, 0], seasonalOrder: [0, 1, 1], period: 12 }),
  ets: () => etsForecaster({ seasonal: 'add', period: 12 }),
}

const flagged = (labels: Tensor): number[] => Array.from(toFlat(labels)).flatMap((v, t) => (v === -1 ? [t] : []))

describe('anomalies from forecast errors', () => {
  const { x, y } = series()
  const precision = (scores: Tensor): number => averagePrecisionScore(y, scores).estimate.value

  for (const [name, make] of Object.entries(forecasters))
    it(`finds the planted values with the ${name} forecaster, which distance from the mean does not`, () => {
      const fitted = forecastResidualDetector(make(), { contamination: 0.025 }).fit({ x }, { key: key(0) })
      const mean = x.reduce((a, v) => a + v, 0) / x.length
      expect(precision(asTensor(x.map((v) => Math.abs(v - mean))) as Tensor)).toBeLessThan(0.2)
      expect(precision(fitted.anomalyScores(x))).toBe(1)
      expect(flagged(fitted.predict(x))).toEqual(SPIKES.map(([t]) => t))
    })

  it('is better than the seasonal naive rule, which a gate keeps from raising echoes', () => {
    const plain = forecastResidualDetector(seasonalNaive({ period: 12 })).fit({ x })
    const gated = forecastResidualDetector(seasonalNaive({ period: 12 }), { gate: 4 }).fit({ x })
    expect(precision(plain.anomalyScores(x))).toBeLessThan(0.6)
    expect(precision(gated.anomalyScores(x))).toBeGreaterThan(precision(plain.anomalyScores(x)) + 0.2)
  })

  it('reads the forecasts of the Kalman filter of the structural model', () => {
    const estimator = forecasters.structural()
    const fitted = forecastResidualDetector(estimator)
      .withObservables({ predict: 'all' })
      .fit({ x }, { key: key(0) })
    const { params } = estimator.fit({ x }, { key: key(0) })
    const m = structuralModel(params.spec, params.variances)
    const reference = filtering.kalmanFilter(m, asTensor(x.map((v) => [v])))
    const predicted = asTensor(reference.predictedMeans)
    const h = toFlat(asTensor(m.H))
    const want = x.map((_, t) => h.reduce((s, v, i) => s + v * (toFlat(predicted)[t * h.length + i] as number), 0))
    const got = toFlat(fitted.query(x).observed['query/forecast'] as Tensor)
    // The first year starts from a diffuse state, where two filters round differently.
    for (let t = 14; t < x.length; t++) expect(got[t]).toBeCloseTo(want[t] as number, 6)
  })

  it('reads the errors of ARIMA and exponential smoothing as their own functions give them', () => {
    const arima = forecasters.arima()
    const a = forecastResidualDetector(arima)
      .withObservables({ predict: 'all' })
      .fit({ x }, { key: key(0) })
    const innovations = arimaResiduals(arima.fit({ x }, { key: key(0) }).params.fit as never, x).innovations
    const residual = toFlat(a.query(x).observed['query/residual'] as Tensor)
    for (const [i, v] of innovations.entries()) expect(residual[x.length - innovations.length + i]).toBeCloseTo(v, 12)
    const ets = forecasters.ets()
    const e = forecastResidualDetector(ets)
      .withObservables({ predict: 'all' })
      .fit({ x }, { key: key(0) })
    const { params } = ets.fit({ x }, { key: key(0) })
    const want = etsFilter(x, params.spec, params.params).fitted
    expect(toFlat(e.query(x).observed['query/forecast'] as Tensor)).toEqual(Array.from(want))
  })

  for (const [name, make] of Object.entries(forecasters))
    it(`holds the parameters the ${name} forecaster fits on its own`, () => {
      const fitted = forecastResidualDetector(make()).fit({ x }, { key: key(0) })
      const alone = make().fit({ x }, { key: key(0) }).params
      expect(fitted.params.model.params).toEqual(JSON.parse(JSON.stringify(alone)))
    })

  it('scores a missing value 0 with the structural model, and takes a limit in spreads', () => {
    const gappy = x.map((v, t) => (t === 100 ? Number.NaN : v))
    const estimator = forecasters.structural()
    const fitted = forecastResidualDetector(estimator, { limit: 5, scale: 'model' }).fit({ x }, { key: key(0) })
    expect(fitted.params.threshold).toBe(5)
    const scores = toFlat(fitted.anomalyScores(gappy))
    expect(scores[100]).toBe(0)
    expect(scores.every((v) => Number.isFinite(v))).toBe(true)
  })

  it('steps through the fit of the forecaster, and a revived detector says the same', () => {
    const estimator = forecastResidualDetector(forecasters.arima())
    const session = estimator.session({ x }, { key: key(0), logs: 'all' })
    session.advance()
    const paths = new Set(session.run().events.map((e) => (e.type === 'metric' || e.type === 'tensor' ? e.name : '')))
    for (const path of ['solver/logLikelihood', 'detector/threshold', 'detector/scores']) expect(paths).toContain(path)
    const fitted = estimator.fit({ x }, { key: key(0) })
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.anomalyScores(x))).toEqual(toFlat(fitted.anomalyScores(x)))
  })

  it('refuses what has no one-step forecast, and data that is not a series', () => {
    expect(() => forecastResidualDetector({ name: 'timeseries/theta-forecaster' } as never)).toThrow(/one-step/)
    expect(() => forecastResidualDetector(seasonalNaive(), { gate: 0 })).toThrow(/gate/)
    const rows = x.slice(0, 20).map((v) => [v, v])
    expect(() => forecastResidualDetector(seasonalNaive()).fit({ x: rows })).toThrow(/series/)
  })
})
