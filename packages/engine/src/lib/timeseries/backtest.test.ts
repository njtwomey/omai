import { describe, expect, it } from 'vitest'
import { airPassengers } from '../datasets/index.ts'
import { kFold, timeSeriesSplit } from '../learn/model-selection/index.ts'
import { add, arange, type Tensor, toFlat } from '../tensor/index.ts'
import { observedRun, recorder, runAlgorithm, runTree } from '../trace/index.ts'
import { backtest, backtestAlgorithm, backtestChannels, backtestResult, type Forecaster } from './backtest.ts'
import { arimaForecaster, etsForecaster, seasonalNaive } from './forecasters.ts'
import { etsFit, smoothingModels } from './smoothing.ts'

/** A forecaster that keeps what it was fitted to and forecasts h for h steps ahead. */
function spy(seen: number[][]): Forecaster {
  return {
    fit: ({ x }) => {
      seen.push([...toFlat(x as ReturnType<typeof arange>)])
      return { forecast: (horizon) => ({ mean: add(arange(0, horizon), 1) as Tensor<'float64'> }) }
    },
  }
}

const x = [...toFlat(arange(0, 20))]

describe('backtest', () => {
  it('fits each fold to the values before the ones it is scored on, and no others', () => {
    const seen: number[][] = []
    const { folds } = backtest({ spy: spy(seen) }, x, timeSeriesSplit(3))
    expect(seen.map((s) => s.length)).toEqual([5, 10, 15])
    for (const [i, fold] of folds.entries()) {
      expect(seen[i]).toEqual(x.slice(0, fold.trainEnd))
      expect(Math.min(...fold.test)).toBeGreaterThanOrEqual(fold.trainEnd)
      expect(fold.trainSize).toBe(seen[i]?.length)
    }
  })

  it('forecasts across a gap and scores only the test rows', () => {
    const { folds } = backtest({ spy: spy([]) }, x, timeSeriesSplit(2, { testSize: 3, gap: 2 }))
    expect(folds.map((f) => [f.trainEnd, f.test])).toEqual([
      [12, [14, 15, 16]],
      [15, [17, 18, 19]],
    ])
    expect(folds.map((f) => [...toFlat(f.forecast)])).toEqual([
      [3, 4, 5],
      [3, 4, 5],
    ])
    // The values are 14, 15, 16 and the forecasts 3, 4, 5.
    expect(folds[0]?.mae).toBe(11)
  })

  it('steps one fit at a time, and every channel is what the result says', () => {
    const forecasters = { last: seasonalNaive(), pair: seasonalNaive({ period: 2 }) }
    const algorithm = () => backtestAlgorithm(forecasters, x, timeSeriesSplit(3))
    const first = runAlgorithm(algorithm(), { maxSteps: 1 })
    expect([first.steps, first.state.records.map((r) => [r.name, r.fold])]).toEqual([1, [['last', 0]]])
    expect(backtestResult(first.state).scores[1]?.mae).toBeNaN()
    const { observed, state } = observedRun(algorithm(), backtestChannels, 'all', { maxSteps: 100 })
    const whole = backtest(forecasters, x, timeSeriesSplit(3))
    expect(backtestResult(state).scores).toEqual(whole.scores)
    expect(observed['backtest/forecaster'].values).toEqual(whole.folds.map((f) => f.name))
    expect(toFlat(observed['backtest/mae'].values)).toEqual(whole.folds.map((f) => f.mae))
    expect(observed['backtest/forecast'].values.map((v) => toFlat(v))).toEqual(
      whole.folds.map((f) => [...toFlat(f.forecast)]),
    )
    expect(toFlat(observed['backtest/actual'].values.at(-1) as Tensor)).toEqual([...(whole.folds.at(-1)?.test ?? [])])
    // The running mean after the last fit of a forecaster is its score.
    expect(observed['backtest/meanAbsoluteError/*'].values.at(-1)).toEqual({ pair: whole.scores[1]?.mae })
  })

  it('hands each fit the run of the backtest to record under', () => {
    const tape = recorder()
    const solving: Forecaster = {
      fit: (data, options) => {
        etsFit(toFlat(data.x as Tensor), smoothingModels['simple'] as never, {
          ...(options?.parent === undefined ? {} : { parent: options.parent }),
        })
        return seasonalNaive().fit(data)
      },
    }
    backtest({ solving }, x, timeSeriesSplit(2), { tracer: tape })
    const [root] = runTree(tape.run())
    expect(root?.run.name).toBe('timeseries/backtest')
    expect(root?.children.map((c) => c.run.name)).toEqual(['ets-fit', 'ets-fit'])
  })

  it('refuses a splitter that trains on the future', () => {
    expect(() => backtest({ naive: seasonalNaive() }, x, kFold(4))).toThrow('backtest')
    expect(() => backtest({}, x)).toThrow('no forecaster')
  })

  it('ranks the forecasters on the airline passengers', () => {
    const { scores, folds } = backtest(
      {
        naive: seasonalNaive(),
        seasonal: seasonalNaive({ period: 12 }),
        ets: etsForecaster({ seasonal: 'add' }),
        arima: arimaForecaster({ order: [0, 1, 1], seasonalOrder: [0, 1, 1], period: 12 }),
      },
      airPassengers(),
      timeSeriesSplit(5, { testSize: 12 }),
    )
    const mase = Object.fromEntries(scores.map((s) => [s.name, s.mase]))
    expect(folds).toHaveLength(20)
    expect(mase['seasonal']).toBeLessThan(mase['naive'] ?? 0)
    expect(mase['ets']).toBeLessThan(mase['seasonal'] ?? 0)
    expect(mase['arima']).toBeLessThan(mase['seasonal'] ?? 0)
  })

  it('scores a first fold shorter than the seasonal ARIMA can estimate from', () => {
    // timeSeriesSplit(5) leaves 24 values to the first fit of the airline model: 11 after differencing.
    const airline = arimaForecaster({ order: [0, 1, 1], seasonalOrder: [0, 1, 1], period: 12 })
    const { folds } = backtest({ airline }, airPassengers())
    expect(folds[0]?.trainSize).toBe(24)
    expect(folds.every((f) => Number.isFinite(f.mae))).toBe(true)
  })
})
