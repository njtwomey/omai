/**
 * Example "Choosing a forecaster, fold by fold": an ARIMA whose orders are searched for, and a
 * backtest that compares it with exponential smoothing (its structure also searched for), Theta and
 * the seasonal naive forecast on a seasonal series whose parts are known.
 *
 * The series is a linear trend, a seasonal pattern of period 12 and AR(1) noise
 * (`seasonalSeries`). First the automatic ARIMA is run as a session, one candidate model a step,
 * and its tape gives the criterion of every model it tried and the best so far. The model it
 * chooses is checked against the truth: the drift it finds against the trend per step, its AR
 * coefficient against that of the noise. Then the backtest runs as an algorithm, one forecaster on
 * one fold a step (four folds of a year each, every fit on the past alone), and the tape gives each
 * forecaster's mean absolute error as it is built up. The noise-free signal (trend plus season),
 * which the truth holds, is the floor no forecaster can be expected to beat.
 */
import { generate } from 'omai-engine/data'
import { seasonalSeries } from 'omai-engine/datasets'
import { timeSeriesSplit } from 'omai-engine/learn/model-selection'
import { key } from 'omai-engine/random'
import { abs, add, asTensor, isTensor, item, mean, reshape, slice, sub, toFlat } from 'omai-engine/tensor'
import {
  autoArimaForecaster,
  autoEtsForecaster,
  backtestAlgorithm,
  backtestResult,
  seasonalNaive,
  thetaForecaster,
} from 'omai-engine/timeseries'
import { metricSeries, recorder, runAlgorithm } from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Outcome } from '../../_shared/contract.ts'
import { Figure, Panel } from '../../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'Choosing a forecaster, fold by fold',
  summary: 'Automatic ARIMA as a session, then a stepped backtest against ETS, Theta and the seasonal naive forecast.',
  readme: false,
  alt: 'A seasonal series with the forecasts of the last fold, the criterion of every ARIMA model tried, and the running mean absolute error of four forecasters by backtest step',
}

const PERIOD = 12
const FOLDS = 4

interface Result {
  readonly y: number[]
  readonly signal: number[]
  /** The forecasts of the last fold, by forecaster, from row `lastStart` on. */
  readonly lastStart: number
  readonly last: Readonly<Record<string, number[]>>
  /** The criterion of each model the ARIMA search tried, and the best so far. */
  readonly criterion: number[]
  readonly best: number[]
  /** The running mean absolute error of each forecaster, at the backtest steps where it was fitted. */
  readonly running: Readonly<Record<string, { steps: number[]; values: number[] }>>
  /** The mean absolute error of the noise-free signal over the rows the folds score. */
  readonly floor: number
  readonly steps: number
}

export function run(): Outcome<Result> {
  const { data, truth } = generate(seasonalSeries, { knobs: { n: 120, period: PERIOD }, key: key(0) })
  // the values are a column [n, 1]: as a vector, so they line up with the truth's parts
  const y = reshape(asTensor(data.values), [-1])
  // the truth's parts are untyped (unknown): checked to be tensors before use
  const trend = truth.latents?.['trend']
  const seasonal = truth.latents?.['seasonal']
  if (!isTensor(trend) || !isTensor(seasonal)) throw new Error('forecast-search: the truth has no trend or season')
  const signal = add(trend, seasonal)

  // the ARIMA search, one candidate model a step, with its criterion recorded
  const arima = autoArimaForecaster({ period: PERIOD, maxP: 2, maxQ: 2, maxSeasonalP: 1, maxSeasonalQ: 1 })
  const watched = arima.withObservables({
    fit: { 'search/model': true, 'search/criterion': true, 'search/bestCriterion': true },
  })
  const search = watched.session({ x: y }, { key: key(1), past: false })
  search.advance()
  const chosen = search.fittedAt(search.t)
  const criterion = toFlat(chosen.observed['search/criterion'].values)
  const best = toFlat(chosen.observed['search/bestCriterion'].values)
  const fit = chosen.params.fit

  // the backtest: each step fits one forecaster to the past of one fold and scores the next year
  const forecasters = {
    arima,
    ets: autoEtsForecaster({ period: PERIOD }),
    theta: thetaForecaster({ period: PERIOD }),
    naive: seasonalNaive({ period: PERIOD }),
  }
  const splitter = timeSeriesSplit(FOLDS, { testSize: PERIOD })
  const tape = recorder()
  const backtest = runAlgorithm(backtestAlgorithm(forecasters, data, splitter, { key: key(2) }), {
    maxSteps: 100,
    tracer: tape,
  })
  const trace = tape.run()
  const names = Object.keys(forecasters)
  const running = Object.fromEntries(
    names.map((name) => [name, metricSeries(trace, `backtest/meanAbsoluteError/${name}`)]),
  )
  const { scores, folds } = backtestResult(backtest.state)
  const lastFold = FOLDS - 1
  const lastStart = 120 - PERIOD
  const last = Object.fromEntries(folds.filter((f) => f.fold === lastFold).map((f) => [f.name, toFlat(f.forecast)]))
  // the noise-free signal scored as a forecast on the rows the folds score
  const scored = 120 - FOLDS * PERIOD
  const floor = item(mean(abs(sub(slice(y, [scored], [120]), slice(signal, [scored], [120])))))

  const fmt = (v: number): string => v.toFixed(3)
  const table = scores.map((s) => `${s.name} ${fmt(s.mae)} (MASE ${fmt(s.mase)})`).join(', ')
  const notes = [
    `auto ARIMA tried ${criterion.length} models in ${search.t} steps (${search.status}); ` +
      `chose ${chosen.params.chosen}`,
    `its drift ${fmt(fit.regression[0] ?? Number.NaN)} per step (true trend ${truth.extra?.['slope']}), ` +
      `AR ${fmt(fit.ar[0] ?? Number.NaN)} (noise AR ${truth.extra?.['phi']}), ` +
      `seasonal MA ${fmt(fit.seasonalMa[0] ?? Number.NaN)}`,
    `backtest, ${backtest.steps} fits (${backtest.status}); mean absolute error: ${table}`,
    `the noise-free signal scores ${fmt(floor)} on the same rows`,
  ]
  return {
    result: {
      y: toFlat(y),
      signal: toFlat(signal),
      lastStart,
      last,
      criterion,
      best,
      running,
      floor,
      steps: backtest.steps,
    },
    tapes: { search, backtest: trace },
    notes,
  }
}

/** A panel's figure, 340 high, with room on the left for the tick labels. */
function frame(width: number, mode: Mode) {
  return figure({ width, height: 340, mode, padding: { top: 30, right: 14, bottom: 46, left: 56 } })
}

const COLOURS: Readonly<Record<string, string>> = { arima: 'tab0', ets: 'tab1', theta: 'tab2', naive: 'tab4' }

export function View({ result, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const rows = result.y.map((_, t) => t)
  const ahead = (values: number[]) => values.map((_, h) => result.lastStart + h)
  const forecasts = Object.entries(result.last).map(([name, values]) => ({
    x: ahead(values),
    y: values,
    name,
    colour: COLOURS[name] ?? 'tab5',
    width: 2,
  }))
  const series = cartesian(
    [
      lines(
        [
          { x: rows, y: result.y, name: 'series', colour: 'muted' },
          { x: rows, y: result.signal, name: 'truth', colour: 'fg', dash: 'dashed' },
          ...forecasts,
        ],
        { mode },
      ),
    ],
    { mode, figure: frame(420, mode), x: { label: 'step' }, y: { label: 'value' }, legend: true },
  )
  const tried = result.criterion.map((_, i) => i + 1)
  const finite = result.criterion.filter((v) => Number.isFinite(v))
  const search = cartesian(
    [
      points([{ x: tried, y: result.criterion, name: 'model tried', size: 7 }], { mode }),
      lines([{ x: tried, y: result.best, name: 'best so far', colour: 'tab3', width: 2 }], { mode }),
    ],
    {
      mode,
      figure: frame(320, mode),
      x: { label: 'model (search step)' },
      y: { label: 'AICc', limits: [Math.min(...finite) - 5, Math.max(...finite) + 5] },
      legend: true,
    },
  )
  const curves = Object.entries(result.running).map(([name, s]) => ({
    x: s.steps,
    y: s.values,
    name,
    colour: COLOURS[name] ?? 'tab5',
    markers: true,
  }))
  const floor = {
    x: [1, result.steps],
    y: [result.floor, result.floor],
    name: 'truth',
    colour: 'fg',
    dash: 'dashed' as const,
  }
  const errors = cartesian([lines([...curves, floor], { mode })], {
    mode,
    figure: frame(340, mode),
    x: { label: 'backtest step (one fit)' },
    y: { label: 'mean absolute error so far', limits: [0, Math.max(...curves.flatMap((c) => c.y)) * 1.1] },
    legend: true,
  })
  return (
    <Figure width={1080} height={370} title={meta.alt} mode={mode}>
      <Panel x={0} width={420} height={340} title="the series and the last fold's forecasts" still={series} />
      <Panel x={420} width={320} height={340} title="the ARIMA search" still={search} />
      <Panel x={740} width={340} height={340} title="the backtest, step by step" still={errors} />
    </Figure>
  )
}
