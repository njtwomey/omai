/**
 * Example "Bayesian trees and their uncertainty": Bayesian additive regression trees (BART) on
 * Friedman's first function, run as a session, with the sampler watched sweep by sweep and the
 * posterior checked against the function the data came from.
 *
 * Friedman's function uses five of the ten features (`friedman1`, noise of standard deviation 1),
 * and its truth holds the function, the noise and which features matter. BART is a sum of 50 small
 * trees whose posterior is sampled by backfitting: 100 sweeps of burn-in, then 50 kept draws. The
 * tape gives, every sweep, the noise standard deviation the sampler holds (it should settle near
 * the true 1), the error of the sum of trees on the training rows, and the share of the splits
 * that use each feature (it should go to the five that matter). Four chains run side by side, 50
 * kept draws each, and R-hat and the effective sample size of the noise say whether they agree.
 * On 300 fresh rows the posterior mean is compared with the true function, the 90% credible
 * intervals are checked for how often they hold it, and a random forest is the baseline.
 */
import { generate } from 'omai-engine/data'
import { friedman1 } from 'omai-engine/datasets'
import { bart, randomForestRegressor } from 'omai-engine/ensembles'
import { key } from 'omai-engine/random'
import { abs, item, lessEqual, mean, mul, slice, square, sub, toFlat, type Value } from 'omai-engine/tensor'
import { barChart, cartesian, lines, points, segments } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Outcome } from '../../_shared/contract.ts'
import { Figure, Panel } from '../../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'Bayesian trees and their uncertainty',
  summary: 'BART on Friedman 1 as a session: the noise and the split shares by sweep, and credible intervals checked.',
  readme: false,
  alt: 'The noise standard deviation and training error of a BART sampler by sweep, the share of splits on each feature at the end, and the posterior mean with 90% intervals against the true function on fresh rows',
}

const BURN = 100
const DRAWS = 50
const SHOWN = 60

interface Result {
  readonly sigma: number[]
  readonly rmse: number[]
  readonly noise: number
  readonly split: number[]
  readonly relevant: number[]
  /** The first rows of the fresh ones: the true function, the posterior mean and its interval. */
  readonly truth: number[]
  readonly predicted: number[]
  readonly lower: number[]
  readonly upper: number[]
}

/** The root mean squared difference of two vectors. */
const rms = (a: Value, b: Value): number => Math.sqrt(item(mean(square(sub(a, b)))))

export function run(): Outcome<Result> {
  const { data, truth } = generate(friedman1, { knobs: { n: 200, noise: 1 }, key: key(0) })
  const fresh = generate(friedman1, { knobs: { n: 300, noise: 1 }, key: key(5) }).data
  const f = truth.regressionFunction
  if (f === undefined) throw new Error('bart-uncertainty: the dataset has no regression function')
  const target = f(fresh.x)

  // the sampler with its noise, training error and split shares recorded every sweep
  const model = bart({ trees: 50, burn: BURN, draws: DRAWS }).withObservables({
    fit: { 'bart/sigma': true, 'solver/rmse': true, 'bart/splitShare': true, 'bart/rhat': true, 'bart/ess': true },
  })
  // no checkpoints: the state holds every kept draw, so a checkpoint a few sweeps would be large;
  // an earlier sweep is the run replayed from its start
  const session = model.session(data, { key: key(1), past: false })
  session.advance()
  const fitted = session.fittedAt(session.t)
  const sigma = toFlat(fitted.observed['bart/sigma'].values)
  const rmse = toFlat(fitted.observed['solver/rmse'].values)
  const shares = fitted.observed['bart/splitShare'].values.at(-1)
  const split = shares === undefined ? [] : toFlat(shares)

  // the posterior on fresh rows: its mean against the true function, and its 90% intervals
  const { mean: predicted, std } = fitted.predictWithStd(fresh.x)
  const half = mul(std, 1.645)
  const held = item(mean(lessEqual(abs(sub(target, predicted)), half)))
  // the model at the end of burn-in, before any draw was kept, for comparison
  const burnt = session.fittedAt(BURN)
  // whether the four chains agree: R-hat and the effective sample size of the noise at the end
  const rhat = toFlat(fitted.observed['bart/rhat'].values).at(-1) ?? Number.NaN
  const ess = toFlat(fitted.observed['bart/ess'].values).at(-1) ?? Number.NaN
  const forest = randomForestRegressor({ nEstimators: 100 }).fit(data, { key: key(2) })
  const relevant = (truth.relevantFeatures ?? []) as number[]
  const onRelevant = relevant.reduce((total, j) => total + (split[j] ?? 0), 0)
  const fmt = (v: number): string => v.toFixed(3)
  const notes = [
    `${session.t} sweeps (${session.status}); noise sd at the end ${fmt(sigma.at(-1) ?? Number.NaN)}, ` +
      `mean of the kept draws ${fmt(item(mean(fitted.sigmaTrace)))} (true ${truth.noiseScale})`,
    `share of the last sweep's splits on the relevant features ${relevant.join(', ')}: ${fmt(onRelevant)}`,
    `error against the true function on 300 fresh rows: BART ${fmt(rms(predicted, target))}, ` +
      `BART after burn-in only ${fmt(rms(burnt.predict(fresh.x), target))}, ` +
      `random forest ${fmt(rms(forest.predict(fresh.x), target))}`,
    `the 90% credible interval holds the true function on ${fmt(held)} of the fresh rows`,
    `R-hat of the noise over the four chains ${fmt(rhat)}, effective sample size ${ess.toFixed(0)} ` +
      `of their ${toFlat(fitted.sigmaTrace).length} draws; posterior sd of the function ${fmt(item(mean(std)))}`,
  ]
  const first = (v: Value): number[] => toFlat(slice(v, [0], [SHOWN]))
  return {
    result: {
      sigma,
      rmse,
      noise: Number(truth.noiseScale),
      split,
      relevant,
      truth: first(target),
      predicted: first(predicted),
      lower: first(sub(predicted, half)),
      upper: first(sub(predicted, mul(half, -1))),
    },
    tapes: { session },
    notes,
  }
}

/** A panel's figure, 340 high, with room on the left for the tick labels. */
function frame(width: number, mode: Mode) {
  return figure({ width, height: 340, mode, padding: { top: 30, right: 14, bottom: 46, left: 56 } })
}

export function View({ result, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const sweeps = result.sigma.map((_, t) => t)
  const top = Math.max(...result.sigma, ...result.rmse) * 1.05
  const sampler = cartesian(
    [
      lines(
        [
          { x: sweeps, y: result.sigma, name: 'noise sd', colour: 'tab0', width: 2 },
          { x: sweeps, y: result.rmse, name: 'training error', colour: 'tab1' },
          {
            x: [0, sweeps.length - 1],
            y: [result.noise, result.noise],
            name: 'true noise sd',
            colour: 'fg',
            dash: 'dashed',
          },
          { x: [BURN, BURN], y: [0, top], name: 'end of burn-in', colour: 'muted', dash: 'dotted' },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: frame(360, mode),
      x: { label: 'sweep' },
      y: { label: 'target units', limits: [0, top] },
      legend: true,
    },
  )
  const features = result.split.map((_, j) => `x${j}`)
  const used = new Set(result.relevant)
  const split = barChart(
    features,
    [
      { name: 'relevant (truth)', values: result.split.map((v, j) => (used.has(j) ? v : 0)), colour: 'tab2' },
      { name: 'noise feature', values: result.split.map((v, j) => (used.has(j) ? 0 : v)), colour: 'muted' },
    ],
    { mode, figure: frame(320, mode), stacked: true, y: { label: 'share of splits, last sweep' }, legend: true },
  )
  const rows = result.truth
  const order = rows.map((_, i) => i).sort((a, b) => (rows[a] ?? 0) - (rows[b] ?? 0))
  const xs = order.map((i) => rows[i] ?? 0)
  const intervals = order.map((i) => ({
    from: [rows[i] ?? 0, result.lower[i] ?? 0] as [number, number],
    to: [rows[i] ?? 0, result.upper[i] ?? 0] as [number, number],
  }))
  const span = [Math.min(...result.lower, ...xs), Math.max(...result.upper, ...xs)]
  const check = cartesian(
    [
      segments(intervals, { mode, colour: 'tab0' }),
      points([{ x: xs, y: order.map((i) => result.predicted[i] ?? 0), name: 'posterior mean', size: 6 }], { mode }),
      lines([{ x: span, y: span, name: 'equal', colour: 'fg', dash: 'dashed' }], { mode }),
    ],
    {
      mode,
      figure: frame(360, mode),
      x: { label: 'true function' },
      y: { label: 'posterior mean, 90% interval' },
      legend: true,
    },
  )
  return (
    <Figure width={1040} height={370} title={meta.alt} mode={mode}>
      <Panel x={0} width={360} height={340} title="the sampler, sweep by sweep" still={sampler} />
      <Panel x={360} width={320} height={340} title="which features the trees split on" still={split} />
      <Panel x={680} width={360} height={340} title={`${SHOWN} fresh rows against the truth`} still={check} />
    </Figure>
  )
}
