/**
 * Example "Make your own model": a model written from scratch in this file and fitted into the
 * library, so that every piece is in view. The model is Huber's robust regression of a line, fitted
 * by iteratively reweighted least squares (IRLS), on a line with outliers above it.
 *
 * First comes the fitting algorithm, an `Algorithm` over tensors. It starts from least squares.
 * Each step solves a weighted least-squares problem, whose weights the Huber loss gave the last
 * residuals, then measures the scale of the new residuals. It ends `converged` when no coefficient
 * moves by more than its tolerance, or `completed` when the step budget runs out. Next comes the
 * channel table, the one place that says what the fit can report: the Huber objective, the largest
 * change of a coefficient, the number of rows down-weighted, the scale and the weight of every row.
 * Then the model gets a probe of its own, 'model/residuals', declared in its contract: the rows
 * with the largest scaled residuals at any step. Last, `observable` turns the pieces into an
 * estimator: fit, predict, score, a session, `withObservables`, checked options, and the probes
 * every regressor has ('model/predictions', 'model/decision-surface').
 *
 * The run then uses the model as any model of the library is used. A session is paused after one
 * step and run to the end; the model is read at step 0 (least squares), step 1 and the end; both
 * kinds of probe are asked; and a five-fold cross-validation reads the down-weighted count of every
 * fold off the tape. The library has this model already, as `robustLinearModel({ norm: 'huber' })`
 * (the same IRLS with the same scale), and also has `huber` (scikit-learn's HuberRegressor, which
 * fits the scale jointly). The notes compare the coefficients found here with the first.
 */
import { generate } from 'omai-engine/data'
import { linearOutliers } from 'omai-engine/datasets'
import {
  checkOptions,
  type LearnData,
  NO_CHANNELS,
  observable,
  requireTargets,
  withDefaultScore,
} from 'omai-engine/estimator'
import { crossValidate } from 'omai-engine/learn/model-selection'
import { robustLinearModel } from 'omai-engine/linear'
import { lstsq } from 'omai-engine/numerics/linalg'
import { key } from 'omai-engine/random'
import { median, medianAbsoluteDeviation } from 'omai-engine/stats'
import {
  abs,
  add,
  asTensor,
  concat,
  div,
  expandDims,
  item,
  less,
  lessEqual,
  linspace,
  matmul,
  max,
  maximum,
  mean,
  mul,
  ones,
  primalOf,
  sqrt,
  square,
  sub,
  sum,
  type TensorLike,
  toArray,
  toFlat,
  topk,
  type Value,
  where,
} from 'omai-engine/tensor'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channelSchema,
  defineContract,
  derived,
  type ObservationOf,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import type { Mode } from '../_shared/colours.ts'
import type { ExampleModule, Outcome } from '../_shared/contract.ts'
import { Figure, Panel } from '../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'Make your own model',
  summary: 'Huber regression written from scratch: its algorithm, channels, probe and estimator, in one file.',
  readme: false,
  alt: 'A line with outliers: the least-squares line, a Huber line after one step and at the end, the points shaded by their weight, the coefficient change by step, and the rows down-weighted by fold',
}

/** What one fit can report, by the names the algorithm writes: each channel says what it holds. */
interface HuberChannels {
  readonly objective: RealSteps
  readonly change: RealSteps
  readonly downweighted: CountSteps
  readonly scale: RealSteps
  readonly weights: TensorSteps<'float64'>
}

/** The channel table: the one declaration of what the fit can report. */
const huberChannels: ChannelTable<HuberChannels> = {
  objective: stepChannels.real('the mean Huber loss of the scaled residuals', 'lower', 'objective'),
  change: stepChannels.real('the largest coefficient change in the last step', 'lower', 'change'),
  downweighted: stepChannels.integer('the rows given a weight below 1'),
  scale: stepChannels.real('the scale of the residuals (their median absolute value over 0.6745)'),
  weights: stepChannels.float64('the weight of each row in the next weighted fit', 'rows'),
}

/** The estimator records what its algorithm reports under 'solver/': the same table, prefixed. */
type HuberFitChannels = PrefixedChannels<'solver', HuberChannels>

const huberFit: ChannelTable<HuberFitChannels> = prefixChannels('solver', huberChannels)

/** The paths this model adds to the ones every estimator has: its own probe. */
type HuberPath = 'model/residuals'

/** The hyperparameters: the Huber constant, the tolerance and the step budget. */
interface HuberHyper {
  readonly c: number
  readonly tol: number
  readonly maxIterations: number
}

const DEFAULTS: HuberHyper = { c: 1.345, tol: 1e-8, maxIterations: 100 }

/** A state of the fit: coefficients (intercept first), scale, weights and the last change. */
interface HuberState {
  readonly beta: Value
  readonly scale: number
  readonly weights: Value
  readonly change: number
}

/** The fitted parameters, as plain JSON (what a saved model is revived from). */
type HuberParams = { readonly intercept: number; readonly coef: number[]; readonly scale: number }

/** The rows with a column of ones in front, for the intercept. */
function withIntercept(x: TensorLike): Value {
  const rows = asTensor(x)
  const n = rows.shape[0] ?? 0
  return concat([ones([n, 1]), rows], 1)
}

/** The scale of the residuals: their median absolute value, made consistent for normal errors. */
function scaleOf(residuals: Value): number {
  const mad = medianAbsoluteDeviation(residuals, { center: 0, scale: 'normal' })
  return Math.max(mad, 1e-12)
}

/** The residuals of the targets from the rows times the coefficients, over the scale. */
function scaled(design: Value, y: Value, state: HuberState): Value {
  return div(sub(y, matmul(design, state.beta)), state.scale)
}

/** The mean Huber loss of scaled residuals: quadratic within c of zero, linear beyond. */
function huberLoss(u: Value, c: number): number {
  const size = abs(u)
  const inside = mul(square(size), 0.5)
  const outside = sub(mul(size, c), (c * c) / 2)
  return item(mean(where(lessEqual(size, c), inside, outside)))
}

/**
 * Huber regression by IRLS as an algorithm. Each step solves least squares with the rows scaled by
 * the square roots of their weights, then measures the scale of the new residuals and gives each
 * row the weight min(1, c / |u|), u being its residual over the scale.
 */
function huberIrls(data: LearnData, hyper: HuberHyper): Algorithm<HuberState, HuberPath> {
  const design = withIntercept(data.x)
  const y = asTensor(requireTargets(data, 'huber-irls'))
  const { c, tol } = hyper
  // The state the coefficients give: residuals, their scale, and the weights for the next step.
  const stateOf = (beta: Value, change: number): HuberState => {
    const residuals = sub(y, matmul(design, beta))
    const scale = scaleOf(residuals)
    const weights = div(c, maximum(div(abs(residuals), scale), c))
    return { beta, scale, weights, change }
  }
  // The tolerance scales with the size of the coefficients.
  const tolerance = (s: HuberState): number => tol * (1 + item(max(abs(s.beta))))
  return {
    name: 'huber-irls',
    config: { c, tol },
    schema: channelSchema(huberChannels),
    init: () => stateOf(lstsq(design, y), Number.POSITIVE_INFINITY),
    step: (s) => {
      const root = sqrt(s.weights)
      const beta = lstsq(mul(design, expandDims(root, 1)), mul(y, root))
      const change = item(max(abs(sub(beta, s.beta))))
      return stateOf(beta, change)
    },
    done: (s) => (s.change <= tolerance(s) ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('largest coefficient change below tolerance', s.change, tolerance(s))
        : undefined,
    observe: (s): ObservationOf<HuberChannels> => ({
      metrics: {
        objective: huberLoss(scaled(design, y, s), c),
        // The start has no last step, so its change is not a number.
        change: Number.isFinite(s.change) ? s.change : Number.NaN,
        downweighted: item(sum(less(s.weights, 1))),
        scale: s.scale,
      },
      tensors: { weights: { role: 'output', value: s.weights } },
    }),
  }
}

/**
 * The estimator: the algorithm, the parameters a state gives, the channels, a probe of its own in
 * the contract, and prediction described once as a chain that the verbs read.
 */
function huberRegressor(hyper: Partial<HuberHyper> = {}) {
  checkOptions('huber-irls', hyper, { c: 'number', tol: 'number', maxIterations: 'number' })
  const chosen = { ...DEFAULTS, ...hyper }
  return observable(
    {
      name: 'huber-irls',
      kind: 'regressor',
      defaults: DEFAULTS,
      algorithm: (data: LearnData, h: HuberHyper) => huberIrls(data, h),
      maxSteps: (h: HuberHyper) => h.maxIterations,
      params: (s: HuberState): HuberParams => {
        const b = toFlat(s.beta)
        return { intercept: b[0] ?? 0, coef: b.slice(1), scale: s.scale }
      },
      channels: { fit: huberFit, predict: NO_CHANNELS },
      // A probe of this model's own: the rows the fit trusts least at a step, with their weights.
      contract: (data: LearnData, h: HuberHyper): Contract<HuberState, HuberPath> => {
        const design = withIntercept(data.x)
        const y = asTensor(requireTargets(data, 'huber-irls'))
        return defineContract({
          'model/residuals': derived<HuberState>({
            description: 'the rows with the largest scaled residuals ({ top }, default 5)',
            cost: 'cheap',
            compute: (s, args) => {
              const top = (args as { readonly top?: number } | undefined)?.top ?? 5
              const u = scaled(design, y, s)
              const worst = topk(abs(u), top)
              return {
                rows: toFlat(worst.indices),
                scaled: toFlat(worst.values),
                weights: toFlat(div(h.c, maximum(worst.values, h.c))),
              }
            },
          }),
        })
      },
      chain: (p: HuberParams) => (x: TensorLike, step) => {
        // ops return a Value (a tensor, or a traced one under a transform); a verb returns a tensor
        const score = (): Value => add(matmul(asTensor(x), asTensor(p.coef)), p.intercept)
        const predicted = step('predicted', () => primalOf(score()))
        return { answers: { predicted }, channels: {} }
      },
      verbs: (p: HuberParams, _h: HuberHyper, chain) =>
        withDefaultScore('regressor', {
          nFeaturesIn: p.coef.length,
          predict: (x: TensorLike) => chain(x).answers.predicted(),
        }),
    },
    chosen,
  )
}

interface Result {
  readonly x: number[]
  readonly y: number[]
  /** The weight of each row at the end of the fit. */
  readonly weights: number[]
  /** Intercept and slope: least squares (step 0), the Huber fit after one step, and at the end. */
  readonly lines: { readonly start: number[]; readonly first: number[]; readonly last: number[] }
  /** The largest change of a coefficient at each step of the session (NaN at the start). */
  readonly change: number[]
  /** The rows down-weighted at each step, by fold (NaN once a fold has stopped). */
  readonly folds: number[][]
}

/** The intercept and slope of a fitted model. */
function lineOf(params: HuberParams): number[] {
  return [params.intercept, params.coef[0] ?? 0]
}

/** What 'model/residuals' returns (a probe's value is JSON, so its shape is said here). */
interface Suspects {
  readonly rows: number[]
  readonly scaled: number[]
  readonly weights: number[]
}

export function run(): Outcome<Result> {
  const knobs = { n: 60, contamination: 0.2, offset: 15 }
  const { data, truth } = generate(linearOutliers, { knobs, key: key(0) })

  // the channels to record are chosen on the model; nothing else is kept
  const model = huberRegressor().withObservables({
    fit: { 'solver/change': true, 'solver/downweighted': true, 'solver/weights': true },
  })
  const session = model.session(data, { key: key(1) })
  // one reweighting, a pause, then on to the end
  session.advance({ steps: 1 })
  session.advance()
  // the model at step 0 (least squares), after one step and at the end
  const start = session.fittedAt(0)
  const first = session.fittedAt(1)
  const last = session.fittedAt(session.t)
  // the model's own probe, after one step and at the end
  const suspectsEarly = session.probe(1, 'model/residuals', { top: 3 }) as unknown as Suspects
  const suspects = session.probe(session.t, 'model/residuals', { top: 3 }) as unknown as Suspects
  // a probe every regressor has, at the start and at the end
  const predictedAtStart = session.probe(0, 'model/predictions') as number[]
  const predicted = session.probe(session.t, 'model/predictions') as number[]
  // the channels switched on, read off the tape
  const change = toFlat(last.observed['solver/change'].values)
  const weights = last.observed['solver/weights'].values.at(-1)
  // the same model cross-validated: each fold's down-weighted count, axes fold and step
  const scoring = ['neg_median_absolute_error' as const]
  const cv = crossValidate(model, data, { cv: 5, scoring, key: key(2) })
  const folds = toArray(cv.series('solver/downweighted').values) as number[][]

  // the library's own Huber IRLS, as a check
  const library = robustLinearModel({ norm: 'huber' }).fit(data).params
  const ours = lineOf(last.params)
  const theirs = [library.intercept, library.coef[0] ?? 0]
  const gap = Math.max(...ours.map((v, i) => Math.abs(v - (theirs[i] ?? 0))))
  const clean = [Number(truth.extra?.['intercept']), Number(truth.extra?.['slope'])]
  const y = asTensor(data.y ?? [])
  const fmt = (values: readonly number[]): string => values.map((v) => v.toFixed(2)).join(', ')
  const said = (s: Suspects): string =>
    `rows ${s.rows.join(', ')}, scaled residuals ${fmt(s.scaled)}, weights ${fmt(s.weights)}`
  const typical = (values: number[]): string => median(abs(sub(y, values))).toFixed(2)
  const errors = (cv.testScores['neg_median_absolute_error'] ?? []).map((v) => -v)
  const lengths = folds.map((r) => r.filter(Number.isFinite).length - 1)
  const notes = [
    `intercept and slope: true ${fmt(clean)}; least squares ${fmt(lineOf(start.params))}; ` +
      `Huber after one step ${fmt(lineOf(first.params))}, ` +
      `after ${session.t} steps ${fmt(ours)} (${session.status})`,
    `robustLinearModel({ norm: 'huber' }) gives ${fmt(theirs)}, at most ${gap.toExponential(1)} away`,
    `'model/residuals' after one step: ${said(suspectsEarly)}`,
    `'model/residuals' at the end: ${said(suspects)}`,
    `median absolute residual from 'model/predictions': ` +
      `least squares ${typical(predictedAtStart)}, Huber ${typical(predicted)}`,
    `held-out median absolute error by fold ${fmt(errors)}; steps by fold ${lengths.join(', ')}`,
  ]
  return {
    result: {
      x: toFlat(asTensor(data.x)),
      y: toFlat(y),
      weights: weights === undefined ? [] : toFlat(weights),
      lines: { start: lineOf(start.params), first: lineOf(first.params), last: ours },
      change,
      folds,
    },
    tapes: { session },
    notes,
  }
}

/** A line over the range of x, as the two lists `lines` draws. */
function curve(line: readonly number[], lo: number, hi: number): { x: number[]; y: number[] } {
  const xs = linspace(lo, hi, 2)
  return { x: toFlat(xs), y: toFlat(add(mul(xs, line[1] ?? 0), line[0] ?? 0)) }
}

/** A panel's figure, 360 high, with room on the left for the tick labels. */
function frame(width: number, left: number, mode: Mode) {
  return figure({ width, height: 360, mode, padding: { top: 30, right: 14, bottom: 46, left } })
}

export function View({ result, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const lo = Math.min(...result.x)
  const hi = Math.max(...result.x)
  const rows = { x: result.x, y: result.y, values: result.weights, name: 'rows', size: 8 }
  const start = { ...curve(result.lines.start, lo, hi), name: 'least squares (step 0)' }
  const first = { ...curve(result.lines.first, lo, hi), name: 'Huber, step 1' }
  const last = { ...curve(result.lines.last, lo, hi), name: 'Huber, end' }
  const fit = cartesian(
    [
      points([rows], { mode }),
      lines(
        [
          { ...start, colour: 'muted', dash: 'dashed' },
          { ...first, colour: 'tab1', width: 2 },
          { ...last, colour: 'tab0', width: 3 },
        ],
        { mode },
      ),
    ],
    { mode, figure: frame(440, 50, mode), x: { label: 'x' }, y: { label: 'y' }, legend: true },
  )
  const steps = result.change.map((_, t) => t)
  const moved = { x: steps, y: result.change, name: 'change', markers: true }
  const change = cartesian([lines([moved], { mode })], {
    mode,
    figure: frame(300, 72, mode),
    x: { label: 'step' },
    y: { label: 'largest coefficient change', scale: 'log' },
    legend: false,
  })
  const foldSteps = (result.folds[0] ?? []).map((_, t) => t)
  const curves = result.folds.map((row, i) => ({ x: foldSteps, y: row, name: `fold ${i + 1}` }))
  const folds = cartesian([lines(curves, { mode })], {
    mode,
    figure: frame(300, 56, mode),
    x: { label: 'step' },
    y: { label: 'rows down-weighted' },
    legend: true,
  })
  const heading = 'the fit; the darker a point, the less it weighs'
  return (
    <Figure width={1040} height={390} title={meta.alt} mode={mode}>
      <Panel x={0} width={440} height={360} title={heading} still={fit} />
      <Panel x={440} width={300} height={360} title="convergence, by step" still={change} />
      <Panel x={740} width={300} height={360} title="rows down-weighted, by fold" still={folds} />
    </Figure>
  )
}
