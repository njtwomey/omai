/**
 * Forecasting by parts, the model that Prophet made popular (Taylor and Letham, 2018): a trend that is a straight line
 * whose slope may change at a few places, plus smooth seasons written as sines and cosines, plus an effect for each
 * named holiday, plus noise. A Laplace prior on the changes of slope sets most of them to exactly zero, so the fit says
 * where the trend turned. It is the most probable parameters under those priors, found by a lasso that alternates with the noise, or by a smooth solver.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import {
  type FittedFacts,
  type LearnData,
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
  type Verbs,
} from '../estimator/index.ts'
import { type MemberEnd, membersEnd } from '../estimator/members.ts'
import { checkOptions } from '../estimator/options.ts'
import { solve } from '../numerics/linalg/index.ts'
import {
  familySolvers,
  lassoCoordinateDescentGramAlgorithm,
  type SmoothProblem,
  type SolverStepChannels,
  slotAlgorithm,
  solverConfigOf,
  solverStepChannels,
  type VectorParams,
} from '../optim/index.ts'
import { choice, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  concat,
  diag,
  div,
  equal,
  item,
  matmul,
  max,
  maximum,
  mul,
  reshape,
  sign,
  sizeOf,
  slice,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  transpose,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  derived,
  type ModeSpec,
  type ModeTable,
  onlyWhen,
  type RealSteps,
  type StepContext,
  stepChannels,
  subRun,
  type TensorSteps,
} from '../trace/index.ts'
import {
  type Columns,
  changepointsOf,
  columnsOf,
  type Design,
  type HolidayColumn,
  layoutOf,
  noiseLogOf,
  noiseOf,
  type Parts,
  type Priors,
  partsOf,
  ridgeOf,
  type Season,
  smoothObjective,
  startOf,
  weightsOf,
} from './_decomposable.ts'
import { column, horizonOf, noRows, normalInterval, seriesOf } from './_forecaster.ts'
import { FORECASTER_FIT, type Forecast, type ForecasterFitChannels, type ForecastOptions } from './forecasters.ts'

/** A season: its length in steps and the number of Fourier pairs that describe it (at most half the length). */
export type Seasonality = Season

/** What a decomposable model is made of. */
export interface DecomposableSpec {
  /** The places where the slope may change (default 10). */
  readonly changepoints?: number
  /** They lie in this first part of the series (default 0.8), so the last slope rests on enough of it. */
  readonly changepointRange?: number
  /** The scale of the Laplace prior of a change of slope (default 0.05): smaller keeps the trend straighter. */
  readonly changepointScale?: number
  /** The seasons, for instance `[{ period: 7, order: 3 }]` for days of the week (default none). */
  readonly seasonalities?: readonly Seasonality[]
  /** The standard deviation of the prior of a season's weights, on the series scaled to 1 (default 10). */
  readonly seasonalScale?: number
  /** Named holidays and the steps they fall on, counted from the first value; steps to come included. */
  readonly holidays?: Readonly<Record<string, readonly number[]>>
  /** Each holiday also has an effect this many steps before and after it (default `[0, 0]`). */
  readonly holidayWindow?: readonly [number, number]
  /** The standard deviation of the prior of a holiday's effect (default 10). */
  readonly holidayScale?: number
  /** Whether seasons and holidays are added to the trend (default) or multiply it. */
  readonly seasonality?: 'additive' | 'multiplicative'
}

type Spec = Required<DecomposableSpec>

function specOf(options: DecomposableSpec): Spec {
  const spec: Spec = {
    changepoints: options.changepoints ?? 10,
    changepointRange: options.changepointRange ?? 0.8,
    changepointScale: options.changepointScale ?? 0.05,
    seasonalities: options.seasonalities ?? [],
    seasonalScale: options.seasonalScale ?? 10,
    holidays: options.holidays ?? {},
    holidayWindow: options.holidayWindow ?? [0, 0],
    holidayScale: options.holidayScale ?? 10,
    seasonality: options.seasonality ?? 'additive',
  }
  const who = 'decomposableForecaster'
  if (!(Number.isInteger(spec.changepoints) && spec.changepoints >= 0))
    throw new OmaiError('value', `${who}: the changepoints are a whole number of at least 0`)
  if (!(spec.changepointRange > 0 && spec.changepointRange <= 1))
    throw new OmaiError('value', `${who}: changepointRange lies in (0, 1]`)
  if (!(spec.changepointScale > 0 && spec.seasonalScale > 0 && spec.holidayScale > 0))
    throw new OmaiError('value', `${who}: the prior scales must be positive`)
  for (const s of spec.seasonalities)
    if (!(s.period >= 2 && Number.isInteger(s.order) && s.order >= 1 && 2 * s.order <= s.period))
      throw new OmaiError(
        'value',
        `${who}: a season needs a period of at least 2 and an order from 1 to half the period, got ${JSON.stringify(s)}`,
      )
  const [before, after] = spec.holidayWindow
  if (!(Number.isInteger(before) && Number.isInteger(after) && before <= after))
    throw new OmaiError('value', `${who}: holidayWindow is [first, last] offset in steps, such as [-1, 1]`)
  return spec
}

const offsetsOf = ([first, last]: readonly [number, number]): number[] => toFlat(arange(first, last + 1))

function designOf(spec: Spec, nobs: number): Design {
  const holidays: HolidayColumn[] = Object.entries(spec.holidays).flatMap(([name, days]) =>
    offsetsOf(spec.holidayWindow).map((offset) => ({ name, offset, at: new Set(days.map((d) => d + offset)) })),
  )
  return {
    nobs,
    changepoints: changepointsOf(nobs, spec.changepoints, spec.changepointRange),
    seasons: spec.seasonalities,
    holidays,
    multiplicative: spec.seasonality === 'multiplicative',
  }
}

const priorsOf = (spec: Spec): Priors => ({
  change: spec.changepointScale,
  season: spec.seasonalScale,
  holiday: spec.holidayScale,
})

/** Everything a fit of one series needs, built once. */
interface Problem {
  readonly design: Design
  readonly priors: Priors
  readonly columns: Columns
  /** The series divided by `scale`, the largest size of a value. */
  readonly y: Value
  readonly scale: number
  readonly x0: number[]
}

function problemOf(series: TensorLike, spec: Spec): Problem {
  const values = asTensor(series, 'float64')
  const nobs = sizeOf(values.shape)
  if (nobs < 3) throw new OmaiError('value', 'decomposableForecaster: the series needs at least 3 values')
  let scale = item(max(abs(values)))
  if (!Number.isFinite(scale)) throw new OmaiError('value', 'decomposableForecaster: the series must be finite')
  if (scale === 0) scale = 1
  const design = designOf(spec, nobs)
  const y = div(values, scale)
  return { design, priors: priorsOf(spec), columns: columnsOf(design, nobs), y, scale, x0: startOf(design, y) }
}

/** Under the smooth solvers the absolute value of a change of slope is rounded at this width. */
const ROUNDING = 1e-4

/** The whole objective with the Laplace prior rounded, for a solver that needs a gradient everywhere. */
function rounded(problem: Problem): SmoothProblem {
  const smooth = smoothObjective(problem.design, problem.priors, problem.columns, problem.y)
  const weights = weightsOf(problem.design, problem.priors)
  return {
    objective: (p) => {
      const x = p as Value
      return add(smooth(x), sum(mul(weights, sub(sqrt(add(square(x), ROUNDING ** 2)), ROUNDING))))
    },
    x0: problem.x0,
  }
}

/** The state of the alternating lasso, in the shape every solver of the slot has. */
interface LassoState {
  readonly x: Float64Array
  readonly value: number
  /** The smallest subgradient of the objective with its absolute values: 0 at the optimum. */
  readonly grad: Float64Array
  readonly step: number
  readonly nfev: number
  readonly stop?: { readonly status: 'converged' }
  /** The worst end of the inner lasso's runs so far, when one did not converge. */
  readonly inner?: MemberEnd
}

/**
 * The family's own solver. With the noise held, the parameters of an additive model solve a lasso: the line, seasons and
 * holidays are exact functions of the changes of slope, so only the changes go to coordinate descent. The noise then has
 * a closed form, and the two alternate. A multiplicative model is linearised at each step (Gauss-Newton), with the step
 * halved until the objective falls.
 */
/** The budget of coordinate-descent sweeps of each inner lasso. */
const INNER_STEPS = 2000

function lassoAlgorithm(problem: Problem, knobs: Readonly<Record<string, unknown>>): Algorithm<LassoState> {
  const { design, priors, columns, y, x0 } = problem
  const smooth = smoothObjective(design, priors, columns, y)
  const gradientOf = valueAndGrad((p: Value) => smooth(p))
  const { changes, length } = layoutOf(design)
  const n = design.nobs
  const weights = weightsOf(design, priors)
  const tol = knobs['tol'] as number
  const coefficients = length - 1
  const changeAt = toFlat(arange(2, 2 + changes))
  const restAt = toFlat(arange(coefficients)).filter((i) => i < 2 || i >= 2 + changes)
  // The prior precision of each parameter but the changes, whose prior is the absolute value.
  const ridge = ridgeOf(design, priors)
  const absolute = (theta: Value): number => item(sum(mul(weights, abs(theta))))

  const at = (
    theta: Tensor<'float64'>,
    step: number,
    nfev: number,
    previous: number,
    inner?: MemberEnd,
  ): LassoState => {
    const found = gradientOf(theta)
    const g = found.grad as Value
    // The smallest subgradient: a change at zero stays there unless the pull on it passes the weight of the prior. The
    // weights are zero for the other parameters, which leave the gradient as it is.
    const grad = where(
      equal(theta, 0),
      mul(sign(g), maximum(sub(abs(g), weights), 0)),
      add(g, mul(sign(theta), weights)),
    ) as Tensor<'float64'>
    const value = item(found.value) + absolute(theta)
    const settled = previous - value <= tol * Math.max(1, Math.abs(value))
    return {
      x: theta.data,
      value,
      grad: grad.data,
      step,
      nfev,
      ...(settled ? { stop: { status: 'converged' as const } } : {}),
      ...(inner === undefined ? {} : { inner }),
    }
  }

  /** The columns of the model linearised at the parameters: for an additive model, the design. */
  const jacobian = (parts: Parts): Value => {
    const all = [columns.line, ...columns.seasons, ...(columns.holidays === undefined ? [] : [columns.holidays])]
    if (!design.multiplicative) return concat(all, 1)
    const other = parts.seasonal.reduce((a, b) => add(a, b), parts.holiday)
    const [line, ...rest] = all as [Value, ...Value[]]
    return concat(
      [mul(line, reshape(add(1, other), [n, 1])), ...rest.map((c) => mul(c, reshape(parts.trend, [n, 1])))],
      1,
    )
  }

  /**
   * The coefficients that solve the linearised problem at the noise `sigma`, and how the lasso on the changes ended (a
   * child run of the step).
   */
  const solveAt = (
    theta: Tensor<'float64'>,
    sigma: number,
    ctx: StepContext,
  ): { readonly solved: Value; readonly end?: MemberEnd } => {
    const parts = partsOf(design, columns, theta)
    const X = jacobian(parts)
    const current = sliceAxis(theta, 0, 0, coefficients)
    const z = add(sub(y, parts.fitted), matmul(X, current))
    const variance = sigma * sigma
    const Q = add(matmul(transpose(X), X), diag(mul(ridge, variance)))
    const b = matmul(transpose(X), z)
    const rest = take(Q, restAt, 0)
    const Qoo = take(rest, restAt, 1)
    const bo = take(b, restAt, 0)
    if (changes === 0) return { solved: solve(Qoo, bo) }
    const Qod = take(rest, changeAt, 1)
    // Qoo^-1 [Qod | bo]: what the other parameters are, given the changes.
    const given = solve(Qoo, concat([Qod, reshape(bo, [restAt.length, 1])], 1))
    const A = slice(given, [0, 0], [restAt.length, changes])
    const c = reshape(slice(given, [0, changes], [restAt.length, changes + 1]), [restAt.length])
    const Qdd = take(take(Q, changeAt, 0), changeAt, 1)
    const reduced = sub(Qdd, matmul(transpose(Qod), A))
    const target = sub(take(b, changeAt, 0), matmul(transpose(Qod), c))
    const size = Math.max(1e-12, item(sum(square(z))) - item(sum(mul(bo, c))))
    // In the units of the squared error the Laplace prior weighs the noise variance over its scale.
    const lasso = lassoCoordinateDescentGramAlgorithm(reduced, target, size, variance / priors.change, {
      tol: 1e-12,
      x0: toFlat(sliceAxis(theta, 0, 2, 2 + changes)),
    })
    const run = subRun(ctx, lasso, { maxSteps: INNER_STEPS })
    const status = run.status ?? 'completed'
    const why = lasso.reason?.(run.state, run.steps, status)
    const reason =
      (typeof why === 'object' ? why.reason : why) ??
      (status === 'completed' ? `the lasso on the changes took its ${INNER_STEPS} iterations` : undefined)
    const delta = asTensor(run.state.x, 'float64')
    const others = sub(c, matmul(A, delta))
    // The line comes first, then the changes, then the seasons and holidays.
    return {
      solved: concat([sliceAxis(others, 0, 0, 2), delta, sliceAxis(others, 0, 2, restAt.length)]),
      end: { status, ...(reason === undefined ? {} : { reason }) },
    }
  }

  const objectiveAt = (theta: Value): number => item(smooth(theta)) + absolute(theta)

  return {
    name: 'alternating-lasso',
    config: { tol },
    init: () => at(asTensor(x0, 'float64') as Tensor<'float64'>, 0, 1, Number.POSITIVE_INFINITY),
    step: (s, ctx) => {
      const x = asTensor(s.x, 'float64') as Tensor<'float64'>
      const { solved, end } = solveAt(x, noiseOf(s.x), ctx)
      // The worst of the inner lasso's ends is kept: an outer stop over a lasso cut short is not a convergence.
      const inner = membersEnd([s.inner, end?.status === 'converged' ? undefined : end], 'inner lasso run')
      const old = sliceAxis(x, 0, 0, coefficients)
      let nfev = s.nfev
      let fraction = 1
      let next: Value
      for (;;) {
        const move = fraction === 1 ? solved : add(old, mul(fraction, sub(solved, old)))
        next = concat([move, sliceAxis(x, 0, coefficients, length)])
        nfev++
        // The additive problem is solved exactly; a linearised step may overshoot.
        if (!design.multiplicative || objectiveAt(next) <= s.value || fraction < 1e-4) break
        fraction /= 2
      }
      const fitted = partsOf(design, columns, next).fitted
      const noise = noiseLogOf(item(sum(square(sub(y, fitted)))), n)
      const refit = concat([sliceAxis(next, 0, 0, coefficients), tensor([noise])]) as Tensor<'float64'>
      return at(refit, item(sqrt(sum(square(sub(refit, x))))), nfev + 1, s.value, inner)
    },
    done: (s, t) => {
      const own = t > 0 ? s.stop?.status : undefined
      return own === undefined ? undefined : (membersEnd([{ status: own }, s.inner], 'stage')?.status ?? own)
    },
    reason: (s, _t, status) =>
      status === 'converged'
        ? 'the objective fell by less than the tolerance'
        : s.inner === undefined
          ? undefined
          : `the objective settled, but an inner lasso did not converge: ${s.inner.reason ?? s.inner.status}`,
  }
}

const lassoMode: ModeSpec<Problem, LassoState, VectorParams> = {
  description: 'a lasso on the changes of slope alternating with the noise in closed form: exact zeros',
  space: dict({ tol: real(1e-15, 0.001, { default: 1e-10, label: 'stop on a relative fall below' }) }),
  make: (problem, knobs) => lassoAlgorithm(problem, knobs as Readonly<Record<string, unknown>>),
  params: (s) => ({ x: Array.from(s.x) }),
}

/**
 * The ways to fit a decomposable model: `{ kind: 'lasso' }` (default), which writes each change of slope as an increase
 * less a decrease and sets most exactly to zero, beside every solver of `smoothSolvers` on the objective with the
 * absolute values rounded at 1e-4.
 *
 * @index table Solvers of the trend-and-season model: its lasso and smooth solvers.
 * @example
 * ```ts
 * import { decomposableSolvers } from 'omai-engine/timeseries'
 * decomposableSolvers.modeOf({ kind: 'lasso' }).name // => 'lasso'
 * decomposableSolvers.names.includes('bfgs') // => true
 * ```
 */
export const decomposableSolvers: ModeTable<Problem, VectorParams> = familySolvers({ lasso: lassoMode }, rounded, {
  label: 'solver',
  description: 'how the most probable parameters are found',
  default: 'lasso',
})

/** What a parameter vector says, in the units of the series. */
interface Reading {
  readonly trend: number[]
  readonly seasonal: number[][]
  readonly holiday: number[]
  readonly fitted: number[]
}

/** The parts at the steps of `columns`, in the units of the series (multiplicative seasons and holidays are ratios). */
function readingOf(design: Design, columns: Columns, theta: ArrayLike<number>, scale: number): Reading {
  const parts: Parts = partsOf(design, columns, asTensor(Array.from(theta), 'float64'))
  const times = (v: Value, factor: number): number[] => toFlat(mul(v, factor))
  const other = design.multiplicative ? 1 : scale
  return {
    trend: times(parts.trend, scale),
    seasonal: parts.seasonal.map((s) => times(s, other)),
    holiday: times(parts.holiday, other),
    fitted: times(parts.fitted, scale),
  }
}

/** The change of slope at each changepoint, per step, in the units of the series. */
const changesOf = (design: Design, theta: ArrayLike<number>, scale: number): number[] =>
  design.changepoints.map((_, j) => ((theta[2 + j] ?? 0) * scale) / Math.max(1, design.nobs - 1))

function logLikelihoodOf(problem: Problem, theta: ArrayLike<number>, fitted: readonly number[]): number {
  const sigma = noiseOf(theta) * problem.scale
  const squares = item(sum(square(sub(mul(problem.y, problem.scale), asTensor(fitted, 'float64')))))
  const count = sizeOf(problem.y.shape)
  return -count * Math.log(Math.sqrt(2 * Math.PI) * sigma) - squares / (2 * sigma * sigma)
}

/** The state of {@link decomposableAlgorithm}: the parameters on the scaled series and the solver's own. */
export type DecomposableState = {
  readonly theta: number[]
  readonly objective: number
  /** The largest entry of the (pseudo-)gradient. */
  readonly gradient: number
  readonly solver: unknown
  /** The solver's steps so far. */
  readonly steps: number
}

/** What {@link decomposableAlgorithm} writes. */
export interface DecomposableStepChannels {
  readonly objective: RealSteps
  readonly gradient: RealSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly lr: RealSteps
  readonly logLikelihood: RealSteps
  readonly sigma: RealSteps
  readonly slopeChanges: TensorSteps<'float64'>
  readonly trend: TensorSteps<'float64'>
  readonly seasonal: TensorSteps<'float64'>
  readonly holiday: TensorSteps<'float64'>
}

const ABOUT = {
  objective: 'the negative log posterior per value of the scaled series',
  gradient: 'the largest entry of the gradient',
  logLikelihood: 'the log-likelihood of the series at the iterate',
  sigma: 'the standard deviation of the noise, in the units of the series',
  slopeChanges: 'the change of slope per step at each changepoint',
  trend: 'the trend at each step',
  seasonal: 'each season at each step (a ratio when multiplicative)',
  holiday: 'the holiday effects at each step (a ratio when multiplicative)',
} as const

/**
 * The channels of {@link decomposableAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { DECOMPOSABLE_STEPS } from 'omai-engine/timeseries'
 * Object.keys(DECOMPOSABLE_STEPS).includes('trend') // => true
 * ```
 */
export const DECOMPOSABLE_STEPS: ChannelTable<DecomposableStepChannels> = {
  objective: stepChannels.real(ABOUT.objective, 'lower'),
  gradient: stepChannels.real(ABOUT.gradient, 'lower'),
  gradNorm: stepChannels.real('the Euclidean norm of the gradient at the iterate', 'lower'),
  step: stepChannels.real('the length of the last step'),
  lr: onlyWhen('the gradient solver', stepChannels.real('the learning rate of the last step')),
  logLikelihood: stepChannels.real(ABOUT.logLikelihood, 'higher'),
  sigma: stepChannels.real(ABOUT.sigma),
  slopeChanges: onlyWhen('changepoints above 0', stepChannels.float64(ABOUT.slopeChanges, 'changepoints')),
  trend: stepChannels.float64(ABOUT.trend, 'steps'),
  seasonal: onlyWhen('a season', stepChannels.float64(ABOUT.seasonal, 'seasons', 'steps')),
  holiday: onlyWhen('holidays', stepChannels.float64(ABOUT.holiday, 'steps')),
}

/** The options of {@link decomposableAlgorithm}. */
export interface DecomposableOptions extends DecomposableSpec {
  /** A value of `decomposableSolvers.space` (default `{ kind: 'lasso' }`). */
  readonly solver?: SpaceValue
  /** Stop once the largest entry of the gradient is at most this (default 1e-5). */
  readonly tol?: number
}

/**
 * The fit of a decomposable model as a traced algorithm, one solver iteration a step; the trend, the seasons and the
 * changes of slope can be watched taking shape.
 *
 * @param series - The series, one value a step.
 * @param options - The parts of the model, the solver and the tolerance.
 * @returns The algorithm.
 * @index algorithm Trend, season and holiday model fitted step by step.
 * @example
 * ```ts
 * import { decomposableAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { arange, less, sub, where } from 'omai-engine/tensor'
 * const t = arange(40)
 * const y = where(less(t, 20), t, sub(40, t))
 * runAlgorithm(decomposableAlgorithm(y, { changepoints: 5 }), { maxSteps: 300 }).status // => 'converged'
 * ```
 */
export function decomposableAlgorithm(
  series: TensorLike,
  options: DecomposableOptions = {},
): Algorithm<DecomposableState, keyof DecomposableStepChannels> {
  const spec = specOf(options)
  const problem = problemOf(series, spec)
  const { design, columns, scale } = problem
  const solver = solverConfigOf(decomposableSolvers, options.solver ?? { kind: 'lasso' })
  const { changes } = layoutOf(design)
  const nobs = design.nobs
  const K = design.seasons.length
  const holidays = design.holidays.length > 0
  return slotAlgorithm<DecomposableState, Problem>({
    name: 'decomposable',
    config: { ...spec, nobs, solver } as unknown as Json,
    schema: {
      metrics: {
        objective: { description: ABOUT.objective, direction: 'lower', quantity: 'objective' },
        gradient: { description: ABOUT.gradient, direction: 'lower', quantity: 'stationarity' },
        logLikelihood: { description: ABOUT.logLikelihood, direction: 'higher' },
        sigma: { description: ABOUT.sigma },
      },
      tensors: {
        ...(changes > 0 ? { slopeChanges: { role: 'param', description: ABOUT.slopeChanges, shape: [changes] } } : {}),
        trend: { role: 'state', description: ABOUT.trend, shape: [nobs] },
        ...(K > 0 ? { seasonal: { role: 'state', description: ABOUT.seasonal, shape: [K, nobs] } } : {}),
        ...(holidays ? { holiday: { role: 'state', description: ABOUT.holiday, shape: [nobs] } } : {}),
      },
    },
    table: decomposableSolvers,
    problem,
    solver,
    tol: options.tol ?? 1e-5,
    view: (r) => ({
      theta: Array.from(r.x),
      objective: r.value,
      gradient: r.grad.reduce((a, b) => Math.max(a, Math.abs(b)), 0),
    }),
    observe: (s) => {
      const at = readingOf(design, columns, s.theta, scale)
      return {
        metrics: {
          objective: s.objective,
          gradient: s.gradient,
          logLikelihood: logLikelihoodOf(problem, s.theta, at.fitted),
          sigma: noiseOf(s.theta) * scale,
        },
        tensors: {
          ...(changes > 0
            ? { slopeChanges: { role: 'param', value: changesOf(design, s.theta, scale), shape: [changes] } }
            : {}),
          trend: { role: 'state', value: at.trend, shape: [nobs] },
          ...(K > 0 ? { seasonal: { role: 'state', value: at.seasonal.flat(), shape: [K, nobs] } } : {}),
          ...(holidays ? { holiday: { role: 'state', value: at.holiday, shape: [nobs] } } : {}),
        },
      }
    },
  }) as Algorithm<DecomposableState, keyof DecomposableStepChannels>
}

/** The hyperparameters of {@link decomposableForecaster}. */
export interface DecomposableForecasterHyper extends Spec {
  /** A value of `decomposableSolvers.space`. */
  readonly solver: SpaceValue
  readonly maxIterations: number
  readonly tol: number
}

/** The fitted parameters of {@link decomposableForecaster}, in the units of the series where they have units. */
export type DecomposableForecasterParams = {
  readonly spec: Spec
  /** The series, its length and the number it is divided by before the fit. */
  readonly series: number[]
  readonly scale: number
  /** The parameters on the scaled series. */
  readonly theta: number[]
  /** The line before any change: its value at the first step and its slope per step. */
  readonly offset: number
  readonly slope: number
  /** The steps where the slope may change, and by how much per step it does (often exactly 0). */
  readonly changepoints: number[]
  readonly slopeChanges: number[]
  /** For each holiday, its effect at each offset of the window (a ratio when multiplicative). */
  readonly holidayEffects: Readonly<Record<string, number[]>>
  /** The standard deviation of the noise. */
  readonly sigma: number
  readonly logLikelihood: number
  readonly converged: boolean
}

/** The parts of a series over the fitted steps and any that follow. */
export interface DecomposableComponents {
  readonly trend: Tensor<'float64'>
  /** One a season, in the order of `seasonalities`. */
  readonly seasonal: readonly Tensor<'float64'>[]
  readonly holiday: Tensor<'float64'>
  readonly fitted: Tensor<'float64'>
}

/** What a fitted {@link decomposableForecaster} does. */
export interface DecomposableVerbs extends Verbs, FittedFacts {
  /** The `horizon` steps after the series, with an interval that widens as the slope is allowed to change again. */
  forecast(horizon: number, options?: ForecastOptions): Forecast
  /** The trend, seasons, holidays and their sum over the series and `horizon` further steps (default none). */
  components(horizon?: number): DecomposableComponents
}

/** What the fit of {@link decomposableForecaster} can report. */
export interface DecomposableFitChannels extends ForecasterFitChannels, SolverStepChannels {
  readonly 'solver/objective': RealSteps
  readonly 'decomposable/sigma': RealSteps
  readonly 'decomposable/slopeChanges': TensorSteps<'float64'>
  readonly 'decomposable/trend': TensorSteps<'float64'>
  readonly 'decomposable/seasonal': TensorSteps<'float64'>
  readonly 'decomposable/holiday': TensorSteps<'float64'>
}

/**
 * The fit channels of {@link decomposableForecaster}.
 *
 * @example
 * ```ts
 * import { DECOMPOSABLE_FIT } from 'omai-engine/timeseries'
 * Object.keys(DECOMPOSABLE_FIT).includes('decomposable/trend') // => true
 * ```
 */
export const DECOMPOSABLE_FIT: ChannelTable<DecomposableFitChannels> = {
  ...FORECASTER_FIT,
  ...solverStepChannels,
  'solver/objective': DECOMPOSABLE_STEPS.objective,
  'decomposable/sigma': DECOMPOSABLE_STEPS.sigma,
  'decomposable/slopeChanges': DECOMPOSABLE_STEPS.slopeChanges,
  'decomposable/trend': DECOMPOSABLE_STEPS.trend,
  'decomposable/seasonal': DECOMPOSABLE_STEPS.seasonal,
  'decomposable/holiday': DECOMPOSABLE_STEPS.holiday,
}

/** The type of {@link decomposableForecaster}. */
export type DecomposableForecaster = ObservableEstimator<
  DecomposableForecasterHyper,
  DecomposableState,
  DecomposableForecasterParams,
  DecomposableVerbs,
  string,
  NoAnswers,
  DecomposableFitChannels,
  NoChannels
>

/**
 * The forecast of a fitted model. The interval holds the noise and the doubt about the trend: a change of slope may come
 * at any step ahead, as often and as large as those seen.
 */
function forecastOf(p: DecomposableForecasterParams, horizon: number, options: ForecastOptions): Forecast {
  const h = horizonOf(horizon, 'decomposableForecaster')
  const nobs = p.series.length
  const design = designOf(p.spec, nobs)
  const at = readingOf(design, columnsOf(design, nobs + h), p.theta, p.scale)
  const changes = p.slopeChanges.length
  const rate = changes / Math.max(1, nobs - 1)
  const size = changes === 0 ? 0 : p.slopeChanges.reduce((a, d) => a + Math.abs(d), 0) / changes
  const steps = add(arange(h), 1)
  // A change a steps ahead has moved the trend by (steps - a) changes by then: the variances of these add.
  const trend = mul(div(mul(mul(sub(steps, 1), steps), sub(mul(2, steps), 1)), 6), Math.min(1, rate) * 2 * size * size)
  const level = asTensor(at.trend.slice(nobs), 'float64')
  const mean = column(at.fitted.slice(nobs))
  const ratio = design.multiplicative ? div(mean, where(equal(level, 0), 1, level)) : 1
  const spread = sqrt(add(p.sigma ** 2, mul(trend, square(ratio))))
  return { mean, interval: normalInterval(mean, column(spread), options.level ?? 0.95) }
}

/**
 * A forecaster by parts: a trend with changes of slope, seasons and holidays (the model Prophet made popular).
 * `fit({ x })` takes the series; `forecast` gives means and an interval, `components` the parts.
 *
 * @param hyper - The parts of the model, the solver, its most iterations and its tolerance.
 * @returns The estimator. `session` steps through the fit.
 * @index estimator Forecast by trend changes, seasons and holidays (Prophet-like).
 * @example
 * ```ts
 * import { decomposableForecaster } from 'omai-engine/timeseries'
 * import { add, arange, minimum, mod, take, toFlat } from 'omai-engine/tensor'
 * // Up one a step, then flat from step 20, with a season of 4.
 * const t = arange(40)
 * const x = add(add(10, minimum(t, 20)), take([3, 0, -3, 0], mod(t, 4)))
 * const fitted = decomposableForecaster({ seasonalities: [{ period: 4, order: 2 }] }).fit({ x })
 * toFlat(fitted.forecast(4).mean).map((v) => Math.round(v)) // => [33, 30, 27, 30]
 * ```
 */
export function decomposableForecaster(hyper: Partial<DecomposableForecasterHyper> = {}): DecomposableForecaster {
  checkOptions('timeseries/decomposable-forecaster', hyper, {
    solver: 'any',
    maxIterations: 'number',
    tol: 'number',
    changepoints: 'number',
    changepointRange: 'number',
    changepointScale: 'number',
    seasonalities: 'any',
    seasonalScale: 'number',
    holidays: 'any',
    holidayWindow: 'any',
    holidayScale: 'number',
    seasonality: ['multiplicative', 'additive'],
  })
  const defaults: DecomposableForecasterHyper = {
    ...specOf({}),
    solver: solverConfigOf(decomposableSolvers, { kind: 'lasso' }),
    maxIterations: 500,
    tol: 1e-5,
  }
  const complete = (h: DecomposableForecasterHyper): DecomposableForecasterHyper => ({
    ...h,
    solver: solverConfigOf(decomposableSolvers, h.solver),
  })
  const dataOf = (data: LearnData): Float64Array => seriesOf(data, 'decomposableForecaster')
  return observable<
    DecomposableForecasterHyper,
    DecomposableState,
    DecomposableForecasterParams,
    DecomposableVerbs,
    string,
    NoAnswers,
    DecomposableFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/decomposable-forecaster',
      kind: 'other',
      channels: { fit: DECOMPOSABLE_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          changepoints: int(0, Math.max(50, h.changepoints), { default: h.changepoints, label: 'changepoints' }),
          changepointScale: real(0.001, Math.max(10, h.changepointScale), {
            default: h.changepointScale,
            label: 'changepoint prior scale',
          }),
          changepointRange: real(0.1, 1, { default: h.changepointRange, label: 'changepoints in the first' }),
          seasonality: choice(['additive', 'multiplicative'] as const, { default: h.seasonality }),
          solver: decomposableSolvers.space,
        }),
      algorithm: (data, h) => decomposableAlgorithm(dataOf(data), h),
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const y = dataOf(data)
        const spec = specOf(h)
        const problem = problemOf(y, spec)
        const { design, scale } = problem
        const at = readingOf(design, problem.columns, s.theta, scale)
        const offsets = offsetsOf(spec.holidayWindow).length
        const first = 2 + design.changepoints.length + layoutOf(design).seasons
        const other = design.multiplicative ? 1 : scale
        return {
          spec,
          series: Array.from(y),
          scale,
          theta: [...s.theta],
          offset: (s.theta[0] ?? 0) * scale,
          slope: ((s.theta[1] ?? 0) * scale) / Math.max(1, y.length - 1),
          changepoints: [...design.changepoints],
          slopeChanges: changesOf(design, s.theta, scale),
          holidayEffects: Object.fromEntries(
            Object.keys(spec.holidays).map((name, k) => [
              name,
              toFlat(
                mul(sliceAxis(asTensor(s.theta, 'float64'), 0, first + k * offsets, first + (k + 1) * offsets), other),
              ),
            ]),
          ),
          sigma: noiseOf(s.theta) * scale,
          logLikelihood: logLikelihoodOf(problem, s.theta, at.fitted),
          converged: s.gradient <= h.tol,
        }
      },
      verbs: (p) => ({
        forecast: (horizon, options = {}) => forecastOf(p, horizon, options),
        components: (horizon = 0) => {
          const design = designOf(p.spec, p.series.length)
          const at = readingOf(design, columnsOf(design, p.series.length + horizon), p.theta, p.scale)
          return {
            trend: column(at.trend),
            seasonal: at.seasonal.map((s) => column(s)),
            holiday: column(at.holiday),
            fitted: column(at.fitted),
          }
        },
      }),
      contract: (data, h) => {
        const spec = specOf(h)
        const problem = problemOf(dataOf(data), spec)
        const { design, columns, scale } = problem
        const { changes } = layoutOf(design)
        const read = (s: DecomposableState): Reading => readingOf(design, columns, s.theta, scale)
        const tensor = (description: string, pick: (s: DecomposableState) => number[] | number[][]) =>
          derived<DecomposableState>({
            description,
            compute: (s) => asTensor(pick(s), 'float64') as Tensor<'float64'>,
          })
        return {
          'solver/logLikelihood': derived<DecomposableState>({
            description: ABOUT.logLikelihood,
            compute: (s) => logLikelihoodOf(problem, s.theta, read(s).fitted),
          }),
          'solver/objective': derived<DecomposableState>({ description: ABOUT.objective, compute: (s) => s.objective }),
          'decomposable/sigma': derived<DecomposableState>({
            description: ABOUT.sigma,
            compute: (s) => noiseOf(s.theta) * scale,
          }),
          'decomposable/trend': tensor(ABOUT.trend, (s) => read(s).trend),
          ...(changes > 0
            ? {
                'decomposable/slopeChanges': tensor(ABOUT.slopeChanges, (s) => changesOf(design, s.theta, scale)),
              }
            : {}),
          ...(design.seasons.length > 0
            ? { 'decomposable/seasonal': tensor(ABOUT.seasonal, (s) => read(s).seasonal) }
            : {}),
          ...(design.holidays.length > 0
            ? { 'decomposable/holiday': tensor(ABOUT.holiday, (s) => read(s).holiday) }
            : {}),
        }
      },
      records: () => [],
      update: (h, changes) => complete({ ...h, ...changes }),
    },
    complete({ ...defaults, ...hyper }),
  )
}
