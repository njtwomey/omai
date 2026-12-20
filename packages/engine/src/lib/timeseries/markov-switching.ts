/**
 * Markov-switching autoregressions (Hamilton 1989): the series follows one of a few regimes, each with its own mean,
 * autoregression or noise, and the regime moves as a hidden Markov chain. The model is a hidden Markov model on the
 * chain of `lib/pgm`: forward-backward gives the likelihood and the probability of each regime at each step, Viterbi
 * the most likely path, and the fit is by expectation-maximisation or by any solver of `smoothSolvers` on the exact
 * gradient of the likelihood. Forecasts carry the exact mean and variance over every future path of the regimes.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  type LearnData,
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import {
  analyticObjective,
  familySolvers,
  type SolverStepChannels,
  slotAlgorithm,
  solverConfigOf,
  solverStepChannels,
  type VectorParams,
} from '../optim/index.ts'
import { type ChainModel, viterbi } from '../pgm/index.ts'
import { bool, choice, dict, int, type SpaceValue } from '../space/index.ts'
import { arange, asTensor, sizeOf, type Tensor, type TensorLike, toFlat, zeros } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  derived,
  type ModeSpec,
  type ModeTable,
  onlyWhen,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { column, horizonOf, noRows, normalInterval, seriesOf } from './_forecaster.ts'
import {
  ahead,
  byRegime,
  chainOf,
  decode,
  type Evaluation,
  encode,
  evaluate,
  gradientOf,
  type Layout,
  layoutOf,
  MAX_STATES,
  mstep,
  orderOf,
  relabel,
  startOf,
  stationaryOf,
} from './_markov-switching.ts'
import { asSeries } from './_series.ts'
import {
  FORECASTER_FIT,
  type Forecast,
  type ForecasterFitChannels,
  type ForecastOptions,
  type ForecastVerbs,
} from './forecasters.ts'

/** Which Markov-switching autoregression. */
export interface MarkovSwitchingSpec {
  /** The number of regimes (default 2). */
  readonly regimes?: number
  /** The order of the autoregression (default 0: a mean and noise only). */
  readonly order?: number
  /**
   * How the autoregression reads its lags. `mean` (default, Hamilton's) takes each lag about the mean of the regime of
   * its own time, so a change of regime moves the level at once; `intercept` is a regression on the lags with an
   * intercept per regime, so the level moves gradually. The two are the same at order 0.
   */
  readonly form?: 'mean' | 'intercept'
  /** Whether each regime has its own mean or intercept (default true). */
  readonly switchingMean?: boolean
  /** Whether each regime has its own autoregressive coefficients (default false). */
  readonly switchingCoefficients?: boolean
  /** Whether each regime has its own noise variance (default false). */
  readonly switchingVariance?: boolean
}

/** The parameters of a Markov-switching autoregression. */
export type MarkovSwitchingParameters = {
  /** `transition[i][j]` is the probability of moving from regime i to regime j. */
  readonly transition: number[][]
  /** The mean (`form: 'mean'`) or intercept (`form: 'intercept'`) of each regime. */
  readonly means: number[]
  /** The autoregressive coefficients of each regime, lag 1 first (the same rows unless they switch). */
  readonly coefficients: number[][]
  /** The noise variance of each regime (the same values unless it switches). */
  readonly variances: number[]
}

/** What the data say about the regimes under given parameters. */
export interface MarkovSwitchingRegimes {
  /** The log-likelihood of the observations after the first `order`. */
  readonly logLikelihood: number
  /** The probability of each regime at each step given the values up to it `[n - order, regimes]`. */
  readonly filtered: Tensor<'float64'>
  /** The same given every value. */
  readonly smoothed: Tensor<'float64'>
  /** The most likely sequence of regimes, one a step (Viterbi). */
  readonly path: number[]
}

/** Forecasts under switching: the mean, the interval and the probability of each regime at each step ahead. */
export interface MarkovSwitchingForecast extends Forecast {
  /** `[horizon, regimes]`. */
  readonly probabilities: Tensor<'float64'>
}

// A type, not an interface: it is part of the parameters, which are JSON.
type Spec = {
  readonly regimes: number
  readonly order: number
  readonly form: 'mean' | 'intercept'
  readonly switchingMean: boolean
  readonly switchingCoefficients: boolean
  readonly switchingVariance: boolean
}

function specOf(spec: MarkovSwitchingSpec): Spec {
  const out: Spec = {
    regimes: spec.regimes ?? 2,
    order: spec.order ?? 0,
    form: spec.form ?? 'mean',
    switchingMean: spec.switchingMean ?? true,
    switchingCoefficients: spec.switchingCoefficients ?? false,
    switchingVariance: spec.switchingVariance ?? false,
  }
  if (!(Number.isInteger(out.regimes) && out.regimes >= 2))
    throw new OmaiError('value', `markovSwitching: two regimes or more, got ${out.regimes}`)
  if (!(Number.isInteger(out.order) && out.order >= 0))
    throw new OmaiError('value', `markovSwitching: the order is a whole number, got ${out.order}`)
  if (!(out.switchingMean || out.switchingVariance || (out.switchingCoefficients && out.order > 0)))
    throw new OmaiError('value', 'markovSwitching: something must differ between the regimes')
  const states = out.regimes ** (out.form === 'mean' ? out.order + 1 : 1)
  if (states > MAX_STATES)
    throw new OmaiError(
      'value',
      `markovSwitching: ${out.regimes} regimes at order ${out.order} need ${states} states, more than ${MAX_STATES}; use form 'intercept'`,
    )
  return out
}

function series(y: TensorLike, who: string): Float64Array {
  const x = asSeries(y, who)
  if (!x.every((v) => Number.isFinite(v))) throw new OmaiError('value', `${who}: the series must be finite`)
  return x
}

function layoutFor(y: TensorLike, spec: Spec): Layout {
  if (sizeOf(asTensor(y).shape) <= spec.order)
    throw new OmaiError('value', `markovSwitching: more values than the order ${spec.order} are needed`)
  return layoutOf(y, spec.regimes, spec.order, spec.form === 'mean', {
    mean: spec.switchingMean,
    coefficients: spec.switchingCoefficients,
    variance: spec.switchingVariance,
  })
}

function checked(parameters: MarkovSwitchingParameters, spec: Spec): MarkovSwitchingParameters {
  const { transition, means, coefficients, variances } = parameters
  const K = spec.regimes
  const shaped =
    transition.length === K &&
    transition.every((r) => r.length === K) &&
    means.length === K &&
    coefficients.length === K &&
    coefficients.every((r) => r.length === spec.order) &&
    variances.length === K
  if (!shaped)
    throw new OmaiError('shape', `markovSwitching: parameters for ${K} regimes at order ${spec.order} expected`)
  if (!variances.every((v) => v > 0)) throw new OmaiError('value', 'markovSwitching: variances must be positive')
  return parameters
}

/**
 * The hidden Markov model that a switching autoregression is on a series: the chain for `forwardBackward`, `viterbi`
 * and the rest of `lib/pgm`, and the regime each of its states is in. With `form: 'mean'` a state holds the last
 * `order + 1` regimes, so there are `regimes ** (order + 1)` of them.
 *
 * @param y - The series.
 * @param parameters - The model's parameters.
 * @param spec - Which model.
 * @returns The chain over the steps after the first `order`, and the current regime of each state.
 * @example
 * ```ts
 * import { markovSwitchingChain } from 'omai-engine/timeseries'
 * const p = { transition: [[0.9, 0.1], [0.2, 0.8]], means: [0, 3], coefficients: [[0.5], [0.5]], variances: [1, 1] }
 * const model = markovSwitchingChain([0, 1, 0, 3, 4, 3], p, { order: 1 })
 * model.regimeOf // => [0, 1, 0, 1]
 * model.chain.logEmission.length // => 5
 * ```
 */
export function markovSwitchingChain(
  y: TensorLike,
  parameters: MarkovSwitchingParameters,
  spec: MarkovSwitchingSpec = {},
): { readonly chain: ChainModel; readonly regimeOf: number[] } {
  const s = specOf(spec)
  const layout = layoutFor(series(y, 'markovSwitchingChain'), s)
  return { chain: chainOf(layout, checked(parameters, s)), regimeOf: layout.history.map((h) => h[0] ?? 0) }
}

function regimesOf(layout: Layout, parameters: MarkovSwitchingParameters): MarkovSwitchingRegimes {
  const order = toFlat(arange(layout.K))
  const e = evaluate(layout, parameters)
  return {
    logLikelihood: e.logLikelihood,
    filtered: asTensor(byRegime(layout, e.filtered, order), 'float64') as Tensor<'float64'>,
    smoothed: asTensor(byRegime(layout, e.smoothed, order), 'float64') as Tensor<'float64'>,
    path: viterbi(chainOf(layout, parameters)).path.map((s) => layout.history[s]?.[0] ?? 0),
  }
}

/**
 * The regimes of a series under given parameters: the likelihood, the filtered and smoothed probability of each regime
 * at each step and the most likely path.
 *
 * @param y - The series.
 * @param parameters - The model's parameters.
 * @param spec - Which model.
 * @returns The regimes over the steps after the first `order`.
 * @index function Regime probabilities and path of a switching autoregression.
 * @example
 * ```ts
 * import { markovSwitchingRegimes } from 'omai-engine/timeseries'
 * const p = { transition: [[0.9, 0.1], [0.1, 0.9]], means: [0, 5], coefficients: [[], []], variances: [1, 1] }
 * markovSwitchingRegimes([0.2, -0.1, 4.8, 5.3, 0.4], p).path // => [0, 0, 1, 1, 0]
 * ```
 */
export function markovSwitchingRegimes(
  y: TensorLike,
  parameters: MarkovSwitchingParameters,
  spec: MarkovSwitchingSpec = {},
): MarkovSwitchingRegimes {
  const s = specOf(spec)
  return regimesOf(layoutFor(series(y, 'markovSwitchingRegimes'), s), checked(parameters, s))
}

/**
 * Forecasts after a series: the mean and variance of each step ahead over every path the regimes can take (exact, by
 * carrying the first two moments of each regime forward), with a normal interval of that mean and variance. The
 * predictive distribution itself is a mixture, so the interval is an approximation.
 *
 * @param y - The series.
 * @param parameters - The model's parameters.
 * @param spec - Which model.
 * @param horizon - How many steps.
 * @param options - The coverage of the interval (default 0.95).
 * @returns The means, the interval and the probability of each regime at each step.
 * @example
 * ```ts
 * import { markovSwitchingForecast } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * const p = { transition: [[0.9, 0.1], [0.1, 0.9]], means: [0, 5], coefficients: [[], []], variances: [1, 1] }
 * const f = markovSwitchingForecast([0.2, -0.1, 4.8, 5.3], p, {}, 1)
 * toFlat(f.probabilities).map((v) => Math.round(v * 100) / 100) // => [0.1, 0.9]
 * ```
 */
export function markovSwitchingForecast(
  y: TensorLike,
  parameters: MarkovSwitchingParameters,
  spec: MarkovSwitchingSpec,
  horizon: number,
  options: ForecastOptions = {},
): MarkovSwitchingForecast {
  const s = specOf(spec)
  const x = series(y, 'markovSwitchingForecast')
  const layout = layoutFor(x, s)
  const p = checked(parameters, s)
  const last = evaluate(layout, p).filtered.at(-1) ?? []
  const f = ahead(layout, p, x, last, horizonOf(horizon, 'markovSwitchingForecast'))
  const mean = column(f.mean)
  const spread = column(f.variance.map(Math.sqrt))
  return {
    mean,
    interval: normalInterval(mean, spread, options.level ?? 0.95),
    probabilities: asTensor(f.probabilities, 'float64') as Tensor<'float64'>,
  }
}

/** What a solver of {@link markovSwitchingSolvers} maximises the likelihood of. */
export interface MarkovSwitchingProblem {
  readonly layout: Layout
  readonly x0: number[]
}

type SwitchingObjective = (x: ArrayLike<number>) => {
  readonly evaluation: Evaluation | undefined
  readonly value: number
  readonly gradient: number[]
}

const objectives = new WeakMap<Layout, SwitchingObjective>()

/** The objective and its gradient at a point; the work at the last point is kept, one per layout. */
function objectiveOf(layout: Layout): SwitchingObjective {
  let kept = objectives.get(layout)
  if (kept !== undefined) return kept
  let at: number[] = []
  let found: ReturnType<SwitchingObjective> | undefined
  kept = (x) => {
    if (found === undefined || at.length !== x.length || at.some((v, i) => v !== x[i])) {
      at = Array.from(x)
      let evaluation: Evaluation | undefined
      try {
        evaluation = evaluate(layout, decode(layout, at))
      } catch (error) {
        // No regime gives some observation any density: a line search backs away from here.
        if (!(error instanceof OmaiError)) throw error
      }
      const usable = evaluation !== undefined && Number.isFinite(evaluation.logLikelihood)
      found = {
        evaluation,
        value: usable ? -(evaluation as Evaluation).logLikelihood / layout.T : 1e10,
        gradient: usable
          ? gradientOf(layout, evaluation as Evaluation).map((g) => -g / layout.T)
          : toFlat(zeros([at.length])),
      }
    }
    return found
  }
  objectives.set(layout, kept)
  return kept
}

type EmState = {
  readonly x: Float64Array
  readonly value: number
  readonly grad: Float64Array
  readonly step: number
  readonly gain: number
  readonly nfev: number
}

const emMode: ModeSpec<MarkovSwitchingProblem, EmState, VectorParams> = {
  description:
    'expectation-maximisation (Hamilton 1990): forward-backward gives the probabilities of the regimes and of the moves between them, then the transitions, means, coefficients and variances are re-estimated from those weights',
  space: dict({}),
  make: ({ layout, x0 }): Algorithm<EmState> => {
    const objective = objectiveOf(layout)
    // The state keeps the iterate and its gradient as the typed storage that every smooth solver's state holds.
    const stored = (v: readonly number[]): Float64Array => (asTensor(v, 'float64') as Tensor<'float64'>).data
    const state = (x: readonly number[], step: number, gain: number, nfev: number): EmState => {
      const at = objective(x)
      return { x: stored(x), value: at.value, grad: stored(at.gradient), step, gain, nfev }
    }
    return {
      name: 'markov-switching-em',
      config: {},
      init: () => state(x0, 0, Number.POSITIVE_INFINITY, 0),
      step: (s) => {
        const { evaluation } = objective(s.x)
        if (evaluation === undefined) return { ...s, step: 0, gain: 0, nfev: s.nfev + 1 }
        const next = encode(layout, mstep(layout, evaluation))
        const length = Math.hypot(...next.map((v, i) => v - (s.x[i] ?? 0)))
        const after = state(next, length, 0, s.nfev + 1)
        return { ...after, gain: s.value - after.value }
      },
      // A step that moves nothing: the point is fixed even where a variance rests on its floor.
      done: (s) => (s.gain < 1e-12 ? 'converged' : undefined),
      reason: (_s, _t, status) => (status === 'converged' ? 'the gain of an EM step fell below 1e-12' : undefined),
    }
  },
  params: (s) => ({ x: Array.from(s.x) }),
}

/**
 * The ways to fit a Markov-switching autoregression: `{ kind: 'em' }` (default) beside every solver of
 * `smoothSolvers` on the likelihood per observation with its exact gradient.
 *
 * @index table Solvers of switching models: EM beside the smooth solvers.
 * @example
 * ```ts
 * import { markovSwitchingSolvers } from 'omai-engine/timeseries'
 * markovSwitchingSolvers.modeOf({ kind: 'em' }).name // => 'em'
 * markovSwitchingSolvers.names.includes('bfgs') // => true
 * ```
 */
export const markovSwitchingSolvers: ModeTable<MarkovSwitchingProblem, VectorParams> = familySolvers(
  { em: emMode },
  ({ layout, x0 }: MarkovSwitchingProblem) => {
    const objective = objectiveOf(layout)
    return {
      objective: analyticObjective({ value: (x) => objective(x).value, gradient: (x) => objective(x).gradient }),
      x0,
    }
  },
  { label: 'solver', description: 'how the likelihood of the switching model is maximised', default: 'em' },
)

/** The options of {@link markovSwitchingAlgorithm}. */
export interface MarkovSwitchingOptions extends MarkovSwitchingSpec {
  /** A value of `markovSwitchingSolvers.space` (default `{ kind: 'em' }`). */
  readonly solver?: SpaceValue
  /** Stop once the largest entry of the gradient per observation is at most this (default 1e-5). */
  readonly tol?: number
  /** Where the solver starts (default: one autoregression, the regimes spread about it). */
  readonly start?: MarkovSwitchingParameters
}

/** The state of {@link markovSwitchingAlgorithm}. */
export type MarkovSwitchingState = {
  /** The parameters as one unconstrained vector. */
  readonly u: number[]
  /** The negative log-likelihood per observation and the largest entry of its gradient. */
  readonly objective: number
  readonly gradient: number
  readonly solver: unknown
  /** The solver's steps so far. */
  readonly steps: number
}

/** What {@link markovSwitchingAlgorithm} writes. */
export interface MarkovSwitchingStepChannels {
  readonly objective: Stepped<Tensor<'float64'>>
  readonly logLikelihood: Stepped<Tensor<'float64'>>
  readonly gradient: Stepped<Tensor<'float64'>>
  readonly gradNorm: Stepped<Tensor<'float64'>>
  readonly step: Stepped<Tensor<'float64'>>
  readonly lr: Stepped<Tensor<'float64'>>
  readonly transition: TensorSteps<'float64'>
  readonly means: TensorSteps<'float64'>
  readonly coefficients: TensorSteps<'float64'>
  readonly variances: TensorSteps<'float64'>
  readonly filtered: TensorSteps<'float64'>
  readonly smoothed: TensorSteps<'float64'>
}

const ABOUT = {
  objective: 'the negative log-likelihood per observation',
  logLikelihood: 'the log-likelihood at the iterate',
  gradient: 'the largest gradient entry',
  transition: 'the probabilities of moving between the regimes',
  means: 'the mean or intercept of each regime',
  coefficients: 'the autoregressive coefficients of each regime',
  variances: 'the noise variance of each regime',
  filtered: 'the probability of each regime at each step, given the values up to it',
  smoothed: 'the probability of each regime at each step, given every value',
} as const

/**
 * The channels of {@link markovSwitchingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { MARKOV_SWITCHING_STEPS } from 'omai-engine/timeseries'
 * Object.keys(MARKOV_SWITCHING_STEPS).includes('smoothed') // => true
 * ```
 */
export const MARKOV_SWITCHING_STEPS: ChannelTable<MarkovSwitchingStepChannels> = {
  objective: stepChannels.real(ABOUT.objective, 'lower'),
  logLikelihood: stepChannels.real(ABOUT.logLikelihood, 'higher'),
  gradient: stepChannels.real(ABOUT.gradient, 'lower'),
  gradNorm: stepChannels.real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
  ),
  step: stepChannels.real('the length of the last step'),
  lr: onlyWhen('the gradient solver', stepChannels.real('the learning rate of the last step')),
  transition: stepChannels.float64(ABOUT.transition, 'regimes', 'regimes'),
  means: stepChannels.float64(ABOUT.means, 'regimes'),
  coefficients: onlyWhen('order above 0', stepChannels.float64(ABOUT.coefficients, 'regimes', 'lags')),
  variances: stepChannels.float64(ABOUT.variances, 'regimes'),
  filtered: stepChannels.float64(ABOUT.filtered, 'steps', 'regimes'),
  smoothed: stepChannels.float64(ABOUT.smoothed, 'steps', 'regimes'),
}

/** The parameters and regimes at a point, the regimes in their naming order. */
function reading(layout: Layout, u: readonly number[]) {
  const raw = decode(layout, u)
  const order = orderOf(layout, raw)
  const evaluation = objectiveOf(layout)(u).evaluation ?? evaluate(layout, raw)
  return {
    raw,
    order,
    parameters: relabel(raw, order),
    logLikelihood: evaluation.logLikelihood,
    filtered: byRegime(layout, evaluation.filtered, order),
    smoothed: byRegime(layout, evaluation.smoothed, order),
  }
}

type Reading = ReturnType<typeof reading>

/** {@link reading}, once per state. */
function readingsOf(layout: Layout): (s: MarkovSwitchingState) => Reading {
  const cache = new WeakMap<MarkovSwitchingState, Reading>()
  return (s) => {
    let found = cache.get(s)
    if (found === undefined) {
      found = reading(layout, s.u)
      cache.set(s, found)
    }
    return found
  }
}

interface Prepared {
  readonly layout: Layout
  readonly x0: number[]
  readonly solver: SpaceValue
}

function prepare(y: Float64Array, options: MarkovSwitchingOptions): Prepared {
  const spec = specOf(options)
  const layout = layoutFor(y, spec)
  const groups = (on: boolean): number => (on ? spec.regimes : 1)
  const free =
    spec.regimes * (spec.regimes - 1) +
    groups(spec.switchingMean) +
    groups(spec.switchingCoefficients) * spec.order +
    groups(spec.switchingVariance)
  // A fit needs more observations than parameters.
  if (layout.T <= free)
    throw new OmaiError('value', `markovSwitching: ${y.length} values are too few for ${free} parameters`)
  const start = options.start === undefined ? startOf(layout) : checked(options.start, spec)
  return {
    layout,
    x0: encode(layout, start),
    solver: solverConfigOf(markovSwitchingSolvers, options.solver ?? { kind: 'em' }),
  }
}

/**
 * The fit of a Markov-switching autoregression as a traced algorithm: one iteration of expectation-maximisation (or of
 * the chosen solver) a step, with the parameters and the probability of each regime at each step logged as it goes.
 *
 * @param y - The series.
 * @param options - The model, the solver and the start.
 * @returns The algorithm.
 * @index algorithm Fit a Markov-switching autoregression, one iteration a step.
 * @example
 * ```ts
 * import { markovSwitchingAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const y = [0.1, -0.2, 0.3, 0, 5.1, 4.8, 5.2, 5, 0.2, -0.1, 0.1, 4.9, 5.1]
 * runAlgorithm(markovSwitchingAlgorithm(y), { maxSteps: 100 }).status // => 'converged'
 * ```
 */
export function markovSwitchingAlgorithm(
  y: TensorLike,
  options: MarkovSwitchingOptions = {},
): Algorithm<MarkovSwitchingState, keyof MarkovSwitchingStepChannels> {
  const x = series(y, 'markovSwitchingAlgorithm')
  const spec = specOf(options)
  const { layout, x0, solver } = prepare(x, options)
  const K = spec.regimes
  const p = spec.order
  const read = readingsOf(layout)
  const config = { ...spec, nobs: layout.T, solver } as unknown as Json
  return slotAlgorithm<MarkovSwitchingState, MarkovSwitchingProblem>({
    name: 'markov-switching',
    config,
    schema: {
      metrics: {
        objective: { description: ABOUT.objective, direction: 'lower', quantity: 'objective' },
        logLikelihood: { description: ABOUT.logLikelihood, direction: 'higher' },
        gradient: { description: ABOUT.gradient, direction: 'lower', quantity: 'stationarity' },
      },
      tensors: {
        transition: { role: 'param', description: ABOUT.transition, shape: [K, K] },
        means: { role: 'param', description: ABOUT.means, shape: [K] },
        ...(p > 0 ? { coefficients: { role: 'param', description: ABOUT.coefficients, shape: [K, p] } } : {}),
        variances: { role: 'param', description: ABOUT.variances, shape: [K] },
        filtered: { role: 'state', description: ABOUT.filtered, shape: [layout.T, K] },
        smoothed: { role: 'state', description: ABOUT.smoothed, shape: [layout.T, K] },
      },
    },
    table: markovSwitchingSolvers,
    problem: { layout, x0 },
    solver,
    tol: options.tol ?? 1e-5,
    view: (r) => ({
      u: Array.from(r.x),
      objective: r.value,
      gradient: r.grad.reduce((a, b) => Math.max(a, Math.abs(b)), 0),
    }),
    observe: (s) => {
      const at = read(s)
      const { parameters } = at
      return {
        metrics: { objective: s.objective, logLikelihood: at.logLikelihood, gradient: s.gradient },
        tensors: {
          transition: { role: 'param', value: parameters.transition.flat(), shape: [K, K] },
          means: { role: 'param', value: parameters.means, shape: [K] },
          ...(p > 0 ? { coefficients: { role: 'param', value: parameters.coefficients.flat(), shape: [K, p] } } : {}),
          variances: { role: 'param', value: parameters.variances, shape: [K] },
          filtered: { role: 'state', value: at.filtered.flat(), shape: [layout.T, K] },
          smoothed: { role: 'state', value: at.smoothed.flat(), shape: [layout.T, K] },
        },
      }
    },
  }) as Algorithm<MarkovSwitchingState, keyof MarkovSwitchingStepChannels>
}

/** The hyperparameters of {@link markovSwitchingForecaster}. */
export interface MarkovSwitchingForecasterHyper extends Required<MarkovSwitchingSpec> {
  /** A value of `markovSwitchingSolvers.space`. */
  readonly solver: SpaceValue
  readonly maxIterations: number
  readonly tol: number
}

/** The fitted parameters of {@link markovSwitchingForecaster}; the regimes are named in order of their means. */
export type MarkovSwitchingForecasterParams = MarkovSwitchingParameters & {
  readonly spec: Spec
  /** How long each regime lasts on average once entered, `1 / (1 - transition[k][k])`. */
  readonly durations: number[]
  /** The share of the time spent in each regime in the long run. */
  readonly stationary: number[]
  /** The probability of each regime at each step after the first `order`, and the most likely path. */
  readonly filtered: number[][]
  readonly smoothed: number[][]
  readonly path: number[]
  readonly series: number[]
  readonly logLikelihood: number
  readonly aic: number
  readonly bic: number
  readonly converged: boolean
}

/** What a fitted {@link markovSwitchingForecaster} does. */
export interface MarkovSwitchingVerbs extends ForecastVerbs {
  forecast(horizon: number, options?: ForecastOptions): MarkovSwitchingForecast
  /** The regimes of the series fitted. */
  regimes(): MarkovSwitchingRegimes
}

/** What the fit of {@link markovSwitchingForecaster} can report. */
export interface MarkovSwitchingFitChannels extends ForecasterFitChannels, SolverStepChannels {
  readonly 'solver/objective': Stepped<Tensor<'float64'>>
  readonly 'markov/transition': TensorSteps<'float64'>
  readonly 'markov/means': TensorSteps<'float64'>
  readonly 'markov/coefficients': TensorSteps<'float64'>
  readonly 'markov/variances': TensorSteps<'float64'>
  readonly 'markov/filtered': TensorSteps<'float64'>
  readonly 'markov/smoothed': TensorSteps<'float64'>
}

/**
 * The fit channels of {@link markovSwitchingForecaster}.
 *
 * @example
 * ```ts
 * import { MARKOV_SWITCHING_FIT } from 'omai-engine/timeseries'
 * Object.keys(MARKOV_SWITCHING_FIT).includes('markov/smoothed') // => true
 * ```
 */
export const MARKOV_SWITCHING_FIT: ChannelTable<MarkovSwitchingFitChannels> = {
  ...FORECASTER_FIT,
  ...solverStepChannels,
  'solver/objective': stepChannel(ABOUT.objective, valueTypes.real(), 'lower'),
  'markov/transition': stepChannels.float64(ABOUT.transition, 'regimes', 'regimes'),
  'markov/means': stepChannels.float64(ABOUT.means, 'regimes'),
  'markov/coefficients': onlyWhen('order above 0', stepChannels.float64(ABOUT.coefficients, 'regimes', 'lags')),
  'markov/variances': stepChannels.float64(ABOUT.variances, 'regimes'),
  'markov/filtered': stepChannels.float64(ABOUT.filtered, 'steps', 'regimes'),
  'markov/smoothed': stepChannels.float64(ABOUT.smoothed, 'steps', 'regimes'),
}

/** The type of {@link markovSwitchingForecaster}. */
export type MarkovSwitchingForecaster = ObservableEstimator<
  MarkovSwitchingForecasterHyper,
  MarkovSwitchingState,
  MarkovSwitchingForecasterParams,
  MarkovSwitchingVerbs,
  string,
  NoAnswers,
  MarkovSwitchingFitChannels,
  NoChannels
>

/**
 * A Markov-switching autoregression as a forecaster: `fit({ x: series })` finds the regimes and gives their parameters,
 * the probability of each at each step and the most likely path; `forecast(horizon)` the mean, the interval and the
 * probability of each regime ahead. The likelihood has several maxima: the fit finds one from a fixed start. `session`
 * steps through the iterations; the channels of `MARKOV_SWITCHING_FIT` record the parameters and probabilities at
 * every one.
 *
 * @param hyper - The model, the solver and the budget.
 * @returns The estimator.
 * @index estimator Markov-switching autoregression: regimes, their probabilities and forecasts.
 * @example
 * ```ts
 * import { markovSwitchingForecaster } from 'omai-engine/timeseries'
 * const x = [0.1, -0.2, 0.3, 0, 5.1, 4.8, 5.2, 5, 0.2, -0.1, 0.1, 4.9, 5.1]
 * const fitted = markovSwitchingForecaster().fit({ x })
 * fitted.params.path // => [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1]
 * fitted.params.means.map((m) => Math.round(m)) // => [0, 5]
 * ```
 */
export function markovSwitchingForecaster(
  hyper: Partial<MarkovSwitchingForecasterHyper> = {},
): MarkovSwitchingForecaster {
  checkOptions('timeseries/markov-switching-forecaster', hyper, {
    solver: 'any',
    maxIterations: 'number',
    tol: 'number',
    regimes: 'number',
    order: 'number',
    form: ['mean', 'intercept'],
    switchingMean: 'boolean',
    switchingCoefficients: 'boolean',
    switchingVariance: 'boolean',
  })
  const defaults: MarkovSwitchingForecasterHyper = {
    regimes: 2,
    order: 0,
    form: 'mean',
    switchingMean: true,
    switchingCoefficients: false,
    switchingVariance: false,
    solver: solverConfigOf(markovSwitchingSolvers, { kind: 'em' }),
    maxIterations: 500,
    tol: 1e-5,
  }
  const complete = (h: MarkovSwitchingForecasterHyper): MarkovSwitchingForecasterHyper => ({
    ...h,
    solver: solverConfigOf(markovSwitchingSolvers, h.solver),
  })
  const dataOf = (data: LearnData): Float64Array => seriesOf(data, 'markovSwitchingForecaster')
  return observable<
    MarkovSwitchingForecasterHyper,
    MarkovSwitchingState,
    MarkovSwitchingForecasterParams,
    MarkovSwitchingVerbs,
    string,
    NoAnswers,
    MarkovSwitchingFitChannels,
    NoChannels
  >(
    {
      name: 'timeseries/markov-switching-forecaster',
      kind: 'other',
      channels: { fit: MARKOV_SWITCHING_FIT, predict: NO_CHANNELS },
      chain: () => noRows,
      defaults,
      hyperSpace: (h) =>
        dict({
          regimes: int(2, 8, { default: h.regimes, label: 'regimes' }),
          order: int(0, 12, { default: h.order, label: 'autoregressive order' }),
          form: choice(['mean', 'intercept'], { default: h.form, label: 'lags about' }),
          switchingMean: bool({ default: h.switchingMean, label: 'the mean switches' }),
          switchingCoefficients: bool({ default: h.switchingCoefficients, label: 'the coefficients switch' }),
          switchingVariance: bool({ default: h.switchingVariance, label: 'the variance switches' }),
          solver: markovSwitchingSolvers.space,
        }),
      algorithm: (data, h) => markovSwitchingAlgorithm(dataOf(data), h),
      maxSteps: (h) => h.maxIterations,
      params: (s, data, h) => {
        const y = dataOf(data)
        const spec = specOf(h)
        const layout = layoutFor(y, spec)
        const at = reading(layout, s.u)
        const rank = at.order.map((_, k) => at.order.indexOf(k))
        const path = viterbi(chainOf(layout, at.raw)).path.map((state) => rank[layout.history[state]?.[0] ?? 0] ?? 0)
        const { transition } = at.parameters
        const free = s.u.length
        return {
          ...at.parameters,
          spec,
          durations: transition.map((row, k) => 1 / (1 - (row[k] ?? 0))),
          stationary: stationaryOf(transition),
          filtered: at.filtered,
          smoothed: at.smoothed,
          path,
          series: Array.from(y),
          logLikelihood: at.logLikelihood,
          aic: 2 * free - 2 * at.logLikelihood,
          bic: Math.log(layout.T) * free - 2 * at.logLikelihood,
          // The run's own verdict on the state it ended at (EM's gain, or the solver's test), as the tape says.
          converged: markovSwitchingAlgorithm(y, h).done?.(s, Number.MAX_SAFE_INTEGER) === 'converged',
        }
      },
      verbs: (p) => ({
        forecast: (horizon, options = {}) => markovSwitchingForecast(p.series, p, p.spec, horizon, options),
        regimes: () => regimesOf(layoutFor(p.series, p.spec), p),
      }),
      contract: (data, h) => {
        const spec = specOf(h)
        const layout = layoutFor(dataOf(data), spec)
        const read = readingsOf(layout)
        const tensor = (description: string, pick: (r: Reading) => number[] | number[][]) =>
          derived<MarkovSwitchingState>({
            description,
            compute: (s) => asTensor(pick(read(s)), 'float64') as Tensor<'float64'>,
          })
        return {
          'solver/logLikelihood': derived<MarkovSwitchingState>({
            description: ABOUT.logLikelihood,
            compute: (s) => read(s).logLikelihood,
          }),
          'markov/transition': tensor(ABOUT.transition, (r) => r.parameters.transition),
          'markov/means': tensor(ABOUT.means, (r) => r.parameters.means),
          ...(spec.order > 0
            ? { 'markov/coefficients': tensor(ABOUT.coefficients, (r) => r.parameters.coefficients) }
            : {}),
          'markov/variances': tensor(ABOUT.variances, (r) => r.parameters.variances),
          'markov/filtered': tensor(ABOUT.filtered, (r) => r.filtered),
          'markov/smoothed': tensor(ABOUT.smoothed, (r) => r.smoothed),
        }
      },
      records: () => [],
      update: (h, changes) => complete({ ...h, ...changes }),
    },
    complete({ ...defaults, ...hyper }),
  )
}
