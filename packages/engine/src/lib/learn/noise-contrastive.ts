/**
 * Noise-contrastive estimation as estimators with typed observables: an unnormalised density fitted against noise draws
 * (`noiseContrastiveEstimation`), and a conditional model fitted by ranking each observation against noise draws
 * (`rankingNce`). A fit records the objective and the largest score component at every solver step; a query records
 * the model's and the noise's log densities, whose difference is what the discrimination reads.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { Chain, FitReport } from '../estimator/bases/observable.ts'
import type { FitOptions, LearnData, Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { type SteppedEstimator, type SteppedLoop, steppedEstimator, timedSteps } from '../estimator/stepped.ts'
import { key as makeKey } from '../random/index.ts'
import {
  type NceFit,
  type NceOptions,
  type NceProblem,
  newtonMleTraining,
  noiseContrastiveProblem,
  type RankingNceOptions,
  rankingNceProblem,
} from '../stats/index.ts'
import { add, asTensor, mean, sub, type Tensor, type TensorLike, toFlat, type Value } from '../tensor/index.ts'
import {
  type ChannelTable,
  decodeState,
  encodeState,
  onceChannel,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type Tracer,
  tee,
  valueTypes,
} from '../trace/index.ts'

/** What a noise-contrastive fit records at every solver step. */
export interface NceFitChannels {
  /** The objective: the log likelihood of the discrimination. */
  readonly 'solver/logLikelihood': RealSteps
  /** The largest absolute component of its gradient. */
  readonly 'solver/gradientNorm': RealSteps
}

/** What lies behind a noise-contrastive query. */
export interface NcePredictChannels {
  /** The unnormalised log density of the model at each query `[queries]`. */
  readonly 'query/logModel': Tensor<'float64'>
  /** The log density of the noise at each query `[queries]`. */
  readonly 'query/logNoise': Tensor<'float64'>
}

const NCE_FIT: ChannelTable<NceFitChannels> = {
  'solver/logLikelihood': stepChannels.real('the log likelihood of the discrimination', 'higher'),
  'solver/gradientNorm': stepChannels.real('the largest absolute component of the gradient', 'lower'),
}

const NCE_PREDICT: ChannelTable<NcePredictChannels> = {
  'query/logModel': onceChannel('the unnormalised log density of the model', valueTypes.float64(['queries'])),
  'query/logNoise': onceChannel('the log density of the noise', valueTypes.float64(['queries'])),
}

/** The learnt parameters of a noise-contrastive fit. */
export type NceParams = {
  /** The model's parameters. */
  readonly theta: number[]
  /** The fitted log normaliser (0 for the ranking variant). */
  readonly c: number
  /** The objective at the fit. */
  readonly logLikelihood: number
  readonly converged: boolean
  readonly iterations: number
}

/** The hyperparameters of {@link nceEstimator}: the options of `noiseContrastiveEstimation` without its data. */
export interface NceHyper
  extends Pick<NceOptions, 'logModel' | 'theta0' | 'noise' | 'nu' | 'normaliser' | 'c0' | 'solver' | 'maxIterations'> {
  /** The seed of the noise draws, when a fit is given no key (default 0). */
  readonly seed?: number
}

/** The hyperparameters of {@link rankingNceEstimator}. */
export interface RankingNceHyper
  extends Pick<RankingNceOptions, 'logModel' | 'theta0' | 'noise' | 'k' | 'solver' | 'maxIterations'> {
  /** The seed of the noise draws, when a fit is given no key (default 0). */
  readonly seed?: number
}

/** The answers of a density fitted by noise contrast. */
export interface NceAnswers {
  /** The fitted log density at each query, `log p(x; theta) + c` `[queries]`. */
  readonly logDensity: Tensor
}

/** The verbs of a density fitted by noise contrast. */
export interface NceVerbs {
  /** The fitted log density at each row `[queries]`. */
  readonly logDensity: (x: TensorLike) => Tensor
  /** The mean fitted log density of the rows of `x`. */
  readonly score: (data: LearnData) => number
}

/** The answers of a conditional model fitted by ranking. */
export interface RankingNceAnswers {
  /** The score of each observation in its context, `log p(x | c; theta) - log q(x)` `[queries]`. */
  readonly scores: Tensor
}

/** The verbs of a conditional model fitted by ranking. */
export interface RankingNceVerbs extends Verbs {
  /** The score of each observation, given the matching rows of the context. */
  readonly scores: (observations: TensorLike, context?: TensorLike) => Tensor
}

/** A density estimator fitted by noise contrast. */
export type NceEstimator = SteppedEstimator<
  NceHyper,
  NceParams,
  NceVerbs,
  NceAnswers,
  NceFitChannels,
  NcePredictChannels
>

/** A conditional model fitted by ranking, with observables. */
export type RankingNceEstimator = SteppedEstimator<
  RankingNceHyper,
  NceParams,
  RankingNceVerbs,
  RankingNceAnswers,
  NceFitChannels,
  NcePredictChannels,
  Record<never, never>,
  Record<never, never>,
  { readonly context?: TensorLike }
>

// A state of the solver with the count of its steps, which a generic solver does not keep.
type NceState = { readonly solver: unknown; readonly taken: number }

// The loop of a noise-contrastive fit: the solver of the slot on the problem, as `newtonMle` runs it.
function nceLoop(problem: NceProblem, h: Pick<NceHyper, 'solver' | 'maxIterations'>): SteppedLoop<NceState, NceParams> {
  const training = newtonMleTraining(problem.logLikelihood, problem.eta0, {
    ...(h.solver === undefined ? {} : { solver: h.solver }),
    ...(h.maxIterations === undefined ? {} : { maxIterations: h.maxIterations }),
  })
  const solver = training.algorithm
  return {
    algorithm: {
      name: solver.name,
      config: solver.config,
      init: (key, watching) => ({ solver: solver.init(key, watching), taken: 0 }),
      step: (s, ctx) => ({ solver: solver.step(s.solver, ctx), taken: s.taken + 1 }),
      done: (s, t) => solver.done?.(s.solver, t),
      reason: (s, t, status) => solver.reason?.(s.solver, t, status),
      serialise: (s) => ({ solver: encodeState(solver, s.solver), taken: s.taken }),
      deserialise: (json) => {
        const { solver: inner, taken } = json as unknown as { readonly solver: Json; readonly taken: number }
        return { solver: decodeState(solver, inner), taken }
      },
    },
    params: (s) => paramsOf(problem.fit(training.result(s.solver, s.taken))),
    observe: (s) => {
      const metrics = solver.observe?.(s.solver, s.taken).metrics ?? {}
      const loss = metrics['loss']
      return {
        'solver/logLikelihood': metrics['logLikelihood'] ?? (loss === undefined ? undefined : -loss),
        'solver/gradientNorm': metrics['gradientNorm'] ?? metrics['gradNorm'],
      }
    },
    // The key `runAlgorithm` uses when a fit gives it none.
    key: makeKey(0),
    maxSteps: training.maxSteps,
  }
}

const NCE_QUANTITIES = { 'solver/logLikelihood': 'objective', 'solver/gradientNorm': 'stationarity' } as const

// The problems of the two fits, from the data and the hyperparameters.
function densityProblem(data: LearnData, h: NceHyper, options: FitOptions): NceOptions {
  const { seed, ...spec } = h
  return { ...spec, data: data.x, key: resolveKey({ ...options, seed: seed ?? 0 }, 'nceEstimator') }
}

function rankingProblem(data: LearnData, h: RankingNceHyper, options: FitOptions): RankingNceOptions {
  if (data.x === undefined) throw new OmaiError('value', 'rankingNceEstimator: x is required')
  const { seed, ...spec } = h
  const conditional = data.y === undefined ? { data: data.x } : { data: data.y, context: data.x }
  return { ...spec, ...conditional, key: resolveKey({ ...options, seed: seed ?? 0 }, 'rankingNceEstimator') }
}

// The solver's steps, heard from its tape: Newton's names, or a generic solver's loss (the negative log likelihood).
function solverEvents(report: FitReport<NceFitChannels>, tracer: Tracer | undefined): Tracer {
  const heard: Tracer = {
    enabled: true,
    emit: (event) => {
      if (event.type !== 'metric') return
      const at = report.at(event.step)
      if (event.name === 'logLikelihood') at('solver/logLikelihood', () => event.value)
      else if (event.name === 'loss') at('solver/logLikelihood', () => -event.value)
      else if (event.name === 'gradientNorm' || event.name === 'gradNorm') at('solver/gradientNorm', () => event.value)
    },
  }
  return tracer === undefined ? heard : tee(heard, tracer)
}

const paramsOf = (fit: NceFit): NceParams => ({
  theta: toFlat(fit.theta),
  c: fit.c,
  logLikelihood: fit.logLikelihood,
  converged: fit.converged,
  iterations: fit.iterations,
})

// The fit of a problem: the solver of the slot run as `newtonMle` runs it, its steps heard and timed.
function solve(
  problem: NceProblem,
  h: Pick<NceHyper, 'solver' | 'maxIterations'>,
  options: FitOptions,
  report: FitReport<NceFitChannels>,
): NceParams {
  const training = newtonMleTraining(problem.logLikelihood, problem.eta0, {
    ...(h.solver === undefined ? {} : { solver: h.solver }),
    ...(h.maxIterations === undefined ? {} : { maxIterations: h.maxIterations }),
  })
  const { state, steps } = runAlgorithm(timedSteps(training.algorithm, report.span), {
    tracer: solverEvents(report, options.parent?.adopt('solver')),
    maxSteps: training.maxSteps,
  })
  return paramsOf(problem.fit(training.result(state, steps)))
}

/**
 * Noise-contrastive estimation of an unnormalised density as an estimator (Gutmann and Hyvarinen 2010): the rows of `x`
 * are the observations, the model's parameters and its log normaliser are fitted by logistic regression against draws
 * from the noise, and the fitted value answers with the log density.
 *
 * @param hyper - The log model, the start, the noise, the draws per observation and the solver.
 * @returns The estimator.
 * @concept density-estimation
 * @index estimator Unnormalised density fitted by noise-contrastive estimation.
 * @example
 * ```ts
 * import { nceEstimator } from 'omai-engine/learn'
 * import { normal } from 'omai-engine/dists'
 * import { mul, neg, square } from 'omai-engine/tensor'
 * const logModel = (theta, x) => mul(neg(square(x)), mul(theta, 0.5))
 * const fitted = nceEstimator({ logModel, theta0: [1], noise: normal(0, 2) }).fit({ x: [0.1, -0.2, 0.3, -0.1] })
 * fitted.logDensity([0, 1]).shape // => [2]
 * ```
 */
export function nceEstimator(hyper: NceHyper): NceEstimator {
  checkOptions('noise-contrastive', hyper, {
    seed: 'number',
    noise: 'any',
    solver: 'any',
    nu: 'number',
    maxIterations: 'number',
    logModel: 'any',
    theta0: 'any',
    normaliser: ['none', 'free'],
    c0: 'number',
  })
  return steppedEstimator<NceHyper, NceParams, NceVerbs, NceAnswers, NceFitChannels, NcePredictChannels, NceState>(
    {
      name: 'noise-contrastive',
      kind: 'density',
      defaults: hyper,
      channels: { fit: NCE_FIT, predict: NCE_PREDICT },
      fit: (data, h, options, report) =>
        solve(noiseContrastiveProblem(densityProblem(data, h, options)), h, options, report),
      chain: (p, h) => densityChain(p, h),
      verbs: (_p, _h, chain) => {
        const logDensity = (x: TensorLike): Tensor => chain(x).answers.logDensity()
        return { logDensity, score: (data) => Number(toFlat(mean(logDensity(data.x)))[0]) }
      },
    },
    {
      quantities: NCE_QUANTITIES,
      open: (data, h, options) => nceLoop(noiseContrastiveProblem(densityProblem(data, h, options)), h),
    },
    hyper,
  )
}

const densityChain =
  (p: NceParams, h: NceHyper): Chain<NceAnswers, NcePredictChannels> =>
  (x, step) => {
    const logModel = step('query/logModel', () => h.logModel(asTensor(p.theta), x) as Tensor<'float64'>)
    return {
      answers: { logDensity: step('logDensity', () => add(logModel() as Value, p.c) as Tensor) },
      channels: {
        'query/logModel': logModel,
        'query/logNoise': step('query/logNoise', () => h.noise.logProb(asTensor(x)) as Tensor<'float64'>),
      },
    }
  }

/**
 * Ranking noise-contrastive estimation of a conditional model as an estimator: with targets, the rows of `x` are the
 * contexts and `y` the observations; without, `x` holds the observations and the model has no context. Each observation
 * competes against `k` noise draws in a softmax, so no normaliser is fitted.
 *
 * @param hyper - The log model, the start, the noise, the number of competing draws and the solver.
 * @returns The estimator.
 * @concept density-estimation
 * @index estimator Conditional model fitted by ranking noise-contrastive estimation.
 * @example
 * ```ts
 * import { rankingNceEstimator } from 'omai-engine/learn'
 * import { normal } from 'omai-engine/dists'
 * import { mul, neg, square } from 'omai-engine/tensor'
 * const logModel = (theta, x) => mul(neg(square(x)), mul(theta, 0.5))
 * const fitted = rankingNceEstimator({ logModel, theta0: [1], noise: normal(0, 2) }).fit({ x: [0.1, -0.2, 0.3] })
 * fitted.scores([0, 1]).shape // => [2]
 * ```
 */
export function rankingNceEstimator(hyper: RankingNceHyper): RankingNceEstimator {
  checkOptions('ranking-noise-contrastive', hyper, {
    seed: 'number',
    noise: 'any',
    solver: 'any',
    k: 'number',
    maxIterations: 'number',
    logModel: 'any',
    theta0: 'any',
  })
  return steppedEstimator<
    RankingNceHyper,
    NceParams,
    RankingNceVerbs,
    RankingNceAnswers,
    NceFitChannels,
    NcePredictChannels,
    NceState,
    { readonly context?: TensorLike }
  >(
    {
      name: 'ranking-noise-contrastive',
      kind: 'other',
      defaults: hyper,
      channels: { fit: NCE_FIT, predict: NCE_PREDICT },
      fit: (data, h, options, report) => solve(rankingNceProblem(rankingProblem(data, h, options)), h, options, report),
      chain: (p, h) => (x, step, options) => {
        const logModel = step(
          'query/logModel',
          () => h.logModel(asTensor(p.theta), x, options?.context) as Tensor<'float64'>,
        )
        const logNoise = step('query/logNoise', () => h.noise.logProb(asTensor(x)) as Tensor<'float64'>)
        return {
          answers: { scores: step('scores', () => sub(logModel() as Value, logNoise() as Value) as Tensor) },
          channels: { 'query/logModel': logModel, 'query/logNoise': logNoise },
        }
      },
      verbs: (_p, _h, chain) => ({
        scores: (observations, context) =>
          chain(observations, context === undefined ? {} : { context }).answers.scores(),
      }),
    },
    {
      quantities: NCE_QUANTITIES,
      open: (data, h, options) => nceLoop(rankingNceProblem(rankingProblem(data, h, options)), h),
    },
    hyper,
  )
}
