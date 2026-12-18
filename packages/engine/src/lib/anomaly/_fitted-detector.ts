// Private: the outlier detector over a fit of something else: a network trained as it always is, the likelihood of a
// forecaster, a matrix profile. The fit is an `Algorithm`, so it is stepped and watched through its own paths; the
// detector adds a score for each row, the threshold from the training scores, and the verbs every detector has.

import { type Json, OmaiError } from '../base/index.ts'
import { anomalyScores } from '../exposition/index.ts'
import { type Chain, type LearnData, type OutlierAnswers, observable, type PredictChain } from '../learn/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import type { DictSpace } from '../space/index.ts'
import type { TensorLike } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Config,
  type Contract,
  channels,
  derived,
  type Method,
  type Step,
  type Steps,
  stateFromJson,
  stateToJson,
  steps,
} from '../trace/index.ts'
import { chainVerbs, outlierAnswers, vector } from './_chains.ts'
import { DETECTOR_FIT, type DetectorFitChannels } from './channels.ts'
import { contaminationThreshold, type DetectorParams, type FittedDetector, type OutlierVerbs } from './combine.ts'

/** A fit a detector stands on: its algorithm, what it writes, and the fitted model a state of it holds. */
export interface DetectorFit<S, M> {
  algorithm(key: Key): Algorithm<S, string>
  contract(key: Key): Contract<S>
  model(state: S): M
}

/** The paths the detector's own base writes, left out of the contract of the fit underneath. */
const BASE_PATHS: ReadonlySet<string> = new Set([
  'model/params',
  'model/scores',
  'model/embedding',
  'model/predictions',
  'model/assignments',
  'model/decision-surface',
  'fit/iteration/end',
])

/**
 * The fit of another estimator, through its method: the same algorithm and channels as a session of it. The algorithm's
 * own trace schema is left out, since the estimator does not declare it either and writes its curves under its own names.
 */
export function fromMethod<S, M>(
  method: Method<S, Config, string>,
  model: (state: S, contract: Contract<S>) => M,
  // For a fit on the iterative base, whose contract declares what its algorithm's own schema writes.
  options: { readonly keepSchema?: boolean } = {},
): DetectorFit<S, M> {
  const contract = (key: Key): Contract<S> =>
    typeof method.contract === 'function' ? method.contract({} as Config, key) : method.contract
  let paths: Contract<S> | undefined
  return {
    contract,
    algorithm: (key) => {
      const made = method.make({} as Config, key)
      const { schema, observe, ...bare } = made
      const inner = options.keepSchema === true ? made : bare
      return {
        ...inner,
        // The base ends each iteration with its own event, so the one of the fit underneath is not sent twice.
        step: (s, ctx) =>
          inner.step(s, {
            ...ctx,
            emit: (path, context) => {
              if (path !== 'fit/iteration/end') ctx.emit(path, context)
            },
          }),
      }
    },
    model: (state) => {
      paths ??= contract(makeKey(0))
      return model(state, paths)
    },
  }
}

/** The state of a fit that is a single computation. */
export interface OneStep<M> {
  readonly model: M
  readonly fitted: boolean
}

/** A model fitted in one computation, as an algorithm of one step. */
export function inOneStep<M extends Json>(name: string, fit: () => M): DetectorFit<OneStep<M>, M> {
  return {
    contract: () => ({}),
    algorithm: () => ({
      name,
      config: {},
      schema: channels({}),
      init: () => ({ model: fit(), fitted: false }),
      step: (s) => ({ ...s, fitted: true }),
      done: (s) => (s.fitted ? 'completed' : undefined),
      reason: () => 'fitted in one computation',
      serialise: (s) => stateToJson(s),
      deserialise: (j) => stateFromJson(j) as OneStep<M>,
    }),
    model: (s) => s.model,
  }
}

/** The scores of the rows of a query, and what lies behind them, as steps. */
export interface Scoring<Q> {
  readonly scores: Step<readonly number[]>
  readonly channels: { readonly [N in keyof Q]: Step<Q[N]> }
}

/** What a detector over a fit declares. */
export interface DetectorParticular<H extends object, S, M extends Json, K extends Json, V extends object, F, Q> {
  readonly name: string
  readonly defaults: H
  readonly hyperSpace: (h: H) => DictSpace
  /** The channels of the fit underneath, and those of a query. */
  readonly channels: { readonly fit: ChannelTable<F>; readonly predict: ChannelTable<Q> }
  fit(data: LearnData, hyper: H): DetectorFit<S, M>
  /** The step budget, for a fit that does not end by itself within the base's default. */
  maxSteps?(hyper: H, data: LearnData): number
  /** The number of features of a row (1 for a series). */
  features(data: LearnData): number
  calibrate(model: M, data: LearnData, hyper: H): K
  score(model: M, calibration: K, hyper: H): (x: TensorLike, step: Steps) => Scoring<Q>
  /** The scores of the training rows, where they are not what `score` gives them (a row is left out of its own fit). */
  training?(model: M, calibration: K, data: LearnData, hyper: H): readonly number[]
  /**
   * The threshold (default the `1 - contamination` quantile of the training scores); a detector whose scores are not
   * ranked against the training rows says its own.
   */
  threshold?(model: M, calibration: K, scores: readonly number[], hyper: H): number
  /** Per-row evidence of the exposition record. */
  evidence?(
    model: M,
    calibration: K,
    data: LearnData,
    hyper: H,
  ): { readonly name: string; readonly values: readonly number[] }
  /** Verbs beside the ones every detector has. */
  verbs?(params: DetectorParams<M, K>, hyper: H, query: (x: TensorLike) => PredictChain<OutlierAnswers, Q>): V
}

/** The contamination fraction a detector's hyperparameters name, if they name one. */
const contaminationOf = (h: object): number | undefined => (h as { readonly contamination?: number }).contamination

/** The threshold at the contamination fraction over the finite scores; infinite (nothing flagged) without any. */
function quantileOfFinite(scores: readonly number[], contamination: number): number {
  const finite = scores.filter((v) => Number.isFinite(v))
  return finite.length === 0 ? Number.POSITIVE_INFINITY : contaminationThreshold(finite, contamination)
}

export function fittedDetector<H extends object, S, M extends Json, K extends Json, V extends object, F, Q>(
  p: DetectorParticular<H, S, M, K, V, F, Q>,
  hyper: H = p.defaults,
): FittedDetector<H, S, M, K, V, F, Q> {
  const given = contaminationOf(hyper)
  if (given !== undefined && !(given > 0 && given <= 0.5))
    throw new OmaiError('value', `${p.name}: contamination must be in (0, 0.5], got ${given}`)
  const fits = new WeakMap<LearnData, Map<string, DetectorFit<S, M>>>()
  const fitOf = (data: LearnData, h: H): DetectorFit<S, M> => {
    const id = JSON.stringify(h)
    const known = fits.get(data) ?? new Map<string, DetectorFit<S, M>>()
    fits.set(data, known)
    const fit = known.get(id) ?? p.fit(data, h)
    known.set(id, fit)
    return fit
  }
  const trainingScores = (model: M, calibration: K, data: LearnData, h: H): readonly number[] =>
    p.training?.(model, calibration, data, h) ?? p.score(model, calibration, h)(data.x, steps()).scores()
  // What a state says is asked for several times at a step (the parameters, the scores, the record): computed once.
  const read = new WeakMap<object, { params: DetectorParams<M, K>; scores: readonly number[]; data: LearnData }>()
  const readState = (s: S, data: LearnData, h: H): { params: DetectorParams<M, K>; scores: readonly number[] } => {
    const known = read.get(s as object)
    if (known !== undefined && known.data === data) return known
    const model = fitOf(data, h).model(s)
    const calibration = p.calibrate(model, data, h)
    const scores = trainingScores(model, calibration, data, h)
    const threshold =
      p.threshold?.(model, calibration, scores, h) ?? quantileOfFinite(scores, contaminationOf(h) ?? 0.1)
    const made = { params: { model, calibration, threshold, features: p.features(data) }, scores, data }
    read.set(s as object, made)
    return made
  }
  const chainOf = (params: DetectorParams<M, K>, h: H): Chain<OutlierAnswers, Q> => {
    const score = p.score(params.model, params.calibration, h)
    return (x, step) => {
      const scoring = score(x, step)
      return { answers: outlierAnswers(step, scoring.scores, params.threshold), channels: scoring.channels }
    }
  }
  return observable<H, S, DetectorParams<M, K>, OutlierVerbs & V, string, OutlierAnswers, F & DetectorFitChannels, Q>(
    {
      name: p.name,
      kind: 'outlier',
      defaults: p.defaults,
      hyperSpace: p.hyperSpace,
      channels: {
        fit: { ...p.channels.fit, ...DETECTOR_FIT } as unknown as ChannelTable<F & DetectorFitChannels>,
        predict: p.channels.predict,
      },
      algorithm: (data, h, key) => fitOf(data, h).algorithm(key),
      ...(p.maxSteps === undefined ? {} : { maxSteps: p.maxSteps }),
      params: (s, data, h) => readState(s, data, h).params,
      chain: chainOf,
      verbs: (params, h, query) =>
        ({
          ...chainVerbs(query, params.threshold, params.features),
          ...p.verbs?.(params, h, query),
        }) as OutlierVerbs & V,
      contract: (data, h): Contract<S> => {
        const own = fitOf(data, h).contract(makeKey(0))
        const kept = Object.fromEntries(Object.entries(own).filter(([path]) => !BASE_PATHS.has(path)))
        return {
          ...(kept as Contract<S>),
          'detector/scores': derived<S>({
            description: 'the anomaly score of each training row under the model at this step',
            cost: 'dear',
            compute: (s) => vector(readState(s, data, h).scores),
          }),
          'detector/threshold': derived<S>({
            description: 'the score above which a row is flagged',
            compute: (s) => readState(s, data, h).params.threshold,
          }),
        }
      },
      records: (s, data, h) => {
        const { params, scores } = readState(s, data, h)
        const evidence = p.evidence?.(params.model, params.calibration, data, h)
        return [
          anomalyScores({
            method: p.name,
            scores,
            threshold: params.threshold,
            ...(evidence === undefined ? {} : { evidence }),
          }),
        ]
      },
    },
    hyper,
  )
}
