/**
 * Wrapper feature selection, which chooses features by refitting a model on candidate subsets: recursive feature
 * elimination (`rfe`, and `rfecv` with the count chosen by cross-validation), greedy forward or backward sequential
 * selection, and stability selection, which keeps the features chosen on most of many random half-samples.
 *
 * @index function RFE, sequential selection and stability selection around any estimator.
 */

import { type Json, meanOf, OmaiError, varianceOf } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import {
  type Chain,
  NO_CHANNELS,
  type NoChannels,
  type ObservableEstimator,
  observable,
  type PredictChain,
} from '../estimator/bases/observable.ts'
import {
  type Estimator,
  type FitOptions,
  type Fitted,
  type Holding,
  holding,
  type LearnData,
  type Verbs,
} from '../estimator/estimator.ts'
import { fitRunOptions } from '../estimator/explained.ts'
import { innerFitOptions } from '../estimator/members.ts'
import { checkOptions } from '../estimator/options.ts'
import { type SteppedEstimator, steppedEstimator, timedSteps } from '../estimator/stepped.ts'
import { fromView, matrixView, takeColumns, takeData } from '../estimator/validation.ts'
import { foldIn, type Key, subsample } from '../random/index.ts'
import { dict, int, type SpaceValue } from '../space/index.ts'
import {
  div,
  ones,
  primalOf,
  type Tensor,
  type TensorLike,
  tensor as tensorOf,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../trace/index.ts'
import {
  RFE_FIT,
  RFECV_FIT,
  type RfecvFitChannels,
  type RfeFitChannels,
  SELECTED_PREDICT,
  SEQUENTIAL_FIT,
  type SelectedPredictChannels,
  type SequentialFitChannels,
  STABILITY_FIT,
  type StabilityFitChannels,
} from './channels.ts'
import { type SelectorVerbs, selectorVerbs } from './feature-selection.ts'
import { eliminationSchedules } from './feature-selection-options.ts'
import { scoresFromJson, scoresToJson } from './model-selection/_state.ts'
import { type CvOption, checkCv, crossValScore, splitInputOf } from './model-selection/cross-validation.ts'
import { splitIndices } from './model-selection/splitters.ts'
import { type Scoring, scorersOf } from './scoring.ts'

function columns(data: LearnData, support: readonly boolean[]): LearnData {
  const m = matrixView(data.x, 'featureSelection', { allowNaN: true })
  return {
    ...data,
    x: fromView(
      takeColumns(
        m,
        support.flatMap((s, j) => (s ? [j] : [])),
      ),
    ),
  }
}

function importancesOf(fitted: Fitted, who: string): readonly number[] {
  const imp = fitted.featureImportances
  if (imp === undefined) throw new OmaiError('value', `${who}: ${fitted.estimator} reports no featureImportances`)
  return imp
}

/** The verbs of a fitted wrapper selector: the selection, and the final estimator's verbs on the selected features. */
export type WrapperVerbs = SelectorVerbs & Verbs

function delegate(final: Fitted | undefined, sel: SelectorVerbs, on: SelectorVerbs = sel): WrapperVerbs {
  const out: Record<string, unknown> = { ...sel }
  if (final !== undefined) {
    for (const verb of ['predict', 'predictProba', 'decisionFunction'] as const) {
      const f = final[verb]
      if (typeof f === 'function') out[verb] = (x: TensorLike) => f(on.transform(x))
    }
    const score = final.score
    if (score !== undefined) out['score'] = (data: LearnData) => score({ ...data, x: on.transform(data.x) })
  }
  return out as unknown as WrapperVerbs
}

/** The answers of a query of a wrapper: what its verbs return. */
export interface WrapperAnswers {
  /** The class or value of each query, when the final model predicts. */
  readonly predicted?: Tensor
  /** The probability of every class, when the final model gives them. */
  readonly proba?: Tensor
  /** The selected columns of each query, what `transform` returns. */
  readonly transformed: Tensor
}

/** The queries of a wrapper: the columns its final model reads, asked once, and each answer from them. */
function selectedChain(
  final: Fitted | undefined,
  selection: SelectorVerbs,
  on: SelectorVerbs,
): Chain<WrapperAnswers, SelectedPredictChannels> {
  return (x, step) => {
    const selected = step('selected', () => on.transform(x))
    const predict = final?.predict
    const proba = final?.predictProba
    return {
      answers: {
        ...(typeof predict === 'function' ? { predicted: step('predicted', () => predict(selected())) } : {}),
        ...(typeof proba === 'function' ? { proba: step('proba', () => proba(selected())) } : {}),
        transformed: step('transformed', () => selection.transform(x)),
      },
      channels: {
        'query/selected': step('query/selected', () => ({ values: selected() as Tensor<'float64'> })),
      },
    }
  }
}

/** A wrapper's verbs with its answers read from the chain. */
function answered(verbs: WrapperVerbs, chain: (x: TensorLike) => PredictChain<WrapperAnswers, unknown>): WrapperVerbs {
  const out = { ...verbs } as unknown as Record<string, unknown>
  out['transform'] = (x: TensorLike) => chain(x).answers.transformed()
  if (typeof verbs.predict === 'function') out['predict'] = (x: TensorLike) => chain(x).answers.predicted?.()
  if (typeof verbs.predictProba === 'function') out['predictProba'] = (x: TensorLike) => chain(x).answers.proba?.()
  return out as unknown as WrapperVerbs
}

/** Options of {@link rfe}. */
export interface RfeOptions {
  readonly estimator: Estimator
  /** How many features to keep (default half; a fraction below 1 of the features). */
  readonly nFeaturesToSelect?: number
  /** Features removed per round (an integer, or a fraction below 1 of the features). */
  readonly step?: number
  /** The schedule of the bite, a value of `eliminationSchedules.space` (takes precedence over `step`). */
  readonly schedule?: SpaceValue
}

/** Parameters of a fitted {@link rfe}. */
export type RfeParams = {
  readonly support: boolean[]
  readonly ranking: number[]
  readonly estimator: Json
  /** The features the estimator was fitted on (the support itself once the elimination is done). */
  readonly estimatorSupport?: boolean[]
}

/** The paths {@link rfeAlgorithm} logs. */
export type RfePath = 'rfe/remaining' | 'rfe/dropped' | 'rfe/ranking' | 'rfe/score'

/** What a stepped elimination logs, by path: features left, features dropped, the ranking and the round's score. */
export const rfeContract: Contract<unknown, RfePath> = defineContract({
  'rfe/remaining': scalar({ description: 'features still in after the round' }),
  'rfe/dropped': scalar({ description: 'features dropped in the round' }),
  'rfe/ranking': tensor({
    role: 'output',
    shape: ['features'],
    description: '1 for kept features, else the rounds survived plus one',
  }),
  'rfe/score': scalar({
    description: 'the round’s model scored on the evaluation data (when given)',
    direction: 'higher',
  }),
})

/**
 * The state of {@link rfeAlgorithm}: the support and ranking so far, and for each round the number of features the
 * model was fitted on and its score on the evaluation data (NaN without any). `estimator` holds the parameters of the
 * last model fitted; once finished, that is the model on the final support.
 */
export interface RfeState {
  readonly support: readonly boolean[]
  readonly ranking: readonly number[]
  /** The features each round's model was fitted on. */
  readonly counts: readonly number[]
  readonly scores: readonly number[]
  readonly finished: boolean
  readonly estimator: Json
  /** The features `estimator` was fitted on. */
  readonly fittedOn: readonly boolean[]
}

/** What {@link rfeAlgorithm} eliminates down to and how. */
export interface RfeSettings {
  /** How many features to keep (default half; a fraction below 1 of the features). */
  readonly nFeaturesToSelect?: number
  /** Features removed per round (an integer, or a fraction below 1 of the features; default 1). */
  readonly step?: number
  /** The schedule of the bite, a value of `eliminationSchedules.space` (takes precedence over `step`). */
  readonly schedule?: SpaceValue
  /** Score each round's model on this data (restricted to the round's features). */
  readonly evaluation?: LearnData
  readonly scoring?: Scoring
}

function stepSize(step: number, d: number, who: string): number {
  if (step > 0 && step < 1) return Math.max(1, Math.floor(step * d))
  if (!(Number.isInteger(step) && step >= 1))
    throw new OmaiError('value', `${who}: step must be an integer >= 1 or a fraction`)
  return step
}

function targetCount(n: number | undefined, d: number): number {
  if (n === undefined) return Math.floor(d / 2)
  if (n > 0 && n < 1) return Math.floor(n * d)
  return Math.min(n, d)
}

/** What {@link rfeAlgorithm} writes. */
export interface RfeChannels {
  readonly nFeatures: RealSteps
  readonly 'rfe/remaining': RealSteps
  readonly 'rfe/dropped': RealSteps
  readonly 'rfe/ranking': TensorSteps<'float64'>
  readonly 'rfe/score': RealSteps
}

/**
 * The channels of {@link rfeAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { rfeChannels } from 'omai-engine/learn'
 * Object.keys(rfeChannels) // => ['nFeatures', 'rfe/remaining', 'rfe/dropped', 'rfe/ranking', 'rfe/score']
 * ```
 */
export const rfeChannels: ChannelTable<RfeChannels> = {
  nFeatures: stepChannels.real('features remaining'),
  'rfe/remaining': stepChannels.real(rfeContract['rfe/remaining'].description),
  'rfe/dropped': stepChannels.real(rfeContract['rfe/dropped'].description),
  'rfe/ranking': stepChannels.float64(rfeContract['rfe/ranking'].description, 'features'),
  'rfe/score': stepChannels.real(rfeContract['rfe/score'].description, 'higher'),
}

/**
 * Recursive feature elimination (Guyon et al. 2002) as a stepped algorithm: each round fits the estimator on the
 * features still in, optionally scores it on evaluation data, and drops the least important by the fitted
 * `featureImportances`, until the target number remain (the last round fits on the final features and drops none). The
 * ranking is 1 for kept features and counts the rounds survived otherwise. The state serialises.
 *
 * @param estimator - The estimator; it must report `featureImportances`.
 * @param data - The data.
 * @param settings - nFeaturesToSelect, step or schedule, evaluation data and scoring.
 * @returns The algorithm, one step per round.
 * @throws OmaiError with code `value` for a step that is neither an integer >= 1 nor a fraction.
 * @concept feature-selection
 * @example
 * ```ts
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { rfeAlgorithm } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { sum, toFlat } from 'omai-engine/tensor'
 * const byColumnSum = defineEstimator(
 *   { name: 'sums', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: (d) => ({ imp: toFlat(sum(d.x, 0)) }), methods: (p) => ({ featureImportances: p.imp }) },
 *   {},
 * )
 * const alg = rfeAlgorithm(byColumnSum, { x: [[1, 5, 2], [1, 5, 2]], y: [0, 0] }, { nFeaturesToSelect: 1 })
 * runAlgorithm(alg, { maxSteps: 10 }).state.ranking // => [3, 1, 2]
 * ```
 */
export function rfeAlgorithm(
  estimator: Estimator,
  data: LearnData,
  settings: RfeSettings = {},
  who = 'rfe',
): Algorithm<RfeState, keyof RfeChannels> {
  const d = matrixView(data.x, who, { allowNaN: true }).d
  const target = targetCount(settings.nFeaturesToSelect, d)
  const schedule =
    settings.schedule === undefined
      ? (
          (k: number) => (remaining: number, goal: number) =>
            Math.min(k, remaining - goal)
        )(stepSize(settings.step ?? 1, d, who))
      : eliminationSchedules.make(settings.schedule)
  const scorer = settings.evaluation === undefined ? undefined : Object.values(scorersOf(settings.scoring))[0]
  return {
    name: who,
    config: {
      estimator: estimator.name,
      nFeatures: d,
      target,
      schedule: eliminationSchedules.optionOf(settings.schedule).name,
    },
    // The score is declared only where there is evaluation data to score on.
    schema: withContract(
      channels({ metrics: { nFeatures: { description: rfeChannels.nFeatures.description } } }),
      scorer === undefined
        ? {
            'rfe/remaining': rfeContract['rfe/remaining'],
            'rfe/dropped': rfeContract['rfe/dropped'],
            'rfe/ranking': rfeContract['rfe/ranking'],
          }
        : rfeContract,
    ),
    init: () => ({
      support: toFlat(ones([d])).map(Boolean),
      ranking: toFlat(ones([d])),
      counts: [],
      scores: [],
      finished: false,
      estimator: null,
      fittedOn: toFlat(ones([d])).map(Boolean),
    }),
    step: (s, ctx) => {
      const fitted = estimator.fit(columns(data, s.support), innerFitOptions({}, foldIn(ctx.key, 0), ctx.run))
      const remaining = s.support.filter(Boolean).length
      const score =
        scorer === undefined || settings.evaluation === undefined
          ? Number.NaN
          : scorer.score(fitted, columns(settings.evaluation, s.support))
      const counts = [...s.counts, remaining]
      const scores = [...s.scores, score]
      if (!Number.isNaN(score)) ctx.log('rfe/score', score)
      if (remaining <= target) {
        ctx.log('rfe/remaining', remaining)
        ctx.log('rfe/dropped', 0)
        if (ctx.wants('rfe/ranking')) ctx.log('rfe/ranking', Int32Array.from(s.ranking))
        return { ...s, counts, scores, finished: true, estimator: fitted.params, fittedOn: s.support }
      }
      const features = s.support.flatMap((on, j) => (on ? [j] : []))
      const imp = importancesOf(fitted, who)
      const order = imp.map((v, r) => ({ v, r })).sort((a, b) => a.v - b.v || a.r - b.r)
      const drop = Math.max(1, Math.min(schedule(remaining, target), remaining - target))
      const support = [...s.support]
      for (const { r } of order.slice(0, drop)) support[features[r] ?? 0] = false
      const ranking = s.ranking.map((rank, j) => (support[j] === true ? rank : rank + 1))
      ctx.log('rfe/remaining', remaining - drop)
      ctx.log('rfe/dropped', drop)
      if (ctx.wants('rfe/ranking')) ctx.log('rfe/ranking', Int32Array.from(ranking))
      return { support, ranking, counts, scores, finished: false, estimator: fitted.params, fittedOn: s.support }
    },
    done: (s) => (s.finished ? 'completed' : undefined),
    reason: () => 'the features are eliminated down to the number asked for',
    observe: (s): ObservationOf<RfeChannels> => ({ metrics: { nFeatures: s.support.filter(Boolean).length } }),
    serialise: (s) => stateToJson({ ...s, scores: scoresToJson(s.scores) }),
    deserialise: (j) => {
      const o = stateFromJson(j) as Omit<RfeState, 'scores'> & { readonly scores: never }
      return { ...o, scores: scoresFromJson(o.scores) }
    },
  }
}

/** Run recursive elimination down to `target` features, fitting once per round (and once at the end). */
function eliminate(
  estimator: Estimator,
  data: LearnData,
  settings: RfeSettings,
  options: FitOptions,
  who: string,
): RfeState {
  const d = matrixView(data.x, who, { allowNaN: true }).d
  return runAlgorithm(rfeAlgorithm(estimator, data, settings, who), { ...fitRunOptions(options, who), maxSteps: d + 1 })
    .state
}

const rfeVerbs = (p: RfeParams, h: { readonly estimator: Estimator }, who: string): WrapperVerbs =>
  delegate(
    p.estimator === null ? undefined : h.estimator.revive(p.estimator),
    selectorVerbs(p.support, who),
    selectorVerbs(p.estimatorSupport ?? p.support, who),
  )

/**
 * Recursive feature elimination (Guyon et al. 2002; sklearn.feature_selection.RFE) on the iterative base: fit, drop
 * the `step` least important features (by the fitted `featureImportances`), and repeat until `nFeaturesToSelect`
 * remain; `ranking` is 1 for kept features and counts the rounds survived otherwise. One step per round
 * ({@link rfeAlgorithm}); the fitted value at step `t` is the selection so far, and at the end it also predicts with
 * the final estimator on the kept features.
 *
 * @param options - estimator, nFeaturesToSelect and step (default 1) or schedule.
 * @returns The estimator.
 * @index estimator Recursive feature elimination.
 * @example
 * ```ts
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { rfe } from 'omai-engine/learn'
 * import { sum, toFlat } from 'omai-engine/tensor'
 * const byColumnSum = defineEstimator(
 *   { name: 'sums', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: (d) => ({ imp: toFlat(sum(d.x, 0)) }), methods: (p) => ({ featureImportances: p.imp }) },
 *   {},
 * )
 * rfe({ estimator: byColumnSum, nFeaturesToSelect: 1 }).fit({ x: [[1, 5, 2], [1, 5, 2]], y: [0, 0] }).params.ranking // => [3, 1, 2]
 * ```
 */
export function rfe<E extends Estimator>(
  options: RfeOptions & { readonly estimator: E },
): Holding<
  ObservableEstimator<
    RfeOptions,
    RfeState,
    RfeParams,
    WrapperVerbs,
    RfePath,
    WrapperAnswers,
    RfeFitChannels,
    SelectedPredictChannels
  >,
  E
> {
  checkOptions('rfe', options, {
    estimator: 'any',
    nFeaturesToSelect: 'number',
    step: 'number',
    schedule: 'any',
  })
  return holding(
    observable<
      RfeOptions,
      RfeState,
      RfeParams,
      WrapperVerbs,
      RfePath,
      WrapperAnswers,
      RfeFitChannels,
      SelectedPredictChannels
    >({
      channels: { fit: RFE_FIT, predict: SELECTED_PREDICT },
      chain: (p, h) => wrapperChain(p, h),
      name: 'rfe',
      kind: options.estimator.kind,
      defaults: options,
      hyperSpace: (h) =>
        dict({
          ...(h.nFeaturesToSelect === undefined || !Number.isInteger(h.nFeaturesToSelect)
            ? {}
            : { nFeaturesToSelect: int(1, 1000, { default: h.nFeaturesToSelect, label: 'features to keep' }) }),
          ...(h.step === undefined || !Number.isInteger(h.step)
            ? {}
            : { step: int(1, 100, { default: h.step, label: 'features per round' }) }),
        }),
      algorithm: (data, h) =>
        rfeAlgorithm(h.estimator, data, {
          ...(h.nFeaturesToSelect === undefined ? {} : { nFeaturesToSelect: h.nFeaturesToSelect }),
          ...(h.step === undefined ? {} : { step: h.step }),
          ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
        }),
      maxSteps: (_, data) => matrixView(data.x, 'rfe', { allowNaN: true }).d + 1,
      // Before the first round there is no model yet: the estimator fitted on every feature stands in, so the fitted value
      // can predict at every step.
      params: (s, data, h) => ({
        support: [...s.support],
        ranking: [...s.ranking],
        estimator: s.estimator ?? h.estimator.fit(data).params,
        estimatorSupport: [...s.fittedOn],
      }),
      verbs: (p, h, chain) => answered(rfeVerbs(p, h, 'rfe'), chain),
      contract: () => rfeContract as Contract<RfeState, RfePath>,
    }),
    'estimator',
    options.estimator,
  )
}

/** The queries of a fitted `rfe` or `rfecv`. */
function wrapperChain(
  p: RfeParams,
  h: { readonly estimator: Estimator },
): Chain<WrapperAnswers, SelectedPredictChannels> {
  return selectedChain(
    p.estimator === null ? undefined : h.estimator.revive(p.estimator),
    selectorVerbs(p.support, 'featureSelection'),
    selectorVerbs(p.estimatorSupport ?? p.support, 'featureSelection'),
  )
}

/** Options of {@link rfecv}. */
export interface RfecvOptions {
  readonly estimator: Estimator
  readonly step?: number
  readonly minFeaturesToSelect?: number
  readonly cv?: CvOption
  readonly scoring?: Scoring
  readonly groups?: ArrayLike<number>
  /** The schedule of the bite, a value of `eliminationSchedules.space` (takes precedence over `step`). */
  readonly schedule?: SpaceValue
}

/** Parameters of a fitted {@link rfecv}. */
export type RfecvParams = RfeParams & {
  /** The feature counts evaluated, increasing. */
  readonly nFeatures: number[]
  /** Mean and standard deviation of the test score at each count. */
  readonly meanTestScore: number[]
  readonly stdTestScore: number[]
  /** splitScores[fold][count]. */
  readonly splitScores: number[][]
}

/** The paths {@link rfecvAlgorithm} logs. */
export type RfecvPath = 'rfecv/fold' | 'rfecv/best' | 'rfecv/remaining'

/** What a stepped cross-validated elimination logs, by path. */
export const rfecvContract: Contract<unknown, RfecvPath> = defineContract({
  'rfecv/fold': scalar({
    description: 'the fold whose elimination path was just scored (from 0)',
    quantity: 'progress',
  }),
  'rfecv/best': scalar({ description: 'the feature count with the best total score, once all folds are done' }),
  'rfecv/remaining': scalar({ description: 'features kept by the final elimination' }),
})

/**
 * The state of {@link rfecvAlgorithm}: the folds scored (each fold's score at every feature count, decreasing in the
 * count), and, after the last step, the final elimination to the best count.
 */
export interface RfecvState {
  readonly done: number
  /** `foldScores[fold][round]`: the test score of the fold's model on the features of that round (counts fall). */
  readonly foldScores: readonly (readonly number[])[]
  readonly foldCounts: readonly (readonly number[])[]
  readonly final: RfeState | null
}

/** What {@link rfecvAlgorithm} writes. */
export interface RfecvChannels {
  readonly nFeatures: RealSteps
  readonly 'rfecv/fold': RealSteps
  readonly 'rfecv/best': RealSteps
  readonly 'rfecv/remaining': RealSteps
}

/**
 * The channels of {@link rfecvAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { rfecvChannels } from 'omai-engine/learn'
 * Object.keys(rfecvChannels) // => ['nFeatures', 'rfecv/fold', 'rfecv/best', 'rfecv/remaining']
 * ```
 */
export const rfecvChannels: ChannelTable<RfecvChannels> = {
  nFeatures: stepChannels.real('the feature count chosen'),
  'rfecv/fold': stepChannels.real(rfecvContract['rfecv/fold'].description),
  'rfecv/best': stepChannels.real(rfecvContract['rfecv/best'].description),
  'rfecv/remaining': stepChannels.real(rfecvContract['rfecv/remaining'].description),
}

/**
 * RFE with the number of features chosen by cross-validation (sklearn RFECV) as a stepped algorithm: each of the first
 * steps eliminates on one fold's training rows, scoring every round's model on the fold's test rows; the last step
 * chooses the count with the best total score (the fewest features on ties) and eliminates on all the data down to it.
 * The state serialises.
 *
 * @param estimator - The estimator; it must report `featureImportances`.
 * @param data - The data.
 * @param options - step or schedule, minFeaturesToSelect, cv, scoring and groups.
 * @returns The algorithm, one step per fold and a last one.
 * @concept feature-selection
 * @example
 * ```ts
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { rfecvAlgorithm } from 'omai-engine/learn'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator(
 *   { name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: (d) => ({ d: d.x.shape[1] }), methods: (p) => ({ featureImportances: Array.from({ length: p.d }, (_, j) => j), predict: (x) => full([x.shape[0]], 0) }) },
 *   {},
 * )
 * const data = { x: [[1, 2], [3, 4], [5, 6], [7, 8]], y: [0, 0, 0, 0] }
 * runAlgorithm(rfecvAlgorithm(constant, data, { cv: 2, scoring: 'neg_mean_squared_error' }, key(0)), { maxSteps: 5 }).steps // => 3
 * ```
 */
export function rfecvAlgorithm(
  estimator: Estimator,
  data: LearnData,
  options: Omit<RfecvOptions, 'estimator'> = {},
  key: Key,
): Algorithm<RfecvState, keyof RfecvChannels> {
  const d = matrixView(data.x, 'rfecv', { allowNaN: true }).d
  const minFeatures = Math.min(options.minFeaturesToSelect ?? 1, d)
  const scorer = Object.values(scorersOf(options.scoring))[0]
  if (scorer === undefined) throw new OmaiError('value', 'rfecv: no scorer')
  const folds = splitIndices(checkCv(options.cv, estimator), splitInputOf(data, options.groups), foldIn(key, 0))
  const settings = (target: number): RfeSettings => ({
    nFeaturesToSelect: target,
    ...(options.step === undefined ? {} : { step: options.step }),
    ...(options.schedule === undefined ? {} : { schedule: options.schedule }),
  })
  // The counts and total scores over the folds, in increasing count order, and the count they favour.
  const choose = (
    s: RfecvState,
  ): { readonly counts: number[]; readonly splitScores: number[][]; readonly n: number } => {
    const counts = [...(s.foldCounts[0] ?? [])].reverse()
    const splitScores = s.foldScores.map((row) => [...row].reverse())
    const totals = counts.map((_, c) => splitScores.reduce((t, row) => t + (row[c] ?? 0), 0))
    let best = 0
    for (const [c, t] of totals.entries()) if (t > (totals[best] ?? Number.NEGATIVE_INFINITY)) best = c
    return { counts, splitScores, n: counts[best] ?? minFeatures }
  }
  const algorithm: Algorithm<RfecvState, RfecvPath> = {
    name: 'rfecv',
    config: { estimator: estimator.name, folds: folds.length, minFeatures },
    schema: withContract(
      channels({ metrics: { nFeatures: { description: rfecvChannels.nFeatures.description } } }),
      rfecvContract,
    ),
    init: () => ({ done: 0, foldScores: [], foldCounts: [], final: null }),
    step: (s, ctx) => {
      const fold = folds[s.done]
      if (fold === undefined) {
        const { n } = choose(s)
        const final = eliminate(estimator, data, settings(n), innerFitOptions({}, foldIn(ctx.key, 0), ctx.run), 'rfecv')
        ctx.log('rfecv/best', n)
        ctx.log('rfecv/remaining', final.support.filter(Boolean).length)
        return { ...s, done: s.done + 1, final }
      }
      const path = eliminate(
        estimator,
        takeData(data, fold.train),
        {
          ...settings(minFeatures),
          evaluation: takeData(data, fold.test),
          ...(options.scoring === undefined ? {} : { scoring: options.scoring }),
        },
        innerFitOptions({}, ctx.key, ctx.run),
        'rfecv',
      )
      ctx.log('rfecv/fold', s.done)
      return {
        done: s.done + 1,
        foldScores: [...s.foldScores, path.scores],
        foldCounts: [...s.foldCounts, path.counts],
        final: null,
      }
    },
    done: (s) => (s.final !== null ? 'completed' : undefined),
    reason: () => 'every fold is scored and the number of features chosen',
    observe: (s): ObservationOf<RfecvChannels> => ({
      metrics: s.final === null ? {} : { nFeatures: s.final.support.filter(Boolean).length },
    }),
    serialise: (s) =>
      stateToJson({
        done: s.done,
        foldScores: s.foldScores.map((r) => scoresToJson(r)),
        foldCounts: s.foldCounts,
        final: s.final === null ? null : { ...s.final, scores: scoresToJson(s.final.scores) },
      }),
    deserialise: (j) => {
      const o = stateFromJson(j) as {
        readonly done: number
        readonly foldScores: readonly never[]
        readonly foldCounts: readonly (readonly number[])[]
        readonly final: (Omit<RfeState, 'scores'> & { readonly scores: never }) | null
      }
      return {
        done: o.done,
        foldScores: o.foldScores.map((r) => scoresFromJson(r)),
        foldCounts: o.foldCounts,
        final: o.final === null ? null : { ...o.final, scores: scoresFromJson(o.final.scores) },
      }
    },
  }
  return algorithm
}

/**
 * Recursive feature elimination with the number of features chosen by cross-validation (sklearn RFECV) on the iterative
 * base: on each fold, eliminate on the training rows scoring every intermediate subset on the test rows; choose the
 * count with the best total score (the fewest features on ties), then eliminate on all the data down to it. One step per
 * fold and a last one ({@link rfecvAlgorithm}).
 *
 * @param options - estimator, step or schedule, minFeaturesToSelect (default 1), cv, scoring and groups.
 * @returns The estimator.
 * @index estimator Recursive feature elimination with the size chosen by cross-validation.
 * @example
 * ```ts
 * import { rfecv } from 'omai-engine/learn'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator(
 *   { name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: (d) => ({ d: d.x.shape[1] }), methods: (p) => ({ featureImportances: Array.from({ length: p.d }, (_, j) => j), predict: (x) => full([x.shape[0]], 0) }) },
 *   {},
 * )
 * rfecv({ estimator: constant, cv: 2, scoring: 'neg_mean_squared_error' }).fit({ x: [[1, 2], [3, 4], [5, 6], [7, 8]], y: [0, 0, 0, 0] }).params.nFeatures // => [1, 2]
 * ```
 */
export function rfecv<E extends Estimator>(
  options: RfecvOptions & { readonly estimator: E },
): Holding<
  ObservableEstimator<
    RfecvOptions,
    RfecvState,
    RfecvParams,
    WrapperVerbs,
    RfecvPath,
    WrapperAnswers,
    RfecvFitChannels,
    SelectedPredictChannels
  >,
  E
> {
  checkOptions('rfecv', options, {
    estimator: 'any',
    step: 'number',
    minFeaturesToSelect: 'number',
    cv: 'any',
    scoring: 'any',
    groups: 'any',
    schedule: 'any',
  })
  return holding(
    observable<
      RfecvOptions,
      RfecvState,
      RfecvParams,
      WrapperVerbs,
      RfecvPath,
      WrapperAnswers,
      RfecvFitChannels,
      SelectedPredictChannels
    >({
      channels: { fit: RFECV_FIT, predict: SELECTED_PREDICT },
      chain: (p, h) => wrapperChain(p, h),
      name: 'rfecv',
      kind: options.estimator.kind,
      defaults: options,
      hyperSpace: (h) =>
        dict({
          ...(h.step === undefined || !Number.isInteger(h.step)
            ? {}
            : { step: int(1, 100, { default: h.step, label: 'features per round' }) }),
          ...(h.minFeaturesToSelect === undefined
            ? {}
            : { minFeaturesToSelect: int(1, 1000, { default: h.minFeaturesToSelect, label: 'fewest features' }) }),
        }),
      algorithm: (data, h, key) => rfecvAlgorithm(h.estimator, data, h, key),
      maxSteps: (_, data) => matrixView(data.x, 'rfecv', { allowNaN: true }).n + 2,
      params: (s, data, h) => {
        const d = matrixView(data.x, 'rfecv', { allowNaN: true }).d
        const minFeatures = Math.min(h.minFeaturesToSelect ?? 1, d)
        const counts = [...(s.foldCounts[0] ?? [])].reverse()
        const splitScores = s.foldScores.map((row) => [...row].reverse())
        const final = s.final
        return {
          support: final === null ? toFlat(ones([d])).map(Boolean) : [...final.support],
          ranking: final === null ? toFlat(ones([d])) : [...final.ranking],
          estimator: final === null ? h.estimator.fit(data).params : final.estimator,
          estimatorSupport: final === null ? toFlat(ones([d])).map(Boolean) : [...final.fittedOn],
          nFeatures: counts.length === 0 ? [minFeatures] : counts,
          meanTestScore: counts.map((_, c) => meanOf(splitScores.map((r) => r[c] ?? 0))),
          stdTestScore: counts.map((_, c) =>
            Math.sqrt(
              varianceOf(
                splitScores.map((r) => r[c] ?? 0),
                0,
              ),
            ),
          ),
          splitScores,
        }
      },
      verbs: (p, h, chain) => answered(rfeVerbs(p, h, 'rfecv'), chain),
      contract: () => rfecvContract as Contract<RfecvState, RfecvPath>,
    }),
    'estimator',
    options.estimator,
  )
}

/** Options of {@link sequentialFeatureSelector}. */
export interface SequentialOptions {
  readonly estimator: Estimator
  /** How many features to keep, or `'auto'` (half, or with `tol`, until the gain drops below it). */
  readonly nFeaturesToSelect?: number | 'auto'
  /** With `'auto'`: stop when adding (or removing) a feature improves the score by less than this. */
  readonly tol?: number
  /** Add features from none (`'forward'`, default) or remove them from all (`'backward'`). */
  readonly direction?: 'forward' | 'backward'
  readonly cv?: CvOption
  readonly scoring?: Scoring
}

/** Parameters of a fitted {@link sequentialFeatureSelector}. */
export type SequentialParams = { readonly support: boolean[]; readonly order: number[]; readonly scores: number[] }

/**
 * Greedy sequential feature selection (sklearn.feature_selection.SequentialFeatureSelector): at each step add (or
 * remove) the feature whose inclusion (or removal) gives the best mean cross-validated score. A traced algorithm with
 * one step per decision.
 *
 * @param options - estimator, nFeaturesToSelect, tol, direction, cv and scoring.
 * @returns The estimator.
 * @index estimator Greedy forward or backward feature selection.
 * @example
 * ```ts
 * import { sequentialFeatureSelector } from 'omai-engine/learn'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { tensor } from 'omai-engine/tensor'
 * const firstColumn = defineEstimator(
 *   { name: 'first', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: (x) => tensor(Array.from({ length: x.shape[0] }, (_, i) => x.data[i * x.shape[1]])) }) },
 *   {},
 * )
 * const x = [[0, 5], [1, 4], [2, 9], [3, 1]]
 * sequentialFeatureSelector({ estimator: firstColumn, nFeaturesToSelect: 1, cv: 2, scoring: 'neg_mean_squared_error' }).fit({ x, y: [0, 1, 2, 3] }).support // => [true, false]
 * ```
 */
export function sequentialFeatureSelector<E extends Estimator>(
  options: SequentialOptions & { readonly estimator: E },
): Holding<
  SteppedEstimator<
    SequentialOptions & Readonly<Record<string, unknown>>,
    SequentialParams,
    SelectorVerbs,
    { readonly transformed: Tensor },
    SequentialFitChannels,
    NoChannels
  >,
  E
> {
  checkOptions('sequential-feature-selector', options, {
    estimator: 'any',
    nFeaturesToSelect: 'any',
    tol: 'number',
    direction: ['forward', 'backward'],
    cv: 'any',
    scoring: 'any',
  })
  const plain: SequentialOptions = options
  const chosen = plain as SequentialOptions & Readonly<Record<string, unknown>>
  return holding(
    steppedEstimator<
      SequentialOptions & Readonly<Record<string, unknown>>,
      SequentialParams,
      SelectorVerbs,
      { readonly transformed: Tensor },
      SequentialFitChannels,
      NoChannels,
      SequentialState
    >(
      {
        name: 'sequential-feature-selector',
        kind: 'transformer',
        defaults: chosen,
        channels: { fit: SEQUENTIAL_FIT, predict: NO_CHANNELS },
        fit: (data, h, fitOptions, report) => {
          const loop = sequentialLoop(data, h, fitOptions)
          const { state } = runAlgorithm(
            timedSteps(
              {
                ...loop.algorithm,
                step: (s, ctx) => {
                  const next = loop.algorithm.step(s, ctx)
                  const reached = next.scores[next.scores.length - 1]
                  if (reached !== undefined) report.at(ctx.t + 1)('score', () => reached)
                  return next
                },
              },
              report.span,
            ),
            { ...fitRunOptions(fitOptions, 'sequentialFeatureSelector'), maxSteps: loop.iterations },
          )
          return loop.params(state)
        },
        chain: (p) => {
          const selection = selectorVerbs(p.support, 'sequentialFeatureSelector')
          return (x, step) => ({
            answers: { transformed: step('transformed', () => selection.transform(x)) },
            channels: {},
          })
        },
        verbs: (p, _h, chain) => ({
          ...selectorVerbs(p.support, 'sequentialFeatureSelector'),
          transform: (x) => chain(x).answers.transformed(),
        }),
      },
      {
        open: (data, h, fitOptions) => {
          const loop = sequentialLoop(data, h, fitOptions)
          return {
            algorithm: loop.algorithm,
            params: loop.params,
            observe: (s) => ({ score: s.scores[s.scores.length - 1] }),
            key: loop.key,
            maxSteps: loop.iterations,
          }
        },
      },
      chosen,
    ),
    'estimator',
    options.estimator,
  )
}

/** What the sequential selection has decided so far. */
type SequentialState = {
  readonly mask: boolean[]
  readonly order: number[]
  readonly scores: number[]
  readonly stop: boolean
}

// The greedy selection set up over the data: the fit runs it and a session steps it.
function sequentialLoop(
  data: LearnData,
  h: SequentialOptions,
  fitOptions: FitOptions,
): {
  readonly algorithm: Algorithm<SequentialState>
  readonly iterations: number
  readonly key: Key
  params(state: SequentialState): SequentialParams
} {
  const d = matrixView(data.x, 'sequentialFeatureSelector', { allowNaN: true }).d
  const forward = (h.direction ?? 'forward') === 'forward'
  const auto = h.nFeaturesToSelect === undefined || h.nFeaturesToSelect === 'auto'
  const wanted = auto
    ? h.tol === undefined
      ? Math.floor(d / 2)
      : d - 1
    : (h.nFeaturesToSelect as number) > 0 && (h.nFeaturesToSelect as number) < 1
      ? Math.floor((h.nFeaturesToSelect as number) * d)
      : (h.nFeaturesToSelect as number)
  if (!(Number.isInteger(wanted) && wanted >= 1 && wanted < d)) {
    throw new OmaiError('value', `sequentialFeatureSelector: nFeaturesToSelect must be in [1, ${d - 1}]`)
  }
  const iterations = auto || forward ? wanted : d - wanted
  const key = resolveKey(fitOptions, 'sequentialFeatureSelector')
  const algorithm: Algorithm<SequentialState> = {
    name: 'sequential-feature-selector',
    config: { estimator: h.estimator.name, direction: forward ? 'forward' : 'backward', iterations },
    schema: channels({
      metrics: { score: { description: 'the best mean CV score of the step', direction: 'higher' } },
    }),
    init: () => ({ mask: toFlat(zeros([d])).map(Boolean), order: [], scores: [], stop: false }),
    step: (s, ctx) => {
      let bestJ = -1
      let bestScore = Number.NEGATIVE_INFINITY
      for (let j = 0; j < d; j++) {
        if (s.mask[j] === true) continue
        const candidate = s.mask.map((v, t) => v || t === j)
        const support = forward ? candidate : candidate.map((v) => !v)
        const score = meanOf(
          crossValScore(h.estimator, columns(data, support), {
            ...innerFitOptions(fitOptions, foldIn(key, 0), ctx.run),
            ...(h.cv === undefined ? {} : { cv: h.cv }),
            ...(h.scoring === undefined ? {} : { scoring: h.scoring }),
          }),
        )
        if (score > bestScore) {
          bestScore = score
          bestJ = j
        }
      }
      const previous = s.scores[s.scores.length - 1] ?? Number.NEGATIVE_INFINITY
      const mask = [...s.mask]
      const stop = auto && h.tol !== undefined && bestScore - previous < h.tol
      if (!stop) mask[bestJ] = true
      return stop
        ? { ...s, stop: true }
        : { mask, order: [...s.order, bestJ], scores: [...s.scores, bestScore], stop: false }
    },
    done: (s) => (s.stop || s.order.length >= iterations ? 'completed' : undefined),
    reason: (s) =>
      s.stop ? 'the best next step improves the score by less than tol' : 'the wanted number of features is reached',
    observe: (s) => ({ metrics: s.scores.length === 0 ? {} : { score: s.scores[s.scores.length - 1] ?? 0 } }),
  }
  return {
    algorithm,
    iterations,
    key,
    params: (s) => ({ support: forward ? s.mask : s.mask.map((v) => !v), order: s.order, scores: s.scores }),
  }
}

/** Options of {@link stabilitySelection}. */
export interface StabilityOptions {
  /** A selector (its fitted `support` is read) or an estimator (features with importance above `eps` count as selected). */
  readonly estimator: Estimator
  /** Subsamples (default 100), each of half the rows without replacement. */
  readonly nSubsamples?: number
  /** Keep features selected in at least this fraction of the subsamples (default 0.6). */
  readonly threshold?: number
  /** Importances at or below this do not count as selected (default 1e-10). */
  readonly eps?: number
}

/** Parameters of a fitted {@link stabilitySelection}. */
export type StabilityParams = { readonly support: boolean[]; readonly frequencies: number[] }

/**
 * Stability selection (Meinshausen and Buehlmann 2010): run a selector (a sparse model or any selector) on many
 * half-size subsamples and keep the features selected in at least `threshold` of them, which controls the expected
 * number of false selections. A traced algorithm with one step per subsample.
 *
 * @param options - estimator (the selector), nSubsamples, threshold and eps.
 * @returns The estimator.
 * @index estimator Feature selection stable across subsamples.
 * @example
 * ```ts
 * import { selectKBest, fRegression, stabilitySelection } from 'omai-engine/learn'
 * const x = Array.from({ length: 40 }, (_, i) => [i, Math.sin(7 * i), (i * 13) % 7])
 * const y = x.map(([a]) => a)
 * stabilitySelection({ estimator: selectKBest({ scoreFunc: fRegression, k: 1 }), nSubsamples: 20 }).fit({ x, y }).support // => [true, false, false]
 * ```
 */
export function stabilitySelection<E extends Estimator>(
  options: StabilityOptions & { readonly estimator: E },
): Holding<
  SteppedEstimator<
    StabilityOptions & Readonly<Record<string, unknown>>,
    StabilityParams,
    SelectorVerbs,
    { readonly transformed: Tensor },
    StabilityFitChannels,
    NoChannels
  >,
  E,
  'estimator'
> {
  checkOptions('stability-selection', options, {
    estimator: 'any',
    nSubsamples: 'number',
    threshold: 'number',
    eps: 'number',
  })
  const plain: StabilityOptions = options
  const given = plain as StabilityOptions & Readonly<Record<string, unknown>>
  return holding(
    steppedEstimator<
      StabilityOptions & Readonly<Record<string, unknown>>,
      StabilityParams,
      SelectorVerbs,
      { readonly transformed: Tensor },
      StabilityFitChannels,
      NoChannels,
      StabilityState
    >(
      {
        name: 'stability-selection',
        kind: 'transformer',
        defaults: given,
        channels: { fit: STABILITY_FIT, predict: NO_CHANNELS },
        fit: (data, h, fitOptions, report) => {
          const loop = stabilityLoop(data, h, fitOptions)
          const { state } = runAlgorithm(
            timedSteps(
              {
                ...loop.algorithm,
                step: (s, ctx) => {
                  const next = loop.algorithm.step(s, ctx)
                  report.at(s.done)('stability/rows', () => next.rows as Tensor<'int32'>)
                  report.at(s.done)('stability/selected', () => tensorOf([...next.selected], { dtype: 'bool' }))
                  report.at(s.done)('stability/frequencies', () => frequencyTensor(next))
                  return next
                },
              },
              report.span,
            ),
            { ...fitRunOptions(fitOptions, 'stabilitySelection'), maxSteps: loop.subsamples },
          )
          return loop.params(state)
        },
        chain: (p) => {
          const selection = selectorVerbs(p.support, 'stabilitySelection')
          return (x, step) => ({
            answers: { transformed: step('transformed', () => selection.transform(x)) },
            channels: {},
          })
        },
        verbs: (p, _h, chain) => ({
          ...selectorVerbs(p.support, 'stabilitySelection'),
          transform: (x) => chain(x).answers.transformed(),
        }),
      },
      {
        open: (data, h, fitOptions) => {
          const loop = stabilityLoop(data, h, fitOptions)
          return {
            algorithm: loop.algorithm,
            params: loop.params,
            observe: (s) =>
              s.rows === null
                ? {}
                : {
                    'stability/rows': s.rows,
                    'stability/selected': tensorOf([...s.selected], { dtype: 'bool' }),
                    'stability/frequencies': frequencyTensor(s),
                  },
            key: loop.key,
            maxSteps: loop.subsamples,
          }
        },
      },
      given,
    ),
    'estimator',
    options.estimator,
  )
}

/** The subsamples run so far, how often each feature was selected, and the last one. */
type StabilityState = {
  readonly done: number
  readonly counts: readonly number[]
  readonly rows: Tensor | null
  readonly selected: readonly boolean[]
}

// The share of the subsamples so far that selected each feature.
const frequencyTensor = (s: StabilityState): Tensor<'float64'> =>
  primalOf(div(tensorOf([...s.counts]), Math.max(1, s.done))) as Tensor<'float64'>

// Stability selection set up over the data: the fit runs it and a session steps it.
function stabilityLoop(
  data: LearnData,
  h: StabilityOptions,
  fitOptions: FitOptions,
): {
  readonly algorithm: Algorithm<StabilityState>
  readonly subsamples: number
  readonly key: Key
  params(state: StabilityState): StabilityParams
} {
  const m = matrixView(data.x, 'stabilitySelection', { allowNaN: true })
  const b = h.nSubsamples ?? 100
  if (!(Number.isInteger(b) && b >= 1)) throw new OmaiError('value', 'stabilitySelection: nSubsamples must be >= 1')
  const half = Math.floor(m.n / 2)
  if (half < 2) throw new OmaiError('value', 'stabilitySelection: needs at least 4 samples')
  const key = resolveKey(fitOptions, 'stabilitySelection')
  const algorithm: Algorithm<StabilityState> = {
    name: 'stability-selection',
    config: { selector: h.estimator.name, nSubsamples: b },
    init: () => ({ done: 0, counts: toFlat(zeros([m.d])), rows: null, selected: [] }),
    step: (s, ctx) => {
      const drawn = subsample(foldIn(ctx.key, 1), m.n, half)
      const rows = toFlat(drawn)
      const fitted = h.estimator.fit(takeData(data, rows), innerFitOptions(fitOptions, foldIn(ctx.key, 0), ctx.run))
      const support = (fitted as Partial<SelectorVerbs>).support
      const chosen = support ?? importancesOf(fitted, 'stabilitySelection').map((v) => Math.abs(v) > (h.eps ?? 1e-10))
      return {
        done: s.done + 1,
        counts: s.counts.map((c, j) => c + (chosen[j] === true ? 1 : 0)),
        rows: drawn,
        selected: chosen,
      }
    },
    done: (s) => (s.done >= b ? 'completed' : undefined),
    reason: () => 'every subsample drawn',
  }
  return {
    algorithm,
    subsamples: b,
    key,
    params: (s) => {
      const frequencies = Array.from(s.counts, (c) => c / Math.max(1, s.done))
      return { support: frequencies.map((f) => f >= (h.threshold ?? 0.6)), frequencies }
    },
  }
}
