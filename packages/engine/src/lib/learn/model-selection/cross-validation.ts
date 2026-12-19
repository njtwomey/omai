/**
 * Cross-validation, scikit-learn style: `crossValidate` and `crossValScore` fit an estimator on each fold's training
 * rows and score it on the held-out rows, `crossValPredict` gives out-of-fold predictions, learning and validation
 * curves show scores against training size or a hyperparameter, and `permutationTestScore` tests whether a score beats
 * chance.
 */

import { isOmaiError, meanOf, OmaiError, varianceOf } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { withCandidate } from '../../estimator/candidate.ts'
import {
  type CallOptions,
  type Estimator,
  type Fitted,
  type Hyper,
  type LearnData,
  requireVerb,
} from '../../estimator/estimator.ts'
import { fitRunOptions } from '../../estimator/explained.ts'
import { innerFitOptions, watchesValidation } from '../../estimator/members.ts'
import { encodeLabels, rowsOf, takeData, targetVector } from '../../estimator/validation.ts'
import { type Explained, learningCurve as learningCurveRecord } from '../../exposition/index.ts'
import { foldIn, type Key, permutation } from '../../random/index.ts'
import { arange, fromStorage, type Tensor, toFlat } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  type ObservationOf,
  type RealSteps,
  type RunHandle,
  runAlgorithm,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  subRun,
  valueTypes,
  withContract,
} from '../../trace/index.ts'
import { type Scorer, type Scoring, scorersOf } from '../scoring.ts'
import { scoreRecordFromJson, scoreRecordToJson, scoresFromJson, scoresToJson } from './_state.ts'
import { foldMasks, type MemberSeries, memberSeries, runOfFitted } from './member-runs.ts'
import { type Fold, kFold, type SplitInput, type Splitter, splitIndices, stratifiedKFold } from './splitters.ts'

/** A splitter, or a number of folds (stratified for classifiers, plain k-fold otherwise, as sklearn's `check_cv`). */
export type CvOption = Splitter | number

/**
 * The splitter an option names: a number of folds becomes stratified k-fold for classifiers and k-fold otherwise.
 *
 * @param cv - A splitter or a number of folds (default 5).
 * @param estimator - The estimator (its kind decides stratification).
 * @returns The splitter.
 * @example
 * ```ts
 * import { checkCv } from 'omai-engine/learn/model-selection'
 * checkCv(3, { kind: 'classifier' }).name // => 'stratified-k-fold'
 * ```
 */
export function checkCv(cv: CvOption | undefined, estimator: Pick<Estimator, 'kind'>): Splitter {
  if (cv === undefined || typeof cv === 'number') {
    const k = cv ?? 5
    return estimator.kind === 'classifier' ? stratifiedKFold(k) : kFold(k)
  }
  return cv
}

/**
 * The split input of learning data: the number of rows, the labels (when `y` is a vector) and the groups.
 *
 * @param data - The data.
 * @param groups - Group ids, if any.
 * @returns The splitter input.
 * @example
 * ```ts
 * import { splitInputOf } from 'omai-engine/learn/model-selection'
 * splitInputOf({ x: [[1], [2]], y: [0, 1] }).n // => 2
 * ```
 */
export function splitInputOf(data: LearnData, groups?: ArrayLike<number>): SplitInput {
  const n = rowsOf(data.x)
  return {
    n,
    ...(data.y === undefined || !isLabelVector(data.y, n) ? {} : { y: targetVector(data.y, 'split', n) }),
    ...(groups === undefined ? {} : { groups }),
  }
}

function isLabelVector(y: LearnData['y'], n: number): boolean {
  try {
    return targetVector(y ?? [], 'split', n).length === n
  } catch {
    return false
  }
}

/** Options of {@link crossValidate}. */
export interface CrossValidateOptions extends CallOptions {
  /** The splitter or number of folds (default 5). */
  readonly cv?: CvOption
  /** One or several scorers (default the estimator's `score`). */
  readonly scoring?: Scoring
  /** Also score the training folds (default false). */
  readonly returnTrainScore?: boolean
  /** Keep the fitted estimator of each fold (default false). */
  readonly returnEstimator?: boolean
  /** Group ids for group splitters. */
  readonly groups?: ArrayLike<number>
  /** The score of a fold whose fit throws, or `'raise'` (default) to rethrow. */
  readonly errorScore?: number | 'raise'
  /**
   * Give each fold's held-out rows to the model as validation rows to watch, never to train on (`FitOptions.validation`),
   * so a trainer given `withObservables({ fit: { 'eval/loss': true } })` records its curve on them (default false). For
   * watching only: a model that would act on them (early stopping on that validation set) is refused, since the test score
   * would then be chosen on the rows it is measured on; early stopping on a split of the training rows stays as it is
   * without this option. A model that watches no validation rows (no fit channel is written `with validation rows`) is
   * refused too, rather than given rows it would not read.
   */
  readonly validateOnHeldOut?: boolean
}

/** The result of {@link crossValidate}. */
export interface CrossValidateResult<F extends Fitted = Fitted> {
  /** Test scores per scorer, one per fold. */
  readonly testScores: Readonly<Record<string, readonly number[]>>
  /** Training scores per scorer, when asked. */
  readonly trainScores?: Readonly<Record<string, readonly number[]>>
  /** The fitted estimator of each fold, when asked. */
  readonly estimators?: readonly F[]
  /** The folds used. */
  readonly folds: readonly Fold[]
  /** Mean and standard deviation (population) of the test scores per scorer. */
  readonly mean: Readonly<Record<string, number>>
  readonly std: Readonly<Record<string, number>>
  /** Which rows each fold trained on, `[fold, row]` (int32): 1 a training row, 0 held out, -1 not used by the fold. */
  readonly masks: Tensor
  /**
   * The model fitted on a fold, with its run and, for a model given `withObservables`, what it recorded
   * (`observed`). Kept whether or not `returnEstimator` was asked.
   *
   * @throws OmaiError with code `value` for a fold out of range or one whose fit failed (`errorScore`).
   */
  readonly fit: (fold: number) => F
  /**
   * One recorded metric of every fold's fit on axes `['fold', 'step']`, padded with NaN to the longest, with each
   * fold's length. A fold records what its model's `withObservables` switched on (`train/loss`, or `eval/loss` on
   * the held-out rows under `validateOnHeldOut`).
   *
   * @throws OmaiError with code `value` when no fold recorded the path.
   */
  readonly series: (path: string) => MemberSeries
}

interface FoldOutcome<F extends Fitted = Fitted> {
  readonly test: Readonly<Record<string, number>>
  readonly train?: Readonly<Record<string, number>>
  readonly fitted?: F
}

function scoreAll(scorers: Readonly<Record<string, Scorer>>, fitted: Fitted, data: LearnData): Record<string, number> {
  return Object.fromEntries(Object.entries(scorers).map(([name, s]) => [name, s.score(fitted, data)]))
}

/** Fit on one fold and score it, as a one-step child run. */
function runFold<F extends Fitted>(
  ctx: { readonly key: Key; readonly run: RunHandle },
  index: number,
  estimator: Estimator<Hyper, F>,
  data: LearnData,
  fold: Fold,
  scorers: Readonly<Record<string, Scorer>>,
  options: CrossValidateOptions,
): FoldOutcome<F> {
  const foldAlgorithm: Algorithm<FoldOutcome<F> | undefined> = {
    name: 'fold',
    config: { fold: index, train: fold.train.length, test: fold.test.length },
    schema: channels({
      metrics: Object.fromEntries(
        Object.keys(scorers).map((n) => [n, { description: `the score ${n} on the fold’s test rows` }]),
      ),
    }),
    init: () => undefined,
    step: (_, c) => {
      const train = takeData(data, fold.train)
      const test = takeData(data, fold.test)
      const watched = options.validateOnHeldOut === true ? { validation: test } : {}
      let fitted: F
      try {
        fitted = estimator.fit(train, { ...innerFitOptions(options, foldIn(c.key, 0), c.run), ...watched })
      } catch (e) {
        // A refusal is the caller's to see, not a fold that failed.
        if (isOmaiError(e) && e.details['refused'] === 'validateOnHeldOut') throw e
        if (options.errorScore === undefined || options.errorScore === 'raise') throw e
        const failed = Object.fromEntries(Object.keys(scorers).map((n) => [n, options.errorScore as number]))
        return { test: failed, ...(options.returnTrainScore === true ? { train: failed } : {}) }
      }
      return {
        test: scoreAll(scorers, fitted, test),
        ...(options.returnTrainScore === true ? { train: scoreAll(scorers, fitted, train) } : {}),
        fitted,
      }
    },
    done: (s) => (s === undefined ? undefined : 'completed'),
    observe: (s) => ({ metrics: s === undefined ? {} : s.test }),
  }
  const r = subRun({ t: index, key: ctx.key, run: ctx.run }, foldAlgorithm, { maxSteps: 1, index })
  if (r.state === undefined) throw new OmaiError('convergence', 'crossValidate: a fold did not run')
  return r.state
}

/** The paths {@link crossValidateAlgorithm} logs: the fold, its sizes and scores (the first scorer, then every scorer). */
export type CrossValidatePath =
  | 'cv/fold'
  | 'cv/trainSize'
  | 'cv/testSize'
  | 'cv/testScore'
  | 'cv/trainScore'
  | 'cv/test/*'
  | 'cv/train/*'

/** What a stepped cross-validation logs, by path. */
export const crossValidateContract: Contract<unknown, CrossValidatePath> = defineContract({
  'cv/fold': scalar({ description: 'the fold just fitted and scored (from 0)', quantity: 'progress' }),
  'cv/trainSize': scalar({ description: 'rows the fold was fitted on' }),
  'cv/testSize': scalar({ description: 'rows the fold was scored on' }),
  'cv/testScore': scalar({ description: 'the test score of the fold under the first scorer', direction: 'higher' }),
  'cv/trainScore': scalar({ description: 'the training score of the fold under the first scorer (when asked)' }),
  'cv/test/*': scalar({ description: 'the test score of the fold under each scorer, by name' }),
  'cv/train/*': scalar({ description: 'the training score of the fold under each scorer, by name (when asked)' }),
})

/**
 * The state of {@link crossValidateAlgorithm}: the folds done and, per scorer, the test scores (and the training scores
 * when asked) of the folds so far. It serialises; the fitted estimators of `returnEstimator` are not part of it.
 */
export interface CvState {
  /** Folds fitted and scored so far. */
  readonly done: number
  readonly test: Readonly<Record<string, readonly number[]>>
  readonly train: Readonly<Record<string, readonly number[]>>
}

interface CvRun<F extends Fitted = Fitted> {
  readonly algorithm: Algorithm<CvState, CrossValidatePath>
  readonly folds: Fold[]
  readonly scorers: Readonly<Record<string, Scorer>>
  /** The fitted estimators of the folds so far, when `returnEstimator`. */
  readonly kept: F[]
  /** The model fitted on each fold so far (undefined for a fold whose fit failed), whatever `returnEstimator`. */
  readonly fits: (F | undefined)[]
}

// The paths a cross-validation writes: the contract's, with its two patterns filled in by the names of the scorers.
function writtenBy(names: readonly string[], withTrain: boolean): Contract<unknown> {
  const { 'cv/fold': fold, 'cv/trainSize': trainSize, 'cv/testSize': testSize } = crossValidateContract
  const test = names.map((n) => [`cv/test/${n}`, crossValidateContract['cv/test/*']])
  const train = names.map((n) => [`cv/train/${n}`, crossValidateContract['cv/train/*']])
  return {
    'cv/fold': fold,
    'cv/trainSize': trainSize,
    'cv/testSize': testSize,
    'cv/testScore': crossValidateContract['cv/testScore'],
    ...(withTrain ? { 'cv/trainScore': crossValidateContract['cv/trainScore'] } : {}),
    ...Object.fromEntries(withTrain ? [...test, ...train] : test),
  } as Contract<unknown>
}

/** One record of the `fold` channel. */
export type FittedFold = { readonly fold: number; readonly train: number; readonly test: number }

/** What {@link crossValidateAlgorithm} writes. */
export interface CrossValidateChannels {
  readonly 'cv/fold': RealSteps
  readonly 'cv/trainSize': RealSteps
  readonly 'cv/testSize': RealSteps
  readonly 'cv/testScore': RealSteps
  readonly fold: Stepped<readonly FittedFold[]>
  readonly 'cv/trainScore': RealSteps
  readonly 'cv/test/*': Stepped<readonly Readonly<Record<string, number>>[]>
  readonly 'cv/train/*': Stepped<readonly Readonly<Record<string, number>>[]>
}

/**
 * The channels of {@link crossValidateAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { crossValidateChannels } from 'omai-engine/learn/model-selection'
 * Object.keys(crossValidateChannels).length // => 8
 * ```
 */
export const crossValidateChannels: ChannelTable<CrossValidateChannels> = {
  'cv/fold': stepChannels.real(crossValidateContract['cv/fold'].description),
  'cv/trainSize': stepChannels.real(crossValidateContract['cv/trainSize'].description),
  'cv/testSize': stepChannels.real(crossValidateContract['cv/testSize'].description),
  'cv/testScore': stepChannels.real(crossValidateContract['cv/testScore'].description, 'higher'),
  fold: stepChannel(
    'a fold was fitted and scored',
    valueTypes.record({ fold: valueTypes.integer(), train: valueTypes.integer(), test: valueTypes.integer() }),
  ),
  'cv/trainScore': stepChannels.real(crossValidateContract['cv/trainScore'].description),
  'cv/test/*': stepChannel(crossValidateContract['cv/test/*'].description, valueTypes.map(valueTypes.real())),
  'cv/train/*': stepChannel(crossValidateContract['cv/train/*'].description, valueTypes.map(valueTypes.real())),
}

function crossValidateRun<F extends Fitted>(
  estimator: Estimator<Hyper, F>,
  data: LearnData,
  options: CrossValidateOptions,
): CvRun<F> {
  if (options.validateOnHeldOut === true && !watchesValidation(estimator))
    throw new OmaiError(
      'value',
      `crossValidate: validateOnHeldOut gives each fold's held-out rows to the model to watch, and ${estimator.name} ` +
        'watches no validation rows (no channel of its fit is written with validation rows): there would be nothing to see',
      { refused: 'validateOnHeldOut' },
    )
  const splitter = checkCv(options.cv, estimator)
  const folds = splitIndices(
    splitter,
    splitInputOf(data, options.groups),
    foldIn(resolveKey(options, 'crossValidate'), 0),
  )
  const scorers = scorersOf(options.scoring)
  const names = Object.keys(scorers)
  const withTrain = options.returnTrainScore === true
  const kept: F[] = []
  const fits: (F | undefined)[] = []
  const empty = (): Record<string, number[]> => Object.fromEntries(names.map((n) => [n, []]))
  const algorithm: Algorithm<CvState, CrossValidatePath> = {
    name: 'cross-validate',
    config: { estimator: estimator.name, splitter: splitter.name, folds: folds.length, scoring: names },
    schema: withContract(
      // The scores by scorer are the contract's `cv/test/<name>`; the fold's own run has them under the bare names.
      channels({
        messages: {
          fold: {
            description: crossValidateChannels.fold.description,
            payload: { fold: 'number', train: 'number', test: 'number' },
          },
        },
      }),
      writtenBy(names, withTrain),
    ),
    init: () => ({ done: 0, test: empty(), train: withTrain ? empty() : {} }),
    step: (s, ctx) => {
      const fold = folds[s.done] as Fold
      const o = runFold(ctx, s.done, estimator, data, fold, scorers, options)
      if (o.fitted !== undefined && options.returnEstimator === true) kept.push(o.fitted)
      fits.push(o.fitted)
      ctx.log('cv/fold', s.done)
      ctx.log('cv/trainSize', fold.train.length)
      ctx.log('cv/testSize', fold.test.length)
      const first = names[0]
      if (first !== undefined) ctx.log('cv/testScore', o.test[first] ?? Number.NaN)
      if (first !== undefined && o.train !== undefined) ctx.log('cv/trainScore', o.train[first] ?? Number.NaN)
      for (const n of names) {
        ctx.log(`cv/test/${n}`, o.test[n] ?? Number.NaN)
        if (o.train !== undefined) ctx.log(`cv/train/${n}`, o.train[n] ?? Number.NaN)
      }
      const add = (
        prev: Readonly<Record<string, readonly number[]>>,
        got: Readonly<Record<string, number>> | undefined,
      ) =>
        got === undefined ? prev : Object.fromEntries(names.map((n) => [n, [...(prev[n] ?? []), got[n] ?? Number.NaN]]))
      return { done: s.done + 1, test: add(s.test, o.test), train: withTrain ? add(s.train, o.train) : {} }
    },
    done: (s) => (s.done >= folds.length ? 'completed' : undefined),
    observe: (s): ObservationOf<CrossValidateChannels> => {
      const f = folds[s.done - 1]
      return {
        messages:
          f === undefined || s.done === 0
            ? []
            : [{ kind: 'fold', payload: { fold: s.done - 1, train: f.train.length, test: f.test.length } }],
      }
    },
    serialise: (s) => stateToJson({ done: s.done, test: scoreRecordToJson(s.test), train: scoreRecordToJson(s.train) }),
    deserialise: (j) => {
      const o = stateFromJson(j) as { readonly done: number; readonly test: never; readonly train: never }
      return { done: o.done, test: scoreRecordFromJson(o.test), train: scoreRecordFromJson(o.train) }
    },
  }
  return { algorithm, folds, scorers, kept, fits }
}

/**
 * Cross-validation as a stepped algorithm: each step fits the estimator on one fold's training rows and scores it on
 * the held-out rows (and on the training rows when asked), the fold a child run under which the estimator's own fit
 * nests. The state (the scores so far) serialises, so a cross-validation can be paused and resumed; the fitted
 * estimators of `returnEstimator` are kept by {@link crossValidate}, not in the state.
 *
 * @param estimator - The estimator.
 * @param data - The data (features, targets, weights).
 * @param options - cv, scoring, returnTrainScore, groups, errorScore and key.
 * @returns The algorithm, one step per fold.
 * @concept cross-validation
 * @example
 * ```ts
 * import { crossValidateAlgorithm } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { full } from 'omai-engine/tensor'
 * const zero = defineEstimator({ name: 'zero', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: (x) => full([x.shape[0]], 0) }) }, {})
 * const alg = crossValidateAlgorithm(zero, { x: [[0], [1], [2], [3]], y: [1, 1, 1, 1] }, { cv: 2, scoring: 'neg_mean_squared_error' })
 * runAlgorithm(alg, { maxSteps: 5 }).state.test.neg_mean_squared_error // => [-1, -1]
 * ```
 */
export function crossValidateAlgorithm(
  estimator: Estimator,
  data: LearnData,
  options: CrossValidateOptions = {},
): Algorithm<CvState, keyof CrossValidateChannels> {
  return crossValidateRun(estimator, data, options).algorithm
}

/**
 * Cross-validate an estimator (sklearn.model_selection.cross_validate): for each fold, fit on the training rows and
 * score on the test rows (and optionally the training rows). This is {@link crossValidateAlgorithm} run to the end, a
 * traced algorithm with one step per fold, each fold a child run under which the estimator's own fit nests.
 *
 * @param estimator - The estimator.
 * @param data - The data (features, targets, weights).
 * @param options - cv, scoring, returnTrainScore, returnEstimator, groups, errorScore, key and tracing.
 * @returns Scores per scorer and fold, their means and deviations, the folds and optionally the fitted estimators.
 * @concept cross-validation
 * @index function Cross-validate an estimator with several scorers.
 * @example
 * ```ts
 * import { crossValidate } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full, mean, item, toArray } from 'omai-engine/tensor'
 * const meanModel = defineEstimator(
 *   { name: 'mean', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: (d) => ({ m: item(mean(d.y)) }), methods: (p) => ({ predict: (x) => full([x.shape[0]], p.m) }) },
 *   {},
 * )
 * const r = crossValidate(meanModel, { x: [[0], [1], [2], [3]], y: [1, 1, 1, 1] }, { cv: 2, scoring: 'neg_mean_absolute_error' })
 * r.testScores.neg_mean_absolute_error // => [-0, -0]
 * // 1 marks the rows a fold trained on, 0 the rows it held out; each fold's fit is kept.
 * toArray(r.masks) // => [[0, 0, 1, 1], [1, 1, 0, 0]]
 * r.fit(1).estimator // => 'mean'
 * ```
 */
export function crossValidate<F extends Fitted = Fitted>(
  estimator: Estimator<Hyper, F>,
  data: LearnData,
  options: CrossValidateOptions = {},
): CrossValidateResult<F> {
  const { algorithm, folds, scorers, kept, fits } = crossValidateRun(estimator, data, options)
  const { state } = runAlgorithm(algorithm, { ...fitRunOptions(options, 'crossValidate'), maxSteps: folds.length })
  const names = Object.keys(scorers)
  const testScores = Object.fromEntries(names.map((n) => [n, [...(state.test[n] ?? [])]]))
  const fit = (fold: number): F => {
    const fitted = fits[fold]
    if (fitted === undefined)
      throw new OmaiError(
        'value',
        fold >= 0 && fold < folds.length
          ? `crossValidate: the fit of fold ${fold} failed (its score is errorScore)`
          : `crossValidate: no fold ${fold} (there are ${folds.length})`,
      )
    return fitted
  }
  return {
    testScores,
    ...(options.returnTrainScore === true
      ? { trainScores: Object.fromEntries(names.map((n) => [n, [...(state.train[n] ?? [])]])) }
      : {}),
    ...(options.returnEstimator === true ? { estimators: kept } : {}),
    folds,
    mean: Object.fromEntries(names.map((n) => [n, meanOf(testScores[n] ?? [])])),
    std: Object.fromEntries(names.map((n) => [n, Math.sqrt(varianceOf(testScores[n] ?? [], 0))])),
    masks: foldMasks(folds, rowsOf(data.x)),
    fit,
    series: (path) =>
      memberSeries(fits.map(runOfFitted), path, ['fold'], [folds.length], { fold: toFlat(arange(folds.length)) }),
  }
}

/**
 * The test scores of one scorer across folds (sklearn.model_selection.cross_val_score).
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param options - As {@link crossValidate}, with a single scorer.
 * @returns One score per fold.
 * @example
 * ```ts
 * import { crossValScore } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const zero = defineEstimator({ name: 'zero', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: (x) => full([x.shape[0]], 0) }) }, {})
 * crossValScore(zero, { x: [[0], [1]], y: [1, 3] }, { cv: 2, scoring: 'neg_mean_squared_error' }) // => [-1, -9]
 * ```
 */
export function crossValScore(estimator: Estimator, data: LearnData, options: CrossValidateOptions = {}): number[] {
  const r = crossValidate(estimator, data, options)
  return [...(Object.values(r.testScores)[0] ?? [])]
}

/** Options of {@link crossValPredict}. */
export interface CrossValPredictOptions extends CallOptions {
  readonly cv?: CvOption
  /** The verb whose out-of-fold output is collected (default `'predict'`). */
  readonly method?: 'predict' | 'predictProba' | 'decisionFunction' | 'transform'
  readonly groups?: ArrayLike<number>
}

/** The paths {@link crossValPredictAlgorithm} logs. */
export type CrossValPredictPath = 'cv/fold' | 'cv/testSize' | 'cv/predicted'

/** What a stepped out-of-fold prediction logs, by path. */
export const crossValPredictContract: Contract<unknown, CrossValPredictPath> = defineContract({
  'cv/fold': scalar({ description: 'the fold just fitted and predicted (from 0)', quantity: 'progress' }),
  'cv/testSize': scalar({ description: 'rows predicted by the fold' }),
  'cv/predicted': scalar({ description: 'rows with an out-of-fold prediction so far' }),
})

/**
 * The state of {@link crossValPredictAlgorithm}: the folds done, the width of the output (0 for one value per row, -1
 * before the first fold) and the predictions so far, row-major in the original row order (zero where not yet predicted).
 */
export interface CvPredictState {
  readonly done: number
  readonly width: number
  readonly predictions: readonly number[]
}

function crossValPredictRun(
  estimator: Estimator,
  data: LearnData,
  options: CrossValPredictOptions,
): { readonly algorithm: Algorithm<CvPredictState, CrossValPredictPath>; readonly folds: Fold[]; readonly n: number } {
  const splitter = checkCv(options.cv, estimator)
  if (!splitter.partition)
    throw new OmaiError('value', `crossValPredict: ${splitter.name} does not partition the samples`)
  const n = rowsOf(data.x)
  const folds = splitIndices(
    splitter,
    splitInputOf(data, options.groups),
    foldIn(resolveKey(options, 'crossValPredict'), 0),
  )
  const method = options.method ?? 'predict'
  const classes =
    method === 'predictProba' && data.y !== undefined ? encodeLabels(data.y, 'crossValPredict', n).classes : undefined
  const algorithm: Algorithm<CvPredictState, CrossValPredictPath> = {
    name: 'cross-val-predict',
    config: { estimator: estimator.name, splitter: splitter.name, method },
    schema: withContract(channels({}), crossValPredictContract),
    init: () => ({ done: 0, width: -1, predictions: [] }),
    step: (s, ctx) => {
      const fold = folds[s.done] as Fold
      const fitted = estimator.fit(takeData(data, fold.train), innerFitOptions(options, foldIn(ctx.key, 0), ctx.run))
      const pred = requireVerb(fitted, method, 'crossValPredict')(takeData(data, fold.test).x)
      const v = toFlat(pred)
      const k = pred.shape.length === 2 ? (pred.shape[1] ?? 1) : 1
      const cols = classes !== undefined ? classes.length : k
      const width = s.width < 0 ? (pred.shape.length === 2 || classes !== undefined ? cols : 0) : s.width
      const out = s.width < 0 ? new Array<number>(n * Math.max(1, width)).fill(0) : [...s.predictions]
      const map = classes !== undefined ? (fitted.classes ?? classes).map((c) => classes.indexOf(c)) : undefined
      for (const [r, i] of fold.test.entries())
        for (let c = 0; c < k; c++) out[i * Math.max(1, width) + (map?.[c] ?? c)] = v[r * k + c] ?? 0
      ctx.log('cv/fold', s.done)
      ctx.log('cv/testSize', fold.test.length)
      ctx.log(
        'cv/predicted',
        folds.slice(0, s.done + 1).reduce((a, f) => a + f.test.length, 0),
      )
      return { done: s.done + 1, width, predictions: out }
    },
    done: (s) => (s.done >= folds.length ? 'completed' : undefined),
    serialise: (s) => stateToJson({ ...s, predictions: scoresToJson(s.predictions) }),
    deserialise: (j) => {
      const o = stateFromJson(j) as { readonly done: number; readonly width: number; readonly predictions: never }
      return { ...o, predictions: scoresFromJson(o.predictions) }
    },
  }
  return { algorithm, folds, n }
}

/** What {@link crossValPredictAlgorithm} writes. */
export interface CrossValPredictChannels {
  readonly 'cv/fold': RealSteps
  readonly 'cv/testSize': RealSteps
  readonly 'cv/predicted': RealSteps
}

/**
 * The channels of {@link crossValPredictAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { crossValPredictChannels } from 'omai-engine/learn/model-selection'
 * Object.keys(crossValPredictChannels) // => ['cv/fold', 'cv/testSize', 'cv/predicted']
 * ```
 */
export const crossValPredictChannels: ChannelTable<CrossValPredictChannels> = {
  'cv/fold': stepChannels.real(crossValPredictContract['cv/fold'].description),
  'cv/testSize': stepChannels.real(crossValPredictContract['cv/testSize'].description),
  'cv/predicted': stepChannels.real(crossValPredictContract['cv/predicted'].description),
}

/**
 * Out-of-fold predictions as a stepped algorithm: each step fits the estimator on one fold's training rows and fills in
 * the predictions of that fold's test rows. The state serialises. Needs a partitioning splitter.
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param options - cv, method, groups and key.
 * @returns The algorithm, one step per fold.
 * @throws OmaiError with code `value` when the splitter does not partition the samples.
 * @index algorithm Out-of-fold predictions, one fold per step.
 * @example
 * ```ts
 * import { crossValPredictAlgorithm } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { full, item, mean } from 'omai-engine/tensor'
 * const meanModel = defineEstimator(
 *   { name: 'mean', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: (d) => ({ m: item(mean(d.y)) }), methods: (p) => ({ predict: (x) => full([x.shape[0]], p.m) }) },
 *   {},
 * )
 * const alg = crossValPredictAlgorithm(meanModel, { x: [[0], [1], [2], [3]], y: [0, 2, 4, 6] }, { cv: 2 })
 * runAlgorithm(alg, { maxSteps: 5 }).state.predictions // => [5, 5, 1, 1]
 * ```
 */
export function crossValPredictAlgorithm(
  estimator: Estimator,
  data: LearnData,
  options: CrossValPredictOptions = {},
): Algorithm<CvPredictState, CrossValPredictPath> {
  return crossValPredictRun(estimator, data, options).algorithm
}

/**
 * Out-of-fold predictions (sklearn.model_selection.cross_val_predict): every sample predicted by the model fitted
 * without its fold. Needs a partitioning splitter. Probability columns are aligned to all the classes in `y`, a class
 * missing from a training fold getting probability 0. This is {@link crossValPredictAlgorithm} run to the end.
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param options - cv, method, groups, key and tracing.
 * @returns `[n]` or `[n, k]` predictions in the original row order.
 * @throws OmaiError with code `value` when the splitter does not partition the samples.
 * @example
 * ```ts
 * import { crossValPredict } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full, item, mean, toFlat } from 'omai-engine/tensor'
 * const meanModel = defineEstimator(
 *   { name: 'mean', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: (d) => ({ m: item(mean(d.y)) }), methods: (p) => ({ predict: (x) => full([x.shape[0]], p.m) }) },
 *   {},
 * )
 * toFlat(crossValPredict(meanModel, { x: [[0], [1], [2], [3]], y: [0, 2, 4, 6] }, { cv: 2 })) // => [5, 5, 1, 1]
 * ```
 */
export function crossValPredict(estimator: Estimator, data: LearnData, options: CrossValPredictOptions = {}): Tensor {
  const { algorithm, folds, n } = crossValPredictRun(estimator, data, options)
  const { state } = runAlgorithm(algorithm, { ...fitRunOptions(options, 'crossValPredict'), maxSteps: folds.length })
  const out = Float64Array.from(state.predictions)
  return state.width > 0 ? fromStorage(out, [n, state.width], 'float64') : fromStorage(out, [n], 'float64')
}

/** Options of {@link learningCurve}. */
export interface LearningCurveOptions extends CallOptions {
  /** Training sizes: fractions in (0, 1] of the largest training set, or counts (default 0.1 to 1 in 5 steps). */
  readonly trainSizes?: readonly number[]
  readonly cv?: CvOption
  readonly scoring?: Scoring
  readonly groups?: ArrayLike<number>
  /** Shuffle each training fold before taking prefixes (default false). */
  readonly shuffle?: boolean
}

/** Scores by setting and fold. */
export interface CurveResult {
  /** The settings (training sizes or parameter values). */
  readonly values: readonly number[]
  /** trainScores[setting][fold]. */
  readonly trainScores: readonly (readonly number[])[]
  /** testScores[setting][fold]. */
  readonly testScores: readonly (readonly number[])[]
}

/** The paths {@link learningCurveAlgorithm} logs. */
export type LearningCurvePath = 'curve/fold' | 'curve/size' | 'curve/trainScore' | 'curve/testScore'

/** What a stepped learning curve logs, by path. */
export const learningCurveContract: Contract<unknown, LearningCurvePath> = defineContract({
  'curve/fold': scalar({ description: 'the fold of the job just done (from 0)', quantity: 'progress' }),
  'curve/size': scalar({ description: 'the number of training rows of the job just done' }),
  'curve/trainScore': scalar({ description: 'the score on the training rows used', direction: 'higher' }),
  'curve/testScore': scalar({ description: 'the score on the fold’s test rows', direction: 'higher' }),
})

/**
 * The state of {@link learningCurveAlgorithm}: jobs (a fold at a training size, fold-major) done and their scores in
 * job order.
 */
export interface LearningCurveState {
  readonly done: number
  readonly train: readonly number[]
  readonly test: readonly number[]
}

/** What {@link learningCurveAlgorithm} writes. */
export interface LearningCurveChannels {
  readonly train: RealSteps
  readonly test: RealSteps
  readonly size: RealSteps
  readonly 'curve/fold': CountSteps
  readonly 'curve/size': CountSteps
  readonly 'curve/trainScore': RealSteps
  readonly 'curve/testScore': RealSteps
}

/**
 * The channels of {@link learningCurveAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { learningCurveChannels } from 'omai-engine/learn/model-selection'
 * Object.keys(learningCurveChannels).length // => 7
 * ```
 */
export const learningCurveChannels: ChannelTable<LearningCurveChannels> = {
  train: stepChannels.real('the training score'),
  test: stepChannels.real('the test score'),
  size: stepChannels.real('training rows'),
  'curve/fold': stepChannels.integer(learningCurveContract['curve/fold'].description),
  'curve/size': stepChannels.integer(learningCurveContract['curve/size'].description),
  'curve/trainScore': stepChannels.real(learningCurveContract['curve/trainScore'].description, 'higher'),
  'curve/testScore': stepChannels.real(learningCurveContract['curve/testScore'].description, 'higher'),
}

function learningCurveRun(
  estimator: Estimator,
  data: LearnData,
  options: LearningCurveOptions,
): {
  readonly algorithm: Algorithm<LearningCurveState, LearningCurvePath>
  readonly sizes: number[]
  readonly folds: Fold[]
  readonly jobs: number
  readonly scoreName: string
} {
  const splitter = checkCv(options.cv, estimator)
  const key = resolveKey(options, 'learningCurve')
  const folds = splitIndices(splitter, splitInputOf(data, options.groups), foldIn(key, 0))
  const scorer = Object.values(scorersOf(options.scoring))[0] as Scorer
  const nMax = folds[0]?.train.length ?? 0
  const requested = options.trainSizes ?? [0.1, 0.325, 0.55, 0.775, 1]
  const fractions = requested.every((s) => s > 0 && s <= 1)
  const sizes = Array.from(
    new Set(requested.map((s) => Math.min(Math.max(fractions ? Math.trunc(s * nMax) : s, 1), nMax))),
  ).sort((a, b) => a - b)
  if (!fractions && requested.some((s) => !Number.isInteger(s) || s < 1 || s > nMax)) {
    throw new OmaiError('value', `learningCurve: train sizes must be fractions in (0, 1] or counts in [1, ${nMax}]`)
  }
  const jobs = folds.flatMap((fold, f) => sizes.map((size) => ({ fold, f, size })))
  const algorithm: Algorithm<LearningCurveState, LearningCurvePath> = {
    name: 'learning-curve',
    config: { estimator: estimator.name, sizes, folds: folds.length },
    schema: withContract(
      channels({
        metrics: {
          train: { description: learningCurveChannels.train.description },
          test: { description: learningCurveChannels.test.description },
          size: { description: learningCurveChannels.size.description },
        },
      }),
      learningCurveContract,
    ),
    init: () => ({ done: 0, train: [], test: [] }),
    step: (s, ctx) => {
      const { fold, f, size } = jobs[s.done] as (typeof jobs)[number]
      const order =
        options.shuffle === true
          ? toFlat(permutation(ctx.key, fold.train.length)).map((r) => fold.train[r] ?? 0)
          : Array.from(fold.train)
      const train = takeData(data, order.slice(0, size))
      const fitted = estimator.fit(train, innerFitOptions(options, foldIn(ctx.key, 0), ctx.run))
      const trainScore = scorer.score(fitted, train)
      const testScore = scorer.score(fitted, takeData(data, fold.test))
      ctx.log('curve/fold', f)
      ctx.log('curve/size', size)
      ctx.log('curve/trainScore', trainScore)
      ctx.log('curve/testScore', testScore)
      return { done: s.done + 1, train: [...s.train, trainScore], test: [...s.test, testScore] }
    },
    done: (s) => (s.done >= jobs.length ? 'completed' : undefined),
    observe: (s): ObservationOf<LearningCurveChannels> => ({
      metrics:
        s.done === 0
          ? {}
          : { train: s.train[s.done - 1] ?? 0, test: s.test[s.done - 1] ?? 0, size: jobs[s.done - 1]?.size ?? 0 },
    }),
    serialise: (s) => stateToJson({ done: s.done, train: scoresToJson(s.train), test: scoresToJson(s.test) }),
    deserialise: (j) => {
      const o = stateFromJson(j) as { readonly done: number; readonly train: never; readonly test: never }
      return { done: o.done, train: scoresFromJson(o.train), test: scoresFromJson(o.test) }
    },
  }
  return {
    algorithm,
    sizes,
    folds,
    jobs: jobs.length,
    scoreName: Object.keys(scorersOf(options.scoring))[0] ?? 'score',
  }
}

/**
 * A learning curve as a stepped algorithm: each step fits the estimator on the first `size` training rows of one fold
 * (shuffled first when asked) and scores it on those rows and on the fold's test rows. Jobs go fold by fold, the sizes
 * in increasing order within each. The state serialises.
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param options - trainSizes, cv, scoring, groups, shuffle and key.
 * @returns The algorithm, one step per fold and size.
 * @throws OmaiError with code `value` for sizes that are neither fractions in (0, 1] nor counts in range.
 * @index algorithm Learning curve, one training size per step.
 * @example
 * ```ts
 * import { learningCurveAlgorithm } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { full } from 'omai-engine/tensor'
 * const zero = defineEstimator({ name: 'zero', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: (x) => full([x.shape[0]], 0) }) }, {})
 * const data = { x: [[0], [1], [2], [3], [4], [5]], y: [0, 0, 0, 0, 0, 0] }
 * runAlgorithm(learningCurveAlgorithm(zero, data, { cv: 3, trainSizes: [0.5, 1] }), { maxSteps: 10 }).state.done // => 6
 * ```
 */
export function learningCurveAlgorithm(
  estimator: Estimator,
  data: LearnData,
  options: LearningCurveOptions = {},
): Algorithm<LearningCurveState, keyof LearningCurveChannels> {
  return learningCurveRun(estimator, data, options).algorithm
}

/**
 * A learning curve (sklearn.model_selection.learning_curve): for each fold and training size, fit on the first n
 * training rows of the fold (shuffled first when asked) and score on them and on the test rows. This is
 * {@link learningCurveAlgorithm} run to the end.
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param options - trainSizes, cv, scoring, groups, shuffle, key and tracing.
 * @returns The absolute training sizes and the scores.
 * @example
 * ```ts
 * import { learningCurve } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const zero = defineEstimator({ name: 'zero', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: (x) => full([x.shape[0]], 0) }) }, {})
 * const x = [[0], [1], [2], [3], [4], [5]]
 * learningCurve(zero, { x, y: [0, 0, 0, 0, 0, 0] }, { cv: 3, trainSizes: [0.5, 1], scoring: 'neg_mean_squared_error' }).values // => [2, 4]
 * ```
 */
export function learningCurve(
  estimator: Estimator,
  data: LearnData,
  options: LearningCurveOptions = {},
): Explained<CurveResult> {
  const { algorithm, sizes, folds, jobs, scoreName } = learningCurveRun(estimator, data, options)
  const { state } = runAlgorithm(algorithm, { ...fitRunOptions(options, 'learningCurve'), maxSteps: jobs })
  const grid = (pick: readonly number[]): number[][] =>
    sizes.map((_, si) => folds.map((_, f) => pick[f * sizes.length + si] ?? Number.NaN))
  const trainScores = grid(state.train)
  const testScores = grid(state.test)
  const sd = (v: readonly number[]): number => Math.sqrt(varianceOf(v))
  return {
    values: sizes,
    trainScores,
    testScores,
    // The mean score over folds at each size, with the folds' standard deviation as the spread.
    exposition: [
      learningCurveRecord({
        sizes,
        train: trainScores.map((f) => meanOf(f)),
        validation: testScores.map((f) => meanOf(f)),
        trainSpread: trainScores.map(sd),
        validationSpread: testScores.map(sd),
        resource: 'training rows',
        scoreName,
      }),
    ],
  }
}

/** Options of {@link validationCurve}. */
export interface ValidationCurveOptions extends CallOptions {
  readonly cv?: CvOption
  readonly scoring?: Scoring
  readonly groups?: ArrayLike<number>
}

/**
 * A validation curve (sklearn.model_selection.validation_curve): cross-validated training and test scores as one
 * hyperparameter varies.
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param param - The hyperparameter (`step.param` for composites). A value with knobs of its own, such as a solver, is
 *   one hyperparameter: name it (`solver`, not `solver.kind`) and give whole values in `range`.
 * @param range - Its values.
 * @param options - cv, scoring, groups, key and tracing.
 * @returns The values and the scores by value and fold.
 * @throws OmaiError with code `value` for a dotted name that no step of a composite takes.
 * @example
 * ```ts
 * import { validationCurve } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator({ name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: (_, h) => ({ predict: (x) => full([x.shape[0]], h.c) }) }, { c: 0 })
 * validationCurve(constant, { x: [[0], [1]], y: [1, 1] }, 'c', [0, 1], { cv: 2, scoring: 'neg_mean_absolute_error' }).testScores // => [[-1, -1], [-0, -0]]
 * ```
 */
export function validationCurve(
  estimator: Estimator,
  data: LearnData,
  param: string,
  range: readonly unknown[],
  options: ValidationCurveOptions = {},
): CurveResult & { readonly params: readonly unknown[] } {
  const results = range.map((v) =>
    crossValidate(withCandidate(estimator, { [param]: v }), data, {
      ...options,
      key: foldIn(resolveKey(options, 'validationCurve'), 0),
      returnTrainScore: true,
    }),
  )
  const first = (r: CrossValidateResult, which: 'test' | 'train'): readonly number[] =>
    Object.values((which === 'test' ? r.testScores : r.trainScores) ?? {})[0] ?? []
  return {
    params: range,
    values: range.map((v) => (typeof v === 'number' ? v : Number.NaN)),
    trainScores: results.map((r) => first(r, 'train')),
    testScores: results.map((r) => first(r, 'test')),
  }
}

/** Options of {@link permutationTestScore}. */
export interface PermutationTestOptions extends CallOptions {
  readonly cv?: CvOption
  readonly scoring?: Scoring
  /** Permutations of the targets (default 100). */
  readonly nPermutations?: number
  /** Permute only within groups (also used by group splitters). */
  readonly groups?: ArrayLike<number>
}

/** The result of {@link permutationTestScore}. */
export interface PermutationTestResult {
  /** The mean cross-validated score on the real targets. */
  readonly score: number
  /** The mean scores on permuted targets. */
  readonly permutationScores: readonly number[]
  /** (count(permuted >= score) + 1) / (nPermutations + 1). */
  readonly pValue: number
}

/** The paths {@link permutationTestAlgorithm} logs. */
export type PermutationTestPath = 'perm/index' | 'perm/score' | 'perm/realScore' | 'perm/pValue'

/** What a stepped permutation test logs, by path. */
export const permutationTestContract: Contract<unknown, PermutationTestPath> = defineContract({
  'perm/index': scalar({ description: 'the permutation just scored (from 0; -1 for the real targets)' }),
  'perm/score': scalar({ description: 'the mean cross-validated score on the permuted targets' }),
  'perm/realScore': scalar({ description: 'the mean cross-validated score on the real targets', direction: 'higher' }),
  'perm/pValue': scalar({
    description: '(count(permuted >= real) + 1) / (permutations so far + 1)',
    direction: 'lower',
  }),
})

/**
 * The state of {@link permutationTestAlgorithm}: the score on the real targets (`null` before the first step) and the
 * scores on the permutations so far.
 */
export interface PermutationTestState {
  readonly real: number | null
  readonly scores: readonly number[]
}

/** What {@link permutationTestAlgorithm} writes. */
export interface PermutationTestChannels {
  readonly score: RealSteps
  readonly 'perm/index': RealSteps
  readonly 'perm/score': RealSteps
  readonly 'perm/realScore': RealSteps
  readonly 'perm/pValue': RealSteps
}

/**
 * The channels of {@link permutationTestAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { permutationTestChannels } from 'omai-engine/learn/model-selection'
 * Object.keys(permutationTestChannels).length // => 5
 * ```
 */
export const permutationTestChannels: ChannelTable<PermutationTestChannels> = {
  score: stepChannels.real('the mean CV score on permuted targets'),
  'perm/index': stepChannels.real(permutationTestContract['perm/index'].description),
  'perm/score': stepChannels.real(permutationTestContract['perm/score'].description),
  'perm/realScore': stepChannels.real(permutationTestContract['perm/realScore'].description, 'higher'),
  'perm/pValue': stepChannels.real(permutationTestContract['perm/pValue'].description, 'lower'),
}

function permutationTestRun(
  estimator: Estimator,
  data: LearnData,
  options: PermutationTestOptions,
): { readonly algorithm: Algorithm<PermutationTestState, PermutationTestPath>; readonly nPerm: number } {
  const nPerm = options.nPermutations ?? 100
  if (!(Number.isInteger(nPerm) && nPerm >= 1))
    throw new OmaiError('value', 'permutationTestScore: nPermutations must be >= 1')
  const key = resolveKey(options, 'permutationTestScore')
  const n = rowsOf(data.x)
  const y = targetVector(data.y ?? [], 'permutationTestScore', n)
  const cvOptions = {
    ...options,
    key: foldIn(key, 0),
    ...(options.groups === undefined ? {} : { groups: options.groups }),
  }
  const meanScore = (d: LearnData, parent?: RunHandle): number =>
    meanOf(crossValScore(estimator, d, { ...cvOptions, ...(parent === undefined ? {} : { parent }) }))
  const permuteWithinGroups = (k: Key): Float64Array => {
    const out = Float64Array.from(y)
    const groups = options.groups
    const blocks =
      groups === undefined
        ? [Array.from({ length: n }, (_, i) => i)]
        : Array.from(new Set(Array.from(groups))).map((g) =>
            Array.from({ length: n }, (_, i) => i).filter((i) => groups[i] === g),
          )
    for (const [b, rows] of blocks.entries()) {
      const perm = toFlat(permutation(foldIn(k, b), rows.length))
      for (const [r, i] of rows.entries()) out[i] = y[rows[perm[r] ?? 0] ?? 0] ?? 0
    }
    return out
  }
  const algorithm: Algorithm<PermutationTestState, PermutationTestPath> = {
    name: 'permutation-test-score',
    config: { estimator: estimator.name, nPermutations: nPerm },
    schema: withContract(
      channels({ metrics: { score: { description: permutationTestChannels.score.description } } }),
      permutationTestContract,
    ),
    init: () => ({ real: null, scores: [] }),
    step: (s, ctx) => {
      if (s.real === null) {
        const real = meanScore(data, ctx.run)
        ctx.log('perm/index', -1)
        ctx.log('perm/realScore', real)
        return { real, scores: [] }
      }
      const score = meanScore({ ...data, y: permuteWithinGroups(ctx.key) }, ctx.run)
      const scores = [...s.scores, score]
      ctx.log('perm/index', s.scores.length)
      ctx.log('perm/score', score)
      ctx.log('perm/realScore', s.real)
      ctx.log('perm/pValue', (scores.filter((v) => v >= (s.real ?? 0)).length + 1) / (scores.length + 1))
      return { real: s.real, scores }
    },
    done: (s) => (s.real !== null && s.scores.length >= nPerm ? 'completed' : undefined),
    observe: (s): ObservationOf<PermutationTestChannels> => ({
      metrics: s.scores.length === 0 ? {} : { score: s.scores[s.scores.length - 1] ?? 0 },
    }),
    serialise: (s) =>
      stateToJson({ real: s.real === null ? null : scoresToJson([s.real]), scores: scoresToJson(s.scores) }),
    deserialise: (j) => {
      const o = stateFromJson(j) as { readonly real: never | null; readonly scores: never }
      return {
        real: o.real === null ? null : (scoresFromJson(o.real)[0] ?? Number.NaN),
        scores: scoresFromJson(o.scores),
      }
    },
  }
  return { algorithm, nPerm }
}

/**
 * A permutation test of a cross-validated score as a stepped algorithm: the first step scores the real targets, and
 * each later step scores one random permutation of the targets (within groups when given), logging the running
 * p-value. The state serialises.
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param options - cv, scoring, nPermutations, groups and key.
 * @returns The algorithm, one step for the real score and one per permutation.
 * @throws OmaiError with code `value` for fewer than one permutation.
 * @example
 * ```ts
 * import { permutationTestAlgorithm } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { full } from 'omai-engine/tensor'
 * const zero = defineEstimator({ name: 'zero', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: (x) => full([x.shape[0]], 0) }) }, {})
 * const alg = permutationTestAlgorithm(zero, { x: [[0], [1], [2], [3]], y: [1, 2, 3, 4] }, { cv: 2, nPermutations: 5 })
 * runAlgorithm(alg, { maxSteps: 10 }).state.scores.length // => 5
 * ```
 */
export function permutationTestAlgorithm(
  estimator: Estimator,
  data: LearnData,
  options: PermutationTestOptions = {},
): Algorithm<PermutationTestState, keyof PermutationTestChannels> {
  return permutationTestRun(estimator, data, options).algorithm
}

/**
 * A permutation test of a cross-validated score (sklearn.model_selection.permutation_test_score; Ojala and Garriga
 * 2010): how often a model on randomly permuted targets (within groups) scores at least as well. This is
 * {@link permutationTestAlgorithm} run to the end, a traced algorithm with one step per permutation.
 *
 * @param estimator - The estimator.
 * @param data - The data.
 * @param options - cv, scoring, nPermutations, groups, key and tracing.
 * @returns The score, the permutation scores and the p-value.
 * @example
 * ```ts
 * import { permutationTestScore } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const zero = defineEstimator({ name: 'zero', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: (x) => full([x.shape[0]], 0) }) }, {})
 * const r = permutationTestScore(zero, { x: [[0], [1], [2], [3]], y: [1, 2, 3, 4] }, { cv: 2, nPermutations: 9, scoring: 'neg_mean_absolute_error' })
 * r.pValue // => 1
 * ```
 */
export function permutationTestScore(
  estimator: Estimator,
  data: LearnData,
  options: PermutationTestOptions = {},
): PermutationTestResult {
  const { algorithm, nPerm } = permutationTestRun(estimator, data, options)
  const { state } = runAlgorithm(algorithm, { ...fitRunOptions(options, 'permutationTestScore'), maxSteps: nPerm + 1 })
  const score = state.real ?? Number.NaN
  return {
    score,
    permutationScores: [...state.scores],
    pValue: (state.scores.filter((s) => s >= score).length + 1) / (nPerm + 1),
  }
}
