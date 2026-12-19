/**
 * Hyperparameter search with cross-validation, scikit-learn style: grids and random candidates (`parameterGrid`,
 * `parameterSampler`), `gridSearchCV` and `randomizedSearchCV`, which cross-validate every candidate, rank them and
 * refit the best, and nested cross-validation for an unbiased estimate of the tuned model's performance.
 */

import { type Json, meanOf, OmaiError, varianceOf } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { candidateOf, withCandidate } from '../../estimator/candidate.ts'
import type { CallOptions, Estimator, Fitted, Hyper, LearnData } from '../../estimator/estimator.ts'
import { fitRunOptions } from '../../estimator/explained.ts'
import { innerFitOptions } from '../../estimator/members.ts'
import { rowsOf, takeData } from '../../estimator/validation.ts'
import { crossValidationCurve, type Explained, type Exposition, searchTrials } from '../../exposition/index.ts'
import { foldIn, permutation } from '../../random/index.ts'
import { type Space, sample } from '../../space/index.ts'
import { arange, type Tensor, toFlat } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channelSchema,
  defineContract,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  valueTypes,
  withContract,
} from '../../trace/index.ts'
import { type Scoring, scorersOf } from '../scoring.ts'
import { scoreRecordFromJson, scoreRecordToJson, scoresFromJson, scoresToJson } from './_state.ts'
import { type CrossValidateResult, type CvOption, checkCv, crossValidate, splitInputOf } from './cross-validation.ts'
import { foldMasks, type MemberSeries, memberSeries, runOfFitted } from './member-runs.ts'
import { type Fold, type Splitter, splitIndices } from './splitters.ts'

/** Hyperparameter settings: each a record of values by name (`step.param` for composites). */
export type Candidate = Readonly<Record<string, unknown>>

/** A grid: each name with the values to try (or several grids, searched one after another). */
export type ParamGrid =
  | Readonly<Record<string, readonly unknown[]>>
  | readonly Readonly<Record<string, readonly unknown[]>>[]

/** The most candidates a grid may expand to. */
export const MAX_CANDIDATES = 100000

/**
 * Every combination of a grid, in sklearn's order (ParameterGrid): names sorted, the last name varying fastest; with
 * several grids, one after another.
 *
 * @param grid - A grid or a list of grids.
 * @returns The candidates.
 * @throws OmaiError with code `value` beyond {@link MAX_CANDIDATES} candidates.
 * @example
 * ```ts
 * import { parameterGrid } from 'omai-engine/learn/model-selection'
 * parameterGrid({ b: [1, 2], a: ['x', 'y'] }) // => [{ a: 'x', b: 1 }, { a: 'x', b: 2 }, { a: 'y', b: 1 }, { a: 'y', b: 2 }]
 * ```
 */
export function parameterGrid(grid: ParamGrid): Candidate[] {
  const grids = Array.isArray(grid) ? grid : [grid as Readonly<Record<string, readonly unknown[]>>]
  const out: Candidate[] = []
  for (const g of grids) {
    const keys = Object.keys(g).sort()
    const total = keys.reduce((p, k) => p * (g[k]?.length ?? 0), 1)
    if (out.length + total > MAX_CANDIDATES)
      throw new OmaiError('value', `parameterGrid: more than ${MAX_CANDIDATES} candidates`)
    for (let i = 0; i < total; i++) {
      let r = i
      const c: Record<string, unknown> = {}
      for (let k = keys.length - 1; k >= 0; k--) {
        const name = keys[k] as string
        const values = g[name] ?? []
        c[name] = values[r % values.length]
        r = Math.floor(r / values.length)
      }
      out.push(Object.fromEntries(keys.map((k) => [k, c[k]])))
    }
  }
  return out
}

/**
 * Random candidates (sklearn's ParameterSampler): draws from a `Space` (such as an estimator's `hyperSpace`), or, from
 * lists of values, distinct grid points without replacement (with replacement once the grid is exhausted is never
 * needed: at most the grid's size is returned).
 *
 * @param distributions - A space, or lists of values by name.
 * @param nIter - The number of candidates.
 * @param key - The key.
 * @returns The candidates: the values inside a composite's dicts named `step.param`, a value with knobs (a union) whole.
 * @example
 * ```ts
 * import { parameterSampler } from 'omai-engine/learn/model-selection'
 * import { key } from 'omai-engine/random'
 * parameterSampler({ a: [1, 2, 3] }, 5, key(0)).length // => 3
 * ```
 */
export function parameterSampler(
  distributions: Space | Readonly<Record<string, readonly unknown[]>>,
  nIter: number,
  key: Parameters<typeof sample>[1],
): Candidate[] {
  if (!(Number.isInteger(nIter) && nIter >= 1)) throw new OmaiError('value', 'parameterSampler: nIter must be >= 1')
  if (typeof (distributions as Space).kind === 'string') {
    const space = distributions as Space
    return Array.from({ length: nIter }, (_, i) => candidateOf(space, sample(space, foldIn(key, i))))
  }
  const grid = parameterGrid(distributions as Readonly<Record<string, readonly unknown[]>>)
  const perm = toFlat(permutation(key, grid.length))
  return perm.slice(0, Math.min(nIter, grid.length)).map((p) => grid[p] as Candidate)
}

/** Options of the searches. */
export interface SearchOptions extends CallOptions {
  readonly cv?: CvOption
  /** One or several scorers (default the estimator's `score`). */
  readonly scoring?: Scoring
  /** Refit the best candidate on all the data (default true); with several scorers, the scorer to rank by. */
  readonly refit?: boolean | string
  readonly returnTrainScore?: boolean
  readonly groups?: ArrayLike<number>
  readonly errorScore?: number | 'raise'
  /**
   * Give each fold's held-out rows to every candidate as validation rows to watch, never to train on, as
   * `crossValidate`'s option of the same name (default false): for watching only, refused with a model that would act
   * on them or that watches none.
   */
  readonly validateOnHeldOut?: boolean
}

/** The results of a search (sklearn's `cv_results_` and best attributes). */
export interface SearchResult<F extends Fitted = Fitted> {
  readonly params: readonly Candidate[]
  /** Per scorer: the mean, standard deviation and rank (1 is best, ties share the smallest rank) over candidates. */
  readonly meanTestScore: Readonly<Record<string, readonly number[]>>
  readonly stdTestScore: Readonly<Record<string, readonly number[]>>
  readonly rankTestScore: Readonly<Record<string, readonly number[]>>
  /** splitTestScores[scorer][candidate][fold]. */
  readonly splitTestScores: Readonly<Record<string, readonly (readonly number[])[]>>
  readonly meanTrainScore?: Readonly<Record<string, readonly number[]>>
  readonly bestIndex: number
  readonly bestParams: Candidate
  readonly bestScore: number
  /** The best candidate refitted on all the data (when `refit`). */
  readonly bestEstimator?: F
  readonly folds: readonly Fold[]
  /** Which rows each fold trained on, `[fold, row]` (int32): 1 a training row, 0 held out, -1 not used by the fold. */
  readonly masks: Tensor
  /**
   * The model a candidate fitted on a fold, with its run and, for a model given `withObservables`, what it recorded.
   *
   * @throws OmaiError with code `value` for an index out of range or a fit that failed (`errorScore`).
   */
  readonly fit: (candidate: number, fold: number) => F
  /**
   * The member fit picked by its hyperparameters and its fold: `{ learningRate: 0.01, fold: 3 }`. The values given must
   * match exactly one candidate (compared as JSON, so `[8]` matches `[8]`).
   *
   * @throws OmaiError with code `value` without a fold, or when no candidate or several match.
   */
  readonly select: (where: Candidate & { readonly fold: number }) => F
  /**
   * One recorded metric of every member fit, padded with NaN to the longest, with each member's length. The axes are
   * `['candidate', 'fold', 'step']`; for a single grid of `gridSearchCV`, the grid's names in their sorted order
   * then `['fold', 'step']`, with each name's values in `coords`.
   *
   * @throws OmaiError with code `value` when no member recorded the path.
   */
  readonly series: (path: string) => MemberSeries
}

/** How a search's candidates lie on axes: one `candidate` axis, or the names of a single grid. */
interface Layout {
  readonly axes: readonly string[]
  readonly sizes: readonly number[]
  readonly coords: Readonly<Record<string, readonly unknown[]>>
}

function rankMin(values: readonly number[]): number[] {
  // scipy.stats.rankdata(-values, method='min'); NaN scores rank last.
  return values.map((v) => (Number.isNaN(v) ? values.length : 1 + values.filter((u) => u > v).length))
}

/** The paths {@link evaluateCandidatesAlgorithm} logs. */
export type SearchPath = 'search/candidate' | 'search/score' | 'search/best' | 'search/bestIndex'

/** What a stepped search logs, by path: the candidate evaluated, its mean score, and the best so far. */
export const searchContract: Contract<unknown, SearchPath> = defineContract({
  'search/candidate': scalar({ description: 'the index of the candidate just cross-validated' }),
  'search/score': scalar({
    description: 'its mean test score under the scorer the search ranks by',
    direction: 'higher',
  }),
  'search/best': scalar({ description: 'the best mean test score so far', direction: 'higher' }),
  'search/bestIndex': scalar({ description: 'the index of the best candidate so far' }),
})

/** One evaluated candidate: its scores per scorer and fold (training scores when asked). */
export interface CandidateScores {
  readonly test: Readonly<Record<string, readonly number[]>>
  readonly train?: Readonly<Record<string, readonly number[]>>
}

/** The state of {@link evaluateCandidatesAlgorithm}: the candidates evaluated so far, in order. It serialises. */
export interface SearchState {
  readonly rows: readonly CandidateScores[]
}

/** One record of the `candidate` channel. */
export type EvaluatedCandidate = { readonly index: number }

/** What {@link evaluateCandidatesAlgorithm} writes. */
export interface EvaluateCandidatesChannels {
  readonly mean: RealSteps
  readonly best: RealSteps
  readonly 'search/candidate': CountSteps
  readonly 'search/score': RealSteps
  readonly 'search/best': RealSteps
  readonly 'search/bestIndex': RealSteps
  readonly candidate: Stepped<readonly EvaluatedCandidate[]>
}

/**
 * The channels of {@link evaluateCandidatesAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { evaluateCandidatesChannels } from 'omai-engine/learn/model-selection'
 * Object.keys(evaluateCandidatesChannels).length // => 7
 * ```
 */
export const evaluateCandidatesChannels: ChannelTable<EvaluateCandidatesChannels> = {
  mean: stepChannels.real('the mean test score of the candidate', 'higher'),
  best: stepChannels.real('the best mean so far', 'higher'),
  'search/candidate': stepChannels.integer(searchContract['search/candidate'].description),
  'search/score': stepChannels.real(searchContract['search/score'].description, 'higher'),
  'search/best': stepChannels.real(searchContract['search/best'].description, 'higher'),
  'search/bestIndex': stepChannels.real(searchContract['search/bestIndex'].description),
  candidate: stepChannel('a candidate was evaluated', valueTypes.record({ index: valueTypes.integer('number') })),
}

function evaluateRun(
  estimator: Estimator,
  candidates: readonly Candidate[],
  data: LearnData,
  options: SearchOptions,
): {
  readonly algorithm: Algorithm<SearchState, SearchPath>
  readonly folds: Fold[]
  readonly scorerNames: string[]
  readonly refitBy: string
  readonly key: ReturnType<typeof resolveKey>
  /** The cross-validation of each candidate so far, with its member fits. */
  readonly results: CrossValidateResult[]
} {
  if (candidates.length === 0) throw new OmaiError('value', 'search: no candidates')
  const key = resolveKey(options, 'search')
  const splitter = checkCv(options.cv, estimator)
  const folds = splitIndices(splitter, splitInputOf(data, options.groups), foldIn(key, 0))
  // Every candidate sees the same folds.
  const cv: Splitter = {
    name: splitter.name,
    randomised: false,
    partition: splitter.partition,
    nSplits: () => folds.length,
    split: () => folds,
  }
  const scorerNames = Object.keys(scorersOf(options.scoring))
  const refitBy = typeof options.refit === 'string' ? options.refit : scorerNames[0]
  if (refitBy === undefined || !scorerNames.includes(refitBy))
    throw new OmaiError('value', `search: refit by unknown scorer ${String(refitBy)}`)
  const results: CrossValidateResult[] = []
  const algorithm: Algorithm<SearchState, SearchPath> = {
    name: 'search',
    config: { estimator: estimator.name, candidates: candidates.length, folds: folds.length },
    schema: withContract(channelSchema(evaluateCandidatesChannels), searchContract),
    init: () => ({ rows: [] }),
    step: (s, ctx) => {
      const index = s.rows.length
      const c = candidates[index] as Candidate
      const r = crossValidate(withCandidate(estimator, c), data, {
        ...innerFitOptions(options, foldIn(ctx.key, 0), ctx.run),
        cv,
        ...(options.scoring === undefined ? {} : { scoring: options.scoring }),
        ...(options.returnTrainScore === true ? { returnTrainScore: true } : {}),
        ...(options.errorScore === undefined ? {} : { errorScore: options.errorScore }),
        ...(options.validateOnHeldOut === true ? { validateOnHeldOut: true } : {}),
      })
      results.push(r)
      const rows = [...s.rows, { test: r.testScores, ...(r.trainScores === undefined ? {} : { train: r.trainScores }) }]
      const means = rows.map((row) => meanOf(row.test[refitBy] ?? []))
      const best = means.reduce((a, b) => (b > a || Number.isNaN(a) ? b : a))
      ctx.log('search/candidate', index)
      ctx.log('search/score', means[index] ?? Number.NaN)
      ctx.log('search/best', best)
      ctx.log('search/bestIndex', means.indexOf(best))
      return { rows }
    },
    done: (s) => (s.rows.length >= candidates.length ? 'completed' : undefined),
    observe: (s): ObservationOf<EvaluateCandidatesChannels> => {
      const means = s.rows.map((r) => meanOf(r.test[refitBy] ?? []))
      return {
        metrics:
          s.rows.length === 0
            ? {}
            : { mean: means[means.length - 1] ?? 0, best: means.reduce((a, b) => Math.max(a, b)) },
        messages: s.rows.length === 0 ? [] : [{ kind: 'candidate', payload: { index: s.rows.length - 1 } }],
      }
    },
    serialise: (s) =>
      stateToJson({
        rows: s.rows.map((r) => ({
          test: scoreRecordToJson(r.test),
          ...(r.train === undefined ? {} : { train: scoreRecordToJson(r.train) }),
        })),
      }),
    deserialise: (j) => {
      const o = stateFromJson(j) as {
        readonly rows: readonly { readonly test: never; readonly train?: never }[]
      }
      return {
        rows: o.rows.map((r) => ({
          test: scoreRecordFromJson(r.test),
          ...(r.train === undefined ? {} : { train: scoreRecordFromJson(r.train) }),
        })),
      }
    },
  }
  return { algorithm, folds, scorerNames, refitBy, key, results }
}

/**
 * The evaluation of a list of candidates as a stepped algorithm: each step cross-validates one candidate on folds
 * shared by all of them, the candidate's cross-validation a child run, and logs its mean score and the best so far.
 * The state (the scores of the candidates so far) serialises.
 *
 * @param estimator - The estimator.
 * @param candidates - Hyperparameter settings (see {@link parameterGrid}, {@link parameterSampler}, `searchDesigns`).
 * @param data - The data.
 * @param options - cv, scoring, refit (which scorer ranks), returnTrainScore, groups, errorScore and key.
 * @returns The algorithm, one step per candidate.
 * @throws OmaiError with code `value` for no candidates or a refit by an unknown scorer.
 * @concept hyperparameter-search
 * @index algorithm Evaluate candidate configurations one by one.
 * @example
 * ```ts
 * import { evaluateCandidatesAlgorithm } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator({ name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: (_, h) => ({ predict: (x) => full([x.shape[0]], h.c) }) }, { c: 0 })
 * const alg = evaluateCandidatesAlgorithm(constant, [{ c: 0 }, { c: 2 }], { x: [[0], [1]], y: [2, 2] }, { cv: 2, scoring: 'neg_mean_absolute_error' })
 * runAlgorithm(alg, { maxSteps: 5 }).state.rows.length // => 2
 * ```
 */
export function evaluateCandidatesAlgorithm(
  estimator: Estimator,
  candidates: readonly Candidate[],
  data: LearnData,
  options: SearchOptions = {},
): Algorithm<SearchState, keyof EvaluateCandidatesChannels> {
  return evaluateRun(estimator, candidates, data, options).algorithm
}

/**
 * Cross-validate a list of candidates (the engine of the searches): one step per candidate, each candidate's cross-
 * validation a child run; all candidates use the same folds. This is {@link evaluateCandidatesAlgorithm} run to the
 * end, then ranked and refitted.
 *
 * @param estimator - The estimator.
 * @param candidates - Hyperparameter settings.
 * @param data - The data.
 * @param options - cv, scoring, refit, returnTrainScore, groups, errorScore, key and tracing.
 * @returns The results.
 * @example
 * ```ts
 * import { evaluateCandidates } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator({ name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: (_, h) => ({ predict: (x) => full([x.shape[0]], h.c) }) }, { c: 0 })
 * const r = evaluateCandidates(constant, [{ c: 0 }, { c: 2 }], { x: [[0], [1]], y: [2, 2] }, { cv: 2, scoring: 'neg_mean_absolute_error' })
 * r.bestParams // => { c: 2 }
 * ```
 */
export function evaluateCandidates<F extends Fitted = Fitted>(
  estimator: Estimator<Hyper, F>,
  candidates: readonly Candidate[],
  data: LearnData,
  options: SearchOptions = {},
): SearchResult<F> {
  return evaluate(estimator, candidates, data, options, {
    axes: ['candidate'],
    sizes: [candidates.length],
    coords: { candidate: candidates },
  })
}

// The same as JSON, for matching a hyperparameter's value given to `select` (`[8]` against `[8]`).
const sameValue = (a: unknown, b: unknown): boolean => a === b || JSON.stringify(a) === JSON.stringify(b)

function evaluate<F extends Fitted>(
  estimator: Estimator<Hyper, F>,
  candidates: readonly Candidate[],
  data: LearnData,
  options: SearchOptions,
  layout: Layout,
): SearchResult<F> {
  const { algorithm, folds, scorerNames, refitBy, key, results } = evaluateRun(estimator, candidates, data, options)
  const { state: end } = runAlgorithm(algorithm, { ...fitRunOptions(options, 'search'), maxSteps: candidates.length })
  const state = end.rows
  const by = (
    pick: (r: CandidateScores) => Readonly<Record<string, readonly number[]>> | undefined,
    f: (xs: readonly number[]) => number,
  ) => Object.fromEntries(scorerNames.map((n) => [n, state.map((r) => f(pick(r)?.[n] ?? []))]))
  const meanTestScore = by((r) => r.test, meanOf)
  const stdTestScore = by(
    (r) => r.test,
    (xs) => Math.sqrt(varianceOf(xs, 0)),
  )
  const rankTestScore = Object.fromEntries(scorerNames.map((n) => [n, rankMin(meanTestScore[n] ?? [])]))
  const ranks = rankTestScore[refitBy] ?? []
  const bestIndex = ranks.indexOf(ranks.reduce((a, b) => Math.min(a, b)))
  const bestParams = candidates[bestIndex] as Candidate
  const refit = options.refit !== false
  const fit = (candidate: number, fold: number): F => {
    const r = results[candidate]
    if (r === undefined)
      throw new OmaiError('value', `search: no candidate ${candidate} (there are ${candidates.length})`)
    return r.fit(fold) as F
  }
  return {
    params: candidates,
    meanTestScore,
    stdTestScore,
    rankTestScore,
    splitTestScores: Object.fromEntries(scorerNames.map((n) => [n, state.map((r) => r.test[n] ?? [])])),
    ...(options.returnTrainScore === true ? { meanTrainScore: by((r) => r.train, meanOf) } : {}),
    bestIndex,
    bestParams,
    bestScore: meanTestScore[refitBy]?.[bestIndex] ?? Number.NaN,
    ...(refit
      ? {
          bestEstimator: withCandidate(estimator, bestParams).fit(
            data,
            innerFitOptions(options, foldIn(key, 1), options.parent, true),
          ),
        }
      : {}),
    folds,
    masks: foldMasks(folds, rowsOf(data.x)),
    fit,
    select: (where) => {
      const { fold, ...given } = where
      if (typeof fold !== 'number') throw new OmaiError('value', 'search.select: say which fold, as { ..., fold: 0 }')
      const matching = candidates.flatMap((c, i) =>
        Object.entries(given).every(([name, v]) => name in c && sameValue(c[name], v)) ? [i] : [],
      )
      if (matching.length !== 1)
        throw new OmaiError(
          'value',
          matching.length === 0
            ? `search.select: no candidate has ${JSON.stringify(given)}`
            : `search.select: ${matching.length} candidates have ${JSON.stringify(given)}; give the other ` +
                `hyperparameters too (${JSON.stringify(matching.map((i) => candidates[i]))})`,
        )
      return fit(matching[0] as number, fold)
    },
    series: (path) =>
      memberSeries(
        results.flatMap((r) => folds.map((_, f) => runOfFitted(memberOf(r, f)))),
        path,
        [...layout.axes, 'fold'],
        [...layout.sizes, folds.length],
        { ...layout.coords, fold: toFlat(arange(folds.length)) },
      ),
  }
}

/** A fold's fit of a candidate's cross-validation, or undefined when it failed. */
function memberOf<F extends Fitted>(r: CrossValidateResult<F>, fold: number): F | undefined {
  try {
    return r.fit(fold)
  } catch {
    return undefined
  }
}

/**
 * Exhaustive search over a grid with cross-validation (sklearn.model_selection.GridSearchCV): every candidate of
 * {@link parameterGrid}, ranked by mean test score, the best refitted on all the data.
 *
 * @param estimator - The estimator.
 * @param grid - The grid (names may address pipeline steps as `step.param`).
 * @param data - The data.
 * @param options - cv, scoring, refit, returnTrainScore, groups, errorScore, key and tracing.
 * @returns The search results.
 * @concept hyperparameter-search
 * @example
 * ```ts
 * import { gridSearchCV } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator({ name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: (_, h) => ({ predict: (x) => full([x.shape[0]], h.c) }) }, { c: 0 })
 * const r = gridSearchCV(constant, { c: [0, 1, 2, 3] }, { x: [[0], [1], [2]], y: [1, 1, 1] }, { cv: 3, scoring: 'neg_mean_squared_error' })
 * r.rankTestScore.neg_mean_squared_error // => [2, 1, 2, 4]
 * ```
 */
export function gridSearchCV<F extends Fitted = Fitted>(
  estimator: Estimator<Hyper, F>,
  grid: ParamGrid,
  data: LearnData,
  options: SearchOptions = {},
): Explained<SearchResult<F>> {
  const candidates = parameterGrid(grid)
  const result = evaluate(estimator, candidates, data, options, gridLayout(grid, candidates))
  return { ...result, exposition: searchExposition(result, 'grid') }
}

// A single grid lies on one axis per name, in parameterGrid's order (names sorted, the last varying fastest); several
// grids, one after another, on a single candidate axis.
function gridLayout(grid: ParamGrid, candidates: readonly Candidate[]): Layout {
  if (Array.isArray(grid)) return { axes: ['candidate'], sizes: [candidates.length], coords: { candidate: candidates } }
  const single = grid as Readonly<Record<string, readonly unknown[]>>
  const names = Object.keys(single).sort()
  return {
    axes: names,
    sizes: names.map((n) => single[n]?.length ?? 0),
    coords: Object.fromEntries(names.map((n) => [n, single[n] ?? []])),
  }
}

/** A candidate's value as columns of a table: one with knobs has a column for each (`solver.kind`). */
function columns(v: unknown, name: string): [string, unknown][] {
  const plainData =
    typeof v === 'object' && v !== null && !Array.isArray(v) && Object.values(v).every((x) => typeof x !== 'function')
  if (!plainData) return [[name, v]]
  return Object.entries(v as object).flatMap(([k, x]) => columns(x, `${name}.${k}`))
}

/**
 * The exposition of a search: every candidate as a trial (its mean score and per-fold scores, under the first
 * scorer), and, when one numeric parameter varies, the score against it with standard errors.
 */
function searchExposition(result: SearchResult, method: string): Exposition[] {
  const scorer = Object.keys(result.meanTestScore)[0] ?? 'score'
  const means = result.meanTestScore[scorer] ?? []
  const folds = result.splitTestScores[scorer] ?? []
  const rows: Record<string, unknown>[] = result.params.map((p) =>
    Object.fromEntries(Object.entries(p).flatMap(([name, v]) => columns(v, name))),
  )
  const names = [...new Set(rows.flatMap((p) => Object.keys(p)))]
  const plain = (v: unknown): Json =>
    typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean' || v === null ? v : String(v)
  const out: Exposition[] = [
    searchTrials({
      method,
      parameters: names,
      trials: rows.map((p, i) => ({
        params: Object.fromEntries(Object.entries(p).map(([k, v]) => [k, plain(v)])),
        value: means[i] ?? Number.NaN,
        intermediate: [...(folds[i] ?? [])],
        state: Number.isFinite(means[i] ?? Number.NaN) ? ('complete' as const) : ('failed' as const),
      })),
      higherIsBetter: true,
      best: result.bestIndex,
      scoreName: scorer,
    }),
  ]
  // One varying numeric parameter: the classic validation curve, in the parameter's order.
  const varying = names.filter((n) => new Set(rows.map((p) => p[n])).size > 1)
  const only = varying[0]
  if (varying.length === 1 && only !== undefined && rows.every((p) => typeof p[only] === 'number')) {
    const order = rows.map((_, i) => i).sort((a, b) => (rows[a]?.[only] as number) - (rows[b]?.[only] as number))
    const se = (f: readonly number[]): number => (f.length < 2 ? 0 : Math.sqrt(varianceOf(f, 1) / f.length))
    out.push(
      crossValidationCurve({
        parameter: only,
        values: order.map((i) => rows[i]?.[only] as number),
        meanScores: order.map((i) => means[i] ?? Number.NaN),
        standardErrors: order.map((i) => se(folds[i] ?? [])),
        foldScores: order.map((i) => [...(folds[i] ?? [])]),
        higherIsBetter: true,
        best: rows[result.bestIndex]?.[only] as number,
        scoreName: scorer,
      }),
    )
  }
  return out
}

/**
 * Random search with cross-validation (sklearn.model_selection.RandomizedSearchCV): `nIter` candidates from
 * {@link parameterSampler} (a space such as `estimator.hyperSpace`, or lists of values), evaluated like the grid
 * search.
 *
 * @param estimator - The estimator.
 * @param distributions - A space or lists of values (default the estimator's `hyperSpace`).
 * @param data - The data.
 * @param options - nIter (default 10) and the search options.
 * @returns The search results.
 * @example
 * ```ts
 * import { randomizedSearchCV } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator({ name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: (_, h) => ({ predict: (x) => full([x.shape[0]], h.c) }) }, { c: 0 })
 * const r = randomizedSearchCV(constant, { c: [0, 1, 2] }, { x: [[0], [1]], y: [1, 1] }, { cv: 2, nIter: 3, scoring: 'neg_mean_absolute_error' })
 * r.bestParams // => { c: 1 }
 * ```
 */
export function randomizedSearchCV<F extends Fitted = Fitted>(
  estimator: Estimator<Hyper, F>,
  distributions: Space | Readonly<Record<string, readonly unknown[]>> | undefined,
  data: LearnData,
  options: SearchOptions & { readonly nIter?: number } = {},
): Explained<SearchResult<F>> {
  const space = distributions ?? estimator.hyperSpace
  if (space === undefined) throw new OmaiError('value', `randomizedSearchCV: ${estimator.name} declares no hyperSpace`)
  const candidates = parameterSampler(space, options.nIter ?? 10, foldIn(resolveKey(options, 'randomizedSearchCV'), 0))
  const result = evaluateCandidates(estimator, candidates, data, options)
  return { ...result, exposition: searchExposition(result, 'random') }
}

/** Options of {@link nestedCrossValidation}. */
export interface NestedOptions extends CallOptions {
  /** The outer splitter (default 5 folds). */
  readonly outerCv?: CvOption
  /** The inner splitter used by the search on each outer training set (default 3 folds). */
  readonly innerCv?: CvOption
  readonly scoring?: Scoring
}

/** The result of {@link nestedCrossValidation}. */
export interface NestedResult {
  /** The outer test score of each outer fold's selected and refitted model. */
  readonly scores: readonly number[]
  /** The candidate each outer fold's inner search chose. */
  readonly chosen: readonly Candidate[]
  readonly mean: number
  readonly std: number
  /** The outer folds, as rows of the data. */
  readonly folds: readonly Fold[]
  /** The inner folds of each outer fold's search, as rows of the data (all within that outer fold's training rows). */
  readonly innerFolds: readonly (readonly Fold[])[]
  /** The inner search's best mean score in each outer fold (the score the choice was made on). */
  readonly innerBestScores: readonly number[]
}

/** The paths {@link nestedCrossValidationAlgorithm} logs. */
export type NestedPath = 'nested/outer' | 'nested/score' | 'nested/mean' | 'nested/chosen'

/** What a stepped nested cross-validation logs, by path. */
export const nestedContract: Contract<unknown, NestedPath> = defineContract({
  'nested/outer': scalar({ description: 'the outer fold just done (from 0)', quantity: 'progress' }),
  'nested/score': scalar({
    description: 'the outer test score of the model the inner search chose',
    direction: 'higher',
  }),
  'nested/mean': scalar({ description: 'the mean outer score so far', direction: 'higher' }),
  'nested/chosen': scalar({ description: 'the index in the grid of the candidate the inner search chose' }),
})

/** Rows of a train and test split as plain numbers (a serialisable fold). */
export interface FoldRows {
  readonly train: readonly number[]
  readonly test: readonly number[]
}

/**
 * The state of {@link nestedCrossValidationAlgorithm}: the outer scores, the chosen candidates, and each inner search's
 * best score and folds (as rows of the data) so far.
 */
export interface NestedState {
  readonly scores: readonly number[]
  readonly chosen: readonly Candidate[]
  readonly innerBestScores: readonly number[]
  readonly innerFolds: readonly (readonly FoldRows[])[]
}

/** What {@link nestedCrossValidationAlgorithm} writes. */
export interface NestedCrossValidationChannels {
  readonly score: RealSteps
  readonly 'nested/outer': CountSteps
  readonly 'nested/score': RealSteps
  readonly 'nested/mean': RealSteps
  readonly 'nested/chosen': CountSteps
}

/**
 * The channels of {@link nestedCrossValidationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { nestedCrossValidationChannels } from 'omai-engine/learn/model-selection'
 * Object.keys(nestedCrossValidationChannels).length // => 5
 * ```
 */
export const nestedCrossValidationChannels: ChannelTable<NestedCrossValidationChannels> = {
  score: stepChannels.real('the outer test score', 'higher'),
  'nested/outer': stepChannels.integer(nestedContract['nested/outer'].description),
  'nested/score': stepChannels.real(nestedContract['nested/score'].description, 'higher'),
  'nested/mean': stepChannels.real(nestedContract['nested/mean'].description, 'higher'),
  'nested/chosen': stepChannels.integer(nestedContract['nested/chosen'].description),
}

function nestedRun(
  estimator: Estimator,
  grid: ParamGrid,
  data: LearnData,
  options: NestedOptions,
): { readonly algorithm: Algorithm<NestedState, NestedPath>; readonly folds: readonly Fold[] } {
  const key = resolveKey(options, 'nestedCrossValidation')
  const outer = splitIndices(checkCv(options.outerCv ?? 5, estimator), splitInputOf(data), foldIn(key, 0))
  const candidates = parameterGrid(grid)
  const scorer = Object.values(scorersOf(options.scoring))[0]
  if (scorer === undefined) throw new OmaiError('value', 'nestedCrossValidation: no scorer')
  const algorithm: Algorithm<NestedState, NestedPath> = {
    name: 'nested-cross-validation',
    config: { estimator: estimator.name, outer: outer.length, candidates: candidates.length },
    schema: withContract(channelSchema(nestedCrossValidationChannels), nestedContract),
    init: () => ({ scores: [], chosen: [], innerBestScores: [], innerFolds: [] }),
    step: (s, ctx) => {
      const fold = outer[s.scores.length] as Fold
      const train = takeData(data, fold.train)
      const inner = evaluateCandidates(estimator, candidates, train, {
        ...innerFitOptions(options, foldIn(ctx.key, 0), ctx.run),
        cv: options.innerCv ?? 3,
        ...(options.scoring === undefined ? {} : { scoring: options.scoring }),
      })
      const best = inner.bestEstimator
      if (best === undefined) throw new OmaiError('value', 'nestedCrossValidation: the inner search did not refit')
      const score = scorer.score(best, takeData(data, fold.test))
      const scores = [...s.scores, score]
      ctx.log('nested/outer', s.scores.length)
      ctx.log('nested/score', score)
      ctx.log('nested/mean', meanOf(scores))
      ctx.log('nested/chosen', inner.bestIndex)
      // The inner folds index the outer training rows; map them back to rows of the data.
      const rowsOf = (idx: Int32Array): number[] => Array.from(idx, (i) => fold.train[i] ?? 0)
      const innerFolds = inner.folds.map((f) => ({ train: rowsOf(f.train), test: rowsOf(f.test) }))
      return {
        scores,
        chosen: [...s.chosen, inner.bestParams],
        innerBestScores: [...s.innerBestScores, inner.bestScore],
        innerFolds: [...s.innerFolds, innerFolds],
      }
    },
    done: (s) => (s.scores.length >= outer.length ? 'completed' : undefined),
    observe: (s): ObservationOf<NestedCrossValidationChannels> => ({
      metrics: s.scores.length === 0 ? {} : { score: s.scores[s.scores.length - 1] ?? 0 },
    }),
    serialise: (s) =>
      stateToJson({
        scores: scoresToJson(s.scores),
        chosen: s.chosen as unknown as Json,
        innerBestScores: scoresToJson(s.innerBestScores),
        innerFolds: s.innerFolds as unknown as Json,
      }),
    deserialise: (j) => {
      const o = stateFromJson(j) as {
        readonly scores: never
        readonly chosen: readonly Candidate[]
        readonly innerBestScores: never
        readonly innerFolds: readonly (readonly FoldRows[])[]
      }
      return {
        scores: scoresFromJson(o.scores),
        chosen: o.chosen,
        innerBestScores: scoresFromJson(o.innerBestScores),
        innerFolds: o.innerFolds,
      }
    },
  }
  return { algorithm, folds: outer }
}

/**
 * Nested cross-validation as a stepped algorithm: each step takes one outer fold, runs the inner search on its training
 * rows (a child run), refits the winner and scores it on the outer test rows. The state (outer scores and the chosen
 * candidates) serialises, so the choices must be JSON values.
 *
 * @param estimator - The estimator.
 * @param grid - The grid searched inside each outer fold.
 * @param data - The data.
 * @param options - outerCv, innerCv, scoring and key.
 * @returns The algorithm, one step per outer fold.
 * @index algorithm Nested cross-validation.
 * @example
 * ```ts
 * import { nestedCrossValidationAlgorithm } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator({ name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: (_, h) => ({ predict: (x) => full([x.shape[0]], h.c) }) }, { c: 0 })
 * const x = [[0], [1], [2], [3], [4], [5]]
 * const alg = nestedCrossValidationAlgorithm(constant, { c: [0, 1] }, { x, y: [1, 1, 1, 1, 1, 1] }, { outerCv: 2, innerCv: 3, scoring: 'neg_mean_absolute_error' })
 * runAlgorithm(alg, { maxSteps: 5 }).state.chosen // => [{ c: 1 }, { c: 1 }]
 * ```
 */
export function nestedCrossValidationAlgorithm(
  estimator: Estimator,
  grid: ParamGrid,
  data: LearnData,
  options: NestedOptions = {},
): Algorithm<NestedState, keyof NestedCrossValidationChannels> {
  return nestedRun(estimator, grid, data, options).algorithm
}

/**
 * Nested cross-validation (Varma and Simon 2006; Cawley and Talbot 2010): an inner grid search selects the
 * hyperparameters on each outer training set, and the outer test fold scores the refitted choice, an almost unbiased
 * estimate of the whole selection procedure's performance. This is {@link nestedCrossValidationAlgorithm} run to the
 * end: one step per outer fold, each inner search a child run.
 *
 * @param estimator - The estimator.
 * @param grid - The grid searched inside each outer fold.
 * @param data - The data.
 * @param options - outerCv, innerCv, scoring, key and tracing.
 * @returns The outer scores, the chosen candidates and their mean and deviation, the outer folds, and each inner
 * search's folds and best score.
 * @example
 * ```ts
 * import { nestedCrossValidation } from 'omai-engine/learn/model-selection'
 * import { defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = defineEstimator({ name: 'c', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: (_, h) => ({ predict: (x) => full([x.shape[0]], h.c) }) }, { c: 0 })
 * const x = [[0], [1], [2], [3], [4], [5]]
 * const r = nestedCrossValidation(constant, { c: [0, 1] }, { x, y: [1, 1, 1, 1, 1, 1] }, { outerCv: 2, innerCv: 3, scoring: 'neg_mean_absolute_error' })
 * r.chosen // => [{ c: 1 }, { c: 1 }]
 * ```
 */
export function nestedCrossValidation(
  estimator: Estimator,
  grid: ParamGrid,
  data: LearnData,
  options: NestedOptions = {},
): NestedResult {
  const { algorithm, folds } = nestedRun(estimator, grid, data, options)
  const { state } = runAlgorithm(algorithm, {
    ...fitRunOptions(options, 'nestedCrossValidation'),
    maxSteps: folds.length,
  })
  const asFold = (f: FoldRows): Fold => ({ train: Int32Array.from(f.train), test: Int32Array.from(f.test) })
  return {
    scores: [...state.scores],
    chosen: [...state.chosen],
    mean: meanOf(state.scores),
    std: Math.sqrt(varianceOf(state.scores, 0)),
    folds,
    innerFolds: state.innerFolds.map((fs) => fs.map(asFold)),
    innerBestScores: [...state.innerBestScores],
  }
}
