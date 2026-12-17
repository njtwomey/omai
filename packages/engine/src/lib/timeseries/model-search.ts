/**
 * The search over candidate models by an information criterion that the automatic forecasters share: one candidate is
 * fitted a step, as a child run of the search, and the best one and its fit are carried in the state. A search is a
 * first round of candidates and, to make it stepwise, a rule for the candidates next to one.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { aic, aicc, bic } from '../learn/model-selection/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  message,
  type RealSteps,
  type RunHandle,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  valueTypes,
  withContract,
} from '../trace/index.ts'

/** One candidate the search has fitted. */
export interface SearchedModel<S> {
  readonly spec: S
  /** The model in words, such as `ARIMA(1,1,0) with drift`. */
  readonly label: string
  /** Its information criterion, lower being better (Infinity when it could not be fitted). */
  readonly criterion: number
  /** Its log-likelihood (NaN when it could not be fitted). */
  readonly logLikelihood: number
}

/** The state of a model search. */
export interface ModelSearchState<S, F> {
  /** The candidates fitted so far, in order. */
  readonly tried: readonly SearchedModel<S>[]
  /** The candidates still to fit. */
  readonly queue: readonly S[]
  /** How many of them belong to the first round, after which a stepwise search looks around the best. */
  readonly opening: number
  /** The position in `tried` of the best so far (-1 before any has been fitted). */
  readonly best: number
  /** The fit of the best so far. */
  readonly fit: F | null
}

/** The paths a model search logs, a candidate a step. */
export type ModelSearchPath =
  | 'search/model'
  | 'search/criterion'
  | 'search/logLikelihood'
  | 'search/best'
  | 'search/bestCriterion'

/** What a stepped model search logs, by path. */
export const modelSearchContract: Contract<unknown, ModelSearchPath> = defineContract({
  'search/model': message({ description: 'the model fitted at this step' }),
  'search/criterion': scalar({ description: 'its information criterion', direction: 'lower' }),
  'search/logLikelihood': scalar({ description: 'its log-likelihood', direction: 'higher' }),
  'search/best': message({ description: 'the best model so far' }),
  'search/bestCriterion': scalar({ description: 'its criterion', direction: 'lower', quantity: 'objective' }),
})

/** What a model search writes. */
export interface ModelSearchChannels {
  readonly 'search/model': Stepped<readonly string[]>
  readonly 'search/criterion': RealSteps
  readonly 'search/logLikelihood': RealSteps
  readonly 'search/best': Stepped<readonly string[]>
  readonly 'search/bestCriterion': RealSteps
}

/**
 * The fit channels of the automatic forecasters: one candidate model a step.
 *
 * @example
 * ```ts
 * import { MODEL_SEARCH_CHANNELS } from 'omai-engine/timeseries'
 * Object.keys(MODEL_SEARCH_CHANNELS)[0] // => 'search/model'
 * ```
 */
export const MODEL_SEARCH_CHANNELS: ChannelTable<ModelSearchChannels> = {
  'search/model': stepChannel(modelSearchContract['search/model'].description, valueTypes.text()),
  'search/criterion': stepChannels.real(modelSearchContract['search/criterion'].description, 'lower'),
  'search/logLikelihood': stepChannels.real(modelSearchContract['search/logLikelihood'].description, 'higher'),
  'search/best': stepChannel(modelSearchContract['search/best'].description, valueTypes.text()),
  'search/bestCriterion': stepChannels.real(modelSearchContract['search/bestCriterion'].description, 'lower'),
}

/** What a search looks over. */
export interface ModelSearchProblem<S, F> {
  /** The name of the algorithm. */
  readonly name: string
  /** What the run records as its configuration. */
  readonly config: Json
  /** The candidates of the first round; all there is, without `neighbours`. */
  readonly start: readonly S[]
  /** A candidate in words; two candidates of the same label are one. */
  label(spec: S): string
  /** Fit a candidate as a child of the run of the search; an `OmaiError` says it cannot be fitted. */
  fit(
    spec: S,
    child: { readonly parent: RunHandle; readonly key: Key },
  ): {
    readonly fit: F
    readonly criterion: number
    readonly logLikelihood: number
  }
  /** The candidates next to one, for a stepwise search. */
  neighbours?(spec: S): readonly S[]
  /** The most candidates fitted. */
  readonly maxModels: number
}

/** The candidates of `specs` that are neither fitted nor listed twice. */
function untried<S>(
  problem: ModelSearchProblem<S, unknown>,
  specs: readonly S[],
  tried: readonly SearchedModel<S>[],
): S[] {
  const seen = new Set(tried.map((m) => m.label))
  return specs.filter((spec) => {
    const label = problem.label(spec)
    if (seen.has(label)) return false
    seen.add(label)
    return true
  })
}

/**
 * The search as an algorithm: a step fits the next candidate and keeps it if its criterion is lower than the best's.
 * A stepwise search (one with `neighbours`) fits the first round, then looks around the best model, moving to a better
 * one as soon as it finds it, until no neighbour is better (Hyndman and Khandakar).
 *
 * @param problem - The candidates, how one is fitted and, for a stepwise search, which are next to it.
 * @returns The algorithm; its state holds every candidate tried, the best of them and its fit.
 * @index algorithm Search candidate models by a criterion, one fit a step.
 * @example
 * ```ts
 * import { modelSearchAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // Walk along the integers to the least value of (k - 3)^2.
 * const search = modelSearchAlgorithm<number, number>({
 *   name: 'walk',
 *   config: {},
 *   start: [0],
 *   label: String,
 *   fit: (k) => ({ fit: k, criterion: (k - 3) ** 2, logLikelihood: 0 }),
 *   neighbours: (k) => [k - 1, k + 1],
 *   maxModels: 20,
 * })
 * runAlgorithm(search, { maxSteps: 20 }).state.fit // => 3
 * ```
 */
export function modelSearchAlgorithm<S, F>(
  problem: ModelSearchProblem<S, F>,
): Algorithm<ModelSearchState<S, F>, ModelSearchPath> {
  const stepwise = problem.neighbours !== undefined
  return {
    name: problem.name,
    config: problem.config,
    schema: withContract(channels({}), modelSearchContract),
    init: () => {
      const queue = untried(problem, problem.start, [])
      return { tried: [], queue, opening: queue.length, best: -1, fit: null }
    },
    step: (s, ctx) => {
      const spec = s.queue[0] as S
      let found: { fit: F | null; criterion: number; logLikelihood: number }
      try {
        const made = problem.fit(spec, { parent: ctx.run, key: foldIn(ctx.key, s.tried.length) })
        const finite = Number.isFinite(made.criterion)
        found = { ...made, criterion: finite ? made.criterion : Number.POSITIVE_INFINITY }
      } catch (error) {
        if (!(error instanceof OmaiError)) throw error
        found = { fit: null, criterion: Number.POSITIVE_INFINITY, logLikelihood: Number.NaN }
      }
      const model: SearchedModel<S> = {
        spec,
        label: problem.label(spec),
        criterion: found.criterion,
        logLikelihood: found.logLikelihood,
      }
      const tried = [...s.tried, model]
      const better = found.fit !== null && found.criterion < (s.tried[s.best]?.criterion ?? Number.POSITIVE_INFINITY)
      const best = better ? tried.length - 1 : s.best
      const opening = Math.max(0, s.opening - 1)
      let queue: readonly S[] = s.queue.slice(1)
      // Look around the best: when the first round is over, and afterwards each time it changes.
      const around = stepwise && opening === 0 && best >= 0 && (s.opening === 1 || (s.opening === 0 && better))
      if (around) queue = untried(problem, problem.neighbours?.((tried[best] as SearchedModel<S>).spec) ?? [], tried)
      const leader = tried[best]
      if (ctx.wants('search/model')) ctx.log('search/model', model.label)
      if (ctx.wants('search/criterion')) ctx.log('search/criterion', model.criterion)
      if (ctx.wants('search/logLikelihood')) ctx.log('search/logLikelihood', model.logLikelihood)
      if (ctx.wants('search/best')) ctx.log('search/best', leader?.label ?? '')
      if (ctx.wants('search/bestCriterion'))
        ctx.log('search/bestCriterion', leader?.criterion ?? Number.POSITIVE_INFINITY)
      return { tried, queue, opening, best, fit: better ? found.fit : s.fit }
    },
    done: (s) =>
      s.queue.length === 0 || s.tried.length >= problem.maxModels
        ? stepwise && s.queue.length === 0
          ? 'converged'
          : 'completed'
        : undefined,
    reason: (s, _t, status) => {
      if (status === 'converged') return 'no model next to the best one is better'
      if (status !== 'completed') return undefined
      return s.queue.length === 0 ? 'every candidate is fitted' : `the budget of ${problem.maxModels} models is spent`
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ModelSearchState<S, F>,
  }
}

/**
 * The criterion a search compares by: the AIC, AICc or BIC of `learn/model-selection`, Infinity for an AICc with too few
 * observations to correct.
 *
 * @param criterion - Which criterion.
 * @param logLikelihood - The maximised log-likelihood.
 * @param k - The number of fitted parameters.
 * @param n - The number of observations.
 * @returns The value, lower being better.
 * @example
 * ```ts
 * import { searchCriterion } from 'omai-engine/timeseries'
 * searchCriterion('aic', -10, 3, 20) // => 26
 * ```
 */
export function searchCriterion(
  criterion: 'aic' | 'aicc' | 'bic',
  logLikelihood: number,
  k: number,
  n: number,
): number {
  if (criterion === 'bic') return bic(logLikelihood, k, n)
  if (criterion === 'aic') return aic(logLikelihood, k)
  return n > k + 1 ? aicc(logLikelihood, k, n) : Number.POSITIVE_INFINITY
}
