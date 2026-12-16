/**
 * The observable base: the iterative base with typed, opt-in channels. A particular declares what its fit and its
 * predictions can report (a `ChannelTable` each) and describes prediction once, as a chain of memoised steps; the base
 * gives the estimator `withObservables`, the fitted model `observed` and `query(x)`, and records nothing that was not
 * switched on. The plain verbs read the same chain as `query`, so they cannot disagree with it. Every model also has
 * the `timing` channel on both phases, which the base fills by itself from the clock it is switched on with.
 *
 * @index structure Observable base: an estimator with typed, opt-in channels.
 */

import type { Json } from '../../base/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelDecl,
  type ChannelIndex,
  type ChannelTable,
  type Chosen,
  type Contract,
  channelInfo,
  channelLogs,
  channelSources,
  contractSchema,
  gated,
  Log,
  logContext,
  logged,
  type NoOtherNames,
  observedOn,
  type Run,
  readChannel,
  recorder,
  resolve,
  type StandardChannels,
  type Step,
  type Steps,
  type Subscription,
  scheduler,
  spans,
  standardChannels,
  startRun,
  steps,
  type TimingSpan,
  timingOf,
  untimed,
} from '../../trace/index.ts'
import type { FitOptions, FittedFacts, LearnData, Verbs } from '../estimator.ts'
import {
  type IterativeEstimator,
  type IterativeFitted,
  type IterativeParticular,
  type IterativePath,
  type IterativeSessionOptions,
  iterative,
} from './iterative.ts'
import type { KindPath } from './kinds.ts'

/** The channels of a model: what a fit can report, and what a query can. */
export interface ModelChannels<F, Q> {
  readonly fit: ChannelTable<F>
  readonly predict: ChannelTable<Q>
}

/** What a model can report, listed by phase and by name: `estimator.channels.fit['tree/split'].description`. */
export interface ChannelListing<F, Q> {
  /** What a fit can report. */
  readonly fit: ChannelIndex<F>
  /** What a query can report. */
  readonly predict: ChannelIndex<Q>
}

/**
 * The names of the channels a fit of the estimator `E` can report, as a union of literals: `FitKey<typeof model>`. A
 * variable of this type holds only a name the estimator has, and `observed[key]` has the type of that channel.
 */
export type FitKey<E> = E extends { readonly channels: { readonly fit: infer I } } ? keyof I & string : never

/** The names of the channels a query of the estimator `E` can report: `PredictKey<typeof model>`. */
export type PredictKey<E> = E extends { readonly channels: { readonly predict: infer I } } ? keyof I & string : never

/** The paths `logs` may name on an observable estimator: its fit channels, `K` and the paths the base adds. */
export type ObservableLogPath<F, K extends string> =
  | (keyof F & string)
  | K
  | 'fit/iteration/end'
  | 'model/params'
  | KindPath

/** The options of an observable estimator's `fit`: those of every estimator, with `logs` naming only its paths. */
export interface ObservableFitOptions<F, K extends string> extends Omit<FitOptions, 'logs'> {
  readonly logs?: Subscription<ObservableLogPath<F, K>>
}

/**
 * One prediction as steps over one input, each computed when first asked for and then kept: the answers, and one step
 * per predict channel. The steps are made by the `Steps` a chain is given (`step('label', compute)`), which is what
 * times them.
 */
export interface PredictChain<A, Q> {
  readonly answers: { readonly [N in keyof A]: Step<A[N]> }
  readonly channels: { readonly [N in keyof Q]: Step<Q[N]> }
}

/** One query: the answers, each computed at most once; the predict channels switched on; and its tape. */
export type Query<A, Q, C> = { readonly [N in keyof A]: A[N] } & {
  readonly observed: Chosen<Q, C>
  readonly run: Run
}

/** A model that answers queries, recording the predict channels chosen (`C`). */
export interface Queryable<A, Q, C> {
  /** Every answer about `x` in one object, with what was observed on the way; nothing is computed twice. */
  query(x: TensorLike): Query<A, Q, C>
}

/** The answers of a classifier's query. */
export interface ClassifierAnswers {
  /** The class of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** The probability of every class for each query `[queries, classes]`, what `predictProba` returns. */
  readonly proba: Tensor
}

/** The answers of a regressor's query. */
export interface RegressorAnswers {
  /** The value of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
}

/** The choice of nothing: the default of `withObservables`. */
export type NoChannels = Record<never, never>

/**
 * A choice as `withObservables` takes it: what was written (`S`), with no name outside the table (`V`). The table's own
 * choices are intersected in so that an editor lists every name as it is typed; without them it offers nothing. They are
 * left out when `S` is `'all'`, or the editor would offer the methods of a string.
 */
export type Selection<S, V> = S & (S extends string ? unknown : Exclude<ChannelChoices<V>, string> & NoOtherNames<S, V>)

/**
 * A fitted value of the observable base: `FC` and `C` are the fit and predict channels switched on. `F` and `Q` are the
 * model's own channels; the standard ones ({@link StandardChannels}) are beside them.
 */
export type ObservableFitted<P extends Json, V, A, F, Q, FC, C> = IterativeFitted<P, V> &
  Queryable<A, Q & StandardChannels, C> & {
    /** The fit channels switched on, read from the tape of the fit. */
    readonly observed: Chosen<F & StandardChannels, FC>
    /** The same fitted model with other predict channels. */
    withObservables<const U extends ChannelChoices<Q & StandardChannels> = NoChannels>(choices: {
      readonly predict?: Selection<U, Q & StandardChannels>
    }): ObservableFitted<P, V, A, F, Q, FC, U>
  }

/**
 * An estimator on the observable base: the iterative estimator with its channels listed and `withObservables`.
 * `FC` and `C` are the fit and predict channels switched on (none by default).
 */
export interface ObservableEstimator<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  K extends string,
  A,
  F,
  Q,
  FC = NoChannels,
  C = NoChannels,
> extends IterativeEstimator<H, S, P, V & Queryable<A, Q & StandardChannels, C>, K, ObservableLogPath<F, K>> {
  /** What this model can report: name, phase, how often, description and type of each channel, by phase and name. */
  readonly channels: ChannelListing<F & StandardChannels, Q & StandardChannels>
  /**
   * The same estimator with these channels switched on and every other off: a new model. A choice is `true`, `false`,
   * for a series a `Log` to thin it, or `'all'` for a whole phase. `timing` is switched on with its clock,
   * `{ timing: { clock } }`, and `'all'` leaves it off.
   */
  withObservables<
    const U extends ChannelChoices<F & StandardChannels> = NoChannels,
    const W extends ChannelChoices<Q & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: Selection<U, F & StandardChannels>
    readonly predict?: Selection<W, Q & StandardChannels>
  }): ObservableEstimator<H, S, P, V, K, A, F, Q, U, W>
  fit(data: LearnData, options?: ObservableFitOptions<F, K>): ObservableFitted<P, V, A, F, Q, FC, C>
  revive(params: Json): ObservableFitted<P, V, A, F, Q, FC, C>
  with(changes: Partial<H>): ObservableEstimator<H, S, P, V, K, A, F, Q, FC, C>
}

/** What a particular declares over the observable base. */
export interface ObservableParticular<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  K extends string,
  A,
  F,
  Q,
> extends Omit<IterativeParticular<H, S, P, V, K>, 'verbs' | 'logs'> {
  /** What a fit and a query can report. The algorithm writes the fit ones by path; the chain gives the others. */
  readonly channels: ModelChannels<F, Q>
  /**
   * Prediction from fitted parameters, described once: the answers and each predict channel as steps over `x`, made with
   * `step('label', compute)` (and `step.span` for a finer timed part of one).
   */
  chain(params: P, hyper: H): (x: TensorLike, step: Steps) => PredictChain<A, Q>
  /** The plain verbs, reading the chain. */
  verbs(params: P, hyper: H, chain: (x: TensorLike) => PredictChain<A, Q>): V
}

const EMPTY_RUN: Run = { schema: 'omai.run/1', events: [] }

/** The queries of a model under a choice of predict channels. */
function queries<A, Q, C>(
  name: string,
  table: ChannelTable<Q & StandardChannels>,
  choices: ChannelChoices<Q & StandardChannels> | undefined,
  chain: (x: TensorLike, step: Steps) => PredictChain<A, Q>,
): (x: TensorLike) => Query<A, Q & StandardChannels, C> {
  const logs = channelLogs(table, choices, name)
  const timing = timingOf(choices as ChannelChoices<StandardChannels> | undefined, name)
  const recorded = Object.keys(logs)
  const names = recorded.filter((channel) => channel !== 'timing')
  const declared = table as Readonly<Record<string, ChannelDecl>>
  const contract = channelSources(table) as Contract<never>
  return (x) => {
    const taken: TimingSpan[] = []
    const span = timing === undefined ? untimed : spans(timing.clock, (record) => taken.push(record))
    const began = timing?.clock()
    const chained = chain(x, steps(span))
    const channels = chained.channels as Readonly<Record<string, () => unknown>>
    const answers = chained.answers as Readonly<Record<string, () => unknown>>
    const values = names.map((channel) => (channels[channel] as () => unknown)())
    if (timing !== undefined && began !== undefined) {
      // The time of a query is the time of all of it: a timed one computes every answer now, asked for or not.
      for (const step of Object.values(answers)) step()
      taken.push({ label: 'query', start: began, duration: timing.clock() - began })
    }
    const observed: Record<string, unknown> = {}
    let run = EMPTY_RUN
    if (recorded.length > 0) {
      const resolved = resolve(contract, logs)
      const sched = scheduler(resolved)
      const rec = recorder()
      const handle = startRun(gated(rec, resolved, sched), {
        name: `${name}/query`,
        seed: null,
        config: {},
        schema: contractSchema(contract),
        policy: resolved.policy,
      })
      const ctx = logContext(handle, resolved, sched, 0, { stop: () => {} })
      for (const [i, channel] of names.entries()) {
        observed[channel] = values[i]
        ctx.log(channel, logged((declared[channel] as ChannelDecl).type, values[i]))
      }
      for (const record of taken) ctx.log('timing', record)
      handle.end('completed', 1)
      run = { schema: 'omai.run/1', events: rec.events }
      if (timing !== undefined) observed['timing'] = readChannel(run, standardChannels, 'timing')
    }
    const query = { observed, run }
    for (const [answer, step] of Object.entries(answers))
      Object.defineProperty(query, answer, { enumerable: true, get: step })
    return query as unknown as Query<A, Q & StandardChannels, C>
  }
}

/**
 * An estimator over the observable base.
 *
 * @param p - The particular.
 * @param hyper - Its hyperparameters (default the particular's defaults).
 * @param choices - The channels switched on (default none).
 * @returns The estimator, with `channels` and `withObservables` beside the iterative base's surface.
 * @concept log-contract
 * @index function Build an estimator with typed, opt-in observables.
 * @example
 * ```ts
 * import { observable } from 'omai-engine/learn'
 * import { asTensor, full, mul, toFlat } from 'omai-engine/tensor'
 * import { onceChannel, stepChannel, valueTypes } from 'omai-engine/trace'
 * // A model that doubles its input: it reports the rows seen by the fit, and the doubled values of a query.
 * const doubler = observable({
 *   name: 'doubler', kind: 'regressor', defaults: {},
 *   channels: {
 *     fit: { 'solver/rows': stepChannel('rows seen', valueTypes.integer()) },
 *     predict: { 'query/doubled': onceChannel('twice the input', valueTypes.float64(['queries'])) },
 *   },
 *   algorithm: () => ({ name: 'none', config: {}, init: () => 0, step: (s) => s, done: () => 'converged',
 *     schema: { metrics: { rows: { description: 'rows' } }, tensors: {}, messages: {}, episodes: false, frames: false },
 *     observe: () => ({ metrics: { rows: 3 } }) }),
 *   params: () => ({}),
 *   chain: () => (x, step) => {
 *     const doubled = step('doubled', () => mul(asTensor(x), 2))
 *     return { answers: { predicted: doubled }, channels: { 'query/doubled': doubled } }
 *   },
 *   verbs: (_p, _h, chain) => ({ predict: (x) => chain(x).answers.predicted() }),
 * })
 * const q = doubler.withObservables({ predict: { 'query/doubled': true } }).fit({ x: [1], y: [0] }).query([1, 2])
 * toFlat(q.observed['query/doubled']) // => [2, 4]
 * q.run.events.length // => 3
 * ```
 */
export function observable<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  K extends string,
  A,
  F,
  Q,
  FC = NoChannels,
  C = NoChannels,
>(
  p: ObservableParticular<H, S, P, V, K, A, F, Q>,
  hyper: H = p.defaults,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> } = {},
): ObservableEstimator<H, S, P, V, K, A, F, Q, FC, C> {
  // Each phase's table is the model's own channels and the standard ones.
  const fitTable = { ...p.channels.fit, ...standardChannels } as unknown as ChannelTable<F & StandardChannels>
  const predictTable = { ...p.channels.predict, ...standardChannels } as unknown as ChannelTable<Q & StandardChannels>
  type FitChoices = ChannelChoices<F & StandardChannels> | undefined
  type PredictChoices = ChannelChoices<Q & StandardChannels> | undefined
  const fitChosen = choices.fit as unknown as FitChoices
  const predictChosen = choices.predict as unknown as PredictChoices
  const fitLogs = channelLogs(fitTable, fitChosen, p.name)
  const fitNames = Object.keys(fitLogs)
  // Timing goes to the session with its clock; the rest of the choice is the subscription.
  const fitTiming = timingOf(choices.fit as ChannelChoices<StandardChannels> | undefined, p.name)
  const { timing: _timed, ...modelLogs } = fitLogs
  // A wrong predict choice is refused here, when the model is made, not at its first query.
  channelLogs(predictTable, predictChosen, p.name)
  // The chain of each set of parameters, built once and shared by the verbs and every query.
  type Chain = (x: TensorLike, step: Steps) => PredictChain<A, Q>
  const chains = new WeakMap<object, Chain>()
  const chainOf = (params: P, h: H): Chain => {
    let chain = chains.get(params as object)
    if (chain === undefined) {
      chain = p.chain(params, h)
      chains.set(params as object, chain)
    }
    return chain
  }
  type Verbs_ = V & Queryable<A, Q & StandardChannels, C>
  const base = iterative<H, S, P, Verbs_, K>(
    {
      ...p,
      logs: modelLogs as unknown as Subscription<IterativePath<K>>,
      ...(fitTiming === undefined ? {} : { timing: fitTiming }),
      contract: (data, h) =>
        ({ ...channelSources(p.channels.fit), ...p.contract?.(data, h) }) as unknown as Contract<S, K>,
      verbs: (params, h): Verbs_ => {
        const chain = chainOf(params, h)
        return {
          ...p.verbs(params, h, (x) => chain(x, steps())),
          query: queries<A, Q, C>(p.name, predictTable, predictChosen, chain),
        }
      },
    },
    hyper,
  )
  /** A fitted value of the base with the fit's observed channels and the queries of a predict choice. */
  const finish = <U>(
    fitted: IterativeFitted<P, Verbs_>,
    observed: Readonly<Record<string, unknown>>,
    predict: PredictChoices,
  ): ObservableFitted<P, V, A, F, Q, FC, U> =>
    ({
      ...fitted,
      observed,
      query: queries<A, Q, U>(p.name, predictTable, predict, chainOf(fitted.params, hyper)),
      withObservables: (next: { readonly predict?: PredictChoices }) => finish(fitted, observed, next.predict),
    }) as unknown as ObservableFitted<P, V, A, F, Q, FC, U>
  const channels: ChannelListing<F & StandardChannels, Q & StandardChannels> = {
    fit: channelInfo('fit', fitTable),
    predict: channelInfo('predict', predictTable),
  }
  const withLogs = <O extends { readonly logs?: unknown }>(options: O): O =>
    options.logs === undefined && fitNames.length > 0 ? { ...options, logs: modelLogs } : options
  /** The subscription the tape of a fit is read under: a timed fit records `timing` whatever `logs` says. */
  const readUnder = (logs: Subscription): Subscription => {
    if (fitTiming === undefined || logs === 'all' || logs === 'defaults') return logs
    return { ...(logs === 'off' ? {} : logs), timing: Log() }
  }
  return {
    ...base,
    channels,
    withObservables: (next: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> }) =>
      observable(p, hyper, next),
    fit: (data: LearnData, options: FitOptions = {}) => {
      const given: FitOptions = withLogs(options)
      const fitted = base.fit(data, given)
      const observed = observedOn(fitted.run, fitTable, fitNames, readUnder(given.logs ?? modelLogs))
      return finish<C>(fitted, observed, predictChosen)
    },
    revive: (params: Json) =>
      finish<C>(base.revive(params), observedOn(EMPTY_RUN, fitTable, fitNames, 'off'), predictChosen),
    with: (changes: Partial<H>) => observable(p, { ...hyper, ...changes }, choices),
    session: (data: LearnData, options: IterativeSessionOptions<IterativePath<K>> = {}) =>
      base.session(data, withLogs(options)),
  } as unknown as ObservableEstimator<H, S, P, V, K, A, F, Q, FC, C>
}
