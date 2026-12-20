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
  type ChannelIndex,
  type ChannelTable,
  type ChannelWriter,
  type Chosen,
  type Contract,
  channelLogs,
  channelSources,
  type ForkOptions,
  observedOn,
  type ProbeIndex,
  type ProbeTable,
  probeInfo,
  type Run,
  type Span,
  type StandardChannels,
  type Step,
  type Steps,
  type Subscription,
  steps,
  type TypedProbes,
  type WrittenChoices,
} from '../../trace/index.ts'
import { estimatorOptions } from '../options.ts'

export type { WrittenChoices }

import type { EstimatorKind, FitOptions, Fitted, FittedFacts, LearnData, Verbs } from '../estimator.ts'
import { completedHyper, iterative } from './_iterative.ts'
import type {
  IterativeEstimator,
  IterativeFitted,
  IterativeParticular,
  IterativePath,
  IterativeSession,
  IterativeSessionOptions,
} from './iterative.ts'
import {
  type EstimatorProbes,
  type KindPath,
  type KindProbeTable,
  kindProbeInfo,
  type ModelProbeContext,
  type ParamsProbe,
  paramsProbeInfo,
} from './kinds.ts'
import {
  answeringFitted,
  answeringSession,
  cachedByParams,
  channelListing,
  chosenOnly,
  EMPTY_RUN,
  fitChoice,
  modelQuery,
  withStandardChannels,
} from './observed.ts'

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

/**
 * The steps of a model's predictions over an input. `O` is the type of the options its verbs take beside the input (an
 * offset, a task), when they take any.
 */
export type Chain<A, Q, O = never> = (x: TensorLike, step: Steps, options?: O) => PredictChain<A, Q>

/** A model that answers queries, recording the predict channels chosen (`C`). */
export interface Queryable<A, Q, C, O = never> {
  /** Every answer about `x` in one object, with what was observed on the way; nothing is computed twice. */
  query(x: TensorLike, options?: O): Query<A, Q, C>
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

/** The answers of a clusterer's query. */
export interface ClustererAnswers {
  /** The cluster of each query `[queries]`, what `predict` returns (-1 for noise where the model has it). */
  readonly predicted: Tensor
}

/** The answers of a transformer's query. */
export interface TransformerAnswers {
  /** The queries mapped forwards `[queries, components]`, what `transform` returns. */
  readonly transformed: Tensor
}

/** The answers of an outlier detector's query. */
export interface OutlierAnswers {
  /** `-1` for an outlier, `1` for an inlier `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** The anomaly score of each query `[queries]`, higher more anomalous, what `anomalyScores` returns. */
  readonly scores: Tensor
}

/** The answers of a model that says nothing about new rows (a biclustering of the matrix it was fitted to). */
export type NoAnswers = Record<never, never>

/** The choice of nothing: the default of `withObservables`. */
export type NoChannels = Record<never, never>

/** The probes of a model with none of its own (beside `model/params` and its kind's). */
export type NoProbes = Record<never, never>

/**
 * What an observable model's probes are listed as: `model/params`, the model's own (`R`, a probe table) and those of
 * its kind (present for the kinds that have them).
 */
export type ProbeListing<P, R> = ProbeIndex<ParamsProbe<P> & R> & Partial<ProbeIndex<KindProbeTable>>

/** What a one-call fit reports through. */
export interface FitReport<F> {
  /** The writer of the fit channels at a step; a value is computed only when its channel is on. */
  at(step: number): ChannelWriter<F>
  /** Whether a channel is switched on at all, so that what only it needs is gathered only then. */
  wants(name: keyof F & string): boolean
  /** Time a part of the fit on the `timing` channel; it only runs when timing is off. */
  readonly span: Span
}

/** The table of a model with nothing to report in a phase. */
export const NO_CHANNELS: ChannelTable<NoChannels> = {}

/**
 * A fitted value `B` with observables: `FC` and `C` are the fit and predict channels switched on. `F` and `Q` are the
 * model's own channels; the standard ones ({@link StandardChannels}) are beside them.
 */
export type ObservableValue<B, A, F, Q, FC, C, O = never> = B &
  Queryable<A, Q & StandardChannels, C, O> & {
    /** The fit channels switched on, read from the tape of the fit. */
    readonly observed: Chosen<F & StandardChannels, FC>
    /** The same fitted model with other predict channels. */
    withObservables<const U extends ChannelChoices<Q & StandardChannels> = NoChannels>(choices: {
      readonly predict?: WrittenChoices<U, Q & StandardChannels>
    }): ObservableValue<B, A, F, Q, FC, U, O>
  }

/** A fitted value of the observable base over the iterative one. */
export type ObservableFitted<P extends Json, V, A, F, Q, FC, C, O = never> = ObservableValue<
  IterativeFitted<P, V>,
  A,
  F,
  Q,
  FC,
  C,
  O
>

/**
 * A session of an estimator on an observable base: the iterative base's, whose model at a step answers as a fitted one
 * does. `K` is the type of the session's paths and `R` the model's own probe table: `probe` is typed for those, for
 * `model/params` and for the kind's (`session.probe(t, 'model/decision-surface', { resolution: 50 })` is a
 * `DecisionSurface`), and takes JSON for any other derived path.
 */
export interface ObservableSession<
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  A,
  F,
  Q,
  FC,
  C,
  O,
  K extends string = string,
  R = NoProbes,
> extends Omit<IterativeSession<S, P, V & Queryable<A, Q & StandardChannels, C, O>, K>, 'fittedAt' | 'fork' | 'probe'>,
    TypedProbes<EstimatorProbes<P> & R, K> {
  /**
   * The model at step `t`: its verbs, `query` and `withObservables` over the predict channels, and in `observed` the
   * fit channels switched on, as the tape has them up to that step (a fork's tape begins where it forked).
   */
  fittedAt(t: number): ObservableValue<Fitted<P> & V, A, F, Q, FC, C, O>
  fork(t: number, options?: ForkOptions<S, K>): ObservableSession<S, P, V, A, F, Q, FC, C, O, K, R>
}

/**
 * An estimator on the observable base: the iterative estimator with its channels and probes listed and
 * `withObservables`. `FC` and `C` are the fit and predict channels switched on (none by default), `R` the model's
 * own probe table (none by default).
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
  O = never,
  R = NoProbes,
> extends IterativeEstimator<H, S, P, V & Queryable<A, Q & StandardChannels, C, O>, K, ObservableLogPath<F, K>> {
  /** What this model can report: name, phase, how often, description and type of each channel, by phase and name. */
  readonly channels: ChannelListing<F & StandardChannels, Q & StandardChannels>
  /** What a session of this model can be asked with `probe`: description, cost and the space of each argument, by path. */
  readonly probes: ProbeListing<P, R>
  /**
   * The same estimator with these channels switched on and every other off: a new model. A choice is `true`, `false`,
   * for a series a `Log` to thin it, or `'all'` for a whole phase. `timing` is switched on with its clock,
   * `{ timing: { clock } }`, and `'all'` leaves it off.
   */
  withObservables<
    const U extends ChannelChoices<F & StandardChannels> = NoChannels,
    const W extends ChannelChoices<Q & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, F & StandardChannels>
    readonly predict?: WrittenChoices<W, Q & StandardChannels>
  }): ObservableEstimator<H, S, P, V, K, A, F, Q, U, W, O, R>
  fit(data: LearnData, options?: ObservableFitOptions<F, K>): ObservableFitted<P, V, A, F, Q, FC, C, O>
  /** A session of the fit, whose model at a step answers as the fitted one does. */
  session(
    data: LearnData,
    options?: IterativeSessionOptions<ObservableLogPath<F, K>>,
  ): ObservableSession<S, P, V, A, F, Q, FC, C, O, IterativePath<K>, R>
  revive(params: Json): ObservableFitted<P, V, A, F, Q, FC, C, O>
  // Said again with this model's fitted value: inherited, it would be the plainer `IterativeFitted`, and a wrapper that
  // infers the fitted type from `Estimator<Hyper, F>` would then lose `observed`.
  readonly fitTransform?: (
    data: LearnData,
    options?: FitOptions,
  ) => { readonly fitted: ObservableFitted<P, V, A, F, Q, FC, C, O>; readonly transformed: Tensor }
  with(changes: Partial<H>): ObservableEstimator<H, S, P, V, K, A, F, Q, FC, C, O, R>
}

/** The answers of a query by the kind of model: what its `chain` gives (none for the kinds without a standard query). */
export type AnswersOf<Kind extends EstimatorKind> = Kind extends 'classifier'
  ? ClassifierAnswers
  : Kind extends 'regressor'
    ? RegressorAnswers
    : Kind extends 'clusterer'
      ? ClustererAnswers
      : Kind extends 'transformer'
        ? TransformerAnswers
        : Kind extends 'outlier'
          ? OutlierAnswers
          : NoAnswers

/**
 * The verbs a model of a kind has at least: `predict` and its default `score` for a classifier or a regressor,
 * `predict` for a clusterer or an outlier detector, `transform` for a transformer.
 */
export type KindVerbs<Kind extends EstimatorKind> = FittedFacts &
  (Kind extends 'classifier' | 'regressor'
    ? { readonly predict: (x: TensorLike) => Tensor; readonly score: (data: LearnData) => number }
    : Kind extends 'clusterer' | 'outlier'
      ? { readonly predict: (x: TensorLike) => Tensor }
      : Kind extends 'transformer'
        ? { readonly transform: (x: TensorLike) => Tensor }
        : Verbs)

/**
 * The types of a model, by name, for {@link EstimatorOf}: the hyperparameters, the kind and the fitted parameters, and,
 * when the model has them, the state of its algorithm, its verbs (default those of its kind, {@link KindVerbs}), its
 * answers (default those of its kind), its fit and predict channels, its probe table and the paths its algorithm logs
 * beyond its channels.
 */
export interface EstimatorTypes {
  readonly hyper: object
  readonly kind: EstimatorKind
  readonly params: Json
  readonly state?: unknown
  readonly verbs?: Verbs & FittedFacts
  readonly answers?: unknown
  readonly fit?: unknown
  readonly predict?: unknown
  readonly probes?: unknown
  readonly paths?: string
}

/**
 * An estimator on the observable base written by what it is made of, the type a factory returns:
 * `EstimatorOf<{ hyper: HuberHyper; kind: 'regressor'; params: HuberParams; state: HuberState; fit: HuberFit }>`.
 * Fields left out take their defaults (no channels, no probes of its own, the verbs and answers of the kind). It is
 * {@link ObservableEstimator} with its twelve parameters filled in, for code that must say its return type (a library
 * factory under `isolatedDeclarations`) and for a reader.
 *
 * @example
 * ```ts
 * import type { EstimatorOf } from 'omai-engine/estimator'
 * // A regressor with one hyperparameter, whose fitted parameters are a mean, fitted by steps of a state.
 * type MeanModel = EstimatorOf<{
 *   hyper: { readonly shrink: number }
 *   kind: 'regressor'
 *   params: { readonly mean: number }
 *   state: { readonly i: number; readonly m: number }
 * }>
 * ```
 */
export type EstimatorOf<T extends EstimatorTypes> = ObservableEstimator<
  T['hyper'],
  T extends { readonly state: infer X } ? X : unknown,
  T['params'],
  T extends { readonly verbs: infer X extends Verbs & FittedFacts } ? X : KindVerbs<T['kind']>,
  T extends { readonly paths: infer X extends string } ? X : never,
  T extends { readonly answers: infer X } ? X : AnswersOf<T['kind']>,
  T extends { readonly fit: infer X } ? X : NoChannels,
  T extends { readonly predict: infer X } ? X : NoChannels,
  NoChannels,
  NoChannels,
  never,
  T extends { readonly probes: infer X } ? X : NoProbes
>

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
  O = never,
  R = NoProbes,
> extends Omit<IterativeParticular<H, S, P, V, K>, 'verbs' | 'logs' | 'probes'> {
  /**
   * The model's own probes, as a table (see `probe`): each is given the data, the hyperparameters and the fitted value
   * of a state beside the state. A session's `probe` is typed for them, and `probes` lists them.
   */
  readonly probes?: R
  /**
   * What a fit records with nothing switched on, for a method whose training curves are part of what it returns
   * (default nothing). Switched-on channels are recorded beside them.
   */
  readonly curves?: Subscription<ObservableLogPath<F, K>>
  /** The hyperparameters after `with(changes)`, when an option among them has to be completed. */
  update?(hyper: H, changes: Partial<H>): H
  /** What a fit and a query can report. The algorithm writes the fit ones by path; the chain gives the others. */
  readonly channels: ModelChannels<F, Q>
  /**
   * Fit channels declared only where switched on, so that a run which does not ask for them has the header it had
   * without them (default none: every channel is declared).
   */
  readonly onRequest?: readonly string[]
  /**
   * Prediction from fitted parameters, described once: the answers and each predict channel as steps over `x`, made with
   * `step('label', compute)` (and `step.span` for a finer timed part of one).
   */
  chain(params: P, hyper: H): Chain<A, Q, O>
  /** The plain verbs, reading the chain. */
  verbs(params: P, hyper: H, chain: (x: TensorLike, options?: O) => PredictChain<A, Q>): V
}

/**
 * An estimator over the observable base.
 *
 * @param p - The particular.
 * @param given - Its hyperparameters (default the particular's defaults); a knob given in part is completed.
 * @param choices - The channels switched on (default none).
 * @returns The estimator, with `channels` and `withObservables` beside the iterative base's surface.
 * @concept log-contract
 * @index function Build an estimator with typed, opt-in observables.
 * @example
 * ```ts
 * import { observable } from 'omai-engine/estimator'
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
  O = never,
  R extends ProbeTable<S, ModelProbeContext<S, H>> = NoProbes,
>(
  p: ObservableParticular<H, S, P, V, K, A, F, Q, O, R>,
  given: H = p.defaults,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> } = {},
): ObservableEstimator<H, S, P, V, K, A, F, Q, FC, C, O, R> {
  // A knob given in part (a solver named by its kind alone) is completed once, here, as the session's configuration is.
  const hyper = completedHyper(p.hyperSpace, given)
  const tables = withStandardChannels(p.channels)
  type FitChoices = ChannelChoices<F & StandardChannels> | undefined
  type PredictChoices = ChannelChoices<Q & StandardChannels> | undefined
  const predictChosen = choices.predict as unknown as PredictChoices
  const chosen = fitChoice(tables.fit, choices.fit as unknown as FitChoices, p.name)
  // A wrong predict choice is refused here, when the model is made, not at its first query.
  channelLogs(tables.predict, predictChosen, p.name)
  // The chain of each set of parameters, built once and shared by the verbs and every query.
  const chainOf = cachedByParams((params: P) => p.chain(params, hyper))
  type Verbs_ = V & Queryable<A, Q & StandardChannels, C, O>
  const recorded = { ...(p.curves as object), ...(chosen.logs as object) } as Subscription
  const base = iterative<H, S, P, Verbs_, K>(
    {
      ...p,
      logs: recorded as unknown as Subscription<IterativePath<K>>,
      undeclared: [
        ...(p.undeclared ?? []),
        ...(p.onRequest ?? []).filter((path) => !chosen.names.includes(path as keyof F & string)),
      ],
      ...(chosen.timing === undefined ? {} : { timing: chosen.timing }),
      contract: (data, h) => {
        const typed = channelSources(p.channels.fit) as unknown as Record<string, { readonly declared?: unknown }>
        const own = (p.contract?.(data, h) ?? {}) as unknown as Record<string, object>
        // A particular's own source for a channel keeps the channel's declared type.
        const kept = Object.entries(own).map(([path, source]) => {
          const declared = typed[path]?.declared
          return [path, declared === undefined ? source : { ...source, declared }]
        })
        return { ...typed, ...Object.fromEntries(kept) } as unknown as Contract<S, K>
      },
      verbs: (params, h): Verbs_ => {
        const chain = chainOf(params)
        return {
          ...p.verbs(params, h, (x, options) => chain(x, steps(), options)),
          query: modelQuery<A, Q, C, O>(p.name, tables.predict, predictChosen, chain),
        }
      },
    },
    hyper,
  )
  /** A fitted value of the base with the fit's observed channels and the queries of the predict choice. */
  const finish = (
    fitted: IterativeFitted<P, Verbs_>,
    observed: Readonly<Record<string, unknown>>,
  ): ObservableFitted<P, V, A, F, Q, FC, C, O> =>
    answeringFitted(
      fitted,
      observed,
      p.name,
      tables.predict,
      predictChosen,
      chainOf(fitted.params),
    ) as ObservableFitted<P, V, A, F, Q, FC, C, O>
  const withLogs = <T extends { readonly logs?: unknown }>(options: T): T =>
    options.logs === undefined && chosen.names.length > 0
      ? // A member (or `explain: false`) records no curves; what is switched on is recorded all the same.
        { ...options, logs: chosenOnly(options as FitOptions) ? chosen.logs : recorded }
      : options
  return {
    ...base,
    channels: channelListing(tables),
    probes: { ...paramsProbeInfo(), ...kindProbeInfo(p.kind), ...probeInfo(p.probes ?? {}) },
    withObservables: (next: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> }) =>
      observable(p, hyper, next),
    fit: (data: LearnData, options: FitOptions = {}) => {
      const given: FitOptions = withLogs(options)
      const fitted = base.fit(data, given)
      const logs = chosen.readUnder(given.logs ?? recorded)
      return finish(fitted, observedOn(fitted.run, tables.fit, chosen.names, logs))
    },
    revive: (params: Json) => finish(base.revive(params), observedOn(EMPTY_RUN, tables.fit, chosen.names, 'off')),
    with: (changes: Partial<H>) => observable(p, estimatorOptions(p.name, hyper, changes, p.update), choices),
    session: (data: LearnData, options: IterativeSessionOptions<IterativePath<K>> = {}) => {
      const given = withLogs(options)
      const logs = chosen.readUnder((given.logs ?? recorded) as Subscription)
      return answeringSession(base.session(data, given), (fitted, tape) =>
        finish(fitted as IterativeFitted<P, Verbs_>, observedOn(tape, tables.fit, chosen.names, logs)),
      )
    },
  } as unknown as ObservableEstimator<H, S, P, V, K, A, F, Q, FC, C, O, R>
}
