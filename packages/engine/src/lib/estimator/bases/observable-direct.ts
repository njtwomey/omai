/**
 * The typed observable surface for estimators that fit in one call, with and without exposition records: the same `channels`, `withObservables`, `observed`, `run` and `query` as the iterative observable base, over the same
 * queries. There is no algorithm to log for them, so the fit writes what it has to report through a {@link FitReport},
 * on a tape of its own. A fit with nothing to report declares an empty table.
 *
 * @index structure Observable surface for one-call estimators: typed, opt-in channels.
 */

import type { Json } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import type { Explained } from '../../exposition/index.ts'
import type { Space } from '../../space/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type Config,
  channelLogs,
  type Method,
  observedOn,
  type Run,
  type StandardChannels,
  steps,
} from '../../trace/index.ts'
import { bareEstimator } from '../_estimator.ts'
import type {
  Estimator,
  EstimatorKind,
  FitOptions,
  Fitted,
  FittedFacts,
  Hyper,
  LearnData,
  Verbs,
} from '../estimator.ts'
import { type ExplainedFit, withInputRows } from '../explained.ts'
import { estimatorOptions } from '../options.ts'
import type { OneCallState } from './_one-call.ts'
import { type OneCallFit, type OneCallPath, type OneCallSession, oneCallMethod, oneCallSession } from './_one-call.ts'
import type { IterativeSessionOptions } from './iterative.ts'

export type { OneCallPath, OneCallSession, OneCallState } from './_one-call.ts'

import type {
  Chain,
  ChannelListing,
  FitReport,
  ModelChannels,
  NoChannels,
  ObservableFitOptions,
  ObservableValue,
  PredictChain,
  WrittenChoices,
} from './observable.ts'
import {
  answeringFitted,
  cachedByParams,
  channelListing,
  EMPTY_RUN,
  fitChoice,
  fitTape,
  withStandardChannels,
} from './observed.ts'

/** What a particular declares over the direct observable surface. */
export interface DirectParticular<H extends Hyper, P extends Json, V extends Verbs & FittedFacts, A, F, Q, O = never> {
  readonly name: string
  readonly kind: EstimatorKind
  /** The hyperparameters, with their defaults. */
  readonly defaults: H
  /** The tunable hyperparameters, given the current ones. */
  readonly hyperSpace?: (hyper: H) => Space
  /** Apply hyperparameter changes (default: a shallow merge). */
  update?(hyper: H, changes: Readonly<Record<string, unknown>>): H
  /** What a fit and a query can report. */
  readonly channels: ModelChannels<F, Q>
  /** Learn the parameters, reporting what the fit channels declare. */
  fit(data: LearnData, hyper: H, options: FitOptions, report: FitReport<F>): P
  /** Prediction from fitted parameters, described once: the answers and each predict channel as steps over `x`. */
  chain(params: P, hyper: H): Chain<A, Q, O>
  /** The plain verbs, reading the chain. */
  verbs(params: P, hyper: H, chain: (x: TensorLike, options?: O) => PredictChain<A, Q>): V
  /** The transform of the training data, when it is not `transform(data.x)` (cross-fitting). */
  fitTransform?(fitted: Fitted<P> & V, data: LearnData): Tensor
}

/** A {@link DirectParticular} whose fit also returns exposition records. */
export interface ExplainedDirectParticular<
  H extends Hyper,
  P extends Json,
  V extends Verbs & FittedFacts,
  A,
  F,
  Q,
  O = never,
> extends Omit<DirectParticular<H, P, V, A, F, Q, O>, 'fit'> {
  fit(data: LearnData, hyper: H, options: FitOptions, report: FitReport<F>): ExplainedFit<P>
}

/** A fitted value of the direct surface: the fitted estimator and the tape of its fit. */
export type DirectValue<P extends Json, V> = Fitted<P> & V & { readonly run: Run }

/** A {@link DirectValue} with its exposition records. */
export type ExplainedValue<P extends Json, V> = Explained<Fitted<P> & V> & { readonly run: Run }

/**
 * A one-call estimator with observables: `B` is its fitted value, `F` and `Q` the model's channels, `FC` and `C` those
 * switched on, `O` the options of its verbs.
 */
export interface ObservableDirectEstimator<
  H extends Hyper,
  B extends Fitted,
  A,
  F,
  Q,
  FC = NoChannels,
  C = NoChannels,
  O = never,
> extends Estimator<H, ObservableValue<B, A, F, Q, FC, C, O>> {
  /** What this model can report, by phase and name. */
  readonly channels: ChannelListing<F & StandardChannels, Q & StandardChannels>
  /** The same estimator with these channels switched on and every other off: a new model. */
  withObservables<
    const U extends ChannelChoices<F & StandardChannels> = NoChannels,
    const W extends ChannelChoices<Q & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, F & StandardChannels>
    readonly predict?: WrittenChoices<W, Q & StandardChannels>
  }): ObservableDirectEstimator<H, B, A, F, Q, U, W, O>
  fit(data: LearnData, options?: ObservableFitOptions<F, never>): ObservableValue<B, A, F, Q, FC, C, O>
  revive(params: Json): ObservableValue<B, A, F, Q, FC, C, O>
  with(changes: Readonly<Record<string, unknown>>): ObservableDirectEstimator<H, B, A, F, Q, FC, C, O>
  /**
   * The method of the fit on a dataset: one step, the fit, drawing from the key a fit given no options would use (to
   * drive as a session, or to read its contract).
   */
  method(data: LearnData): Method<OneCallState, Config, OneCallPath<F & StandardChannels>>
  /**
   * A session of the fit: one step, which is the fit, its tape under the session's run. Advanced, it ends as the fit
   * ends, and `fittedAt(1)` is the value `fit(data)` gives with the same key.
   */
  session(
    data: LearnData,
    options?: IterativeSessionOptions<OneCallPath<F & StandardChannels>>,
  ): OneCallSession<ObservableValue<B, A, F, Q, FC, C, O>, OneCallPath<F & StandardChannels>>
}

/**
 * The method and the session of a one-call fit, from its fit and the rebuilding of a fitted value: what every direct
 * base gives its estimators.
 */
function oneCallVerbs<V>(spec: OneCallFit<V>): {
  method(data: LearnData): Method<OneCallState, Config, string>
  session(data: LearnData, options?: IterativeSessionOptions): OneCallSession<V>
} {
  return {
    method: (data) => oneCallMethod(spec, data, { key: resolveKey({}, spec.name), logs: spec.defaults }, new WeakMap()),
    session: (data, options = {}) => oneCallSession(spec, data, { ...options, key: resolveKey(options, spec.name) }),
  }
}

/** The parts both kinds of direct estimator share. */
function direct<H extends Hyper, P extends Json, V extends Verbs & FittedFacts, A, F, Q, O>(
  p: ExplainedDirectParticular<H, P, V, A, F, Q, O>,
  hyper: H,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> },
  explained: boolean,
  again: (hyper: H, choices: object) => unknown,
): unknown {
  const tables = withStandardChannels(p.channels)
  type FitChoices = ChannelChoices<F & StandardChannels> | undefined
  type PredictChoices = ChannelChoices<Q & StandardChannels> | undefined
  const predictChosen = choices.predict as unknown as PredictChoices
  const chosen = fitChoice(tables.fit, choices.fit as unknown as FitChoices, p.name)
  // A wrong predict choice is refused here, when the model is made, not at its first query.
  channelLogs(tables.predict, predictChosen, p.name)
  const chainOf = cachedByParams((params: P) => p.chain(params, hyper))
  const base = bareEstimator<H, P, V>(
    {
      name: p.name,
      kind: p.kind,
      ...(p.hyperSpace === undefined ? {} : { hyperSpace: p.hyperSpace }),
      fit: () => {
        throw new Error(`${p.name}: fitted through the observable surface`)
      },
      methods: (params, h) => {
        const chain = chainOf(params)
        return p.verbs(params, h, (x, options) => chain(x, steps(), options))
      },
    },
    hyper,
  )
  const finish = (params: P, run: Run, observed: Readonly<Record<string, unknown>>, extra: object): unknown =>
    answeringFitted(
      { ...base.revive(params), run, ...extra },
      observed,
      p.name,
      tables.predict,
      predictChosen,
      chainOf(params),
    )
  const fit = (data: LearnData, options: FitOptions = {}): unknown => {
    const logs = options.logs ?? chosen.logs
    let fitted: ExplainedFit<P> | undefined
    const run = fitTape<F>(p.name, tables.fit, logs, chosen, options, (report, given) => {
      fitted = p.fit(data, hyper, given, report)
      return fitted
    })
    const { params, exposition } = fitted as ExplainedFit<P>
    const observed = observedOn(run, tables.fit, chosen.names, chosen.readUnder(logs))
    if (!explained) return finish(params, run, observed, {})
    const facts = base.revive(params)
    const records = options.explain === false ? exposition : withInputRows(exposition, data, facts.classes, facts.kind)
    return finish(params, run, observed, { exposition: records })
  }
  const crossFit = p.fitTransform
  const rebuild = (params: Json, run: Run): unknown =>
    finish(
      params as P,
      run,
      observedOn(run, tables.fit, chosen.names, chosen.readUnder(chosen.logs)),
      explained ? { exposition: [] } : {},
    )
  const stepped = oneCallVerbs<unknown>({
    name: p.name,
    kind: p.kind,
    table: tables.fit as unknown as ChannelTable<StandardChannels>,
    defaults: chosen.logs,
    fit: (data, options) => {
      const value = fit(data, options) as Fitted & { readonly run: Run }
      return { value, params: value.params, run: value.run }
    },
    rebuild,
  })
  return {
    ...stepped,
    name: base.name,
    kind: base.kind,
    hyper,
    ...(base.hyperSpace === undefined ? {} : { hyperSpace: base.hyperSpace }),
    channels: channelListing(tables),
    withObservables: (next: object) => again(hyper, next),
    with: (changes: Readonly<Record<string, unknown>>) =>
      again(estimatorOptions(p.name, hyper, changes, p.update), choices),
    ...(crossFit === undefined
      ? {}
      : {
          fitTransform: (data: LearnData, options?: FitOptions) => {
            const fitted = fit(data, options) as Fitted<P> & V
            return { fitted, transformed: crossFit(fitted, data) }
          },
        }),
    fit,
    revive: (params: Json) =>
      finish(
        params as P,
        EMPTY_RUN,
        observedOn(EMPTY_RUN, tables.fit, chosen.names, 'off'),
        explained ? { exposition: [] } : {},
      ),
  }
}

/**
 * A one-call estimator with typed, opt-in channels: `channels`, `withObservables`, `observed` and `query`. The base
 * for a model fitted in one call with something to report; with nothing, `defineEstimator`.
 *
 * @param p - The particular.
 * @param hyper - Its hyperparameters (default the particular's defaults).
 * @param choices - The channels switched on (default none).
 * @returns The estimator.
 * @index function Build a one-call estimator with typed observables.
 * @example
 * ```ts
 * import { observableEstimator } from 'omai-engine/estimator'
 * import { full, item, mean, toFlat } from 'omai-engine/tensor'
 * import { onceChannel, stepChannel, valueTypes } from 'omai-engine/trace'
 * const meanRegressor = observableEstimator({
 *   name: 'mean', kind: 'regressor', defaults: {},
 *   channels: {
 *     fit: { 'solver/mean': stepChannel('the mean', valueTypes.real()) },
 *     predict: { 'query/rows': onceChannel('rows asked about', valueTypes.integer()) },
 *   },
 *   fit: (data, _h, _o, report) => {
 *     const m = item(mean(data.y))
 *     report.at(0)('solver/mean', () => m)
 *     return { mean: m }
 *   },
 *   chain: (p) => (x, step) => {
 *     const rows = step('rows', () => (x as number[][]).length)
 *     return {
 *       answers: { predicted: step('predicted', () => full([rows()], p.mean)) },
 *       channels: { 'query/rows': rows },
 *     }
 *   },
 *   verbs: (_p, _h, chain) => ({ predict: (x) => chain(x).answers.predicted() }),
 * })
 * const fitted = meanRegressor.withObservables({ predict: { 'query/rows': true } }).fit({ x: [[0], [1]], y: [1, 3] })
 * const q = fitted.query([[5]])
 * const seen = [toFlat(q.predicted)[0], q.observed['query/rows']]
 * seen // => [2, 1]
 * ```
 */
export function observableEstimator<H extends Hyper, P extends Json, V extends Verbs & FittedFacts, A, F, Q, O = never>(
  p: DirectParticular<H, P, V, A, F, Q, O>,
  hyper: H = p.defaults,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> } = {},
): ObservableDirectEstimator<H, DirectValue<P, V>, A, F, Q, NoChannels, NoChannels, O> {
  const explained: ExplainedDirectParticular<H, P, V, A, F, Q, O> = {
    ...p,
    fit: (data, h, options, report) => ({ params: p.fit(data, h, options, report), exposition: [] }),
  }
  return direct(explained, hyper, choices, false, (h, next) =>
    observableEstimator(p, h, next),
  ) as ObservableDirectEstimator<H, DirectValue<P, V>, A, F, Q, NoChannels, NoChannels, O>
}

/**
 * A composite: an estimator whose fitted value holds the fitted values of others (a pipeline, a calibrated
 * classifier), so it is built from them and not from its parameters alone. `B` is its fitted value, `A` its answers,
 * `F` what a fit reports and `Q` what a query reports.
 */
export interface CompositeParticular<H extends Hyper, B extends Fitted, A, F, Q> {
  readonly name: string
  readonly kind: EstimatorKind
  readonly hyper: H
  readonly hyperSpace?: Space
  readonly channels: ModelChannels<F, Q>
  /** Fit the parts, writing the fit channels. */
  fit(data: LearnData, options: FitOptions, report: FitReport<F>): B
  /** The fitted value of parameters. */
  revive(params: Json): B
  /** The queries of a fitted value. */
  chain(fitted: B): Chain<A, Q>
  /** The verbs of a fitted value that read the chain, in place of its own. */
  verbs(fitted: B, chain: (x: TensorLike) => PredictChain<A, Q>): Partial<B>
  /** The same composite with other hyperparameters. */
  with(changes: Readonly<Record<string, unknown>>): CompositeParticular<H, B, A, F, Q>
}

/**
 * The observable surface of a composite estimator: `channels`, `withObservables`, `observed` and `query`, over fitted
 * values that keep their parts.
 *
 * @param p - The composite.
 * @param choices - The channels switched on (default none).
 * @returns The estimator.
 * @index function Give a composite estimator typed observables.
 * @example
 * ```ts
 * import { observableComposite } from 'omai-engine/estimator'
 * import { full, toFlat } from 'omai-engine/tensor'
 * import { onceChannel, valueTypes } from 'omai-engine/trace'
 * const rows = (x: unknown) => (x as number[]).length
 * const zero = observableComposite({
 *   name: 'zero', kind: 'regressor', hyper: {},
 *   channels: { fit: {}, predict: { 'query/rows': onceChannel('rows asked about', valueTypes.integer()) } },
 *   fit: () => ({ estimator: 'zero', kind: 'regressor', params: {} }),
 *   revive: () => ({ estimator: 'zero', kind: 'regressor', params: {} }),
 *   chain: () => (x, step) => ({
 *     answers: { predicted: step('predicted', () => full([rows(x)], 0)) },
 *     channels: { 'query/rows': step('query/rows', () => rows(x)) },
 *   }),
 *   verbs: () => ({}),
 *   with() { return this },
 * })
 * const q = zero.withObservables({ predict: 'all' }).fit({ x: [1, 2] }).query([1, 2, 3])
 * const seen = [toFlat(q.predicted).length, q.observed['query/rows']]
 * seen // => [3, 3]
 * ```
 */
export function observableComposite<H extends Hyper, B extends Fitted, A, F, Q>(
  p: CompositeParticular<H, B, A, F, Q>,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> } = {},
): ObservableDirectEstimator<H, B & { readonly run: Run }, A, F, Q> {
  const tables = withStandardChannels(p.channels)
  type FitChoices = ChannelChoices<F & StandardChannels> | undefined
  type PredictChoices = ChannelChoices<Q & StandardChannels> | undefined
  const predictChosen = choices.predict as unknown as PredictChoices
  const chosen = fitChoice(tables.fit, choices.fit as unknown as FitChoices, p.name)
  channelLogs(tables.predict, predictChosen, p.name)
  const finish = (built: B, run: Run, observed: Readonly<Record<string, unknown>>): unknown => {
    const chain = p.chain(built)
    const verbs = p.verbs(built, (x) => chain(x, steps()))
    return answeringFitted({ ...built, ...verbs, run }, observed, p.name, tables.predict, predictChosen, chain)
  }
  const fit = (data: LearnData, options: FitOptions = {}): unknown => {
    const logs = options.logs ?? chosen.logs
    let built: B | undefined
    const run = fitTape<F>(p.name, tables.fit, logs, chosen, options, (report, given) => {
      built = p.fit(data, given, report)
      return built
    })
    return finish(built as B, run, observedOn(run, tables.fit, chosen.names, chosen.readUnder(logs)))
  }
  const stepped = oneCallVerbs<unknown>({
    name: p.name,
    kind: p.kind,
    table: tables.fit as unknown as ChannelTable<StandardChannels>,
    defaults: chosen.logs,
    fit: (data, options) => {
      const value = fit(data, options) as Fitted & { readonly run: Run }
      return { value, params: value.params, run: value.run }
    },
    rebuild: (params, run) =>
      finish(p.revive(params), run, observedOn(run, tables.fit, chosen.names, chosen.readUnder(chosen.logs))),
  })
  return {
    ...stepped,
    name: p.name,
    kind: p.kind,
    hyper: p.hyper,
    ...(p.hyperSpace === undefined ? {} : { hyperSpace: p.hyperSpace }),
    channels: channelListing(tables),
    withObservables: (next: object) => observableComposite(p, next),
    with: (changes: Readonly<Record<string, unknown>>) =>
      observableComposite(p.with(estimatorOptions(p.name, {}, changes)), choices),
    fit,
    revive: (params: Json) =>
      finish(p.revive(params), EMPTY_RUN, observedOn(EMPTY_RUN, tables.fit, chosen.names, 'off')),
  } as unknown as ObservableDirectEstimator<H, B & { readonly run: Run }, A, F, Q>
}

/**
 * As {@link observableEstimator}, for a fit that returns exposition records with its parameters.
 *
 * @param p - The particular.
 * @param hyper - Its hyperparameters (default the particular's defaults).
 * @param choices - The channels switched on (default none).
 * @returns The estimator.
 * @index function Build a one-call estimator with exposition and typed observables.
 * @example
 * ```ts
 * import { observableExplained } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const zero = observableExplained({
 *   name: 'zero', kind: 'regressor', defaults: {}, channels: { fit: {}, predict: {} },
 *   fit: () => ({ params: {}, exposition: [] }),
 *   chain: () => (x, step) => ({
 *     answers: { predicted: step('predicted', () => full([(x as number[]).length], 0)) },
 *     channels: {},
 *   }),
 *   verbs: (_p, _h, chain) => ({ predict: (x) => chain(x).answers.predicted() }),
 * })
 * zero.fit({ x: [1], y: [0] }).exposition // => []
 * ```
 */
export function observableExplained<H extends Hyper, P extends Json, V extends Verbs & FittedFacts, A, F, Q, O = never>(
  p: ExplainedDirectParticular<H, P, V, A, F, Q, O>,
  hyper: H = p.defaults,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> } = {},
): ObservableDirectEstimator<H, ExplainedValue<P, V>, A, F, Q, NoChannels, NoChannels, O> {
  return direct(p, hyper, choices, true, (h, next) => observableExplained(p, h, next)) as ObservableDirectEstimator<
    H,
    ExplainedValue<P, V>,
    A,
    F,
    Q,
    NoChannels,
    NoChannels,
    O
  >
}
