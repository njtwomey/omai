/**
 * The parts every observable base is built from, public so that a base outside this folder (the trainer base in
 * `nn/trainer`) is built from the same ones: a model's tables with the standard channels and their listing, the split of
 * a fit's choice into its subscription and its clock, the tape of a one-call fit and how it ended (`fitEnd`, the end
 * status rule of a one-call fit), the queries of a model under a choice of predict channels, the fitted value and the
 * session that answer them, and the tape cut at a step.
 */

import type { TensorLike } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type ChannelWriter,
  type Config,
  channelInfo,
  channelLogs,
  channelRun,
  type EndEvent,
  Log,
  type Run,
  type RunHandle,
  type RunStatus,
  readChannel,
  type Session,
  type StandardChannels,
  type Steps,
  type Subscription,
  spans,
  standardChannels,
  steps,
  type TimingChoice,
  type TimingSpan,
  type TracePolicy,
  timingOf,
  untimed,
} from '../../trace/index.ts'
import type { FitOptions, LearnData } from '../estimator.ts'
import type { ChannelListing, FitReport, ModelChannels, PredictChain, Query } from './observable.ts'
import { extendSession } from './session-verbs.ts'

/**
 * The tape of nothing: the run of a fitted value revived from its parameters, or of a query with no channel switched on.
 *
 * @example
 * ```ts
 * import { EMPTY_RUN } from 'omai-engine/estimator'
 * EMPTY_RUN.events.length // => 0
 * ```
 */
export const EMPTY_RUN: Run = { schema: 'omai.run/1', events: [] }

/** A model's own tables with the standard channels beside them ({@link withStandardChannels}). */
export interface ObservedTables<F, Q> {
  readonly fit: ChannelTable<F & StandardChannels>
  readonly predict: ChannelTable<Q & StandardChannels>
}

/**
 * A model's tables with the standard channels (`timing`) beside its own, for the fit and for the predictions.
 *
 * @param channels - The model's own channel tables.
 * @returns The two tables with the standard channels added.
 * @example
 * ```ts
 * import { NOTHING_TO_OBSERVE, withStandardChannels } from 'omai-engine/estimator'
 * Object.keys(withStandardChannels(NOTHING_TO_OBSERVE).fit) // => ['timing']
 * ```
 */
export function withStandardChannels<F, Q>(channels: ModelChannels<F, Q>): ObservedTables<F, Q> {
  return {
    fit: { ...channels.fit, ...standardChannels } as unknown as ChannelTable<F & StandardChannels>,
    predict: { ...channels.predict, ...standardChannels } as unknown as ChannelTable<Q & StandardChannels>,
  }
}

/**
 * What an estimator lists as its `channels`: the description of every channel of its fit and of its predictions.
 *
 * @param tables - The model's tables with the standard channels.
 * @returns The listing, by phase.
 * @example
 * ```ts
 * import { channelListing, NOTHING_TO_OBSERVE, withStandardChannels } from 'omai-engine/estimator'
 * Object.keys(channelListing(withStandardChannels(NOTHING_TO_OBSERVE)).fit) // => ['timing']
 * ```
 */
export function channelListing<F, Q>(
  tables: ObservedTables<F, Q>,
): ChannelListing<F & StandardChannels, Q & StandardChannels> {
  return { fit: channelInfo('fit', tables.fit), predict: channelInfo('predict', tables.predict) }
}

/** The choice of a fit: what the subscription asks of the model's channels, the clock, and every name switched on. */
export interface FitChoice {
  readonly logs: Subscription
  readonly timing: TimingChoice | undefined
  readonly names: readonly string[]
  /** The subscription a tape is read under: a timed fit records `timing` whatever `logs` it was given. */
  readUnder(logs: Subscription): Subscription
}

/**
 * The choice of a fit split into what it asks of the model's channels and the clock of the `timing` channel.
 *
 * @param table - The fit's channel table, with the standard channels.
 * @param choices - The channels switched on (`withObservables({ fit })`), or nothing.
 * @param name - The estimator, for the messages.
 * @returns The subscription, the clock and the names switched on.
 * @example
 * ```ts
 * import { fitChoice, NOTHING_TO_OBSERVE, withStandardChannels } from 'omai-engine/estimator'
 * fitChoice(withStandardChannels(NOTHING_TO_OBSERVE).fit, undefined, 'demo').names // => []
 * ```
 */
export function fitChoice<V>(table: ChannelTable<V>, choices: ChannelChoices<V> | undefined, name: string): FitChoice {
  const all = channelLogs(table, choices, name)
  const timing = timingOf(choices as ChannelChoices<StandardChannels> | undefined, name)
  const { timing: _timed, ...logs } = all
  return {
    logs,
    timing,
    names: Object.keys(all),
    readUnder: (asked) => {
      if (timing === undefined || asked === 'all' || asked === 'defaults') return asked
      return { ...(asked === 'off' ? {} : asked), timing: Log() }
    },
  }
}

/**
 * What is kept for each set of parameters, made once: the chain of a fitted value is built on the first query and
 * reused by the next ones, for as long as the parameters live.
 *
 * @param make - What to make from a set of parameters.
 * @returns The same function, made once per parameters object.
 * @example
 * ```ts
 * import { cachedByParams } from 'omai-engine/estimator'
 * const sizeOf = cachedByParams((p: { readonly w: readonly number[] }) => ({ n: p.w.length }))
 * const params = { w: [1, 2, 3] }
 * sizeOf(params) === sizeOf(params) // => true
 * sizeOf(params).n // => 3
 * ```
 */
export function cachedByParams<P, C>(make: (params: P) => C): (params: P) => C {
  const made = new WeakMap<object, C>()
  return (params) => {
    let value = made.get(params as object)
    if (value === undefined) {
      value = make(params)
      made.set(params as object, value)
    }
    return value
  }
}

/**
 * What is prepared from the data and the hyperparameters of a fit, made once: a model's probes are given both at every
 * call, and what they share (the classes and pairs of a classifier, a kernel matrix) is built on the first and reused
 * by the next ones, for as long as the data and the hyperparameters live.
 *
 * @param make - What to make from the data and the hyperparameters.
 * @returns The same function, made once per data and hyperparameters objects.
 * @example
 * ```ts
 * import { cachedByData } from 'omai-engine/estimator'
 * const scaled = cachedByData((_data, h: { readonly scale: number }) => ({ scale: h.scale }))
 * const data = { x: [[0], [1]] }
 * const h = { scale: 2 }
 * scaled(data, h) === scaled(data, h) // => true
 * scaled(data, h).scale // => 2
 * ```
 */
export function cachedByData<H extends object, C>(
  make: (data: LearnData, hyper: H) => C,
): (data: LearnData, hyper: H) => C {
  const made = new WeakMap<object, WeakMap<object, C>>()
  return (data, hyper) => {
    let byHyper = made.get(data)
    if (byHyper === undefined) {
      byHyper = new WeakMap()
      made.set(data, byHyper)
    }
    let value = byHyper.get(hyper)
    if (value === undefined) {
      value = make(data, hyper)
      byHyper.set(hyper, value)
    }
    return value
  }
}

type AnyChain<A, Q, O> = (x: TensorLike, step: Steps, options?: O) => PredictChain<A, Q>

/**
 * The queries of a model under a choice of predict channels: each call runs the chain over its input, records the
 * channels switched on on a tape of its own, and answers with the chain's answers, computed when first read.
 *
 * @param name - The estimator, for the tape and the messages.
 * @param table - The predict channel table, with the standard channels.
 * @param choices - The predict channels switched on, or nothing.
 * @param chain - The steps behind the answers over an input.
 * @returns The query of the model.
 * @example
 * ```ts
 * import { modelQuery, NOTHING_TO_OBSERVE, verbChain, withStandardChannels } from 'omai-engine/estimator'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const chain = verbChain({ predict: (x) => x })
 * const query = modelQuery('demo', withStandardChannels(NOTHING_TO_OBSERVE).predict, undefined, chain)
 * toFlat(query(tensor([[1], [2]])).predicted) // => [1, 2]
 * ```
 */
export function modelQuery<A, Q, C, O>(
  name: string,
  table: ChannelTable<Q & StandardChannels>,
  choices: ChannelChoices<Q & StandardChannels> | undefined,
  chain: AnyChain<A, Q, O>,
): (x: TensorLike, options?: O) => Query<A, Q & StandardChannels, C> {
  const logs = channelLogs(table, choices, name)
  const timing = timingOf(choices as ChannelChoices<StandardChannels> | undefined, name)
  const recorded = Object.keys(logs)
  const names = recorded.filter((channel) => channel !== 'timing')
  return (x, options) => {
    const taken: TimingSpan[] = []
    const span = timing === undefined ? untimed : spans(timing.clock, (record) => taken.push(record))
    const began = timing?.clock()
    const chained = chain(x, steps(span), options)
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
      // Written through the table's writer, as a fit's channels are: a family one path per name, a message as a message.
      const tape = channelRun(`${name}/query`, table, logs, timing === undefined ? {} : { timing })
      const write = tape.at(0) as unknown as ChannelWriter<Readonly<Record<string, unknown>>>
      for (const [i, channel] of names.entries()) {
        observed[channel] = values[i]
        write(channel, () => values[i])
      }
      for (const record of taken) tape.context(0).log('timing', record)
      run = tape.end('completed', 1)
      if (timing !== undefined) observed['timing'] = readChannel(run, standardChannels, 'timing')
    }
    const query = { observed, run }
    for (const [answer, step] of Object.entries(answers))
      Object.defineProperty(query, answer, { enumerable: true, get: step })
    return query as unknown as Query<A, Q & StandardChannels, C>
  }
}

/**
 * Whether a fit keeps only what its estimator's `withObservables` switched on (its run and end always), not the
 * defaults of a fit of its own: a member of a composite (`member`, which `innerFitOptions` sets), or a fit told not to
 * explain itself (`explain: false`).
 *
 * @param options - The options of the fit.
 * @returns `true` for a member or a fit with `explain: false`.
 * @example
 * ```ts
 * import { chosenOnly } from 'omai-engine/estimator'
 * ;[chosenOnly({}), chosenOnly({ member: true }), chosenOnly({ explain: false })] // => [false, true, true]
 * ```
 */
export function chosenOnly(options: Pick<FitOptions, 'explain' | 'member'>): boolean {
  return options.member === true || options.explain === false
}

/**
 * What the runs inside a fit keep, as options to spread: its `inner` as given, else nothing of them when its members
 * are off (`members: 'off'`), else nothing said (they follow the fit's own subscription).
 *
 * @param options - The options of the fit.
 * @returns `{ inner }`, or nothing.
 * @example
 * ```ts
 * import { innerRuns } from 'omai-engine/estimator'
 * ;[innerRuns({}), innerRuns({ members: 'off' })] // => [{}, { inner: 'off' }]
 * ```
 */
export function innerRuns(options: Pick<FitOptions, 'inner' | 'members'>): { readonly inner?: TracePolicy | 'off' } {
  const inner = options.inner ?? (options.members === 'off' ? 'off' : undefined)
  return inner === undefined ? {} : { inner }
}

/**
 * What a fit keeps: what it was asked to (`logs`, else the default, `off` for a member or when `explain` is false),
 * and whatever that is, its run and how it ended: `off` keeps no channel, but a tape.
 *
 * @param options - The options of the fit.
 * @param defaults - What a fit keeps when it is not asked (`defaults`).
 * @returns The subscription of the fit's tape.
 * @example
 * ```ts
 * import { fitLogs } from 'omai-engine/estimator'
 * fitLogs({}) // => 'defaults'
 * fitLogs({ explain: false }) // => {}
 * fitLogs({ member: true }) // => {}
 * ```
 */
export function fitLogs(options: FitOptions, defaults: Subscription = 'defaults'): Subscription {
  const asked = options.logs ?? (chosenOnly(options) ? 'off' : defaults)
  return asked === 'off' ? {} : asked
}

/**
 * The options a fit hands its parts: the fit's own run as their parent; what the fit keeps is its own, not theirs.
 *
 * @param options - The options of the fit.
 * @param parent - The fit's own run.
 * @returns The options of a part.
 * @example
 * ```ts
 * import { NOTHING_TO_OBSERVE, partOptions, withStandardChannels } from 'omai-engine/estimator'
 * import { channelRun } from 'omai-engine/trace'
 * const tape = channelRun('demo/fit', withStandardChannels(NOTHING_TO_OBSERVE).fit, {})
 * Object.keys(partOptions({ logs: 'all', explain: true }, tape.handle)) // => ['explain', 'parent']
 * ```
 */
export function partOptions(options: FitOptions, parent: RunHandle): FitOptions {
  const { logs: _logs, inner: _inner, ...rest } = options
  return { ...rest, parent }
}

/**
 * The tape of one fit: what to report through, and the run once the fit is done. The run is recorded whatever is
 * subscribed (its `run` and `end` at least), under the caller's run when the options name one, and the fit is handed
 * options whose parent is this run, so that what it fits or runs inside nests under it. The run ends as {@link fitEnd}
 * says.
 *
 * @param name - The estimator; the run is `<name>/fit`.
 * @param table - The fit's channel table, with the standard channels.
 * @param logs - What the tape records.
 * @param chosen - The fit's choice (its clock).
 * @param options - The options of the fit.
 * @param fit - The fit, given what to report through and the options of its parts.
 * @returns The run of the fit.
 * @example
 * ```ts
 * import { fitChoice, fitTape, NOTHING_TO_OBSERVE, withStandardChannels } from 'omai-engine/estimator'
 * const table = withStandardChannels(NOTHING_TO_OBSERVE).fit
 * const run = fitTape('demo', table, {}, fitChoice(table, undefined, 'demo'), {}, () => ({ converged: true }))
 * run.events.at(-1)?.type // => 'end'
 * ```
 */
export function fitTape<F>(
  name: string,
  table: ChannelTable<F & StandardChannels>,
  logs: Subscription,
  chosen: FitChoice,
  options: FitOptions,
  fit: (report: FitReport<F>, options: FitOptions) => unknown,
): Run {
  const tape = channelRun(`${name}/fit`, table, logs, {
    ...(options.parent === undefined ? {} : { parent: options.parent }),
    ...innerRuns(options),
    ...(chosen.timing === undefined ? {} : { timing: chosen.timing }),
  })
  let result: unknown
  try {
    result = tape.span('fit', () =>
      fit(
        {
          at: (t) => tape.at(t) as unknown as ChannelWriter<F>,
          wants: (path) => tape.wants(path),
          span: tape.span,
        },
        partOptions(options, tape.handle),
      ),
    )
  } catch (error) {
    tape.fail(error)
    throw error
  }
  const { status, reason } = fitEnd(result, tape.inner())
  return tape.end(status, 1, reason)
}

const ONE_CALL = 'the fit is one call: it has no iterations to record'

/**
 * How a one-call fit ended, for the end of its run: the verdict of its solver when it gives one, so that the tape and the
 * fitted parameters agree, the same rule on every base. A run under the fit that diverged makes the fit diverged.
 * Parameters (the fit's result, or its `params`) that say `converged: true` make it converged, and `converged: false`
 * completed, with the reason its solver stopped; a `status` that is a run status is taken as it is. Anything else is a
 * fit of one call with nothing to say: completed.
 *
 * @param result - What the fit returned.
 * @param inner - The ends of the runs directly under the fit's run.
 * @returns The status and reason of the fit's end.
 * @example
 * ```ts
 * import { fitEnd } from 'omai-engine/estimator'
 * fitEnd({ params: { converged: true } }, []) // => { status: 'converged' }
 * fitEnd({ params: {} }, []).status // => 'completed'
 * ```
 */
export function fitEnd(result: unknown, inner: readonly EndEvent[]): { status: RunStatus; reason?: string } {
  const diverged = inner.find((e) => e.status === 'diverged')
  if (diverged !== undefined)
    return { status: 'diverged', reason: `a run inside the fit diverged: ${diverged.reason ?? 'not finite'}` }
  const params = verdictOf(result)
  const last = inner.at(-1)
  if (params.converged === true)
    return last?.status === 'converged' && last.reason !== undefined
      ? { status: 'converged', reason: last.reason }
      : { status: 'converged' }
  if (params.converged === false) {
    const why = last !== undefined && last.status === 'completed' && last.reason !== undefined ? `: ${last.reason}` : ''
    return { status: 'completed', reason: `the solver stopped before it converged${why}` }
  }
  if (typeof params.status === 'string' && Object.hasOwn(RUN_STATUSES, params.status))
    return { status: params.status as RunStatus, reason: `the fit ended ${params.status}` }
  return { status: 'completed', reason: ONE_CALL }
}

const RUN_STATUSES: Readonly<Record<RunStatus, true>> = {
  completed: true,
  converged: true,
  diverged: true,
  stopped: true,
  failed: true,
}

// The fields of a fit's result that carry its solver's verdict: on the result itself or on its `params`.
function verdictOf(result: unknown): { readonly converged?: unknown; readonly status?: unknown } {
  if (typeof result !== 'object' || result === null) return {}
  const own = result as { readonly converged?: unknown; readonly status?: unknown; readonly params?: unknown }
  if (own.converged !== undefined || own.status !== undefined) return own
  return typeof own.params === 'object' && own.params !== null
    ? (own.params as { converged?: unknown; status?: unknown })
    : {}
}

/**
 * The tape as it stood at step `t`: the records of the steps up to it, gathered when first read. The header stays. The
 * end of the run is there only if the run had ended by `t` (it ran no more steps than that), and an event with no step
 * of its own, an episode, only if it was written before the first record of a later step.
 *
 * @param run - The whole tape.
 * @param t - The step.
 * @returns The tape up to step `t`.
 * @example
 * ```ts
 * import { tapeUpTo } from 'omai-engine/estimator'
 * import { kMeans } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * const run = kMeans({ nClusters: 1, nInit: 1 }).fit({ x: [[0], [1]] }, { key: key(0) }).run
 * tapeUpTo(run, 0).events.some((e) => e.type === 'end') // => false
 * ```
 */
export function tapeUpTo(run: Run, t: number): Run {
  let events: Run['events'] | undefined
  return {
    schema: run.schema,
    get events() {
      if (events === undefined) {
        const cut = run.events.findIndex((e) => 'step' in e && e.step > t)
        events = run.events.filter((e, i) => {
          if ('step' in e) return e.step <= t
          if (e.type === 'end') return e.steps <= t
          return e.type === 'run' || cut < 0 || i < cut
        })
      }
      return events
    },
  }
}

/**
 * A session whose model at a step answers as a fitted one does: `answer` makes it from the verbs there and the tape up
 * to that step. Its forks answer the same way, from their own tapes.
 *
 * @param s - The session.
 * @param answer - The fitted value at a step, from the verbs there and the tape up to it.
 * @returns The session, whose `fittedAt` answers.
 * @example
 * ```ts
 * import { answeringSession } from 'omai-engine/estimator'
 * import { kMeans } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * const s = kMeans({ nClusters: 2, nInit: 1 }).session({ x: [[0], [1], [9], [10]] }, { key: key(0) })
 * s.advance()
 * const labelled = answeringSession(s, (fitted, tape) => ({ ...fitted, events: tape.events.length }))
 * typeof (labelled.fittedAt(1) as { events: number }).events // => 'number'
 * ```
 */
export function answeringSession<X extends { run(): Run; fittedAt(t: number): object }>(
  s: X,
  answer: (fitted: object, tape: Run) => unknown,
): X {
  return extendSession(s as unknown as Session<unknown, Config, string>, (inner) => ({
    fittedAt: (t: number): unknown => answer((inner as unknown as X).fittedAt(t), tapeUpTo(inner.run(), t)),
  })) as unknown as X
}

/**
 * A fitted value with its observed fit channels, its queries (`query`, through {@link modelQuery}), and
 * `withObservables` over the predict ones.
 *
 * @param fitted - The fitted value.
 * @param observed - What the fit observed.
 * @param name - The estimator.
 * @param table - The predict channel table, with the standard channels.
 * @param choices - The predict channels switched on, or nothing.
 * @param chain - The steps behind the answers over an input.
 * @returns The fitted value that answers queries.
 * @example
 * ```ts
 * import { answeringFitted, NOTHING_TO_OBSERVE, verbChain, withStandardChannels } from 'omai-engine/estimator'
 * import { type Tensor, tensor, toFlat } from 'omai-engine/tensor'
 * const predict = withStandardChannels(NOTHING_TO_OBSERVE).predict
 * const fitted = answeringFitted({}, {}, 'demo', predict, undefined, verbChain({ predict: (x) => x })) as {
 *   query(x: Tensor): { predicted: Tensor }
 * }
 * toFlat(fitted.query(tensor([[3]])).predicted) // => [3]
 * ```
 */
export function answeringFitted<A, Q, O>(
  fitted: object,
  observed: Readonly<Record<string, unknown>>,
  name: string,
  table: ChannelTable<Q & StandardChannels>,
  choices: ChannelChoices<Q & StandardChannels> | undefined,
  chain: AnyChain<A, Q, O>,
): unknown {
  return {
    ...fitted,
    observed,
    query: modelQuery(name, table, choices, chain),
    withObservables: (next: { readonly predict?: ChannelChoices<Q & StandardChannels> }) =>
      answeringFitted(fitted, observed, name, table, next.predict, chain),
  }
}
