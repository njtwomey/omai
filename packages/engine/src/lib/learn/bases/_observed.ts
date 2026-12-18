/**
 * What the observable bases share: the listing of a model's channels, the split of a fit's choice into its subscription
 * and its clock, the queries of a model under a choice of predict channels, and the fitted value that answers them.
 */

import type { TensorLike } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelDecl,
  type ChannelTable,
  type Config,
  type Contract,
  channelInfo,
  channelLogs,
  channelSources,
  channelWriter,
  contractSchema,
  gated,
  Log,
  logContext,
  logged,
  type Run,
  readChannel,
  recorder,
  resolve,
  type Session,
  type StandardChannels,
  type Steps,
  type Subscription,
  scheduler,
  spans,
  standardChannels,
  startRun,
  steps,
  type TimingChoice,
  type TimingSpan,
  timingOf,
  untimed,
} from '../../trace/index.ts'
import { extendSession } from './_session.ts'
import type { ChannelListing, FitReport, ModelChannels, PredictChain, Query } from './observable.ts'

export const EMPTY_RUN: Run = { schema: 'omai.run/1', events: [] }

/** A model's own tables with the standard channels beside them. */
export interface Tables<F, Q> {
  readonly fit: ChannelTable<F & StandardChannels>
  readonly predict: ChannelTable<Q & StandardChannels>
}

export function withStandard<F, Q>(channels: ModelChannels<F, Q>): Tables<F, Q> {
  return {
    fit: { ...channels.fit, ...standardChannels } as unknown as ChannelTable<F & StandardChannels>,
    predict: { ...channels.predict, ...standardChannels } as unknown as ChannelTable<Q & StandardChannels>,
  }
}

export function listing<F, Q>(tables: Tables<F, Q>): ChannelListing<F & StandardChannels, Q & StandardChannels> {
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

/** What is kept for each set of parameters, made once. */
export function cached<P, C>(make: (params: P) => C): (params: P) => C {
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

type AnyChain<A, Q, O> = (x: TensorLike, step: Steps, options?: O) => PredictChain<A, Q>

/** The queries of a model under a choice of predict channels. */
export function queries<A, Q, C, O>(
  name: string,
  table: ChannelTable<Q & StandardChannels>,
  choices: ChannelChoices<Q & StandardChannels> | undefined,
  chain: AnyChain<A, Q, O>,
): (x: TensorLike, options?: O) => Query<A, Q & StandardChannels, C> {
  const logs = channelLogs(table, choices, name)
  const timing = timingOf(choices as ChannelChoices<StandardChannels> | undefined, name)
  const recorded = Object.keys(logs)
  const names = recorded.filter((channel) => channel !== 'timing')
  const declared = table as Readonly<Record<string, ChannelDecl>>
  const contract = channelSources(table) as Contract<never>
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

/** The tape of one fit: what to report through, and the run once the fit is done. */
export function fitTape<F>(
  name: string,
  table: ChannelTable<F & StandardChannels>,
  logs: Subscription,
  chosen: FitChoice,
  fit: (report: FitReport<F>) => void,
): Run {
  const { timing } = chosen
  const asked: Subscription = typeof logs === 'string' ? (logs === 'all' ? 'all' : {}) : logs
  if (timing === undefined && asked !== 'all' && Object.keys(asked).length === 0) {
    fit({ at: () => () => {}, wants: () => false, span: untimed })
    return EMPTY_RUN
  }
  const contract = channelSources(table)
  let subscription: Subscription = asked
  if (timing !== undefined) {
    const { clock: _clock, ...thinned } = timing
    const rest = asked === 'all' ? Object.fromEntries(Object.keys(contract).map((path) => [path, Log()])) : asked
    subscription = { ...(rest as object), timing: Log({ ...thinned, detail: 'full' }) } as Subscription
  }
  const resolved = resolve(contract, subscription as never)
  const sched = scheduler(resolved)
  const rec = recorder()
  const handle = startRun(gated(rec, resolved, sched), {
    name: `${name}/fit`,
    seed: null,
    config: {},
    schema: contractSchema(contract),
    policy: resolved.policy,
  })
  const control = { stop: () => {}, ...(timing === undefined ? {} : { clock: timing.clock }) }
  const context = (t: number) => logContext(handle, resolved, sched, t, control)
  context(0).span('fit', () =>
    fit({
      at: (t) => channelWriter(context(t), table as unknown as ChannelTable<F>),
      wants: (name) => sched.entry(name) !== undefined,
      span: context(0).span,
    }),
  )
  handle.end('completed', 1)
  return { schema: 'omai.run/1', events: rec.events }
}

/**
 * The tape as it stood at step `t`: the records of the steps up to it, gathered when first read. The header stays. The
 * end of the run is there only if the run had ended by `t` (it ran no more steps than that), and an event with no step
 * of its own, an episode, only if it was written before the first record of a later step.
 */
export function upTo(run: Run, t: number): Run {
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
 */
export function answeringSession<X extends { run(): Run; fittedAt(t: number): object }>(
  s: X,
  answer: (fitted: object, tape: Run) => unknown,
): X {
  return extendSession(s as unknown as Session<unknown, Config, string>, (inner) => ({
    fittedAt: (t: number): unknown => answer((inner as unknown as X).fittedAt(t), upTo(inner.run(), t)),
  })) as unknown as X
}

/** A fitted value with its observed fit channels, its queries, and `withObservables` over the predict ones. */
export function answering<A, Q, O>(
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
    query: queries(name, table, choices, chain),
    withObservables: (next: { readonly predict?: ChannelChoices<Q & StandardChannels> }) =>
      answering(fitted, observed, name, table, next.predict, chain),
  }
}
