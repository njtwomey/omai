/**
 * The one way to open a run outside an algorithm: `openRun` for a call that writes its own events (under the caller's
 * run, or on a tracer), and `channelRun` for a run that writes the channels of a table on a tape of its own, as a fit or a
 * query of a model does, nested under the caller's run when it is given one. Both take the caller's run as `parent`, so a
 * composite and its parts make one tree of runs.
 */

import type { Json } from '../base/index.ts'
import { relay } from './_relay.ts'
import { type ChannelSources, type ChannelWriter, channelSources, channelWriter } from './channels.ts'
import { contractSchema, Log, resolve, type Subscription } from './contract.ts'
import type { EndEvent, Run, RunStatus } from './events.ts'
import { gated, type LogContext, logContext, scheduler } from './logging.ts'
import type { TracePolicy } from './policy.ts'
import type { ChannelTable } from './shapes.ts'
import type { Span, TimingChoice } from './timing.ts'
import { nullTracer, type RunHandle, type RunInfo, recorder, startRun, type Tracer } from './tracer.ts'

/** Where a call writes its run: the caller's run to nest under, else a tracer, with the policy to record under. */
export interface TraceTarget {
  readonly tracer?: Tracer
  readonly policy?: TracePolicy
  readonly parent?: RunHandle
}

/**
 * Open the run of a call: a child of the caller's run when there is one, else a run on the tracer (none: a run that
 * records nothing, for a step context that needs a handle). The policy, when given, is the run's.
 *
 * @param target - The caller's run, or the tracer, and the policy.
 * @param info - The run's name, seed, configuration and schema.
 * @returns The run handle.
 * @concept tracing
 * @index function Open the run of a call, under the caller's run or on a tracer.
 * @example
 * ```ts
 * import { openRun, recorder, startRun } from 'omai-engine/trace'
 * const rec = recorder()
 * const outer = startRun(rec, { name: 'outer', seed: 0, config: {} })
 * openRun({ parent: outer }, { name: 'part', seed: null, config: {} }).runId // => 'outer:0/part#1'
 * openRun({}, { name: 'quiet', seed: null, config: {} }).enabled // => false
 * ```
 */
export function openRun(target: TraceTarget, info: Omit<RunInfo, 'parent' | 'policy'>): RunHandle {
  const own = target.policy === undefined ? info : { ...info, policy: target.policy }
  return target.parent !== undefined ? target.parent.child(own) : startRun(target.tracer ?? nullTracer, own)
}

/** Options of {@link channelRun}. */
export interface ChannelRunOptions {
  /** The caller's run: the run is recorded under it as well, as a child (see `RunHandle.adopt`). */
  readonly parent?: RunHandle
  /**
   * What the runs inside this one keep (an inner solve, the fit of a part): with a policy, they are recorded whole, under
   * their own ids; with `off`, nothing of them. Without it an inner solve shares this run's subscription, so its `run`
   * and `end` are kept and what it reports under this run's own paths; a fit with a tape of its own (adopted) is kept
   * as its own subscription recorded it.
   */
  readonly inner?: TracePolicy | 'off'
  /** Time the run on the `timing` channel with the caller's clock. */
  readonly timing?: TimingChoice
  /** The run's configuration (default none). */
  readonly config?: Json
}

/** A run that writes the channels of a table on its own tape. */
export interface ChannelRun<V> {
  /** The run, to pass on as `parent` to what runs inside it. */
  readonly handle: RunHandle
  /** The writer of the table at step `t`: a channel is computed only when it is subscribed and due. */
  at(t: number): ChannelWriter<V>
  /** The log context at step `t`, for what is not a channel of the table (a timing record). */
  context(t: number): LogContext
  /** Whether a channel is subscribed. */
  wants(name: string): boolean
  /** Time a part of the run on the `timing` channel (untimed without a clock). */
  readonly span: Span
  /** End the run (default `completed` after one step) and return its tape. */
  end(status?: RunStatus, steps?: number, reason?: string): Run
  /** The ends of the runs directly under this one so far (an inner solver's, a part's), in the order they ended. */
  inner(): readonly EndEvent[]
  /** End the run as `failed` with the error's message and return its tape (the error is the caller's to rethrow). */
  fail(error: unknown, steps?: number): Run
}

/**
 * A run that writes the channels of a table on a tape of its own: the fit of a one-call model, a query. It always has its
 * `run` and `end` events, whatever is subscribed, so a tape says that the call ran and how it ended; the channels are
 * written through the table's writer (a family one path per name, a message channel as a message), each only when it is
 * subscribed. With a `parent` the same events reach the caller's run, as a child of it.
 *
 * @param name - The run's name (`<model>/fit`, `<model>/query`).
 * @param table - The channels it may write.
 * @param logs - What to keep: `all`, a subscription by name, or `off` (and `defaults`): the run and its end only.
 * @param options - The caller's run, what the runs inside keep, a clock, the configuration.
 * @returns The run.
 * @concept log-contract
 * @index function Record a run that writes a channel table on a tape of its own.
 * @example
 * ```ts
 * import { type ChannelTable, channelRun, metricSeries, type RealSteps, stepChannels } from 'omai-engine/trace'
 * const table: ChannelTable<{ 'fit/mean': RealSteps }> = { 'fit/mean': stepChannels.real('the mean') }
 * const tape = channelRun('mean/fit', table, 'all')
 * tape.at(0)('fit/mean', () => 2)
 * const run = tape.end('converged', 1, 'closed form')
 * metricSeries(run, 'fit/mean').values // => [2]
 * run.events.map((e) => e.type) // => ['run', 'metric', 'end']
 * ```
 */
export function channelRun<V>(
  name: string,
  table: ChannelTable<V>,
  logs: Subscription,
  options: ChannelRunOptions = {},
): ChannelRun<V> {
  const { timing, inner } = options
  const asked: Subscription = typeof logs === 'string' ? (logs === 'all' ? 'all' : {}) : logs
  // The standard timing channel is on the run only when a clock times it.
  const sources: Readonly<Record<string, ChannelSources<string>[string]>> = channelSources(table)
  const { timing: _untimed, ...untimed } = sources
  const contract = timing === undefined ? untimed : sources
  let subscription: Subscription = asked
  if (timing !== undefined) {
    const { clock: _clock, ...thinned } = timing
    const rest = asked === 'all' ? Object.fromEntries(Object.keys(contract).map((path) => [path, Log()])) : asked
    subscription = { ...(rest as object), timing: Log({ ...thinned, detail: 'full' }) } as Subscription
  }
  const resolved = resolve(contract, subscription as never)
  const sched = scheduler(resolved)
  const rec = recorder()
  const keepsInner = inner !== undefined && inner !== 'off'
  const handle = startRun(gated(relay(rec, options.parent?.adopt(name)), resolved, sched, { inner: keepsInner }), {
    name,
    seed: null,
    config: options.config ?? {},
    schema: contractSchema(contract),
    policy: inner === undefined ? resolved.policy : { ...resolved.policy, inner },
  })
  const control = { stop: () => {}, ...(timing === undefined ? {} : { clock: timing.clock }) }
  const context = (t: number): LogContext => logContext(handle, resolved, sched, t, control)
  const tape = (): Run => ({ schema: 'omai.run/1', events: rec.events })
  return {
    handle,
    at: (t) => channelWriter(context(t), table as unknown as ChannelTable<Record<string, unknown>>) as ChannelWriter<V>,
    context,
    wants: (path) => sched.entry(path) !== undefined,
    span: context(0).span,
    end: (status = 'completed', steps = 1, reason) => {
      handle.end(status, steps, {}, reason)
      return tape()
    },
    inner: () => {
      const under = new Set(rec.events.flatMap((e) => (e.type === 'run' && e.parent === handle.runId ? [e.runId] : [])))
      return rec.events.filter((e): e is EndEvent => e.type === 'end' && under.has(e.runId))
    },
    fail: (error, steps = 0) => {
      handle.end('failed', steps, {}, error instanceof Error ? error.message : String(error))
      return tape()
    },
  }
}
