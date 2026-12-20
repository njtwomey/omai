/**
 * The session of a fit of one call: a session of one step, whose step is the fit. The fit runs as `fit` runs it, on a
 * tape of its own (its channels at its own steps, the runs of its solvers and parts under it), and that tape is put
 * under the session's run at its one step; the session ends as the fit did. Its state holds the parameters, the fit's
 * tape and how it ended, so a session sought or forked gives the fitted value `fit` gives. The randomness of the fit is
 * drawn from the session's key, as `fit` draws it from its key: `session(data, { key }).advance()` ends at
 * `fit(data, { key })`, and a fork on another seed fits again on the same draws (they belong to the start).
 */

import type { Json } from '../../base/index.ts'
import { OmaiError } from '../../base/index.ts'
import { dict } from '../../space/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Config,
  type Contract,
  channelSources,
  type DerivedSource,
  dataCard,
  defineMethod,
  derived,
  type EndEvent,
  type ForkOptions,
  type Method,
  type Run,
  type RunStatus,
  type Session,
  type StandardChannels,
  type Subscription,
  session,
} from '../../trace/index.ts'
import type { EstimatorKind, FitOptions, Fitted, LearnData } from '../estimator.ts'
import type { IterativeSessionOptions } from './iterative.ts'
import { type KindPath, kindProbes } from './kinds.ts'
import { chosenOnly, innerRuns } from './observed.ts'
import { extendSession, type PassedSessionOptions, passedSessionOptions } from './session-verbs.ts'

/** The state of a one-call session: nothing before its step; the parameters, the fit's tape and its end after. */
export interface OneCallState {
  /** The fitted parameters, `null` before the fit. */
  readonly params: Json | null
  /** The fit's own tape. */
  readonly run?: Run
  /** How the fit ended. */
  readonly status?: RunStatus
  /** Why, in words. */
  readonly reason?: string
}

/** The paths of a one-call session: the fit's channels, the parameters and the kind's probes. */
export type OneCallPath<F = unknown> = (keyof F & string) | 'model/params' | KindPath

/**
 * A session of a one-call fit: the session's verbs, and the fitted value once its one step is taken. Its forks are
 * one-call sessions too.
 */
export interface OneCallSession<V, K extends string = string> extends Omit<Session<OneCallState, Config, K>, 'fork'> {
  /** The fitted value at step `t`: at 1, the value `fit` gives; there is no model before the fit (step 0). */
  fittedAt(t: number): V
  fork(t: number, options?: ForkOptions<OneCallState, K>): OneCallSession<V, K>
}

/** What a base gives to make the session of its one-call fit. */
export interface OneCallFit<V> {
  readonly name: string
  readonly kind: EstimatorKind
  /** The fit's channel table: the paths a session may subscribe, written on the fit's own tape. */
  readonly table: ChannelTable<StandardChannels>
  /** What the fit records when the session is given no `logs` (the channels switched on). */
  readonly defaults: Subscription
  /**
   * Fit, as `fit` does (on a tape of its own, under `options.parent`): the value `fit` returns, its parameters as
   * plain JSON and its tape.
   */
  fit(data: LearnData, options: FitOptions): { readonly value: V; readonly params: Json; readonly run: Run }
  /** The fitted value of a state whose fit this session did not keep (one sought or forked): from its parameters and tape. */
  rebuild(params: Json, run: Run): V
}

// The end of a tape's own run.
function endOf(run: Run): EndEvent | undefined {
  const root = run.events.find((e) => e.type === 'run' && e.parent === undefined)
  return run.events.find((e): e is EndEvent => e.type === 'end' && e.runId === root?.runId)
}

/** What a subscription of the session asks of the fit's tape: the fit's own paths of it. */
function fitSubscription(logs: Subscription, table: object, defaults: Subscription): Subscription {
  if (logs === 'defaults') return defaults
  if (typeof logs === 'string') return logs
  return Object.fromEntries(Object.entries(logs).filter(([path]) => Object.hasOwn(table, path))) as Subscription
}

/**
 * The method of a one-call fit over a dataset: one step, the fit, with `key` the key it draws from and `options`
 * the rest of the fit's options (what it records, what the runs inside it keep).
 */
export function oneCallMethod<V>(
  spec: OneCallFit<V>,
  data: LearnData,
  options: FitOptions,
  kept: WeakMap<OneCallState, V>,
): Method<OneCallState, Config, string> {
  const fitted = (s: OneCallState): Fitted => {
    if (s.params === null) throw new OmaiError('value', `${spec.name}: there is no model before the fit`)
    const value = kept.get(s) ?? spec.rebuild(s.params, s.run ?? { schema: 'omai.run/1', events: [] })
    return value as unknown as Fitted
  }
  const { timing: _timing, ...sources } = channelSources(spec.table) as Readonly<Record<string, unknown>>
  // Before the fit (step 0) there is no model: the probes of the kind write nothing there. Nor do they where the
  // kind's verb does not read the training rows (an encoder of targets, a coder over a dictionary of its own).
  const probe =
    (source: DerivedSource<OneCallState>) =>
    (s: OneCallState, args?: Json): Json | undefined => {
      if (s.params === null) return undefined
      try {
        return source.compute(s, args) as Json
      } catch (e) {
        if (e instanceof OmaiError) return undefined
        throw e
      }
    }
  const probes = Object.fromEntries(
    Object.entries(kindProbes<OneCallState>(spec.kind, { data, fitted })).map(([path, source]) => [
      path,
      { ...source, compute: probe(source) },
    ]),
  )
  const contract = {
    ...sources,
    'model/params': derived<OneCallState>({
      description: 'the fitted parameters at this step',
      compute: (s) => (s.params ?? undefined) as Json,
    }),
    ...probes,
  } as unknown as Contract<OneCallState, string>
  return defineMethod<OneCallState, Config, string>({
    name: spec.name,
    config: dict({}),
    data: dataCard(data),
    oneCall: true,
    make: (): Algorithm<OneCallState> => ({
      name: spec.name,
      config: {},
      init: () => ({ params: null }),
      step: (s, ctx) => {
        if (s.params !== null) return s
        const { value, params, run } = spec.fit(data, { ...options, parent: ctx.run })
        const end = endOf(run)
        const next: OneCallState = {
          params,
          run,
          status: end?.status ?? 'completed',
          ...(end?.reason === undefined ? {} : { reason: end.reason }),
        }
        kept.set(next, value)
        return next
      },
      done: (s) => (s.params === null ? undefined : s.status),
      reason: (s) => s.reason,
    }),
    contract,
  })
}

/**
 * A session of a one-call fit over a dataset, under the session options of the iterative base.
 *
 * @param spec - The fit.
 * @param data - The dataset.
 * @param options - The session's options; `key` is the key the fit draws from.
 * @returns The session, with `fittedAt`.
 */
export function oneCallSession<V>(
  spec: OneCallFit<V>,
  data: LearnData,
  options: IterativeSessionOptions & { readonly key: NonNullable<FitOptions['key']> },
): OneCallSession<V> {
  const { logs, mode, steps, explain, key } = options
  const { inner } = innerRuns(options)
  const asked: Subscription = (logs as Subscription | undefined) ?? (chosenOnly(options) ? 'off' : 'defaults')
  const kept = new WeakMap<OneCallState, V>()
  const fitOptions: FitOptions = {
    key,
    logs: fitSubscription(asked, spec.table, spec.defaults),
    ...(explain === undefined ? {} : { explain }),
    ...(inner === undefined ? {} : { inner }),
  }
  const method = oneCallMethod(spec, data, fitOptions, kept)
  // Every option the caller gave is passed on; the base fills in what was left out.
  const s = session(method, {
    ...(passedSessionOptions(options) as PassedSessionOptions<OneCallState>),
    key,
    logs: asked === 'defaults' ? spec.defaults : asked,
    mode: mode ?? 'live',
    steps: steps ?? 1,
    ...(inner === undefined ? {} : { inner }),
  })
  return extendSession(s, (inner_) => ({
    fittedAt: (t: number): V => {
      const state = inner_.stateAt(t)
      if (state.params === null) throw new OmaiError('value', `${spec.name}: there is no model before the fit (step 0)`)
      return kept.get(state) ?? spec.rebuild(state.params, state.run ?? { schema: 'omai.run/1', events: [] })
    },
  })) as unknown as OneCallSession<V>
}
