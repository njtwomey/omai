/**
 * Methods and sessions: a `Method` declares how to build a run from its configuration and what can be known about it
 * (its contract), and a `Session` is a method running or run: the tape plus the verbs to advance it eagerly or live,
 * seek any recorded step, fork from one, probe a derived path at any step and export the tape. Eager against live is
 * the session's business: the same tape and the same numbers either way.
 *
 * @index structure Methods and sessions: drive, seek and fork a run step by step.
 */

import { type Json, OmaiError, unknownOption } from '../base/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { complete, contains, type DictSpace, defaults, type Space, type SpaceValue } from '../space/index.ts'
import { asTensor, type TensorLike } from '../tensor/index.ts'
import { captureState, detachedState, encodeChecked, expectCheckpointable } from './_capture.ts'
import { closeRun, failRun } from './_end.ts'
import { rootKey, rootLabel, seedOf } from './_keys.ts'
import { rangeText } from './_range.ts'
import { relay } from './_relay.ts'
import { type Algorithm, initialSlice, runAlgorithm, runFor, type Slice, type SliceBudget } from './algorithm.ts'
import { buildKeyOf, withBuildKey } from './build-keys.ts'
import { channelSources, standardChannels } from './channels.ts'
import { seek } from './checkpoint.ts'
import {
  type Contract,
  contractSchema,
  type Derived,
  type EventSchedule,
  type Hook,
  isPattern,
  Log,
  type LogSpec,
  type Resolved,
  resolve,
  type Subscription,
} from './contract.ts'
import type { CheckpointEvent, DataCard, Run, RunStatus } from './events.ts'
import { gated, logContext, type Scheduler, scheduler } from './logging.ts'
import { policies, type TracePolicy } from './policy.ts'
import type { TimingChoice, TimingSpan } from './timing.ts'
import { type Recorder, type RunHandle, recorder, startRun } from './tracer.ts'

/** A method's configuration: its knobs' values. */
export type Config = Readonly<Record<string, SpaceValue>>

/**
 * A method: a declaration of how to build a run and what can be known about it. It writes no loop and no hook of its
 * own; everything it has to say goes through `ctx.log` against its contract.
 *
 * The third parameter is the type of the contract's paths (`string`: any path, the default). With the paths as a
 * union of literals (a contract made by `defineContract`, or `Method<S, C, 'a' | 'b'>`), the algorithm's `ctx.log`
 * and `ctx.emit`, the `defaults` and every session's `logs` accept only those paths (and patterns, `*`).
 *
 * @concept log-contract
 */
export interface Method<S, C extends Config = Config, K extends string = string> {
  readonly name: string
  /** Knobs with defaults: the application's parameters, never functions. */
  readonly config: DictSpace
  /** Build the run from constructables (a dataset, a model, an environment, a problem). */
  make(config: C, key: Key): Algorithm<S, NoInfer<K>>
  /**
   * What can be logged and hooked, by path. A function of the configuration and key when derived paths need the
   * constructables `make` builds (the same key builds the same ones). It is the one place the path type `K` is
   * inferred from: the algorithm, `defaults` and the subscriptions of sessions are checked against it.
   */
  readonly contract: Contract<S, K> | ((config: C, key: Key) => Contract<S, K>)
  /**
   * The subscription used when the caller gives none (default: nothing). A function of the contract is for defaults
   * that depend on what the configuration put in it (the paths a validation set adds); it is called with the contract
   * of the session being made, so it needs no run of its own to learn the paths.
   */
  readonly defaults?: Subscription<NoInfer<K>> | ((contract: Contract<S, NoInfer<K>>) => Subscription<NoInfer<K>>)
  /** Hooks exported by name, so `On('name', options)` can cross to a worker. */
  readonly hooks?: Readonly<Record<string, (options?: Json) => Hook>>
  /** Bespoke records from the tape, for views the generic ones cannot give. */
  readonly projections?: Readonly<Record<string, (run: Run, options?: Json) => Derived | undefined>>
  /** The data the method was built over, for its sessions' run events (see {@link dataCard}). */
  readonly data?: DataCard
  /**
   * The run is one call, a fit with no iterations of its own: its one step is the whole of it, and the call's own run
   * (its channels at its own steps, its solvers under it) is held under that step. Its contract lists every channel the
   * call may write, some only for some configurations. A reader that steps through runs (a player, the observability
   * check) reads such a run through the call's own.
   */
  readonly oneCall?: boolean
  /**
   * The configuration takes names outside its space, which `make` reads itself. Without it a session refuses a name
   * that is not one of the space's (a slip such as `numDraw` for `numDraws`), with the nearest name in the message.
   */
  readonly freeConfig?: boolean
}

/** The methods declared with a contract that is a function, whose first session checks it. */
const unchecked = new WeakSet<object>()

/** The subscription a method keeps by default under a contract (a function of the contract is called with it). */
function defaultsOf<S, C extends Config, K extends string>(
  method: Method<S, C, K>,
  contract: Contract<S, K>,
): Subscription<K> | undefined {
  return typeof method.defaults === 'function' ? method.defaults(contract) : method.defaults
}

/** What `defineMethod` checks of a contract: its paths are well formed and the method's defaults resolve against it. */
function checkContract<S, C extends Config, K extends string>(method: Method<S, C, K>, contract: Contract<S, K>): void {
  for (const path of Object.keys(contract)) {
    if (path === '' || path.split('/').some((seg) => seg === ''))
      throw new OmaiError('value', `defineMethod: ${method.name} has a malformed path '${path}'`)
  }
  resolve<S, K>(contract, defaultsOf(method, contract) ?? 'off', {
    ...(method.hooks === undefined ? {} : { hooks: method.hooks }),
  })
}

/**
 * Declare a method, checking its contract's paths and that its defaults resolve against it. Its configuration's names
 * are the keys of its space: a session refuses any other name it is given (with the nearest name, for a slip), unless
 * the method declares `freeConfig`. A contract that is a
 * function of the configuration and key is built from the constructables `make` builds, so it is checked when the
 * first session of the method reads it (from the same constructables, not from a second set made for the check); a
 * contract that is a value is checked here.
 *
 * @param method - The method.
 * @returns The method.
 * @throws OmaiError with code `value` for an empty or malformed path, or defaults the contract cannot satisfy (here
 *   for a contract that is a value, in `session` for one that is a function).
 * @index function Declare how to build a run from its configuration and contract.
 * @example
 * ```ts
 * import { defineMethod, scalar } from 'omai-engine/trace'
 * import { dict } from 'omai-engine/space'
 * const m = defineMethod({
 *   name: 'count', config: dict({}),
 *   make: () => ({ name: 'count', config: {}, init: () => 0, step: (s: number, ctx) => { ctx.log('n', s); return s + 1 } }),
 *   contract: { n: scalar() },
 * })
 * m.name // => 'count'
 * ```
 */
export function defineMethod<S, C extends Config, K extends string = string>(method: Method<S, C, K>): Method<S, C, K> {
  if (typeof method.contract === 'function') unchecked.add(method)
  else checkContract(method, method.contract)
  return method
}

/**
 * A method's contract for a configuration and key.
 *
 * @param method - The method.
 * @param config - The configuration.
 * @param key - The key `make` is given.
 * @returns The contract.
 * @example
 * ```ts
 * import { dict } from 'omai-engine/space'
 * import { key } from 'omai-engine/random'
 * import { contractOf, defineMethod, scalar } from 'omai-engine/trace'
 * const m = defineMethod({
 *   name: 'count', config: dict({}),
 *   make: () => ({ name: 'count', config: {}, init: () => 0, step: (s: number, ctx) => { ctx.log('n', s); return s + 1 } }),
 *   contract: { n: scalar() },
 * })
 * Object.keys(contractOf(m, {}, key(0))) // => ['n']
 * ```
 */
export function contractOf<S, C extends Config, K extends string = string>(
  method: Method<S, C, K>,
  config: C,
  key: Key,
): Contract<S, K> {
  return typeof method.contract === 'function' ? method.contract(config, key) : method.contract
}

/**
 * What to say of the data a run is given, for a saved run to be read without the code that made it: the shape of each of
 * `x`, `y`, `weights` and `offset` that is there, and the names under `featureNames` and `targetNames`. An array that is
 * not numbers in a box (documents, sequences of different lengths) is said by its length alone.
 *
 * @param data - A dataset, or any record with those fields.
 * @returns The card: give it to a session or a method as `data`.
 * @concept log-contract
 * @index function Say the shape and column names of a run's data.
 * @example
 * ```ts
 * import { dataCard } from 'omai-engine/trace'
 * const card = dataCard({ x: [[1, 2], [3, 4], [5, 6]], y: [0, 1, 0], featureNames: ['width', 'height'] })
 * card.shape // => { x: [3, 2], y: [3] }
 * card.columns // => ['width', 'height']
 * ```
 */
export function dataCard(data: object): DataCard {
  const record = data as Readonly<Record<string, unknown>>
  const shape: Record<string, readonly number[]> = {}
  for (const name of ['x', 'y', 'weights', 'offset']) {
    const value = record[name]
    if (value === undefined) continue
    try {
      shape[name] = [...asTensor(value as TensorLike).shape]
    } catch {
      const length = (value as { readonly length?: unknown }).length
      if (typeof length === 'number') shape[name] = [length]
    }
  }
  const columns = record['featureNames'] as readonly string[] | undefined
  const targets = record['targetNames'] as readonly string[] | undefined
  return {
    shape,
    ...(columns === undefined ? {} : { columns: [...columns] }),
    ...(targets === undefined ? {} : { targets: [...targets] }),
  }
}

/** When a session computes: up front, when asked, or up front to a point and then when asked. */
export type Mode = 'eager' | 'live' | { readonly eager: number | EventSchedule }

/** Options of {@link session}. */
export interface SessionOptions<S, C extends Config, K extends string = string> {
  /** Knob values over the method's defaults. */
  readonly config?: Partial<C>
  /** The seed the run draws from: its root is `key(seed)` (seed 0 when neither this nor `key` is given). */
  readonly seed?: number
  /** The run's root key, in place of the seed (an estimator fitting with a key from its options). */
  readonly key?: Key
  /** What to keep (default the method's `defaults`). */
  readonly logs?: Subscription<NoInfer<K>>
  /** Default `live`. */
  readonly mode?: Mode
  /** The whole run's budget in steps (default 1000); eager mode runs to it. */
  readonly steps?: number
  /**
   * Store a checkpoint every this many steps, a positive whole number (default about a hundred over the run:
   * `max(1, floor(steps / 100))`), for `stateAt`, `fork` and `probe`. Each checkpoint is the whole state, serialised,
   * so the checkpoints cost about the size of the state times `steps / checkpointEvery` on the tape, kept however large
   * that is; a state that grows over the run (a sampler that keeps its draws) makes them grow with the square of the
   * run. A wider interval keeps fewer, and a seek then replays up to `checkpointEvery - 1` steps from the checkpoint
   * before; a narrower one makes seeks cheap. `past: false` keeps none.
   */
  readonly checkpointEvery?: number
  /**
   * Keep checkpoints, whatever `logs` is, so `stateAt`, `fork` and `probe` start from the nearest one (default
   * `true`). With `false` the tape holds no checkpoints (it costs nothing for the state) and those verbs replay the run
   * from its start; with `logs: 'off'` as well there is no tape at all, only the raw algorithm. A fit runs this way.
   */
  readonly past?: boolean
  /**
   * What the runs inside the steps keep (a fold, an inner solve). With a policy, they are recorded under it, whole and
   * under their own run ids, beside this run's paths; a read that names no run still takes this run's. With `'off'`,
   * nothing of them is kept. Without it they share this run's subscription, so only what they report under its own
   * paths is kept.
   */
  readonly inner?: TracePolicy | 'off'
  /**
   * The caller's run: the session's run is recorded under it as well, as a child of it (a fold of a cross-validation, a
   * part of a pipeline), while its own tape stays a root run. Forks are not nested.
   */
  readonly parent?: RunHandle
  /** Start from a state at a step instead of `init` (forks). */
  readonly start?: { readonly state: S; readonly t: number }
  /**
   * Time the run on the `timing` path, which the session adds to the contract: `init`, each `step` (thinned as
   * `every` says), `conclude` and the whole `fit`, and whatever the algorithm times with `ctx.span`. The clock is the
   * caller's. Without this nothing is measured.
   */
  readonly timing?: TimingChoice
  /** The data the run is given, for its run event (default the method's `data`; see {@link dataCard}). */
  readonly data?: DataCard
}

/**
 * The policy of a subscription with its renamed paths selected too: `resolve` selects one under its native name, which
 * `observe` reports, and `ctx.log` writes it under the path.
 */
function withRenamedPaths<S>({ policy, logs }: Resolved<S>): TracePolicy {
  const add = (names: boolean | readonly string[], kind: 'scalar' | 'tensor' | 'message'): boolean | string[] => {
    if (typeof names === 'boolean') return names
    const renamed = logs.filter((l) => l.source.kind === kind && 'from' in l.source && l.source.from !== undefined)
    return [...names, ...renamed.map((l) => l.path)]
  }
  return {
    ...policy,
    metrics: add(policy.metrics, 'scalar'),
    tensors: add(policy.tensors, 'tensor'),
    messages: add(policy.messages, 'message'),
  }
}

/** A subscription with the `timing` path added to whatever was asked for. */
function withTiming<S>(
  contract: Contract<S>,
  asked: Subscription,
  fallback: Subscription | undefined,
  { clock: _clock, ...thinned }: TimingChoice,
): Subscription {
  const chosen = asked === 'defaults' ? (fallback ?? 'off') : asked
  const rest: Readonly<Record<string, LogSpec | unknown>> =
    chosen === 'all'
      ? Object.fromEntries(resolve(contract, 'all').logs.map((l) => [l.path, l.spec]))
      : chosen === 'off' || chosen === 'defaults'
        ? {}
        : chosen
  return { ...rest, timing: Log({ ...thinned, detail: 'full' }) } as Subscription
}

/** The options of a fork: those of its session, not nested under the session's caller. */
function withoutParent<O extends { readonly parent?: RunHandle }>(options: O): Omit<O, 'parent'> {
  const { parent: _parent, ...rest } = options
  return rest
}

/** What a {@link Session.fork} changes. */
export interface ForkOptions<S = unknown, K extends string = string> {
  /**
   * Draw the steps from `key(seed)`. The session's own root key continues exactly; any other branches, over what `make`
   * built for the session. A session on a key of its own has the seed it was asked for, which is not its root: leave
   * the seed out to continue it.
   */
  readonly seed?: number
  /** Knob values over the session's. */
  readonly config?: Partial<Config>
  /** What the fork keeps, instead of what the session does. The state it starts from is then recorded too. */
  readonly logs?: Subscription<NoInfer<K>>
  /** What runs inside the fork's steps keep (see {@link SessionOptions.inner}). */
  readonly inner?: TracePolicy | 'off'
  /**
   * Change the state the fork starts from: set a centre, clear a momentum buffer, give a bandit a false history. It is
   * handed a copy, so it may change it in place, and returns the state to go on from. The state it returns is recorded,
   * and the fork's run says it was edited.
   */
  edit?(state: S): S
}

/**
 * A method running or run: the tape plus the verbs to advance it, seek it, fork it, probe it and export it.
 *
 * @concept log-contract
 */
export interface Session<S, C extends Config = Config, K extends string = string> {
  readonly method: Method<S, C, K>
  readonly config: C
  /**
   * The seed the run draws from, also when it was given as `key(n)`: the run id ends in it (`name:seed`, and
   * `name:seed@t` for a fork from step t). A run on a key that is no seed's (a key derived from another) has none: its
   * run id names the key's words instead (`name:k<hex>`), and its run event records no seed but the words.
   */
  readonly seed: number | undefined
  readonly algorithm: Algorithm<S, K>
  /** The contract this session was made with. */
  readonly contract: Contract<S, K>
  /** The step reached, the state there, and the status once the run has ended. */
  readonly t: number
  /**
   * The state at the step reached: the live object, the very one the next step goes on from. An algorithm may change
   * its state in place, so a reference kept from an earlier step shows the latest state, not that step's. State and
   * mutation: what a view draws at a step comes from the tape (what `observe` reported, or `ctx.log` and `ctx.emit`
   * wrote at that step), or from {@link Session.stateAt}; a history kept by hand takes `snapshotOf(algorithm, state)`
   * of each state as it goes by (see `Algorithm`).
   */
  readonly state: S
  readonly status: RunStatus | undefined
  /** Compute more: by a budget of steps or milliseconds (default: the rest of the run). */
  advance(budget?: SliceBudget): Slice<S>
  /**
   * End the run where it stands, as `stopped` (the tape stays whole and replayable); a run that has ended is left as it
   * is. Present on the sessions `session` makes (a replay or a remote session of a worker has none: the run was ended
   * where it ran).
   */
  stop?(): void
  /**
   * The state at any recorded step: the nearest earlier checkpoint re-run forward with the original keys. It is exact
   * (the same state an uninterrupted run had at `t`) and a state of its own, whatever the algorithm mutates in place
   * later, because a checkpoint is the serialised state (by the algorithm's own `serialise`, or the generic codec, which
   * the session checks on its first state); for the step reached it is the live `state`. A session with `past: false`
   * keeps none: it replays the run from its start (`init`, or a fork's first state) with the same keys.
   */
  stateAt(t: number): S
  /**
   * A new session starting from `stateAt(t)`. With no `seed`, or one whose `key(seed)` is the session's own root, it
   * continues exactly. Another seed branches: the steps from `t` draw from it, over what `make` built for this session (its data, model or
   * environment), which the state at `t` belongs to. With `logs` it records something else from there on, and with
   * `edit` it starts from a state you have changed: what had it been otherwise.
   */
  fork(t: number, options?: ForkOptions<S, K> & { readonly config?: Partial<C> }): Session<S, C, K>
  /** A derived path of the contract, computed on the state at a step. */
  probe(t: number, path: K, args?: Json): Derived
  /** A bespoke record of the method, from the tape so far. */
  project(name: string, options?: Json): Derived | undefined
  /**
   * The tape so far, as a view made in constant time: it reads the live tape as it stood at the call, so a page may call
   * it at every version and read a series for each chart without copying the events. `tapeOf(session.run())` is the tape
   * itself (for code that wants only the events added since it last looked), when the session keeps one.
   */
  run(): Run
  /** The steps at which an event has fired so far. */
  stepsOf(event: K): readonly number[]
}

// Every name given must be one of the space's, unless the method takes names of its own (`freeConfig`).
function checkConfigNames(method: Method<never, never, string>, given: object | undefined): void {
  if (given === undefined || method.freeConfig === true) return
  const known = Object.keys(method.config.spaces)
  for (const name of Object.keys(given)) if (!known.includes(name)) throw unknownOption(method.name, name, known)
}

// A value given in part (a solver named by its kind alone) takes the defaults of the rest, as a key left out does.
function configOf<C extends Config>(space: DictSpace, given: Partial<C> | undefined, who: string): C {
  const config = complete(space, { ...(defaults(space) as Config), ...given } as SpaceValue) as C
  if (contains(space, config)) return config
  const record = config as Readonly<Record<string, SpaceValue>>
  const off = Object.keys(space.spaces).find(
    (k) => k in record && !contains(space.spaces[k] as Space, record[k] as SpaceValue),
  )
  if (off === undefined) throw new OmaiError('value', `${who}: the configuration is outside the method's space`)
  throw new OmaiError(
    'value',
    `${who}: ${off} = ${JSON.stringify(record[off])} is outside the method's space (${rangeText(space.spaces[off] as Space)})`,
  )
}

/**
 * Start a session of a method: build its run, resolve what to keep, and, in eager mode, compute up front.
 *
 * @param method - The method.
 * @param options - Configuration, seed, subscription, mode and budgets.
 * @returns The session.
 * @throws OmaiError with code `value` for a configuration outside the method's space or a subscription the contract
 *   cannot satisfy; and, when the first state is made, for a session with a past (the default) whose algorithm gives no
 *   codec of its own and whose state the generic codec cannot carry (seek, fork and probe of a past step need it).
 * @concept log-contract
 * @index function Open a session on a method to step, seek and fork.
 * @example
 * ```ts
 * import { defineMethod, Log, metricSeries, scalar, session } from 'omai-engine/trace'
 * import { dict } from 'omai-engine/space'
 * const count = defineMethod({
 *   name: 'count', config: dict({}),
 *   make: () => ({
 *     name: 'count', config: {}, init: () => 0, step: (s: number, ctx) => { ctx.log('n', s); return s + 1 },
 *   }),
 *   contract: { n: scalar() },
 * })
 * const s = session(count, { mode: 'eager', steps: 6, logs: { n: Log({ every: 2 }) } })
 * metricSeries(s.run(), 'n').values // => [0, 2, 4]
 * s.stateAt(3) // => 3
 * ```
 */
export function session<S, C extends Config, K extends string = string>(
  method: Method<S, C, K>,
  options: SessionOptions<S, C, K> = {},
): Session<S, C, K> {
  const root: Key = rootKey(options)
  return openSession(method, options, root, buildKeyOf(root))
}

/**
 * {@link session} with its two keys apart: `root` is what the run's steps draw from, `built` what `make` and the contract
 * are given. They part only in a fork on a new seed, which draws anew over what its parent built.
 */
function openSession<S, C extends Config, K extends string>(
  method: Method<S, C, K>,
  options: SessionOptions<S, C, K>,
  root: Key,
  built: Key,
  /** Of a fork: whether to record the state it starts from, and whether that state or one before it was edited. */
  forked: { readonly record?: boolean; readonly edited?: boolean } = {},
): Session<S, C, K> {
  checkConfigNames(method as unknown as Method<never, never, string>, options.config)
  const config = configOf<C>(method.config, options.config, method.name)
  // A root that is `key(n)` is the seed n, however the session was asked for; any other key has no seed, and the run
  // id names the key's words.
  const seed = seedOf(root)
  const total = options.steps ?? 1000
  if (
    options.checkpointEvery !== undefined &&
    !(Number.isInteger(options.checkpointEvery) && options.checkpointEvery > 0)
  )
    throw new OmaiError(
      'value',
      `${method.name}: checkpointEvery is a positive whole number of steps, not ${options.checkpointEvery} (past: false keeps no checkpoints)`,
    )
  const checkpointEvery = options.checkpointEvery ?? Math.max(1, Math.floor(total / 100))
  const timing = options.timing
  // What the method builds without a key of its own (an nn module) takes one from the build key.
  const declared = withBuildKey(built, () => contractOf(method, config, built))
  // The `timing` path is in the contract only of a timed run: one without a clock has nothing to say on it.
  const contract =
    timing === undefined
      ? declared
      : ({ ...declared, timing: channelSources(standardChannels).timing } as unknown as Contract<S, K>)
  if (unchecked.has(method)) {
    checkContract(method, contract)
    unchecked.delete(method)
  }
  const past = options.past !== false
  const fallback = defaultsOf(method, contract)
  const asked: Subscription = (options.logs as Subscription | undefined) ?? 'defaults'
  const subscription =
    timing === undefined
      ? asked
      : withTiming(contract as Contract<S>, asked, fallback as Subscription | undefined, timing)
  const resolved: Resolved<S> = resolve<S, K>(contract, subscription as Subscription<K>, {
    ...(fallback === undefined ? {} : { defaults: fallback }),
    ...(method.hooks === undefined ? {} : { hooks: method.hooks }),
    ...(past ? { checkpointInterval: checkpointEvery } : {}),
  })
  const sched: Scheduler<S> = scheduler(resolved)
  // `off` keeps only checkpoints (no metrics, tensors, messages, frames, derived work or hooks), and nothing at all
  // without a past; any other subscription keeps checkpoints only with a past.
  const { inner } = options
  const keepsInner = inner !== undefined && inner !== 'off'
  const rec: Recorder | undefined = resolved.off && !past && !keepsInner ? undefined : recorder()
  const own = resolved.off
    ? { ...resolved.policy, metrics: false, checkpoints: past, checkpointInterval: checkpointEvery }
    : withRenamedPaths(resolved)
  const policy = inner === undefined ? own : { ...own, inner }
  const startAt = options.start?.t ?? 0
  const card = options.data ?? method.data
  // Nested under the caller's run, what the tape keeps goes there too.
  const dest = relay(rec, options.parent?.adopt(method.name))
  const run: RunHandle = startRun(
    resolved.off || !dest.enabled ? dest : gated(dest, resolved, sched, { inner: keepsInner }),
    {
      name: method.name,
      seed: seed ?? null,
      ...(seed === undefined ? { key: root.words } : {}),
      config: config as Json,
      ...(card === undefined ? {} : { data: card }),
      runId: startAt === 0 ? `${method.name}:${rootLabel(root)}` : `${method.name}:${rootLabel(root)}@${startAt}`,
      ...(forked.edited ? { edited: true } : {}),
      schema: contractSchema(contract),
      policy,
    },
  )
  const raw = withBuildKey(built, () => method.make(config, built))
  let stopped: RunStatus | undefined
  let stoppedFor: string | undefined
  // A hook's `stop(reason)`: the first one ends the run after the step, and its reason is the end event's.
  const control = {
    ...(timing === undefined ? {} : { clock: timing.clock }),
    stop: (reason: string): void => {
      if (stopped !== undefined) return
      stopped = 'stopped'
      stoppedFor = reason
    },
  }
  // Most sessions (a fit) subscribe no derived path: they compute none and build no context per step for it.
  const hasDerived = resolved.logs.some((l) => l.source.kind === 'derived')
  const derive = (state: S, t: number): void => {
    if (!run.enabled || !hasDerived) return
    const logs = logContext(run, resolved, sched, t, control)
    for (const l of resolved.logs) {
      if (l.source.kind !== 'derived' || !logs.wants(l.path)) continue
      // A derived path with nothing at this step (a model before its fit) writes nothing.
      const value = l.source.compute(state, l.spec.args)
      if (value !== undefined) logs.log(l.path, value)
    }
  }
  // The spans of `init`, `conclude` and the whole run are kept whatever the steps' schedule.
  let began: number | undefined
  const kept = (t: number, label: string, start: number): void => {
    const record: TimingSpan = { label, start, duration: (timing as TimingChoice).clock() - start }
    rec?.emit({ type: 'message', runId: run.runId, step: t, kind: 'timing', payload: record })
  }
  // The step the algorithm last reached: a throw inside step t ends the run with t steps taken.
  let reached = startAt
  const algorithm: Algorithm<S> = {
    ...raw,
    init: (k, _watching, parent) => {
      began = timing?.clock()
      const s = raw.init(k, (path) => sched.entry(path) !== undefined, parent)
      // A past is kept in checkpoints: a state the codec cannot carry fails here, not at a later seek or fork.
      if (past) expectCheckpointable(raw, s)
      if (began !== undefined) kept(0, 'init', began)
      derive(s, 0)
      return s
    },
    step: (s, ctx) => {
      reached = ctx.t
      // A fork has no `init`: its run begins at its first step.
      began ??= timing?.clock()
      const logs = logContext(run, resolved, sched, ctx.t, control)
      const inner = { ...ctx, log: logs.log, wants: logs.wants, emit: logs.emit, taps: logs.taps, span: logs.span }
      const next = logs.span('step', () => raw.step(s, inner))
      derive(next, ctx.t + 1)
      reached = ctx.t + 1
      return next
    },
    done: (s, t) => stopped ?? raw.done?.(s, t),
    reason: (s, t, status) => (stopped === undefined ? raw.reason?.(s, t, status) : stoppedFor),
  }
  // An observation reaches the tape only through a subscribed path that is due (the gating tracer drops the rest), so
  // the state is observed only at a step where one is: never under `off`, every hundredth step for a path logged
  // every hundred. What is kept is what was kept before; what nobody asked for is not computed.
  const observed = timing === undefined ? resolved.logs : resolved.logs.filter((l) => l.path !== 'timing')
  const everyStep = observed.some(
    (l) => l.spec.every === undefined || (typeof l.spec.every === 'number' && l.spec.every <= 1),
  )
  const due = (t: number): boolean => run.enabled && (everyStep || observed.some((l) => sched.due(l.path, t)))
  let slice: Slice<S> | undefined = options.start === undefined ? undefined : { ...options.start }
  const start = slice !== undefined && run.wants('checkpoint') ? captureState(raw, slice.state) : undefined
  if (slice !== undefined && start !== undefined) run.checkpoint(slice.t, start)
  // Without a past, a fork keeps its first state to replay from (off the tape, which holds no checkpoints), when the
  // codec carries it; a state it cannot carry leaves the fork running on, and only a seek into it fails (below).
  const origin: CheckpointEvent | undefined =
    slice !== undefined && !past ? originOf(raw, run.runId, slice.t, slice.state) : undefined
  const current = (): Slice<S> => {
    if (slice === undefined) slice = initialSlice(algorithm, { key: root, run, due })
    return slice
  }
  if (forked.record && slice !== undefined) {
    derive(slice.state, slice.t)
    slice = initialSlice(algorithm, { key: root, run, due, at: slice })
  }
  // What an algorithm reports once per run is logged as the run ends, before its `end` event.
  const conclude = (state: S, t: number): void => {
    if (!run.enabled) return
    if (raw.conclude !== undefined) {
      const start = timing?.clock()
      const logs = logContext(run, resolved, sched, t, control)
      raw.conclude(state, { t, log: logs.log, wants: logs.wants })
      if (start !== undefined) kept(t, 'conclude', start)
    }
    if (began !== undefined) kept(t, 'fit', began)
  }
  // A throw from the initial state or a step ends the run `failed` once, with the message, and goes on to the caller; the
  // session then stands where it was, with the status `failed`, so another `advance` does not take the failed step again.
  let ended = false
  const advance = (budget: SliceBudget = { steps: Number.POSITIVE_INFINITY }): Slice<S> => {
    try {
      const from = current()
      if (from.status !== undefined) return from
      const next = runFor(algorithm, budget, { key: root, maxSteps: total, from, run, due })
      slice = next
      if (next.status !== undefined) {
        conclude(next.state, next.t)
        closeRun(run, algorithm, next.state, next.t, next.status, {}, total)
        ended = true
      }
      return next
    } catch (error) {
      if (!ended) {
        ended = true
        failRun(run, reached, error)
        if (slice !== undefined && slice.status === undefined) slice = { ...slice, status: 'failed' }
      }
      throw error
    }
  }
  const stop = (): void => {
    const from = current()
    if (from.status !== undefined) return
    slice = { ...from, status: 'stopped' }
    conclude(from.state, from.t)
    run.end('stopped', from.t, {}, 'stopped by the caller')
  }
  const stateAt = (t: number): S => {
    const now = current()
    if (t === now.t) return now.state
    if (t > now.t || t < 0) throw new OmaiError('value', `${method.name}: step ${t} has not been reached`)
    // `seek` only reads the tape: a view of it, which finds its checkpoint in the index.
    if (past && rec !== undefined) return seek(raw, rec.run(), t, { key: root })
    // Without a past the run is replayed from its start, with the same keys: from `init`, or from a fork's first state.
    if (options.start === undefined) return runAlgorithm(raw, { key: root, maxSteps: t }).state
    if (origin === undefined)
      throw new OmaiError(
        'value',
        `${method.name}: a fork without a past whose first state the codec cannot carry has nothing to replay from`,
      )
    return seek(raw, { schema: 'omai.run/1', events: [origin] }, t, { key: root })
  }
  // A state of the fork's own, as a checkpoint would give it back: what an edit changes in place stays in the fork.
  const detached = (state: S): S => detachedState(raw, state)
  const self: Session<S, C, K> = {
    method,
    config,
    seed,
    algorithm: raw,
    contract,
    get t() {
      return current().t
    },
    get state() {
      return current().state
    },
    get status() {
      return current().status
    },
    advance,
    stop,
    stateAt,
    fork: (t, forkOptions = {}) => {
      // A fork seed s draws from key(s): the session's own root continues exactly, any other branches, whatever key the
      // session had (so on a session with a key of its own, its asked seed is another root, not its own).
      const own = (s: number): boolean => makeKey(s).words[0] === root.words[0] && makeKey(s).words[1] === root.words[1]
      const branch = forkOptions.seed !== undefined && !own(forkOptions.seed) ? forkOptions.seed : undefined
      // A fork stands at its start until asked to advance, whatever mode its parent ran in.
      const { logs, inner } = forkOptions
      // A fork where the session stands starts from a copy: an algorithm may change its state in place (the contract
      // allows it), and the live object is the parent's own. A past step is read from the tape, already a copy.
      const live = t === current().t
      const at = stateAt(t)
      const first = live || forkOptions.edit !== undefined ? detached(at) : at
      const state = forkOptions.edit === undefined ? first : forkOptions.edit(first)
      return openSession(
        method,
        {
          ...withoutParent(options),
          mode: 'live',
          config: { ...config, ...forkOptions.config } as Partial<C>,
          ...(branch === undefined ? {} : { seed: branch }),
          start: { state, t },
          ...(logs === undefined ? {} : { logs }),
          ...(inner === undefined ? {} : { inner }),
        },
        branch === undefined ? root : makeKey(branch),
        built,
        {
          record: logs !== undefined || forkOptions.edit !== undefined,
          edited: forked.edited === true || forkOptions.edit !== undefined,
        },
      )
    },
    probe: (t, path, args) => {
      const source = contract[path]
      if (source === undefined || source.kind !== 'derived')
        throw new OmaiError('value', `${method.name}: '${path}' is not a derived path`)
      return source.compute(stateAt(t), args)
    },
    project: (name, projectOptions) => {
      const p = method.projections?.[name]
      if (p === undefined) throw new OmaiError('value', `${method.name}: no projection '${name}'`)
      return p(self.run(), projectOptions)
    },
    run: () => (rec === undefined ? { schema: 'omai.run/1', events: [] } : rec.run()),
    stepsOf: (ev) => sched.stepsOf(ev).slice(),
  }
  const mode = options.mode ?? 'live'
  if (mode === 'eager') advance()
  else if (mode !== 'live') {
    const until = mode.eager
    if (typeof until === 'number') advance({ steps: until })
    else {
      const [ev, n] = typeof until === 'string' ? [until, 1] : until
      // Slices of a few dozen steps overshoot the nth firing by at most a slice; the states stay exact.
      while (sched.stepsOf(ev).length < n && current().status === undefined) advance({ steps: 32 })
    }
  }
  return self
}

// The first state of a fork without a past, as a checkpoint to replay from; none when the codec cannot carry it.
function originOf<S, K extends string>(
  raw: Algorithm<S, K>,
  runId: string,
  step: number,
  state: S,
): CheckpointEvent | undefined {
  try {
    return { type: 'checkpoint', runId, step, state: encodeChecked(raw, state) }
  } catch {
    return undefined
  }
}

/** Options of {@link zoom}. */
export interface ZoomOptions<K extends string = string> {
  /** What to keep over the window (default every path of the contract, tensors in full, at every step). */
  readonly logs?: Subscription<NoInfer<K>>
  /** What runs inside the window's steps keep (default everything). */
  readonly inner?: TracePolicy | 'off'
}

/** Every path of a contract at every step, in full; a derived pattern names nothing that could be computed. */
function wholly<S>(contract: Contract<S>): Subscription {
  return Object.fromEntries(
    Object.entries(contract)
      .filter(([path, source]) => !(source.kind === 'derived' && isPattern(path)))
      .map(([path]) => [path, Log({ detail: 'full' })]),
  )
}

/**
 * Look closely at a stretch of a run that was recorded sparingly: a new session that starts from the state at `from`,
 * draws the same numbers, records everything, and runs to `to`. Its state there is the one the run had. The session
 * it was taken from is left as it is, and its hooks are not run.
 *
 * The state at `from` is rebuilt as {@link Session.stateAt} does, from a checkpoint (or, for a session with
 * `past: false`, by a replay from its start). Derived paths are computed at every step of the window: name
 * the ones wanted in `logs` where that is dear.
 *
 * @param s - A session that has run at least to `to`.
 * @param from - The first step of the window.
 * @param to - The last (default the step the session has reached).
 * @param options - What to keep over the window.
 * @returns The window's session, at `to`; it can be advanced further.
 * @throws OmaiError with code `value` unless `0 <= from < to <= s.t`.
 * @concept log-contract
 * @index function Re-run a window of a session with everything recorded.
 * @example
 * ```ts
 * import { defineMethod, Log, metricSeries, scalar, session, zoom } from 'omai-engine/trace'
 * import { dict } from 'omai-engine/space'
 * const count = defineMethod({
 *   name: 'count', config: dict({}),
 *   make: () => ({
 *     name: 'count', config: {}, init: () => 0, step: (s: number, ctx) => { ctx.log('n', s); return s + 1 },
 *   }),
 *   contract: { n: scalar() },
 * })
 * const sparse = session(count, { mode: 'eager', steps: 100, logs: { n: Log({ every: 50 }) } })
 * const close = zoom(sparse, 40, 43)
 * metricSeries(close.run(), 'n').values // => [40, 41, 42]
 * close.state === sparse.stateAt(43) // => true
 * ```
 */
export function zoom<S, C extends Config, K extends string = string>(
  s: Session<S, C, K>,
  from: number,
  to: number = s.t,
  options: ZoomOptions<K> = {},
): Session<S, C, K> {
  if (!(Number.isInteger(from) && Number.isInteger(to) && from >= 0 && from < to && to <= s.t)) {
    throw new OmaiError('value', `zoom: the window ${from} to ${to} is not within the ${s.t} steps run`)
  }
  const window = s.fork(from, {
    logs: (options.logs ?? wholly(s.contract as Contract<S>)) as Subscription<K>,
    inner: options.inner ?? policies.debug,
  })
  window.advance({ steps: to - from })
  return window
}
