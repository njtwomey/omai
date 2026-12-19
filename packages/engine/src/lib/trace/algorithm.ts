/**
 * The `Algorithm` protocol, the one shape for iterative methods (optimisers, training loops, samplers, EM, message
 * passing, solvers, searches, agents): an `init` and a `step` over an explicit state. `runAlgorithm` runs one to
 * completion while recording a traced run, `iterate` steps through it lazily, and `runFor` advances it in time-budgeted
 * slices for interactive pages. The three are loops over one stepper, which owns the keys of a run (init, steps), the
 * order of observing and checkpointing, and the rule that ends it, so a run ends the same way whichever way it is
 * driven. `done` is asked at every step, the last included, and its verdict ends the run with that `RunStatus`
 * (`converged`, `diverged`, `stopped`, `failed`); a run that reaches its step budget with no verdict ends `completed`.
 * So an algorithm whose `done` fires at the budget's last step ends with its own status in all three. A `done` that
 * counts its own steps says `completed`; `converged` is kept for a stop test that fired. The algorithm may also say why, once, when the run has ended
 * ({@link Algorithm.reason}); the `end` event then carries the words, and a run that ran out of budget says so itself.
 *
 * @index structure The Algorithm protocol (init and step) every iterative method implements.
 */

import { allFinite, type Json, OmaiError } from '../base/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import type { Value } from '../tensor/index.ts'
import { captureState } from './_capture.ts'
import { closeRun, failRun } from './_end.ts'
import { keyTags, rootKey, rootLabel, seedOf } from './_keys.ts'
import { withBuildKey } from './build-keys.ts'
import type { RunStatus, TensorRole } from './events.ts'
import { defaultLogContext, type LogContext } from './logging.ts'
import { type ChannelSelection, shouldRecord, type TracePolicy } from './policy.ts'
import type { TraceSchema } from './schema.ts'
import { decodeState } from './serialise.ts'
import { type CandidateTally, noneScored } from './tally.ts'
import { nullTracer, type RunHandle, startRun, type Tracer } from './tracer.ts'

/**
 * What an algorithm sees at each step. The parameter is the type of the paths it may log (`string` by default: any
 * path; a union of literals when the algorithm is typed by its method's contract, see {@link defineContract}).
 */
export interface StepContext<K extends string = string>
  extends Pick<LogContext<K>, 'log' | 'wants' | 'emit' | 'taps' | 'span'> {
  readonly t: number
  /** A key derived from the run's key and `t`: the same at step `t` however the run was paused or resumed. */
  readonly key: Key
  /** The run, for emitting extra events or starting child runs of inner algorithms. */
  readonly run: RunHandle
}

/**
 * The context of a step: the step, its key, the run, and the log context (the run's own by default, a session's
 * when it drives the algorithm).
 *
 * @param t - The step.
 * @param key - The step's key.
 * @param run - The run.
 * @param logs - The log context (default the run's).
 * @returns The context.
 * @example
 * ```ts
 * import { nullTracer, startRun, stepContext } from 'omai-engine/trace'
 * import { key } from 'omai-engine/random'
 * stepContext(3, key(0), startRun(nullTracer, { name: 'x', seed: 0, config: {} })).t // => 3
 * ```
 */
export function stepContext(t: number, key: Key, run: RunHandle, logs?: LogContext): StepContext {
  const l = logs ?? defaultLogContext(run, t)
  return { t, key, run, log: l.log, wants: l.wants, emit: l.emit, taps: l.taps, span: l.span }
}

/** What an algorithm reports about a state when it is observed. */
export interface Observation {
  readonly metrics?: Readonly<Record<string, number>>
  readonly tensors?: Readonly<
    Record<
      string,
      { readonly role: TensorRole; readonly value: Value | ArrayLike<number>; readonly shape?: readonly number[] }
    >
  >
  readonly messages?: readonly {
    readonly kind: string
    readonly payload: Json
    readonly from?: string
    readonly to?: string
  }[]
  readonly frame?: Json
}

/**
 * Why a run ended, for the `end` event: the words (`reason`) and, when the stop test is a value against a tolerance,
 * both numbers, which go into the end event's numeric `summary` as `stopValue` and `stopTolerance` under the same
 * names for every method that has them.
 */
export interface StopReason {
  readonly reason: string
  /** The value the stop test measured (the gradient norm, the change between iterates, the gap). */
  readonly stopValue?: number
  /** The tolerance it was compared with. */
  readonly stopTolerance?: number
}

/** A number for a sentence: three significant digits, no trailing zeros (`3.2e-9`, `0.00123`). */
function short(x: number): string {
  return Number(x.toPrecision(3)).toString()
}

/**
 * The reason of a run that stopped because a test fell to its tolerance: the words with both numbers in them, and the
 * numbers for the end event's summary, so every method says it the same way.
 *
 * @param text - What the test says in words, ending in "below tolerance" (`'gradient norm below tolerance'`).
 * @param value - The value the test measured.
 * @param tolerance - The tolerance it was compared with.
 * @returns The reason, with `stopValue` and `stopTolerance` set when the numbers are finite.
 * @index function The reason of a run that stopped at a tolerance, with its numbers.
 * @example
 * ```ts
 * import { toleranceStop } from 'omai-engine/trace'
 * toleranceStop('gradient norm below tolerance', 3.2e-9, 1e-8).reason // => 'gradient norm below tolerance (3.2e-9 against 1e-8)'
 * ```
 */
export function toleranceStop(text: string, value: number, tolerance: number): StopReason {
  return {
    reason: `${text} (${short(value)} against ${short(tolerance)})`,
    ...(Number.isFinite(value) ? { stopValue: value } : {}),
    ...(Number.isFinite(tolerance) ? { stopTolerance: tolerance } : {}),
  }
}

/**
 * The verdict of a `done` for the failure every loop shares: `'diverged'` when a number the loop watches (its loss, a
 * gradient norm, a running mean, the entries of an iterate) is NaN or infinite, `undefined` while all are finite. A loop
 * puts it first in its `done`, so a run whose loss has left the finite numbers ends `diverged` at that step (the runner
 * words it "objective or state not finite" unless the algorithm's `reason` says more) instead of running its budget out
 * and ending `completed` with NaN on the tape.
 *
 * @param values - What to watch: numbers, lists of them (a flat parameter vector), or a list of such lists (a vector per
 *   row). Pass a list whose length grows with the data as it is: spread into the call, it overflows the stack.
 * @returns `'diverged'` at the first value that is not finite, else `undefined`.
 * @index function The done verdict for a non-finite loss or iterate: diverged, else continue.
 * @example
 * ```ts
 * import { divergedIfNotFinite } from 'omai-engine/trace'
 * divergedIfNotFinite(0.5, [1, 2]) // => undefined
 * divergedIfNotFinite(0.5, [1, Number.NaN]) // => 'diverged'
 * ```
 */
export function divergedIfNotFinite(
  ...values: readonly (number | ArrayLike<number> | readonly ArrayLike<number>[])[]
): 'diverged' | undefined {
  for (const v of values) if (typeof v === 'number' ? !Number.isFinite(v) : !finiteThroughout(v)) return 'diverged'
  return undefined
}

/** Whether a list of numbers, or every list in a list of them, holds only finite numbers. */
function finiteThroughout(v: ArrayLike<number> | readonly ArrayLike<number>[]): boolean {
  return Array.isArray(v) && typeof v[0] === 'object' ? v.every(allFinite) : allFinite(v as ArrayLike<number>)
}

/**
 * The one protocol for iterative methods: optimisers, training loops, samplers, EM, message passing, solvers, searches,
 * agents. An algorithm is plain data plus pure functions over an explicit state; {@link runAlgorithm} drives it and
 * records what the caller's policy asks for. `observe` is only called when someone is recording, so tracing never
 * slows an untraced run.
 *
 * The second parameter is the type of the paths the algorithm logs (`ctx.log`, `ctx.emit`, `ctx.wants`): `string`
 * unless its method's contract declares them, when only those compile. An `Algorithm<S, 'a' | 'b'>` can be given
 * wherever an `Algorithm<S>` is wanted, and a runner hands it a context that accepts any path.
 *
 * ## State and mutation
 *
 * A state does not have to be immutable: the library's own searches (`search/_best-first.ts`) update their frontier in
 * place, and that is fine. The rule is about where a view reads from. What a view draws at a step comes from what was
 * recorded when the step happened: `observe` (metrics, tensors, frame, messages) or `ctx.log` and `ctx.emit` at emit
 * time, which are copied onto the tape then. `session.state` (and the `state` of `iterate` and `runFor`) is the live
 * object, the one the next step goes on to change, so a drawing that holds on to it shows the latest state at every
 * frame. `session.stateAt(t)` is exact through checkpoints, which every algorithm has (its own `serialise`, or the
 * generic codec, which a session checks on its first state). A consumer that keeps
 * states of its own across steps (a history for stepping back, as `useLiveRun` does) calls `snapshot` on each, and an
 * algorithm that mutates its state in place gives it, so each kept frame is the state of its own step.
 *
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { iterate, snapshotOf, type Algorithm } from 'omai-engine/trace'
 * // The frontier is changed in place, so the states an iteration yields are one object; a snapshot copies it.
 * const frontier: Algorithm<{ open: number[] }> = {
 *   name: 'frontier',
 *   config: {},
 *   init: () => ({ open: [] }),
 *   step: (s, ctx) => {
 *     s.open.push(ctx.t)
 *     return s
 *   },
 *   snapshot: (s) => ({ open: [...s.open] }),
 * }
 * const kept = Array.from(iterate(frontier, { maxSteps: 3 }), (x) => snapshotOf(frontier, x.state).open)
 * kept // => [[], [0], [0, 1], [0, 1, 2]]
 * ```
 */
export interface Algorithm<S, K extends string = string> {
  readonly name: string
  readonly config: Json
  readonly schema?: TraceSchema
  /**
   * The first state. A session says through `watching` which paths are subscribed, for an algorithm that must keep more
   * from its first state for a report it makes when the run ends (`conclude`). `run` is the run being recorded, for an
   * algorithm whose first state fits something that nests its own run under it (a member of a composite), as `ctx.run`
   * is for a step.
   */
  init(key: Key, watching?: (path: string) => boolean, run?: RunHandle): S
  step(state: S, ctx: StepContext<K>): S
  /**
   * Log what is reported once per run, with the state it ended in: a session calls it before the `end` event of a run
   * that ends on its own or is stopped (not one that threw, nor a bare `runAlgorithm`).
   */
  conclude?(state: S, ctx: Pick<StepContext<K>, 't' | 'log' | 'wants'>): void
  /** A status to stop with, or `undefined` to continue. */
  done?(state: S, t: number): RunStatus | undefined
  /**
   * Why the run ended, in words, for the `end` event's `reason`: asked once, after `done` has returned a status (never
   * per step, and not at all with no tracer), with the state the run ended in, the step and the status. A string, or a
   * {@link StopReason} to put the stop test's value and tolerance in the end summary too. Return `undefined` to say
   * nothing. A run that merely ran out of its step budget is worded by the runner ("maximum number of iterations (n)
   * reached") and `reason` is not asked; one that ends `diverged` with no reason of its own says its state left the
   * finite numbers.
   */
  reason?(state: S, t: number, status: RunStatus): string | StopReason | undefined
  /**
   * For a search that evaluates many candidates: how many gave a number and how many gave NaN, so far. The runner adds
   * the counts to the end reason when any gave NaN, and ends `diverged` a run in which none gave a number, unless it
   * ended `converged` (a goal can be reached without one). A search whose `done` says `converged` for merely having
   * finished says `diverged` itself in that case.
   */
  tally?(state: S): CandidateTally
  observe?(state: S, t: number): Observation
  /**
   * Serialise a state for checkpoints (and restore it), enabling resume and seek. Omitted, the generic codec
   * (`stateToJson` and `stateFromJson`) is used, which takes plain objects, arrays, numbers, strings, keys, typed arrays
   * and tensors: give the pair only for a state it refuses (a map, a set, a class instance, a function) or to encode
   * something else than the state as it is. Read a state's JSON with `encodeState` and `decodeState`, never through these
   * members. A checkpoint is taken when the step is taken, as a copy of the state ({@link snapshot} when the algorithm has
   * one, else a generic copy), and `serialise` runs on that copy the first time the checkpoint's `state` is read (an
   * export, a worker transfer, a seek): so `serialise` must be a function of the state alone, not of anything else that
   * changes after the step. A state the generic copy refuses is serialised at once.
   */
  serialise?(state: S): Json
  deserialise?(json: Json): S
  /**
   * A copy of a state that later steps cannot change, for an algorithm whose `step` mutates its state in place. A
   * consumer that keeps states across steps (a ring buffer of frames, a history) takes them through this (see
   * {@link snapshotOf}); the stepping itself never calls it. Omitted, a state is kept as it is.
   */
  snapshot?(state: S): S
}

/**
 * A state as a consumer that keeps it should hold it: the algorithm's `snapshot` of it when it has one, else the state
 * itself.
 *
 * @param algorithm - The algorithm.
 * @param state - A state it produced.
 * @returns A state that later steps will not change (the state itself when the algorithm gives no `snapshot`).
 * @example
 * ```ts
 * import { snapshotOf, type Algorithm } from 'omai-engine/trace'
 * const set: Algorithm<Set<number>> = {
 *   name: 'set', config: {}, init: () => new Set<number>(), step: (s) => s,
 *   snapshot: (s) => new Set(s),
 * }
 * const live = new Set([1])
 * const kept = snapshotOf(set, live)
 * live.add(2)
 * kept.size // => 1
 * ```
 */
export function snapshotOf<S>(algorithm: Algorithm<S>, state: S): S {
  return algorithm.snapshot === undefined ? state : algorithm.snapshot(state)
}

/** Options for {@link runAlgorithm}. */
export interface RunOptions {
  readonly maxSteps: number
  /** The seed the steps draw from: `key(seed)`, which is `key(0)` when neither this nor `key` is given. */
  readonly seed?: number
  /**
   * The root key the steps draw from, in place of the seed's. A run given a key that is not `key(seed)` records its words
   * in its `run` event, so that `seek` rebuilds its draws from the tape.
   */
  readonly key?: Key
  readonly tracer?: Tracer
  readonly policy?: TracePolicy
  readonly runId?: string
  /** Run as a child of another run (an inner algorithm); the tracer and policy come from the parent. */
  readonly parent?: RunHandle
  /** Start from a stored state at a step instead of `init` (used by resume and seek). */
  readonly start?: { readonly state: unknown; readonly step: number; readonly serialised?: boolean }
  /**
   * Call the algorithm's `conclude` as the run ends, before its `end` event, as a session does, so what is reported once
   * per run is on the tape. `true`: whatever the policy records. A function: only the paths it accepts. Default
   * `false`. Read by {@link runAlgorithm} alone.
   */
  readonly conclude?: boolean | ((path: string) => boolean)
}

/** The tracing part of {@link RunOptions}: what a function that runs an algorithm passes on to the run. */
export type TracingOptions = Partial<Pick<RunOptions, 'tracer' | 'policy' | 'parent'>>

/**
 * The tracing options of a call, with the ones not given left out (so they can be spread into the run's options under
 * `exactOptionalPropertyTypes`).
 *
 * @param o - Options that may carry a tracer, a policy and a parent run.
 * @returns The tracer, policy and parent that were given.
 * @example
 * ```ts
 * import { recorder, tracingOf } from 'omai-engine/trace'
 * Object.keys(tracingOf({})) // => []
 * Object.keys(tracingOf({ tracer: recorder() })) // => ['tracer']
 * ```
 */
export function tracingOf(o: TracingOptions): TracingOptions {
  return {
    ...(o.tracer === undefined ? {} : { tracer: o.tracer }),
    ...(o.policy === undefined ? {} : { policy: o.policy }),
    ...(o.parent === undefined ? {} : { parent: o.parent }),
  }
}

/** The outcome of {@link runAlgorithm}. */
export interface RunResult<S> {
  readonly state: S
  readonly steps: number
  readonly status: RunStatus
  readonly runId: string
}

/**
 * What a run event says of its draws: the seed it draws from (`null` when none was asked for, which draws from
 * `key(0)`), and the words of the key when the run draws from one that is no seed's (a derived key), since `seek`
 * rebuilds the draws from the event. A run given `key(n)` draws from the seed n, whatever seed was asked for.
 */
function drawsRecord(options: Pick<RunOptions, 'key' | 'seed'>): {
  readonly seed: number | null
  readonly key?: readonly [number, number]
} {
  const given = options.key
  if (given === undefined) return { seed: options.seed ?? null }
  const seed = seedOf(given)
  return seed === undefined ? { seed: null, key: [given.words[0], given.words[1]] } : { seed }
}

/** The run id of a run that was given a key or a seed: its name and what it draws from (`name:seed` or `name:k<hex>`). */
function runIdOf(
  name: string,
  options: Pick<RunOptions, 'key' | 'seed' | 'runId' | 'parent'>,
): { readonly runId?: string } {
  if (options.runId !== undefined) return { runId: options.runId }
  // A child run's id is its parent's, with its name and number.
  if (options.parent !== undefined || options.key === undefined) return {}
  return { runId: `${name}:${rootLabel(options.key)}` }
}

/** A run that records nothing, for the drivers that are given no run to record into. */
function quietRun<S>(algorithm: Algorithm<S>, options: Pick<RunOptions, 'seed'>): RunHandle {
  return startRun(nullTracer, { name: algorithm.name, seed: options.seed ?? null, config: algorithm.config })
}

/** Whether a channel selection selects nothing. */
const none = (selection: ChannelSelection): boolean =>
  selection === false || (Array.isArray(selection) && selection.length === 0)

/**
 * Whether anything an observation reports (metrics, tensors, messages, a frame) can be recorded under a policy: a policy
 * that keeps only checkpoints records none of it, so the state need not be observed until the end.
 */
const recordsObservations = (policy: TracePolicy): boolean =>
  !none(policy.metrics) ||
  !(none(policy.tensors) || policy.roles.length === 0) ||
  !none(policy.messages) ||
  policy.frames

/**
 * The one stepper behind the three drivers: it owns the keys of a run, the rule that ends it and the order of observing
 * and checkpointing, so that however a run is driven (to the end, lazily, in slices) it computes, ends and records the
 * same. The drivers differ only in where they stop to look.
 */
interface Stepper<S> {
  /** The initial state, from the run's init key. */
  init(): S
  /**
   * The status of the run at `(state, t)`, or `undefined` to continue: the algorithm's `done` is asked at every step,
   * the limit included, and a run that reaches the limit with no verdict is `completed`.
   */
  verdict(state: S, t: number): RunStatus | undefined
  /** Take step `t` with its derived key; the state at `t + 1` is observed if due and checkpointed. */
  advance(state: S, t: number): S
  /** Observe the state at `t` when it is due. */
  open(state: S, t: number): void
  /** Store a checkpoint of the state at `t` when the policy records them. */
  mark(state: S, t: number): void
  /** Observe the state at `t` unless it was just observed (the last state is always recorded); the last metrics. */
  close(state: S, t: number): Readonly<Record<string, number>>
  /**
   * The end of a sliced run: the last state recorded as `close` records it, when an observation of it can be recorded at
   * all (no summary is wanted here). Under the run's own schedule the last state always can; under a caller's `due` only
   * where it says so, and then it was observed already.
   */
  finish(state: S, t: number): void
  /** The last step whose state was observed, `-1` before any. */
  readonly observedAt: number
}

/**
 * The stepper of a run. A state is observed at a step when `due` says so (the run's schedule by default) and the policy
 * records something an observation reports; `close` observes the last state once at the end whatever they say, for the
 * summary of the `end` event.
 */
function stepper<S>(
  algorithm: Algorithm<S>,
  root: Key,
  run: RunHandle,
  limit: number,
  observedAt = -1,
  given?: (t: number) => boolean,
): Stepper<S> {
  const stepsKey = foldIn(root, keyTags.steps)
  const due = given ?? run.due
  // Decided once per run: a policy that records nothing an observation reports never needs one before the end.
  const observing = run.enabled && recordsObservations(run.policy)
  let seen = observedAt
  let last: Readonly<Record<string, number>> = {}
  const observe = (state: S, t: number): void => {
    if (!run.enabled) return
    const o = algorithm.observe?.(state, t) ?? {}
    for (const [name, value] of Object.entries(o.metrics ?? {})) run.metric(t, name, value)
    for (const [name, x] of Object.entries(o.tensors ?? {})) run.tensor(t, name, x.role, x.value, x.shape)
    for (const m of o.messages ?? []) {
      run.message(t, m.kind, m.payload, {
        ...(m.from === undefined ? {} : { from: m.from }),
        ...(m.to === undefined ? {} : { to: m.to }),
      })
    }
    if (o.frame !== undefined) run.frame(t, o.frame)
    last = o.metrics ?? {}
    seen = t
  }
  const mark = (state: S, t: number): void => {
    if (run.enabled && shouldRecord(run.policy, { kind: 'checkpoint' }, t)) {
      const taken = captureState(algorithm, state)
      if (taken !== undefined) run.checkpoint(t, taken)
    }
  }
  return {
    init: () => {
      // What the first state builds without a key of its own (an nn module) takes one from the init key.
      const key = foldIn(root, keyTags.init)
      return withBuildKey(key, () => algorithm.init(key, undefined, run))
    },
    verdict: (state, t) => {
      const own = algorithm.done?.(state, t) ?? (t >= limit ? 'completed' : undefined)
      if (own === undefined || own === 'converged' || algorithm.tally === undefined) return own
      return noneScored(algorithm.tally(state)) ? 'diverged' : own
    },
    advance: (state, t) => {
      const next = algorithm.step(state, stepContext(t, foldIn(stepsKey, t), run))
      if (observing && due(t + 1)) observe(next, t + 1)
      mark(next, t + 1)
      return next
    },
    open: (state, t) => {
      if (observing && due(t)) observe(state, t)
    },
    mark,
    close: (state, t) => {
      if (seen !== t) observe(state, t)
      return last
    },
    finish: (state, t) => {
      if (seen !== t && observing && given === undefined) observe(state, t)
    },
    get observedAt() {
      return seen
    },
  }
}

/** What an algorithm reports once, for the paths accepted, into a run that is about to end. */
function concludeRun<S>(
  run: RunHandle,
  algorithm: Algorithm<S>,
  state: S,
  t: number,
  accepted: true | ((path: string) => boolean),
): void {
  if (!run.enabled || algorithm.conclude === undefined) return
  const logs = defaultLogContext(run, t)
  const accepts = accepted === true ? () => true : accepted
  algorithm.conclude(state, {
    t,
    wants: (path) => accepts(path) && logs.wants(path),
    log: (path, value) => {
      if (accepts(path)) logs.log(path, value)
    },
  })
}

/**
 * Run an {@link Algorithm}, recording a traced run.
 *
 * Step keys are `foldIn(stepsKey, t)`, so step `t` draws the same numbers however the run was paused, resumed or
 * replayed. The state is observed on the policy's schedule and always at the last step (and only there when the policy
 * records nothing an observation reports, such as a policy of checkpoints alone); when the policy records checkpoints
 * with an interval (see `checkpointEvery`), a checkpoint is stored at every multiple of the interval, encoded by the
 * algorithm's own `serialise` or by the generic codec.
 *
 * When `init`, a step, an observation or `done` throws, a traced run ends with an `end` event of status `failed` and the
 * error's message as its reason, and the error is thrown on unchanged: a tape never stops short with no end. With no
 * tracer nothing is recorded and the throw is all there is.
 *
 * @param algorithm - The algorithm.
 * @param options - Step budget, seed or key, tracer and policy (or a parent run), and a start state.
 * @returns The final state, steps taken, status and run id.
 * @throws Whatever the algorithm throws, after the run has ended `failed`.
 * @concept algorithm-protocol
 * @index function Run an Algorithm and record a traced run.
 * @example
 * ```ts
 * import { runAlgorithm, recorder } from 'omai-engine/trace'
 * const halve = {
 *   name: 'halve',
 *   config: {},
 *   init: () => 8,
 *   step: (x: number) => x / 2,
 *   done: (x: number) => (x < 1 ? ('converged' as const) : undefined),
 *   observe: (x: number) => ({ metrics: { x } }),
 * }
 * const rec = recorder()
 * runAlgorithm(halve, { seed: 0, maxSteps: 10, tracer: rec }).steps // => 4
 * rec.run() // => trace
 * ```
 */
export function runAlgorithm<S>(algorithm: Algorithm<S>, options: RunOptions): RunResult<S> {
  const info = {
    name: algorithm.name,
    ...drawsRecord(options),
    config: algorithm.config,
    ...runIdOf(algorithm.name, options),
    ...(algorithm.schema === undefined ? {} : { schema: algorithm.schema }),
  }
  const run =
    options.parent !== undefined
      ? options.parent.child({ ...info, ...(options.policy === undefined ? {} : { policy: options.policy }) })
      : startRun(options.tracer ?? nullTracer, {
          ...info,
          ...(options.policy === undefined ? {} : { policy: options.policy }),
        })
  const restore = options.start
  const t0 = restore?.step ?? 0
  const steps = stepper(algorithm, rootKey(options), run, t0 + options.maxSteps)
  let t = t0
  let state: S
  let status: RunStatus | undefined
  // Whatever throws (init, a step, an observation, `done`) leaves a tape that ends `failed` with the message, and goes on.
  try {
    state =
      restore === undefined
        ? steps.init()
        : restore.serialised === true
          ? decodeState(algorithm, restore.state as Json)
          : (restore.state as S)
    steps.open(state, t)
    if (restore === undefined) steps.mark(state, t)
    status = steps.verdict(state, t)
    while (status === undefined) {
      state = steps.advance(state, t)
      t += 1
      status = steps.verdict(state, t)
    }
    const summary = steps.close(state, t)
    if (options.conclude !== undefined && options.conclude !== false)
      concludeRun(run, algorithm, state, t, options.conclude)
    closeRun(run, algorithm, state, t, status, summary, t0 + options.maxSteps)
  } catch (error) {
    failRun(run, t, error)
    throw error
  }
  return { state, steps: t, status, runId: run.runId }
}

/**
 * Step through an algorithm lazily, yielding every state (for live figures and for stepping by hand). Nothing is
 * recorded.
 *
 * @param algorithm - The algorithm.
 * @param options - Seed or key and a step budget.
 * @returns A generator of `{ t, state, status }`; `status` is set on the last item and is what `runAlgorithm` ends with
 *   (the algorithm's own verdict, `completed` when the budget ran out first).
 * @index function Step an algorithm lazily, yielding every state.
 * @example
 * ```ts
 * import { iterate } from 'omai-engine/trace'
 * const count = { name: 'count', config: {}, init: () => 0, step: (s: number) => s + 1 }
 * Array.from(iterate(count, { maxSteps: 3 }), (x) => x.state) // => [0, 1, 2, 3]
 * ```
 */
export function* iterate<S>(
  algorithm: Algorithm<S>,
  options: Pick<RunOptions, 'seed' | 'key' | 'maxSteps'>,
): Generator<{ readonly t: number; readonly state: S; readonly status?: RunStatus }> {
  const run = quietRun(algorithm, options)
  const steps = stepper(algorithm, rootKey(options), run, options.maxSteps)
  let state = steps.init()
  let t = 0
  for (;;) {
    const status = steps.verdict(state, t)
    if (status !== undefined) {
      yield { t, state, status }
      return
    }
    yield { t, state }
    state = steps.advance(state, t)
    t += 1
  }
}

/** Where a sliced run stands: the state at step `t`, and its status once it has finished. */
export interface Slice<S> {
  readonly state: S
  readonly t: number
  readonly status?: RunStatus
  /** The last step whose state was recorded (so the next slice does not record it twice). */
  readonly observedAt?: number
}

/**
 * How much one slice may do: at most `steps` steps, and, with an injected `clock` in milliseconds (the browser timer
 * passed in by the app, say), at most `ms` milliseconds. The library never reads a clock itself, because traces must be
 * deterministic; a time budget only changes where slices end, never what the run computes.
 */
export interface SliceBudget {
  readonly steps?: number
  readonly ms?: number
  readonly clock?: () => number
}

/**
 * The slice a run starts from: the initial state, observed and checkpointed as `runAlgorithm` would, without taking a
 * step (so a session can stand at step 0 until asked to advance).
 *
 * @param algorithm - The algorithm.
 * @param options - Seed or key, a run handle to record into, and `due`: the steps at which to observe the state (default
 *   the run's schedule, `run.due`; a session passes the schedules of its subscription, so a state nobody would record
 *   is not observed).
 * @returns The slice at step 0.
 * @example
 * ```ts
 * import { initialSlice, runFor, type Algorithm } from 'omai-engine/trace'
 * const count: Algorithm<number> = { name: 'count', config: {}, init: () => 0, step: (s) => s + 1 }
 * const first = initialSlice(count, {})
 * [first.t, runFor(count, { steps: 2 }, { maxSteps: 10, from: first }).state] // => [0, 2]
 * ```
 */
export function initialSlice<S>(
  algorithm: Algorithm<S>,
  options: Pick<RunOptions, 'seed' | 'key'> & {
    readonly run?: RunHandle
    readonly due?: (t: number) => boolean
    /** Begin at a state already reached instead of at `init`: it is observed if due, and no checkpoint is stored. */
    readonly at?: { readonly state: S; readonly t: number }
  },
): Slice<S> {
  const run = options.run ?? quietRun(algorithm, options)
  const steps = stepper(algorithm, rootKey(options), run, Number.POSITIVE_INFINITY, -1, options.due)
  const { at } = options
  const state = at === undefined ? steps.init() : at.state
  const t = at?.t ?? 0
  steps.open(state, t)
  if (at === undefined) steps.mark(state, 0)
  return { state, t, observedAt: steps.observedAt }
}

/**
 * Advance an algorithm by one budgeted slice, for long runs on interactive pages: run a slice, yield to the event loop,
 * run the next. Slices continue exactly where the last stopped (step keys are `foldIn(stepsKey, t)`, as in
 * {@link runAlgorithm}), so any sequence of slices computes the same states as one uninterrupted run. With a `run`
 * handle, states are recorded on the policy's schedule and at the end, exactly as `runAlgorithm` records them; the
 * caller ends the run when a slice comes back with a status.
 *
 * @param algorithm - The algorithm.
 * @param budget - Steps and, with an injected clock, milliseconds for this slice (at least one step is taken).
 * @param options - Seed or key and the total step budget as for `runAlgorithm`, the slice to continue from, a run handle
 * to record into, and `due`, the steps at which to observe the state (as for {@link initialSlice}).
 * @returns The slice reached; `status` is set once the algorithm is done or the total budget is used up.
 * @throws OmaiError with code `value` when the budget is not positive.
 * @concept algorithm-protocol
 * @index function Advance an algorithm by one budgeted slice.
 * @example
 * ```ts
 * import { runFor, type Algorithm } from 'omai-engine/trace'
 * const count: Algorithm<number> = { name: 'count', config: {}, init: () => 0, step: (s) => s + 1 }
 * const first = runFor(count, { steps: 4 }, { maxSteps: 10 })
 * first.state // => 4
 * const second = runFor(count, { steps: 100 }, { maxSteps: 10, from: first })
 * [second.state, second.status] // => [10, 'completed']
 * ```
 */
export function runFor<S>(
  algorithm: Algorithm<S>,
  budget: SliceBudget,
  options: Pick<RunOptions, 'seed' | 'key' | 'maxSteps'> & {
    readonly from?: Slice<S>
    readonly run?: RunHandle
    readonly due?: (t: number) => boolean
  },
): Slice<S> {
  const limit = budget.steps ?? Number.POSITIVE_INFINITY
  if (!(limit > 0) || (budget.ms !== undefined && !(budget.ms > 0))) {
    throw new OmaiError('value', 'runFor: the step and time budgets must be positive')
  }
  const run = options.run ?? quietRun(algorithm, options)
  if (options.from?.status !== undefined) return options.from
  const from = options.from ?? initialSlice(algorithm, { ...options, run })
  const steps = stepper(algorithm, rootKey(options), run, options.maxSteps, from.observedAt, options.due)
  const started = budget.clock?.()
  const outOfTime = (): boolean =>
    budget.clock !== undefined && budget.ms !== undefined && budget.clock() - (started ?? 0) >= budget.ms
  let state = from.state
  let t = from.t
  let taken = 0
  let status = steps.verdict(state, t)
  while (status === undefined && taken < limit && !(taken > 0 && outOfTime())) {
    state = steps.advance(state, t)
    t += 1
    taken += 1
    status = steps.verdict(state, t)
  }
  if (status !== undefined) steps.finish(state, t)
  return { state, t, observedAt: steps.observedAt, ...(status === undefined ? {} : { status }) }
}
