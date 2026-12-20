/**
 * Reading recorded traces: metric and tensor series over steps for plotting, messages, episodes and animation frames,
 * the tree of runs by parent link, per-run summaries, `diffRuns` to compare the configuration, seeds and results of
 * two runs, `firstDifference` to find the step and path where two runs first part, and `metricsOfQuantity` to find the metric that is "the objective" of a run whatever its method calls it.
 * A read that names no run takes the outer runs' events, so an inner run that records the same path does not mix into
 * them; when no outer run has any (a sampler's chains, under a run that only holds them), it takes every run's.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { isTensor } from '../tensor/index.ts'
import { innerRunIds, outerFirst, readerOf } from './_tape.ts'
import type {
  EndEvent,
  EpisodeEvent,
  FrameEvent,
  MessageEvent,
  MetricEvent,
  Run,
  RunEvent,
  TensorEvent,
  TraceEvent,
} from './events.ts'
import { changed } from './policy.ts'
import type { MetricQuantity, TraceSchema } from './schema.ts'

/** A time series of one metric. */
export interface Series {
  readonly steps: number[]
  readonly values: number[]
}

function inRun(e: TraceEvent, runId: string | undefined): boolean {
  return runId === undefined || e.runId === runId
}

/** A plain run's events for a read that keeps those `wanted`: of the run named, or else of the outer runs. */
function reading<E extends TraceEvent>(run: Run, wanted: (e: TraceEvent) => e is E, runId: string | undefined): E[] {
  const found = run.events.filter((e): e is E => wanted(e) && inRun(e, runId))
  return runId === undefined ? outerFirst(found, innerRunIds(run.events)) : found
}

/** The `run` events of a trace, in order: from the index when the run is a view of a tape, else by a scan. */
function runEventsOf(run: Run): readonly RunEvent[] {
  return readerOf(run)?.runEvents() ?? run.events.filter((e): e is RunEvent => e.type === 'run')
}

/** The `end` events of a trace, in order. */
function endEventsOf(run: Run): readonly EndEvent[] {
  return readerOf(run)?.endEvents() ?? run.events.filter((e): e is EndEvent => e.type === 'end')
}

/**
 * The values of one metric over steps, for plotting.
 *
 * With runs nested inside it (the trials of a study, the folds of a validation, an inner solve, a sampler's chains), a
 * read that names no `runId` returns what the outer run recorded and not what the runs inside did: name an inner run's
 * `runId` to read it.
 *
 * @param run - The trace.
 * @param name - The metric.
 * @param runId - Restrict to one run (default: the outer runs, or every run when none of them has the metric).
 * @returns Parallel arrays of steps and values.
 * @index function The values of one metric over steps, for plotting.
 * @example
 * ```ts
 * import { metricSeries } from 'omai-engine/trace'
 * const run = { schema: 'omai.run/1' as const, events: [
 *   { type: 'metric' as const, runId: 'r', step: 0, name: 'loss', value: 2 },
 *   { type: 'metric' as const, runId: 'r', step: 1, name: 'loss', value: 1 },
 * ] }
 * metricSeries(run, 'loss') // => { steps: [0, 1], values: [2, 1] }
 * ```
 */
export function metricSeries(run: Run, name: string, runId?: string): Series {
  const view = readerOf(run)
  if (view !== undefined) return view.metricSeries(name, runId)
  const events = reading(run, (e): e is MetricEvent => e.type === 'metric' && e.name === name, runId)
  return { steps: events.map((e) => e.step), values: events.map((e) => e.value) }
}

function isRecord(value: Json | undefined): value is { readonly [key: string]: Json } {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** The names of the metrics in a run event's `channels` (the schema as JSON) that declare a quantity. */
function quantityNamesIn(channelsJson: Json | undefined, quantity: MetricQuantity): string[] {
  if (!isRecord(channelsJson)) return []
  const metrics = channelsJson['metrics']
  if (!isRecord(metrics)) return []
  return Object.entries(metrics)
    .filter(([, declared]) => isRecord(declared) && declared['quantity'] === quantity)
    .map(([name]) => name)
}

/**
 * The names of the metrics that carry a quantity, in the order they were declared: ask for the `objective` or the
 * `stationarity` of a run without knowing what its method called it (`loss`, `cost`, `solver/objective`). More than
 * one name is possible (a method may log a loss and a robust cost that is the same objective); none is the answer for a
 * method that does not tag the quantity and for a tape recorded before quantities existed, so the caller falls back to
 * the names it knows. The names are those of the declaration, and `metricSeries` reads the values under them.
 *
 * For a schema, its metrics are read; for a `run` event, the schema it recorded (`channels`); for a trace, the run
 * events with no parent (the runs a caller started, not the inner runs of a penalty or global method), or the run named
 * by `runId`.
 *
 * @param source - A trace schema, a `run` event, or a recorded trace.
 * @param quantity - What the metric is.
 * @param runId - For a trace, the run to read instead of its root runs.
 * @returns The metric names (empty when none carries the quantity).
 * @index function Metric names that carry a quantity, from a schema or tape.
 * @example
 * ```ts
 * import { channels, metricsOfQuantity } from 'omai-engine/trace'
 * const schema = channels({
 *   metrics: {
 *     loss: { description: 'the loss', direction: 'lower', quantity: 'objective' },
 *     gradNorm: { description: 'the gradient norm', quantity: 'stationarity' },
 *     lr: { description: 'the learning rate' },
 *   },
 * })
 * metricsOfQuantity(schema, 'objective') // => ['loss']
 * metricsOfQuantity(schema, 'evidence') // => []
 * ```
 */
export function metricsOfQuantity(
  source: TraceSchema | RunEvent | Run,
  quantity: MetricQuantity,
  runId?: string,
): string[] {
  if ('metrics' in source) {
    return Object.entries(source.metrics)
      .filter(([, declared]) => declared.quantity === quantity)
      .map(([name]) => name)
  }
  if ('type' in source) return quantityNamesIn(source.channels, quantity)
  const names: string[] = []
  for (const e of runEventsOf(source)) {
    if (runId === undefined ? e.parent !== undefined : e.runId !== runId) continue
    for (const name of quantityNamesIn(e.channels, quantity)) if (!names.includes(name)) names.push(name)
  }
  return names
}

/**
 * The recorded values of one tensor channel over steps.
 *
 * With runs nested inside it (the trials of a study, the folds of a validation, an inner solve, a sampler's chains), a
 * read that names no `runId` returns what the outer run recorded and not what the runs inside did: name an inner run's
 * `runId` to read it.
 *
 * @param run - The trace.
 * @param name - The tensor channel.
 * @param runId - Restrict to one run (default: the outer runs, or every run when none of them has the tensor).
 * @returns The tensor events in order.
 * @index function The recorded values of one tensor channel over steps.
 * @example
 * ```ts
 * import { tensorSeries } from 'omai-engine/trace'
 * tensorSeries({ schema: 'omai.run/1', events: [] }, 'w') // => []
 * ```
 */
export function tensorSeries(run: Run, name: string, runId?: string): TensorEvent[] {
  const view = readerOf(run)
  if (view !== undefined) return view.tensorSeries(name, runId)
  return reading(run, (e): e is TensorEvent => e.type === 'tensor' && e.name === name, runId)
}

/**
 * The messages of a trace, optionally of one kind.
 *
 * With runs nested inside it (the trials of a study, the folds of a validation, an inner solve, a sampler's chains), a
 * read that names no `runId` returns what the outer run recorded and not what the runs inside did: name an inner run's
 * `runId` to read it.
 *
 * Messages are kept only when the run's policy selects them: a run given no policy records its metrics alone
 * (`policies.minimal`), and a session records the message paths it subscribes to. A kind the run's policy left out is
 * refused rather than read as empty, since no messages and messages not recorded are not the same thing.
 *
 * @param run - The trace.
 * @param kind - The message kind.
 * @param runId - Restrict to one run (default: the outer runs, or every run when none of them has such a message).
 * @returns The message events in order.
 * @throws OmaiError with code `value` when no message of `kind` is on the tape and the run's policy left that kind out.
 * @index function The messages of a trace, optionally of one kind.
 * @example
 * ```ts
 * import { messages } from 'omai-engine/trace'
 * messages({ schema: 'omai.run/1', events: [] }) // => []
 * const run = { type: 'run' as const, runId: 'r', name: 'rrt', seed: 0, version: '0', config: {}, recordedMessages: [] }
 * messages({ schema: 'omai.run/1', events: [run] }, 'rewire') // => throws value
 * ```
 */
export function messages(run: Run, kind?: string, runId?: string): MessageEvent[] {
  const view = readerOf(run)
  const wanted = (e: TraceEvent): e is MessageEvent => e.type === 'message' && (kind === undefined || e.kind === kind)
  const found = view !== undefined ? view.messages(kind, runId) : reading(run, wanted, runId)
  if (kind !== undefined && found.length === 0) refuseUnrecorded(run, kind, runId)
  return found
}

/** Throw when the runs a read is of (the one named, or else the outer ones) all kept their messages without `kind`. */
function refuseUnrecorded(run: Run, kind: string, runId: string | undefined): void {
  const runs = runEventsOf(run).filter((e) => (runId === undefined ? e.parent === undefined : e.runId === runId))
  const left = runs.filter((e) => e.recordedMessages !== undefined && !e.recordedMessages.includes(kind))
  if (runs.length === 0 || left.length < runs.length) return
  const kept = left[0]?.recordedMessages ?? []
  throw new OmaiError(
    'value',
    `messages: '${kind}' was not recorded: the policy of run ${left[0]?.runId} kept ` +
      `${kept.length === 0 ? 'no messages (a run given no policy keeps its metrics alone)' : `only ${kept.join(', ')}`}; ` +
      `record it with messages: true or ['${kind}'] in the policy, or subscribe to it in a session`,
  )
}

/** One event of what happened inside a step: its step, its position within the step, its path and its payload. */
export interface SubStep<E extends Json = Json> {
  readonly step: number
  /** The position among the recorded events of its step, from 0. */
  readonly index: number
  readonly kind: string
  readonly event: E
}

/**
 * What happened inside the steps of a run: the message events an algorithm emitted during its steps
 * (`ctx.emit(path, payload)`), in the order they were emitted, numbered within each step. The payload type is the
 * algorithm's own event type (see `docs/design/sub-step-events.md`); the run must have been recorded with messages
 * kept (`tracePolicy({ messages: true })` or a session subscribing to the paths).
 *
 * With runs nested inside it (the trials of a study, the folds of a validation, an inner solve, a sampler's chains), a
 * read that names no `runId` returns what the outer run recorded and not what the runs inside did: name an inner run's
 * `runId` to read it.
 *
 * @param run - The trace.
 * @param options - Only the events of one step, of some paths (kinds) or of one run.
 * @returns The events in order.
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { subSteps } from 'omai-engine/trace'
 * const run = { schema: 'omai.run/1' as const, events: [
 *   { type: 'message' as const, runId: 'r', step: 0, kind: 'rule', payload: { rule: 'decompose' } },
 *   { type: 'message' as const, runId: 'r', step: 0, kind: 'equation', payload: { equation: 'X = a' } },
 *   { type: 'message' as const, runId: 'r', step: 1, kind: 'rule', payload: { rule: 'eliminate' } },
 * ] }
 * subSteps(run, { step: 0 }).map((e) => [e.index, e.kind]) // => [[0, 'rule'], [1, 'equation']]
 * ```
 */
export function subSteps<E extends Json = Json>(
  run: Run,
  options: { readonly step?: number; readonly kind?: string | readonly string[]; readonly runId?: string } = {},
): SubStep<E>[] {
  const view = readerOf(run)
  if (view !== undefined) return view.subSteps<E>(options)
  const kinds =
    options.kind === undefined ? undefined : typeof options.kind === 'string' ? [options.kind] : options.kind
  const seen = new Map<string, number>()
  const out: SubStep<E>[] = []
  const wanted = (e: TraceEvent): e is MessageEvent =>
    e.type === 'message' && (kinds === undefined || kinds.includes(e.kind))
  // Whether the outer runs record these kinds is asked over every step, so a step they are silent at stays empty.
  const inner = options.runId === undefined ? innerRunIds(run.events) : new Set<string>()
  const outerOnly = inner.size > 0 && run.events.some((e) => wanted(e) && !inner.has(e.runId))
  for (const e of run.events) {
    if (e.type !== 'message' || !inRun(e, options.runId) || (outerOnly && inner.has(e.runId))) continue
    // The index counts every message of the step and run, so it does not change with the filters.
    const slot = `${e.runId}:${e.step}`
    const index = seen.get(slot) ?? 0
    seen.set(slot, index + 1)
    if (options.step !== undefined && e.step !== options.step) continue
    if (kinds !== undefined && !kinds.includes(e.kind)) continue
    out.push({ step: e.step, index, kind: e.kind, event: e.payload as E })
  }
  return out
}

/**
 * The episodes of a trace.
 *
 * With runs nested inside it (the trials of a study, the folds of a validation, an inner solve, a sampler's chains), a
 * read that names no `runId` returns what the outer run recorded and not what the runs inside did: name an inner run's
 * `runId` to read it.
 *
 * @param run - The trace.
 * @param runId - Restrict to one run (default: the outer runs, or every run when none of them has an episode).
 * @returns The episode events in order.
 * @index function The episodes of a trace.
 * @example
 * ```ts
 * import { episodes } from 'omai-engine/trace'
 * episodes({ schema: 'omai.run/1', events: [] }) // => []
 * ```
 */
export function episodes(run: Run, runId?: string): EpisodeEvent[] {
  const view = readerOf(run)
  if (view !== undefined) return view.episodes(runId)
  return reading(run, (e): e is EpisodeEvent => e.type === 'episode', runId)
}

/**
 * The frames of a trace, as `{ step, frame }` pairs for building animations.
 *
 * With runs nested inside it (the trials of a study, the folds of a validation, an inner solve, a sampler's chains), a
 * read that names no `runId` returns what the outer run recorded and not what the runs inside did: name an inner run's
 * `runId` to read it.
 *
 * @param run - The trace.
 * @param runId - Restrict to one run (default: the outer runs, or every run when none of them has a frame).
 * @returns The frames in order.
 * @example
 * ```ts
 * import { frames } from 'omai-engine/trace'
 * frames({ schema: 'omai.run/1', events: [] }) // => []
 * ```
 */
export function frames(run: Run, runId?: string): { readonly step: number; readonly frame: Json }[] {
  const view = readerOf(run)
  if (view !== undefined) return view.frames(runId)
  return reading(run, (e): e is FrameEvent => e.type === 'frame', runId).map((e) => ({ step: e.step, frame: e.frame }))
}

/** A node of a run tree. */
export interface RunNode {
  readonly run: RunEvent
  readonly end: EndEvent | undefined
  readonly children: readonly RunNode[]
}

/**
 * The runs of a trace arranged as a tree by their parent links (a study with trials, an outer loop with inner solves).
 *
 * @param run - The trace.
 * @returns The root runs with their children.
 * @example
 * ```ts
 * import { runTree } from 'omai-engine/trace'
 * runTree({ schema: 'omai.run/1', events: [] }) // => []
 * ```
 */
export function runTree(run: Run): RunNode[] {
  const runs = runEventsOf(run)
  const ends = new Map(endEventsOf(run).map((e) => [e.runId, e]))
  const build = (r: RunEvent): RunNode => ({
    run: r,
    end: ends.get(r.runId),
    children: runs.filter((c) => c.parent === r.runId).map(build),
  })
  return runs.filter((r) => r.parent === undefined || !runs.some((p) => p.runId === r.parent)).map(build)
}

/**
 * The final status, step count and summary metrics of each run in a trace.
 *
 * @param run - The trace.
 * @returns One summary per run, keyed by run id.
 * @example
 * ```ts
 * import { summary } from 'omai-engine/trace'
 * summary({ schema: 'omai.run/1', events: [{ type: 'end', runId: 'r', status: 'converged', steps: 3, summary: { loss: 0 } }] }).r.steps // => 3
 * ```
 */
export function summary(run: Run): Record<string, EndEvent> {
  const out: Record<string, EndEvent> = {}
  for (const e of endEventsOf(run)) out[e.runId] = e
  return out
}

/**
 * Compare two runs: configuration differences, seeds, versions, statuses and final metrics.
 *
 * @param a - The first trace (its first run is compared).
 * @param b - The second trace.
 * @returns The differing fields.
 * @index function Compare two runs: configuration differences, seeds, versions, statuses and final metrics.
 * @example
 * ```ts
 * import { diffRuns } from 'omai-engine/trace'
 * const r = (lr: number) => ({ schema: 'omai.run/1' as const, events: [{ type: 'run' as const, runId: 'x', name: 'sgd', seed: 0, version: '1', config: { lr } }] })
 * diffRuns(r(0.1), r(0.2)).config // => { lr: [0.1, 0.2] }
 * ```
 */
export function diffRuns(
  a: Run,
  b: Run,
): {
  readonly config: Record<string, [Json | undefined, Json | undefined]>
  readonly seed?: [number | null, number | null]
  readonly version?: [string, string]
  readonly status?: [string | undefined, string | undefined]
  readonly metrics: Record<string, [number | undefined, number | undefined]>
} {
  const ra = runEventsOf(a)[0]
  const rb = runEventsOf(b)[0]
  const ea = endEventsOf(a).find((e) => e.runId === ra?.runId)
  const eb = endEventsOf(b).find((e) => e.runId === rb?.runId)
  const ca = (ra?.config ?? {}) as Record<string, Json>
  const cb = (rb?.config ?? {}) as Record<string, Json>
  const config: Record<string, [Json | undefined, Json | undefined]> = {}
  for (const k of new Set([...Object.keys(ca), ...Object.keys(cb)])) {
    if (JSON.stringify(ca[k]) !== JSON.stringify(cb[k])) config[k] = [ca[k], cb[k]]
  }
  const metrics: Record<string, [number | undefined, number | undefined]> = {}
  for (const k of new Set([...Object.keys(ea?.summary ?? {}), ...Object.keys(eb?.summary ?? {})])) {
    const x = ea?.summary[k]
    const y = eb?.summary[k]
    if (x !== y) metrics[k] = [x, y]
  }
  return {
    config,
    ...(ra?.seed === rb?.seed ? {} : { seed: [ra?.seed ?? null, rb?.seed ?? null] as [number | null, number | null] }),
    ...(ra?.version === rb?.version ? {} : { version: [ra?.version ?? '', rb?.version ?? ''] as [string, string] }),
    ...(ea?.status === eb?.status
      ? {}
      : { status: [ea?.status, eb?.status] as [string | undefined, string | undefined] }),
    metrics,
  }
}

/** Where two traces first part: the step and path, the run, and what each trace holds there. */
export interface Difference {
  /** The step, in the count of the run it is in. */
  readonly step: number
  /** A metric or tensor name, a message kind, or `frame`, `episode`, `checkpoint` (the state) or `end`. */
  readonly path: string
  /** The run's id, as `a` has it (as `b` has it when only `b` holds the record). */
  readonly runId: string
  /** What each trace holds there: `undefined` where it holds nothing. */
  readonly a: Json | undefined
  readonly b: Json | undefined
}

// The step a trace's run starts at: 0, or the step a fork was taken at, which its run id ends with.
function startOf(run: Run): number {
  const at = /@(\d+)$/.exec(run.events.find((e) => e.type === 'run')?.runId ?? '')
  return Number(at?.[1] ?? 0)
}

/** One record of a trace, with what pairs it to the other trace's: the run, the path, the step and how many before. */
interface Placed {
  readonly slot: string
  readonly step: number
  readonly path: string
  readonly runId: string
  /** Whether the run is inside no other. */
  readonly outer: boolean
  /** Whether it is a checkpointed state. */
  readonly state: boolean
  readonly value: unknown
}

// What an event records: its path, its step, its value and what tells it from others of its path (the step, but for an
// episode its number and for the end nothing). `undefined` for events that say nothing about what a run did.
function recordOf(e: TraceEvent, last: number): readonly [string, number, unknown, number] | undefined {
  switch (e.type) {
    case 'metric':
      return [e.name, e.step, e.value, e.step]
    case 'tensor': {
      const { type: _type, runId: _runId, step, name, ...held } = e
      return [name, step, held, step]
    }
    case 'message': {
      const { kind, step, from, to, payload } = e
      // A measured time differs between any two runs.
      if (kind === 'timing') return undefined
      return [kind, step, from === undefined && to === undefined ? payload : { from, to, payload }, step]
    }
    case 'frame':
      return ['frame', e.step, e.frame, e.step]
    case 'episode': {
      const { type: _type, runId: _runId, ...held } = e
      return ['episode', last, held, e.episode]
    }
    case 'checkpoint':
      return ['checkpoint', e.step, e.state, e.step]
    case 'end':
      return ['end', e.steps, { status: e.status, steps: e.steps, summary: e.summary }, 0]
    default:
      return undefined
  }
}

// The records of a trace in the order they were written. Runs are told apart by their place in the tree, not by their
// ids, which carry the seed: an outer run by its order, an inner one by its parent, name and order.
function placed(run: Run): Placed[] {
  const runs = new Map<string, string>()
  const counts = new Map<string, number>()
  const last = new Map<string, number>()
  const out: Placed[] = []
  const next = (of: string): number => {
    const n = counts.get(of) ?? 0
    counts.set(of, n + 1)
    return n
  }
  for (const e of run.events) {
    if (e.type === 'run') {
      const group = e.parent === undefined ? '' : `${runs.get(e.parent) ?? e.parent}/${e.name}`
      runs.set(e.runId, `${group}#${next(group)}`)
      continue
    }
    const record = recordOf(e, last.get(e.runId) ?? 0)
    if (record === undefined) continue
    const [path, step, value, at] = record
    last.set(e.runId, step)
    const id = runs.get(e.runId) ?? e.runId
    const slot = `${id} ${e.type} ${path} ${at}`
    out.push({
      slot: `${slot} ${next(slot)}`,
      step,
      path,
      runId: e.runId,
      outer: !id.includes('/'),
      state: e.type === 'checkpoint',
      value,
    })
  }
  return out
}

// Whether two recorded values differ: numbers by more than the tolerance, anything else in its shape or in any part.
function differs(a: unknown, b: unknown, tolerance: number): boolean {
  if (typeof a === 'number' && typeof b === 'number') return changed(a, b, tolerance)
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return a !== b
  if (isTensor(a) || isTensor(b))
    return !isTensor(a) || !isTensor(b) || differs(a.shape, b.shape, 0) || changed(a.data, b.data, tolerance)
  const x = a as Readonly<Record<string, unknown>>
  const y = b as Readonly<Record<string, unknown>>
  // A field left undefined is a field a saved trace does not have.
  const keys = Object.keys(x).filter((k) => x[k] !== undefined)
  return (
    keys.length !== Object.keys(y).filter((k) => y[k] !== undefined).length ||
    keys.some((k) => differs(x[k], y[k], tolerance))
  )
}

/**
 * The first place two traces part, in the order they were recorded: the step and path where a value differs by more than
 * the tolerance, or where one trace holds a record and the other none. It compares what the runs did (metrics, tensors,
 * messages, frames, episodes, how each ended, and the states where both checkpointed one), not what they were given:
 * `diffRuns` compares the configurations and seeds. Compare traces recorded under the same subscription, or a path one
 * of them left out is reported as the difference. A fork is compared from the step it starts at.
 *
 * @param a - One trace.
 * @param b - The other.
 * @param options - `tolerance`: the largest difference between two numbers that still counts as the same (default 0).
 * @returns Where they part, or `undefined` when they do not.
 * @index function The first step and path where two traces differ, within a tolerance.
 * @example
 * ```ts
 * import { firstDifference, recorder, startRun } from 'omai-engine/trace'
 * const of = (values: readonly number[]) => {
 *   const rec = recorder()
 *   const run = startRun(rec, { name: 'x', seed: 0, config: {} })
 *   values.forEach((v, t) => run.metric(t, 'loss', v))
 *   return rec.run()
 * }
 * firstDifference(of([3, 2, 1]), of([3, 2.5, 1])) // => { step: 1, path: 'loss', runId: 'x:0', a: 2, b: 2.5 }
 * firstDifference(of([3, 2, 1]), of([3, 2, 1 + 1e-12]), { tolerance: 1e-9 }) // => undefined
 * ```
 */
export function firstDifference(a: Run, b: Run, options: { readonly tolerance?: number } = {}): Difference | undefined {
  const tolerance = options.tolerance ?? 0
  const both = [placed(a), placed(b)] as const
  // A fork records from the step it starts at: what the other trace recorded before has nothing to pair with.
  const from = Math.max(startOf(a), startOf(b))
  const [left, right] = both.map((records) => records.filter((r) => !r.outer || r.step >= from)) as [Placed[], Placed[]]
  // Nor, at that step, has what was made of the state the fork was given: a fork does not record it again.
  const unpaired = (r: Placed): boolean => !(from > 0 && r.outer && r.step === from)
  const inLeft = new Map(left.map((r) => [r.slot, r]))
  const inRight = new Map(right.map((r) => [r.slot, r]))
  const found = (r: Placed, x: unknown, y: unknown): Difference => ({
    step: r.step,
    path: r.path,
    runId: r.runId,
    a: x as Json | undefined,
    b: y as Json | undefined,
  })
  // What was logged: the earlier of the first record of `a` that `b` does not match and of `b` that `a` lacks.
  const i = left.findIndex((r) => {
    const other = inRight.get(r.slot)
    return !r.state && (other === undefined ? unpaired(r) : differs(r.value, other.value, tolerance))
  })
  const j = right.findIndex((r) => !r.state && !inLeft.has(r.slot) && unpaired(r))
  const l = left[i]
  const r = right[j]
  const logged =
    l !== undefined && (r === undefined || i <= j)
      ? { at: i, difference: found(l, l.value, inRight.get(l.slot)?.value) }
      : r === undefined
        ? undefined
        : { at: j, difference: found(r, undefined, r.value) }
  // A state that only one trace checkpointed says nothing: they may have kept them at other intervals.
  const k = left.findIndex((s) => {
    const other = inRight.get(s.slot)
    return s.state && other !== undefined && differs(s.value, other.value, tolerance)
  })
  const s = left[k]
  if (s === undefined) return logged?.difference
  const state = found(s, s.value, inRight.get(s.slot)?.value)
  if (logged === undefined) return state
  // The state answers only when it parted before anything logged did, at an earlier step: a path says more.
  const { at, difference } = logged
  return k < at && !(state.runId === difference.runId && state.step >= difference.step) ? state : difference
}
