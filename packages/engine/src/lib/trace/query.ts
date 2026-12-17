/**
 * Reading recorded traces: metric and tensor series over steps for plotting, messages, episodes and animation frames,
 * the tree of runs by parent link, per-run summaries, `diffRuns` to compare the configuration, seeds and results of
 * two runs, and `metricsOfQuantity` to find the metric that is "the objective" of a run whatever its method calls it.
 * A read that names no run takes the outer runs' events, so an inner run that records the same path does not mix into
 * them; when no outer run has any (a sampler's chains, under a run that only holds them), it takes every run's.
 */

import type { Json } from '../base/index.ts'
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
 * @param run - The trace.
 * @param kind - The message kind.
 * @param runId - Restrict to one run (default: the outer runs, or every run when none of them has such a message).
 * @returns The message events in order.
 * @index function The messages of a trace, optionally of one kind.
 * @example
 * ```ts
 * import { messages } from 'omai-engine/trace'
 * messages({ schema: 'omai.run/1', events: [] }) // => []
 * ```
 */
export function messages(run: Run, kind?: string, runId?: string): MessageEvent[] {
  const view = readerOf(run)
  if (view !== undefined) return view.messages(kind, runId)
  const wanted = (e: TraceEvent): e is MessageEvent => e.type === 'message' && (kind === undefined || e.kind === kind)
  return reading(run, wanted, runId)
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
