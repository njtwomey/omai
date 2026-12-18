/**
 * The implementation of the tape (`tape.ts` says what it is for): the append-only log with tombstones and compaction, the
 * index that catches up over the events appended since the last read, the readers that answer `query.ts` and `seek` from
 * it, and the view class a session hands out as its run. Internal to `trace`: `recorder()` builds the tape, the readers
 * of `query.ts` and `checkpoint.ts` ask `readerOf` whether a run is a view.
 */

import type { Json } from '../base/index.ts'
import type {
  CheckpointEvent,
  EndEvent,
  EpisodeEvent,
  FrameEvent,
  MessageEvent,
  MetricEvent,
  RunEvent,
  TensorEvent,
  TraceEvent,
} from './events.ts'
import type { Series, SubStep } from './query.ts'
import type { RunView, Tape, TapeSince } from './tape.ts'

/** Below this many dead events the log is not worth compacting. */
const COMPACT_FLOOR = 16

/**
 * The positions in the log of the live events of one path, in order. Entries before `head` belong to events that were
 * forgotten from the front (the usual case: a window drops its oldest); a metric path also keeps its steps and values as
 * two columns, so a series is a copy of them.
 */
class Path {
  readonly pos: number[] = []
  readonly steps: number[] = []
  readonly values: number[] = []
  head = 0
  readonly columns: boolean

  constructor(columns: boolean) {
    this.columns = columns
  }

  /** The entry index one past the last entry whose position is below `limit` (at least `head`). */
  end(limit: number): number {
    const pos = this.pos
    const n = pos.length
    if (n === this.head || (pos[n - 1] as number) < limit) return n
    let lo = this.head
    let hi = n
    while (lo < hi) {
      const mid = (lo + hi) >>> 1
      if ((pos[mid] as number) < limit) lo = mid + 1
      else hi = mid
    }
    return lo
  }

  /** Remove the entry at log position `p`: from the front by moving the head, from the middle by splicing. */
  drop(p: number): void {
    const pos = this.pos
    let lo = this.head
    let hi = pos.length
    while (lo < hi) {
      const mid = (lo + hi) >>> 1
      if ((pos[mid] as number) < p) lo = mid + 1
      else hi = mid
    }
    if (lo >= pos.length || pos[lo] !== p) return
    if (lo === this.head) {
      this.head += 1
      // Give the dead front back once it is the larger part.
      if (this.head >= 1024 && this.head * 2 >= pos.length) {
        pos.splice(0, this.head)
        if (this.columns) {
          this.steps.splice(0, this.head)
          this.values.splice(0, this.head)
        }
        this.head = 0
      }
      return
    }
    pos.splice(lo, 1)
    if (this.columns) {
      this.steps.splice(lo, 1)
      this.values.splice(lo, 1)
    }
  }
}

function pathOf(paths: Map<string, Path>, name: string, columns: boolean): Path {
  let path = paths.get(name)
  if (path === undefined) {
    path = new Path(columns)
    paths.set(name, path)
  }
  return path
}

const inRun = (e: { readonly runId: string }, runId: string | undefined): boolean =>
  runId === undefined || e.runId === runId

/** The ids of the runs of a trace that run inside another: those whose `run` event names a parent. */
export function innerRunIds(events: readonly TraceEvent[]): Set<string> {
  const out = new Set<string>()
  for (const e of events) if (e.type === 'run' && e.parent !== undefined) out.add(e.runId)
  return out
}

/**
 * What a read that names no run takes: the events of the outer runs when they have any, else all of them (a trace whose
 * outer run only holds its children, as the chains of a sampler). The readers of `query.ts` and the tape's index share it.
 */
export function outerFirst<E extends { readonly runId: string }>(events: E[], inner: ReadonlySet<string>): E[] {
  if (inner.size === 0) return events
  const outer = events.filter((e) => !inner.has(e.runId))
  return outer.length > 0 ? outer : events
}

/** The recorder's tape: see `tape.ts`. */
export class EventTape implements Tape {
  // The log: events in the order they arrived, `undefined` where one was forgotten.
  private readonly log: (TraceEvent | undefined)[] = []
  // The serial of the event at each position, once a compaction has moved events (until then a position is its own serial).
  private serials: number[] | undefined
  // The number of events ever appended: the serial of the next one.
  private appended = 0
  private dead = 0
  private forgottenCount = 0
  // The index. `indexed` is how many positions of the log it has read.
  private indexed = 0
  private metrics = new Map<string, Path>()
  private tensors = new Map<string, Path>()
  private kinds = new Map<string, Path>()
  private allMessages = new Path(false)
  private frameList = new Path(false)
  private episodeList = new Path(false)
  private runList = new Path(false)
  private endList = new Path(false)
  private checkpointList = new Path(false)
  // Whether the checkpoints arrived in step order (they do unless child runs write their own), so a seek can bisect.
  private checkpointsSorted = true
  private checkpointLast = Number.NEGATIVE_INFINITY
  // The messages of each step (all runs), built the first time a step is asked for; `byStepTo` is how far it has read.
  private byStep: Map<number, number[]> | undefined
  private byStepTo = 0
  private compacted = 0
  // The inner runs among the run events the last read saw, and how many times they were worked out.
  private innerKept: { readonly head: number; readonly end: number; readonly ids: ReadonlySet<string> } | undefined
  private scans = 0
  private readonly floor: number

  /** @param floor - Below this many dead events the log is not compacted (the tests lower it to compact often). */
  constructor(floor: number = COMPACT_FLOOR) {
    this.floor = floor
  }

  append(event: TraceEvent): void {
    this.log.push(event)
    const serials = this.serials
    if (serials !== undefined) serials.push(this.appended)
    this.appended += 1
  }

  /** Drop one event by identity (the last one that is the same object); an unknown one is ignored. */
  forget(event: TraceEvent): void {
    const log = this.log
    // The forgotten event is usually near the end (a path's window of the last few), so search from there.
    const i = log.lastIndexOf(event)
    if (i < 0) return
    log[i] = undefined
    this.dead += 1
    this.forgottenCount += 1
    if (i < this.indexed) this.unindex(i, event)
    if (this.dead >= this.floor && this.dead * 4 > log.length) this.compact()
  }

  get events(): readonly TraceEvent[] {
    if (this.dead > 0) this.compact()
    return this.log as TraceEvent[]
  }

  get size(): number {
    return this.log.length - this.dead
  }

  get version(): number {
    return this.appended + this.forgottenCount
  }

  get forgotten(): number {
    return this.forgottenCount
  }

  /** How many times the log has been compacted. */
  get compactions(): number {
    return this.compacted
  }

  /** How many times the runs inside others were worked out for a read (a read of a tape that has not changed reuses them). */
  get innerScans(): number {
    return this.scans
  }

  view(): RunView {
    return new TapeRunView(this, this.appended)
  }

  since(cursor: number): TapeSince {
    const log = this.log
    const events: TraceEvent[] = []
    for (let i = this.positionOf(cursor); i < log.length; i++) {
      const e = log[i]
      if (e !== undefined) events.push(e)
    }
    return { events, cursor: this.appended }
  }

  // ---- positions and serials ----

  /** The position of the first event with serial `serial` or later (the log's length when there is none). */
  private positionOf(serial: number): number {
    const n = this.log.length
    if (serial <= 0) return 0
    if (serial >= this.appended) return n
    const serials = this.serials
    if (serials === undefined) return Math.min(serial, n)
    let lo = 0
    let hi = n
    while (lo < hi) {
      const mid = (lo + hi) >>> 1
      if ((serials[mid] as number) < serial) lo = mid + 1
      else hi = mid
    }
    return lo
  }

  /** Rewrite the log without its tombstones, in place (so the array a reader holds stays the log). */
  private compact(): void {
    const log = this.log
    const old = this.serials
    const serials = old ?? []
    let w = 0
    for (let i = 0; i < log.length; i++) {
      const e = log[i]
      if (e === undefined) continue
      // `old` and `serials` are one array after the first compaction: read the slot before it is overwritten.
      const serial = old === undefined ? i : (old[i] as number)
      log[w] = e
      serials[w] = serial
      w += 1
    }
    log.length = w
    serials.length = w
    this.serials = serials
    this.dead = 0
    this.compacted += 1
    this.resetIndex()
  }

  private resetIndex(): void {
    this.indexed = 0
    this.metrics = new Map()
    this.tensors = new Map()
    this.kinds = new Map()
    this.allMessages = new Path(false)
    this.frameList = new Path(false)
    this.episodeList = new Path(false)
    this.runList = new Path(false)
    this.innerKept = undefined
    this.endList = new Path(false)
    this.checkpointList = new Path(false)
    this.checkpointsSorted = true
    this.checkpointLast = Number.NEGATIVE_INFINITY
    this.byStep = undefined
    this.byStepTo = 0
  }

  // ---- the index ----

  /** Take an event that was already indexed out of the index (its slot in the log is already a tombstone). */
  private unindex(i: number, e: TraceEvent): void {
    switch (e.type) {
      case 'metric':
        this.metrics.get(e.name)?.drop(i)
        return
      case 'tensor':
        this.tensors.get(e.name)?.drop(i)
        return
      case 'message':
        this.kinds.get(e.kind)?.drop(i)
        this.allMessages.drop(i)
        return
      case 'frame':
        this.frameList.drop(i)
        return
      case 'episode':
        this.episodeList.drop(i)
        return
      case 'run':
        this.runList.drop(i)
        this.innerKept = undefined
        return
      case 'end':
        this.endList.drop(i)
        return
      case 'checkpoint':
        this.checkpointList.drop(i)
        return
      default:
        break
    }
  }

  /** Read the events appended since the last read into the index. */
  private catchUp(): void {
    const log = this.log
    const n = log.length
    for (let i = this.indexed; i < n; i++) {
      const e = log[i]
      if (e === undefined) continue
      switch (e.type) {
        case 'metric': {
          const path = pathOf(this.metrics, e.name, true)
          path.pos.push(i)
          path.steps.push(e.step)
          path.values.push(e.value)
          break
        }
        case 'tensor':
          pathOf(this.tensors, e.name, false).pos.push(i)
          break
        case 'message':
          pathOf(this.kinds, e.kind, false).pos.push(i)
          this.allMessages.pos.push(i)
          break
        case 'frame':
          this.frameList.pos.push(i)
          break
        case 'episode':
          this.episodeList.pos.push(i)
          break
        case 'run':
          this.runList.pos.push(i)
          break
        case 'end':
          this.endList.pos.push(i)
          break
        case 'checkpoint':
          if (e.step < this.checkpointLast) this.checkpointsSorted = false
          else this.checkpointLast = e.step
          this.checkpointList.pos.push(i)
          break
        default:
          break
      }
    }
    this.indexed = n
  }

  /** The log position bound of a view made when `upto` events had been appended. */
  private limit(upto: number): number {
    return this.positionOf(upto)
  }

  // ---- reads, each bounded to what had been appended when the view was made ----

  /** The live events a view reads, in order: a copy of the log up to its bound. */
  eventsUpTo(upto: number): TraceEvent[] {
    const log = this.log
    const limit = this.limit(upto)
    if (this.dead === 0) return log.slice(0, limit) as TraceEvent[]
    const out: TraceEvent[] = []
    for (let i = 0; i < limit; i++) {
      const e = log[i]
      if (e !== undefined) out.push(e)
    }
    return out
  }

  metricSeries(upto: number, name: string, runId: string | undefined): Series {
    this.catchUp()
    const path = this.metrics.get(name)
    if (path === undefined) return { steps: [], values: [] }
    const end = path.end(this.limit(upto))
    const inner = runId === undefined ? this.innerAt(upto) : undefined
    const whole = (): Series => ({ steps: path.steps.slice(path.head, end), values: path.values.slice(path.head, end) })
    if (inner?.size === 0) return whole()
    const steps: number[] = []
    const values: number[] = []
    for (let k = path.head; k < end; k++) {
      const id = (this.log[path.pos[k] as number] as MetricEvent).runId
      if (inner === undefined ? id !== runId : inner.has(id)) continue
      steps.push(path.steps[k] as number)
      values.push(path.values[k] as number)
    }
    // No outer run records the path: the read takes what there is.
    return inner !== undefined && steps.length === 0 ? whole() : { steps, values }
  }

  tensorSeries(upto: number, name: string, runId: string | undefined): TensorEvent[] {
    this.catchUp()
    const path = this.tensors.get(name)
    return path === undefined ? [] : this.read<TensorEvent>(path, upto, runId)
  }

  messages(upto: number, kind: string | undefined, runId: string | undefined): MessageEvent[] {
    this.catchUp()
    const path = kind === undefined ? this.allMessages : this.kinds.get(kind)
    return path === undefined ? [] : this.read<MessageEvent>(path, upto, runId)
  }

  frames(upto: number, runId: string | undefined): { readonly step: number; readonly frame: FrameEvent['frame'] }[] {
    this.catchUp()
    return this.read<FrameEvent>(this.frameList, upto, runId).map((e) => ({ step: e.step, frame: e.frame }))
  }

  episodes(upto: number, runId: string | undefined): EpisodeEvent[] {
    this.catchUp()
    return this.read<EpisodeEvent>(this.episodeList, upto, runId)
  }

  runEvents(upto: number): RunEvent[] {
    this.catchUp()
    return this.collect<RunEvent>(this.runList, upto, undefined)
  }

  endEvents(upto: number): EndEvent[] {
    this.catchUp()
    return this.collect<EndEvent>(this.endList, upto, undefined)
  }

  /** The events of a path for a read: those of the run it names, or of the outer runs. */
  private read<E extends TraceEvent & { readonly runId: string }>(
    path: Path,
    upto: number,
    runId: string | undefined,
  ): E[] {
    const found = this.collect<E>(path, upto, runId)
    return runId === undefined ? outerFirst(found, this.innerAt(upto)) : found
  }

  /** The events of a path below the view's bound, from the log, those of one run when asked. */
  private collect<E extends TraceEvent & { readonly runId: string }>(
    path: Path,
    upto: number,
    runId: string | undefined,
  ): E[] {
    const log = this.log
    const out: E[] = []
    const end = path.end(this.limit(upto))
    for (let k = path.head; k < end; k++) {
      const e = log[path.pos[k] as number] as E
      if (inRun(e, runId)) out.push(e)
    }
    return out
  }

  subSteps<E extends Json>(
    upto: number,
    options: { readonly step?: number; readonly kind?: string | readonly string[]; readonly runId?: string },
  ): SubStep<E>[] {
    this.catchUp()
    const log = this.log
    const limit = this.limit(upto)
    const kinds =
      options.kind === undefined ? undefined : typeof options.kind === 'string' ? [options.kind] : options.kind
    const out: SubStep<E>[] = []
    const seen = new Map<string, number>()
    const takes = this.takenBy(limit, upto, kinds, options.runId)
    if (options.step !== undefined) {
      if (Number.isNaN(options.step)) return out
      // The messages of one step, in order: the index of an event counts those of its run before it, whatever the filters.
      for (const p of this.messagesAtStep(options.step)) {
        if (p >= limit) break
        const e = log[p] as MessageEvent | undefined
        if (e === undefined || !takes(e)) continue
        const index = seen.get(e.runId) ?? 0
        seen.set(e.runId, index + 1)
        if (kinds !== undefined && !kinds.includes(e.kind)) continue
        out.push({ step: e.step, index, kind: e.kind, event: e.payload as E })
      }
      return out
    }
    const all = this.allMessages
    const end = all.end(limit)
    for (let k = all.head; k < end; k++) {
      const e = log[all.pos[k] as number] as MessageEvent
      if (!takes(e)) continue
      // The index counts every message of the step and run, so it does not change with the filters.
      const slot = `${e.runId}:${e.step}`
      const index = seen.get(slot) ?? 0
      seen.set(slot, index + 1)
      if (kinds !== undefined && !kinds.includes(e.kind)) continue
      out.push({ step: e.step, index, kind: e.kind, event: e.payload as E })
    }
    return out
  }

  /**
   * Which messages `subSteps` reads: those of the run named; else those of the outer runs, at whatever step, when any of
   * them records one of these kinds; else all.
   */
  private takenBy(
    limit: number,
    upto: number,
    kinds: readonly string[] | undefined,
    runId: string | undefined,
  ): (e: MessageEvent) => boolean {
    if (runId !== undefined) return (e) => e.runId === runId
    const inner = this.innerAt(upto)
    if (inner.size === 0) return () => true
    const all = this.allMessages
    for (let k = all.head; k < all.end(limit); k++) {
      const e = this.log[all.pos[k] as number] as MessageEvent
      if (!inner.has(e.runId) && (kinds === undefined || kinds.includes(e.kind))) return (m) => !inner.has(m.runId)
    }
    return () => true
  }

  /** The log positions of the messages of one step (every run), built on first use and caught up after. */
  private messagesAtStep(step: number): readonly number[] {
    let byStep = this.byStep
    if (byStep === undefined) {
      byStep = new Map()
      this.byStep = byStep
      this.byStepTo = 0
    }
    const all = this.allMessages
    for (let k = all.end(this.byStepTo); k < all.pos.length; k++) {
      const p = all.pos[k] as number
      const s = (this.log[p] as MessageEvent).step
      const list = byStep.get(s)
      if (list === undefined) byStep.set(s, [p])
      else list.push(p)
    }
    this.byStepTo = this.indexed
    return byStep.get(step) ?? []
  }

  /** The checkpoint `seek` starts from: the last one at or before a step (the first of them on a tie). */
  checkpointAtOrBefore(upto: number, step: number): CheckpointEvent | undefined {
    this.catchUp()
    const list = this.checkpointList
    const log = this.log
    const pos = list.pos
    const end = list.end(this.limit(upto))
    const stepAt = (k: number): number => (log[pos[k] as number] as CheckpointEvent).step
    if (end === list.head) return undefined
    const inner = this.innerAt(upto)
    if (this.checkpointsSorted && inner.size === 0) {
      let lo = list.head
      let hi = end
      while (lo < hi) {
        const mid = (lo + hi) >>> 1
        if (stepAt(mid) <= step) lo = mid + 1
        else hi = mid
      }
      if (lo === list.head) return undefined
      const best = stepAt(lo - 1)
      let a = list.head
      let b = lo - 1
      while (a < b) {
        const mid = (a + b) >>> 1
        if (stepAt(mid) < best) a = mid + 1
        else b = mid
      }
      return log[pos[a] as number] as CheckpointEvent
    }
    const all: CheckpointEvent[] = []
    for (let k = list.head; k < end; k++) all.push(log[pos[k] as number] as CheckpointEvent)
    return latestCheckpoint(all, inner, step)
  }

  /**
   * The inner runs a view knows of: from the run events it holds, so one made before a child began does not. Worked out
   * once for the run events a view sees (a read asks every time), and again when a run begins or one is forgotten.
   */
  private innerAt(upto: number): ReadonlySet<string> {
    const list = this.runList
    const end = list.end(this.limit(upto))
    const kept = this.innerKept
    if (kept !== undefined && kept.head === list.head && kept.end === end) return kept.ids
    const ids = innerRunIds(this.collect<RunEvent>(list, upto, undefined))
    this.scans += 1
    this.innerKept = { head: list.head, end, ids }
    return ids
  }
}

/**
 * The checkpoint with the greatest step at or before `step` (the first on a tie), among the checkpoints of the outer runs:
 * a child's states are not the states of the run it is inside, so a trace whose outer run holds checkpoints, none of them
 * early enough, has none to start from. Only a trace whose outer runs hold no checkpoint at all is sought from those of
 * its inner runs.
 *
 * @param checkpoints - Every checkpoint of the trace, whatever its step.
 * @param inner - The ids of the runs inside others.
 * @param step - The step to start at or before.
 */
export function latestCheckpoint(
  checkpoints: CheckpointEvent[],
  inner: ReadonlySet<string>,
  step: number,
): CheckpointEvent | undefined {
  let best: CheckpointEvent | undefined
  for (const e of outerFirst(checkpoints, inner))
    if (e.step <= step && (best === undefined || e.step > best.step)) best = e
  return best
}

/**
 * A {@link RunView}: a run that reads a tape as it stood when it was made. Its `schema` is a field and its `events` an own
 * accessor, built from the log the first time it is read (so a spread, `JSON.stringify` and a structured clone see both as
 * they see a plain run); the rest is private, and the readers of `query.ts` reach the index through `readerOf`.
 */
export class TapeRunView implements RunView {
  readonly schema = 'omai.run/1' as const
  declare readonly events: readonly TraceEvent[]
  readonly #tape: EventTape
  readonly #upto: number
  #built: readonly TraceEvent[] | undefined

  constructor(tape: EventTape, upto: number) {
    this.#tape = tape
    this.#upto = upto
    Object.defineProperty(this, 'events', TapeRunView.#events)
  }

  static readonly #events: PropertyDescriptor = {
    get(this: TapeRunView): readonly TraceEvent[] {
      return this.#build()
    },
    enumerable: true,
    configurable: true,
  }

  #build(): readonly TraceEvent[] {
    this.#built ??= this.#tape.eventsUpTo(this.#upto)
    return this.#built
  }

  metricSeries(name: string, runId: string | undefined): Series {
    return this.#tape.metricSeries(this.#upto, name, runId)
  }

  tensorSeries(name: string, runId: string | undefined): TensorEvent[] {
    return this.#tape.tensorSeries(this.#upto, name, runId)
  }

  messages(kind: string | undefined, runId: string | undefined): MessageEvent[] {
    return this.#tape.messages(this.#upto, kind, runId)
  }

  subSteps<E extends Json>(options: {
    readonly step?: number
    readonly kind?: string | readonly string[]
    readonly runId?: string
  }): SubStep<E>[] {
    return this.#tape.subSteps<E>(this.#upto, options)
  }

  frames(runId: string | undefined): { readonly step: number; readonly frame: FrameEvent['frame'] }[] {
    return this.#tape.frames(this.#upto, runId)
  }

  episodes(runId: string | undefined): EpisodeEvent[] {
    return this.#tape.episodes(this.#upto, runId)
  }

  runEvents(): RunEvent[] {
    return this.#tape.runEvents(this.#upto)
  }

  endEvents(): EndEvent[] {
    return this.#tape.endEvents(this.#upto)
  }

  checkpointAtOrBefore(step: number): CheckpointEvent | undefined {
    return this.#tape.checkpointAtOrBefore(this.#upto, step)
  }

  /** The tape this view reads. */
  source(): EventTape {
    return this.#tape
  }
}

/**
 * The view a run is, when it is one: what the readers of `query.ts` and `seek` ask to answer from the index. A run made
 * by hand, parsed from a file or merged is not one, and is scanned.
 */
export function readerOf(run: { readonly events: readonly TraceEvent[] }): TapeRunView | undefined {
  return run instanceof TapeRunView ? run : undefined
}
