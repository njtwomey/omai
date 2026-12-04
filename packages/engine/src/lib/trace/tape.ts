/**
 * The tape of a recording and the view of it a session hands out as its run. A recorder keeps its events in a
 * {@link Tape}: an append-only log with an index per path (metric name, tensor name, message kind, frames, episodes,
 * runs, ends, checkpoints) that is built when a read asks, never when an event is written. A {@link RunView} is a
 * {@link Run} that reads the tape as it stood when the view was made: making one takes constant time and holds no
 * events, and the readers of `query.ts` (`metricSeries`, `tensorSeries`, `messages`, `subSteps`, `frames`,
 * `episodes`, `runTree`, `summary`) and `seek` answer from the index when given one. Anything that takes a `Run` takes a
 * view (its `events` is built from the log on first use); a `Run` made by hand is read by scanning, with the same answers.
 *
 * A window (`Log({ keep })`) forgets the oldest events of a path as new ones arrive. A forgotten event leaves a tombstone
 * in the log, and the log is compacted once a quarter of it is dead, so positions stay valid between compactions and a
 * window slides at the cost of a write. A view reads through the index, so an event forgotten after the view was made is
 * gone from it; a view that has already built its `events` keeps the events it built.
 *
 * @index structure The tape of a recording: an append-only log, an index built on read, views in place of copies.
 */

import { readerOf } from './_tape.ts'
import type { Run, TraceEvent } from './events.ts'

/** A {@link Run} that reads a {@link Tape} as it stood when the view was made, without copying it. */
export interface RunView extends Run {}

/** The events added to a tape since a cursor, and the cursor to ask from next. */
export interface TapeSince {
  /** The events, oldest first, that were appended at or after the cursor and are still on the tape. */
  readonly events: readonly TraceEvent[]
  /** The cursor to give the next call: events appended from now on. */
  readonly cursor: number
}

/**
 * The events of a recording: an append-only log with an index per path that is built when a read asks. A recorder
 * holds one (`recorder().tape`); `session.tape` is the tape of a session that keeps one.
 */
export interface Tape {
  /**
   * The live events, oldest first: the log itself, so the array stays the same object while events are appended.
   * Reading it compacts a log that holds forgotten events first.
   */
  readonly events: readonly TraceEvent[]
  /** The number of events on the tape (forgotten ones not counted). */
  readonly size: number
  /** A number that grows with every event appended or forgotten: a reader that remembers it knows nothing changed. */
  readonly version: number
  /** How many events have been forgotten so far; a consumer that keeps copies of events rebuilds when this moves. */
  readonly forgotten: number
  /** A {@link Run} reading the tape as it stands now, in constant time. */
  view(): RunView
  /**
   * The events appended at or after a cursor, so code that wants only what is new does not read the whole tape. A
   * cursor counts every event ever appended (forgotten ones too), and `0` asks for everything.
   */
  since(cursor: number): TapeSince
}

/**
 * The tape a run reads, when it is a view of one (what `recorder().run()` and `session.run()` return): for code that keeps a
 * cursor and wants only the events appended since it last looked, or has to know whether any event was forgotten.
 *
 * @param run - A run.
 * @returns The tape it is a view of, or `undefined` for a run made by hand, parsed from a file or merged.
 * @example
 * ```ts
 * import { recorder, tapeOf } from 'omai-engine/trace'
 * const rec = recorder()
 * rec.emit({ type: 'metric', runId: 'r', step: 0, name: 'x', value: 1 })
 * tapeOf(rec.run())?.since(0).cursor // => 1
 * tapeOf({ schema: 'omai.run/1', events: [] }) // => undefined
 * ```
 */
export function tapeOf(run: Run): Tape | undefined {
  return readerOf(run)?.source()
}
