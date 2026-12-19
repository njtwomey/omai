/**
 * A destination that keeps a run's own tape and passes what it records on to another tracer as well (the caller's run,
 * for a run nested under it). Internal to `trace`: a session and a channel run use it. What the own tape forgets (a
 * window that keeps the last few) is forgotten there only.
 */

import type { TraceEvent } from './events.ts'
import { nullTracer, passOn, type Recorder, type Tracer } from './tracer.ts'

/**
 * The own tape with another tracer beside it: the tape alone when the other records nothing, the other alone when there
 * is no tape. The result can forget, as the tape can, so a gating tracer keeps its windows on the tape.
 *
 * @param tape - The run's own recorder, if it has one.
 * @param also - Where the events go as well.
 * @returns The destination.
 */
export function relay(tape: Recorder | undefined, also: Tracer | undefined): Tracer {
  if (also === undefined || !also.enabled) return tape ?? nullTracer
  if (tape === undefined) return also
  return {
    enabled: true,
    emit: (event) => {
      tape.emit(event)
      also.emit(event)
    },
    // An adopted run's event is kept on the tape and handed on as one, so a gate further up lets it through too.
    pass: (event: TraceEvent) => {
      tape.emit(event)
      passOn(also, event)
    },
    forget: (event: TraceEvent) => {
      tape.forget(event)
    },
  } as Tracer
}
