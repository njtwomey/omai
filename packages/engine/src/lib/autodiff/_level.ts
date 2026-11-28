// The depth of nested transformations. A transform takes the next level for the duration of its function call and
// restores it on exit, so a closure that captures an outer transform's value is always processed at the right level.
// The traces created inside a call are claimed by it and marked finished when it returns or throws, so a value that
// escapes (a closure writes it somewhere, or it is returned by mistake) is recognised later by its trace, not mistaken
// for a constant of whichever trace reuses its level. This is the one piece of internal bookkeeping state in the tensor
// machinery: it never changes a result and is always balanced by try/finally.
import type { Trace } from '../tensor/index.ts'

let depth = 0
const frames: Trace[][] = []

export function withLevel<T>(fn: (level: number) => T): T {
  depth += 1
  const frame: Trace[] = []
  frames.push(frame)
  try {
    return fn(depth)
  } finally {
    frames.pop()
    for (const trace of frame) trace.finished = true
    depth -= 1
  }
}

/**
 * Whether a reverse-mode transform is running around the current call (one of its traces is claimed and not finished):
 * operations done now may be recorded on its tape and differentiated later.
 */
export function insideReverse(): boolean {
  for (const frame of frames) {
    for (const trace of frame)
      if ((trace as { kind?: unknown }).kind === 'reverse' && trace.finished !== true) return true
  }
  return false
}

/** Register a trace with the transform that is running at its level, so it is finished when that transform ends. */
export function claimTrace<T extends Trace>(trace: T): T {
  if (trace.level === depth) frames[frames.length - 1]?.push(trace)
  return trace
}
