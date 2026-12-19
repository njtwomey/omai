// Internal: the answers of a session's probes kept per session, shared by the panels' hooks and the headless figures.

import type { Json } from 'omai-engine/base'
import type { Session } from 'omai-engine/trace'
import { canProbeAsync } from '../../producer/remote.ts'

// The answers of a session's probes at steps the tape already has (a probe there never changes), the most recent kept
// per session: scrubbing back to a step, or looping over a run, does not compute its grid again. Held by the session,
// so they go with it. Answers are not copied: a reader must not change what a probe returned.
const PROBES_KEPT = 48
const answers = new WeakMap<object, Map<string, unknown>>()

/**
 * The answer kept under `key` for a session, computed once while the step is on the tape.
 *
 * @param session - The session the answer belongs to.
 * @param t - The step (a step past the tape is computed every time).
 * @param key - What the answer is of (path, step and arguments).
 * @param compute - Computes the answer.
 * @returns The answer.
 */
export function remembered(
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  session: Session<any, any>,
  t: number,
  key: string,
  compute: () => unknown,
): unknown {
  if (t > session.t) return compute()
  const kept = answers.get(session) ?? new Map<string, unknown>()
  answers.set(session, kept)
  if (kept.has(key)) {
    const hit = kept.get(key)
    kept.delete(key)
    kept.set(key, hit)
    return hit
  }
  const value = compute()
  kept.set(key, value)
  if (kept.size > PROBES_KEPT) kept.delete(kept.keys().next().value as string)
  return value
}

/**
 * A derived path of a session at a step, kept as {@link remembered} (a session in a worker keeps its own answers, so
 * the stand-in a pending probe returns is never kept here). Throws what the probe throws.
 *
 * @param session - The session.
 * @param t - The step.
 * @param path - The derived path.
 * @param args - The probe's arguments.
 * @returns The value.
 */
export function probeAt(
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  session: Session<any, any>,
  t: number,
  path: string,
  args?: Json,
): unknown {
  const read = (): unknown => session.probe(t, path, args)
  return canProbeAsync(session) ? read() : remembered(session, t, `${path}|${t}|${JSON.stringify(args ?? null)}`, read)
}
