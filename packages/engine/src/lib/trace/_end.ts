/**
 * How a run is ended: the `end` event with its reason and its summary. Internal to `trace`: `runAlgorithm`, a session and
 * the instrumented calls close a run with it, so the words of an `end` event come from one place. Nothing is computed for a
 * run with no tracer.
 */

import type { Algorithm, StopReason } from './algorithm.ts'
import type { RunStatus } from './events.ts'
import type { CandidateTally } from './tally.ts'
import type { RunHandle } from './tracer.ts'

/**
 * Whether a search has passed over candidates and none it evaluated gave a number: the one case in which skipping them
 * leaves no answer.
 */
export function nothingScored(tally: CandidateTally | undefined): boolean {
  return tally !== undefined && tally.nan > 0 && tally.succeeded === 0
}

/** The reason with what a search passed over added to it, or as it was when nothing was. */
function withTally(why: StopReason | undefined, tally: CandidateTally | undefined): StopReason | undefined {
  if (tally === undefined || tally.nan === 0) return why
  const all = tally.succeeded + tally.nan
  const note = `skipped ${tally.nan} of ${all} candidates, whose value was not a number`
  return why === undefined ? { reason: note } : { ...why, reason: `${why.reason}; ${note}` }
}

/**
 * The reason of a run that ended in `state` at step `t` with `status`: the algorithm's own, else a default for the two
 * endings every algorithm shares (the budget ran out; the state is not finite). A run that ended `completed` at its
 * budget with no verdict from `done` (asked once more here, as it was at every step) is the runner's to word: the
 * algorithm has no verdict to explain.
 */
function reasonOf<S>(
  algorithm: Pick<Algorithm<S>, 'done' | 'reason' | 'tally'>,
  state: S,
  t: number,
  status: RunStatus,
  limit: number,
): StopReason | undefined {
  const tally = algorithm.tally?.(state)
  if (status === 'diverged' && nothingScored(tally)) return { reason: `no candidate gave a number (${tally?.nan} tried)` }
  return withTally(endReason(), tally)
  function endReason(): StopReason | undefined {
    const outOfBudget = status === 'completed' && t >= limit && algorithm.done?.(state, t) === undefined
    const own = outOfBudget ? undefined : algorithm.reason?.(state, t, status)
    if (own !== undefined) return typeof own === 'string' ? { reason: own } : own
    if (outOfBudget) return { reason: `maximum number of iterations (${limit}) reached` }
    if (status === 'diverged') return { reason: 'objective or state not finite' }
    return undefined
  }
}

/**
 * End a run: its status, steps, summary and why it ended. The algorithm's `reason` is asked once, here, and only for a
 * run somebody records; the stop test's value and tolerance, when it gives them, join the summary as `stopValue` and
 * `stopTolerance`.
 *
 * @param run - The run to end.
 * @param algorithm - The algorithm that ran (only its `done` and `reason` are read).
 * @param state - The state the run ended in.
 * @param t - The step it ended at.
 * @param status - How it ended.
 * @param summary - The numeric summary (the last observed metrics).
 * @param limit - The step budget (an absolute step), for the default reason of a run that ran out of it.
 */
export function closeRun<S>(
  run: RunHandle,
  algorithm: Pick<Algorithm<S>, 'done' | 'reason' | 'tally'>,
  state: S,
  t: number,
  status: RunStatus,
  summary: Readonly<Record<string, number>>,
  limit: number,
): void {
  if (!run.enabled) return
  const why = reasonOf(algorithm, state, t, status, limit)
  if (why === undefined) {
    run.end(status, t, summary)
    return
  }
  const { reason, stopValue, stopTolerance } = why
  run.end(
    status,
    t,
    {
      ...summary,
      ...(stopValue === undefined ? {} : { stopValue }),
      ...(stopTolerance === undefined ? {} : { stopTolerance }),
    },
    reason,
  )
}

/**
 * End a run whose computation threw: status `failed`, the steps it had taken and the error's message as the reason (the
 * error itself is the caller's to rethrow). `runAlgorithm` and a session close a run this way when `init`, a step, an
 * observation or the algorithm's own `done` throws, and `instrument` and `traceCall` when the wrapped function does, so
 * a tape that stops short has an `end` event that says why.
 *
 * @param run - The run to end.
 * @param t - The steps taken before the throw.
 * @param error - What was thrown (an `Error`'s message, else the value as text).
 */
export function failRun(run: RunHandle, t: number, error: unknown): void {
  if (!run.enabled) return
  run.end('failed', t, {}, error instanceof Error ? error.message : String(error))
}
