/**
 * The tracing fields a one-call numerics function passes to the run inside it, so that a recorder, or the run that
 * called it, sees the iteration the function makes. Private to the domain.
 */

import type { RunOptions, RunStatus } from '../trace/index.ts'

/** Where a one-call function records its run: the tracer and its policy, or the run it is part of. */
export type TraceOptions = Partial<Pick<RunOptions, 'tracer' | 'policy' | 'parent'>>

/**
 * The tracing fields of an options object, without the undefined ones.
 *
 * @param o - Options that may carry a tracer, a policy and a parent run among other things.
 * @returns Those three alone, each only when given.
 */
export function tracingOf(o: TraceOptions): TraceOptions {
  return {
    ...(o.tracer === undefined ? {} : { tracer: o.tracer }),
    ...(o.policy === undefined ? {} : { policy: o.policy }),
    ...(o.parent === undefined ? {} : { parent: o.parent }),
  }
}

/**
 * How a one-call iteration ended, for its tape.
 *
 * @param value - What it computed, or anything that is not finite when it was lost.
 * @param converged - Whether it met its tolerance.
 * @param met - The reason of a converged end.
 * @param short - The reason of an end without meeting the tolerance.
 * @returns The status and the reason of the end event.
 */
export function endOf(
  value: number,
  converged: boolean,
  met: string,
  short: string,
): { readonly status: RunStatus; readonly reason: string } {
  if (!Number.isFinite(value)) return { status: 'diverged', reason: 'the result is not finite' }
  return converged ? { status: 'converged', reason: met } : { status: 'completed', reason: short }
}
