// What an exact engine writes when it is called with a tracer or under a parent run: it is one computation and not an
// iteration, so one step with the evidence it found, and how it ended.
import { type TraceTarget, traceGrid } from '../../trace/index.ts'
import type { Posterior } from '../posterior.ts'

/** A trace target whose fields may be there and hold nothing, as the engines' options declare them. */
type Target = { readonly [K in keyof TraceTarget]: TraceTarget[K] | undefined }

/** Run an exact engine's computation, recorded as a run named `name`; with nothing to write to it is only run. */
export function recordExact(name: string, options: Target, compute: () => Posterior): Posterior {
  return traceGrid(
    name,
    // `traceGrid` asks of each field whether it is undefined.
    options as TraceTarget,
    { logEvidence: { description: 'log p(data)', quantity: 'evidence' } },
    compute,
    (p) => {
      const z = p.logEvidence?.value
      return { logEvidence: z !== undefined && Number.isFinite(z) ? [z] : [] }
    },
    (p) => {
      // An evidence of minus infinity is data of zero probability; one that is not a number, or plus infinity, is not.
      const z = p.logEvidence?.value ?? 0
      return Number.isNaN(z) || z === Number.POSITIVE_INFINITY
        ? { status: 'diverged', reason: 'the log evidence is not a finite number' }
        : { status: 'completed', reason: 'the posterior is one computation: it has no iterations' }
    },
  )
}
