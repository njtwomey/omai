/**
 * How a run stands: the verdict of a state (converged, completed as stalled or at the sweep cap, failed as degenerate,
 * diverged, or still going) from the beliefs, the unresolved updates and the restarts, and why when it did not converge.
 */

import type { RunStatus } from '../../trace/index.ts'
import type { CompiledGraph } from '../core/graph.ts'
import { residualUnresolved } from './_cavities.ts'
import { allFinite, largestOf, lostData, restartDiffers } from './_restart.ts'
import { propose } from './_update.ts'
import { beliefOf } from './cavity.ts'
import type { EngineSettings, ImproperCounts, MpState } from './state.ts'

/** What the improper-message repair did to one factor's message to one variable. */
export interface FactorRepair extends ImproperCounts {
  /** The factor's id (as in the graph). */
  readonly factor: string
  /** The variable the message goes to. */
  readonly variable: string
  /** The factor's operator. */
  readonly operator: string
}

/**
 * Which factors the improper policy has acted on, so a run that stalls, or whose evidence is undefined, can be put down
 * to a factor: for each message that was repaired or could not be computed, the counts of `state.improper` for it alone.
 *
 * @param g - The compiled graph.
 * @param state - A state of a run.
 * @returns One entry per message acted on, in the graph's edge order; empty when the policy has acted on none.
 * @index function Which factors a message-passing run skipped, damped or reset.
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, epAlgorithm, gaussianPrior, repairsByFactor } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // A factor that always sends a negative precision.
 * const sharp = { name: 'sharp', description: '', ports: [{ name: 'x', accepts: ['gaussian'] }], support: { ep: 'exact' }, ep: () => ({ message: [0, -2] }) } as const
 * const g = compileGraph(
 *   { variables: [{ name: 'x', family: { kind: 'gaussian' } }], factors: [gaussianPrior('x', 0, 1), { operator: 'sharp', args: ['x'] }] },
 *   { ...defaultOperators(), sharp },
 * )
 * const state = runAlgorithm(epAlgorithm(g, { improper: 'skip' }), { maxSteps: 50 }).state
 * repairsByFactor(g, state).map((r) => [r.operator, r.variable, r.skipped > 0]) // => [['sharp', 'x', true]]
 * ```
 */
export function repairsByFactor(g: CompiledGraph, state: MpState): readonly FactorRepair[] {
  return Object.entries(state.repairs ?? {}).map(([e, counts]) => {
    const edge = g.edges[Number(e)] as CompiledGraph['edges'][number]
    const factor = g.factors[edge.factor] as CompiledGraph['factors'][number]
    const variable = (g.variables[edge.variable] as CompiledGraph['variables'][number]).name
    return { factor: factor.id, variable, operator: factor.operator.name, ...counts }
  })
}

/** How a run stands: the status it has reached (undefined while it can go on) and, for one that did not converge, why. */
export interface MpVerdict {
  readonly status: RunStatus | undefined
  /** What went wrong (`diverged`, `stalled`, `degenerate`) or ran out (`completed`); undefined for a run that is converged or still going. */
  readonly reason: string | undefined
}

/**
 * The verdict of a state: `converged` when the beliefs have stopped moving (below `tol` over a sweep, or no residual above
 * it), every update that can be computed reproduces its message, and no belief is without a density. A run whose beliefs
 * stopped moving while some updates could not be computed (an improper cavity: the old message is kept, so the change is
 * zero for want of an update, not at a fixed point) is `completed` with the reason `stalled` (which a damped restart,
 * `EngineSettings.restarts`, tries to recover from); one that has been restarted and is stuck on the same kind of update
 * is `converged` with the count in the reason (the stall is not an artifact of its first trajectory: the usual skip of an
 * update with an improper cavity, which leaves that message as it was). A fixed point with a belief that has no density is
 * `failed` with the reason `degenerate`; messages that are not finite are `diverged`; a run that reaches the sweep cap (counted from its last restart) is `completed`.
 * A run of a graph with an observation or a constant that is not a number is `diverged` when it ends, whatever its messages did,
 * and so is one that left updates out because the density of a factor is not a number. One that left out a factor with no
 * mass at all (a log density of minus infinity wherever it was asked), whose update can never be computed, is `failed`.
 *
 * @param g - The compiled graph.
 * @param state - A state of a run.
 * @param s - The slots the verdict depends on: the tolerance, the sweep cap, the schedule and the projection.
 * @returns The status and the reason.
 */
export function mpVerdict(
  g: CompiledGraph,
  state: MpState,
  s: Pick<EngineSettings, 'tol' | 'maxSweeps' | 'schedule' | 'projection'> &
    Partial<Pick<EngineSettings, 'damping' | 'restarts'>>,
): MpVerdict {
  const verdict = messageVerdict(g, state, s)
  if (verdict.status === undefined) return verdict
  if (lostData(g)) return { status: 'diverged', reason: 'an observation or a constant of the graph is not a number' }
  const beyond = neverComputable(g, state, s)
  if (beyond === 'lost') return { status: 'diverged', reason: 'the density of a factor is not a number' }
  if (beyond === 'empty')
    return {
      status: 'failed',
      reason: 'a factor has no mass under any message it is shown, so the beliefs leave it out',
    }
  return verdict
}

/**
 * Whether some update cannot be computed whatever it is shown: its factor is not a number (`lost`), or has no mass
 * (`empty`). Asked only of a run that left updates out: the others have nothing to look for.
 */
function neverComputable(
  g: CompiledGraph,
  state: MpState,
  s: Pick<EngineSettings, 'schedule' | 'projection'>,
): 'lost' | 'empty' | undefined {
  const unresolved =
    s.schedule === 'residual' ? residualUnresolved(g, s.projection, state.candidates) : state.unresolved
  if (unresolved === 0) return undefined
  let empty = false
  for (let e = 0; e < g.edges.length; e++) {
    const p = propose(g, s, state.messages, e)
    if (p.kind !== 'failed') continue
    if (p.lost === true) return 'lost'
    if (p.empty === true) empty = true
  }
  return empty ? 'empty' : undefined
}

/** The verdict from the messages alone. */
function messageVerdict(
  g: CompiledGraph,
  state: MpState,
  s: Pick<EngineSettings, 'tol' | 'maxSweeps' | 'schedule' | 'projection'> &
    Partial<Pick<EngineSettings, 'damping' | 'restarts'>>,
): MpVerdict {
  if (!allFinite(state.messages)) return { status: 'diverged', reason: 'a message is not finite' }
  const still =
    s.schedule === 'residual'
      ? state.updates > 0 && (state.residuals.length === 0 || largestOf(state.residuals) < s.tol)
      : state.sweeps >= 1 && state.cursor === 0 && state.change < s.tol
  if (still) {
    const unresolved =
      s.schedule === 'residual' ? residualUnresolved(g, s.projection, state.candidates) : state.unresolved
    const many = `${unresolved} message update${unresolved === 1 ? '' : 's'}`
    // A run asked to restart but already damped as much as a restart would be is not restarted (see `restartDiffers`): it is judged as the restart would be.
    const replays = (s.restarts ?? 0) > 0 && !restartDiffers(s.damping ?? 0, 1)
    // A stall is the run's own end without a verdict: completed, with the reason (`stopped` is only for a run stopped from outside).
    if (unresolved > 0 && state.restarts === 0 && !replays)
      return {
        status: 'completed',
        reason: `stalled: ${many} could not be computed in the last sweep (an improper cavity, or an update the repair policy dropped), so those messages were not recomputed and the beliefs stopped moving without reaching a fixed point`,
      }
    const improper = g.variables.flatMap((v, i) =>
      v.edges.length > 0 && v.observed === undefined && !v.family.isProper(beliefOf(g, state.messages, i))
        ? [v.name]
        : [],
    )
    if (improper.length > 0)
      return {
        status: 'failed',
        reason: `degenerate: the beliefs of ${improper.slice(0, 4).join(', ')}${improper.length > 4 ? ` and ${improper.length - 4} more` : ''} have no density at the point where the messages stopped moving`,
      }
    return {
      status: 'converged',
      reason:
        unresolved === 0
          ? undefined
          : state.restarts === 0
            ? `converged, but ${many} could not be computed (an improper cavity: the skip of such an update leaves its message as it was); a restart would repeat the run, which is already damped by ${s.damping ?? 0}, so none was made`
            : `converged after ${state.restarts} damped restart${state.restarts === 1 ? '' : 's'}, but ${many} could not be computed even then (an improper cavity: the skip of such an update leaves its message as it was)`,
    }
  }
  return state.sweeps - state.restartAt >= s.maxSweeps
    ? { status: 'completed', reason: 'the sweep budget ran out' }
    : { status: undefined, reason: undefined }
}
