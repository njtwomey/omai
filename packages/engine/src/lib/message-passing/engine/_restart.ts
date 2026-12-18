/**
 * The restarts of a run that stalls: the damping of the k-th restart, whether a restart could do anything, whether a state
 * is one that has stalled, and the state after a restart; with the two questions every verdict asks of a state (are the messages
 * finite, how large is the largest residual), answered from what each step changed rather than by a scan of every edge.
 * Internal to message passing.
 */

import type { CompiledGraph } from '../core/graph.ts'
import { residualUnresolved } from './_cavities.ts'
import type { EngineSettings, MpState } from './state.ts'

/** Whether one message has no NaN and no +Infinity. */
function finiteMessage(m: readonly number[] | undefined): boolean {
  if (m === undefined) return true
  for (let i = 0; i < m.length; i++) {
    const v = m[i] as number
    if (Number.isNaN(v) || v === Number.POSITIVE_INFINITY) return false
  }
  return true
}

/**
 * The arrays of messages known to hold no NaN and no +Infinity: those a scan found so, and those a step made from one of them by
 * writing finite messages to some of its edges (`carryFinite`). The arrays of a state are never written once the state is made,
 * so what was true of one stays true, and a step costs a check of the messages it wrote instead of a scan of every edge. A weak
 * set: an array is forgotten with its state.
 */
const knownFinite = new WeakSet<object>()

/** Graphs already looked at for a value that is not a number, and what was found. */
const lostGraphs = new WeakMap<CompiledGraph, boolean>()

/**
 * Whether the graph holds an observation or a constant that is not a number. Every update that reads one is skipped or
 * misreads it, so a run can come to rest without that data: its verdict is then `diverged`.
 */
export function lostData(g: CompiledGraph): boolean {
  let lost = lostGraphs.get(g)
  if (lost === undefined) {
    lost = g.factors.some((f) => f.ports.some((p) => p.value !== undefined && [p.value].flat().some(Number.isNaN)))
    lostGraphs.set(g, lost)
  }
  return lost
}

/** Whether no message is NaN or +Infinity: a scan, unless the array is known to be finite. */
export function allFinite(messages: readonly (readonly number[])[]): boolean {
  if (knownFinite.has(messages)) return true
  for (const m of messages) if (!finiteMessage(m)) return false
  knownFinite.add(messages)
  return true
}

/**
 * Record that `next`, made from `previous` by writing the messages of the edges `written` and nothing else, is finite: when
 * `previous` is known to be and the messages written are. Otherwise nothing is recorded, and the next question scans.
 *
 * @param previous - The messages the step started from.
 * @param next - The messages it made.
 * @param written - Every edge whose message it wrote.
 */
export function carryFinite(
  previous: readonly (readonly number[])[],
  next: readonly (readonly number[])[],
  written: Iterable<number>,
): void {
  if (!knownFinite.has(previous)) return
  for (const e of written) if (!finiteMessage(next[e])) return
  knownFinite.add(next)
}

/**
 * The largest value of the arrays of residuals the residual schedule made, read off its priority queue: the first of the largest
 * (where a scan would stop on it) and whether any is NaN. A weak map, like `knownFinite`.
 */
const knownLargest = new WeakMap<object, { readonly top: number | undefined; readonly nan: boolean }>()

/**
 * Record the largest of an array of residuals: `top`, the value of the first of the largest that are not NaN (undefined for an
 * empty array), and whether any is NaN. `largestOf` then answers without a scan.
 *
 * @param values - The residuals (never written afterwards).
 * @param top - The first of the largest values that are not NaN.
 * @param nan - Whether some value is NaN.
 */
export function recordLargest(values: readonly number[], top: number | undefined, nan: boolean): void {
  knownLargest.set(values, { top, nan })
}

/**
 * The damping of the `k`-th automatic restart of a run damped by `damping`: at least a half, then a step of 0.3 more for each
 * further restart, at most 0.9.
 */
function restartDamping(damping: number, k: number): number {
  return Math.min(0.9, Math.max(damping, 0.5) + 0.3 * (k - 1))
}

/**
 * Whether a restart from the start messages could do anything: only when it is damped more than the run it replaces. A run
 * already damped by a half or more (or by more than 0.9) that restarts would repeat itself to the last digit, so it is not
 * restarted: whatever stalled it would stall the restart, and its verdict is the one a restart would have reached.
 */
export function restartDiffers(damping: number, k: number): boolean {
  return restartDamping(damping, k) > damping
}

/**
 * The largest of the values and `floor` (NaN if any is NaN, as `Math.max` is), by a loop: `Math.max(...values)` with one value per
 * edge overflows the call stack at about 120 000 of them.
 */
export function largestOf(values: ArrayLike<number>, floor?: number): number {
  const known = knownLargest.get(values)
  if (known !== undefined) {
    if (known.nan) return Number.NaN
    const least = floor ?? Number.NEGATIVE_INFINITY
    return known.top !== undefined && known.top > least ? known.top : least
  }
  let top = floor ?? Number.NEGATIVE_INFINITY
  for (let i = 0; i < values.length; i++) {
    const v = values[i] as number
    if (Number.isNaN(v)) return Number.NaN
    if (v > top) top = v
  }
  return top
}

/** Whether a state that has stopped moving is one that has run out of updates it can compute, and may be restarted. */
export function isStalled(g: CompiledGraph, settings: EngineSettings, state: MpState): boolean {
  const residual = settings.schedule === 'residual'
  if (state.restarts >= (settings.restarts ?? 0)) return false
  if (!restartDiffers(settings.damping, state.restarts + 1)) return false
  if (!allFinite(state.messages)) return true
  if (residual)
    return (
      state.updates > 0 &&
      largestOf(state.residuals, 0) < settings.tol &&
      residualUnresolved(g, settings.projection, state.candidates) > 0
    )
  return state.sweeps >= 1 && state.cursor === 0 && state.change < settings.tol && state.unresolved > 0
}

/** The state after a restart: every message back at its start, the damping raised, the sweeps, updates and repair counts carried on. */
export function restartOf(settings: EngineSettings, init: () => MpState, state: MpState): MpState {
  const k = state.restarts + 1
  const damping = restartDamping(settings.damping, k)
  return {
    ...init(),
    sweeps: state.sweeps,
    updates: state.updates,
    improper: state.improper,
    ...(state.repairs === undefined ? {} : { repairs: state.repairs }),
    restarts: k,
    damping,
    restartAt: state.sweeps,
  }
}
