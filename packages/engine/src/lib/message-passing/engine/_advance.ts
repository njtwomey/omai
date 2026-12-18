/**
 * The advance of a run by one step: the messages of one group of the plan sent from the current ones (a sweep, a factor or a
 * message; flooding from the messages frozen at the start of the sweep), or, for the residual schedule, the one message whose
 * recomputed candidate has moved most, with the candidates of the edges it touches recomputed. The residual schedule finds that
 * message in a priority queue of the edges by residual, and each step records what the verdict asks of the state it makes (the
 * messages finite, the largest residual) from what it wrote, so neither needs a scan of every edge. Internal to message passing.
 */

import { IndexedQueue } from '../../graph/index.ts'
import type { CompiledGraph } from '../core/graph.ts'
import type { Eta } from '../core/types.ts'
import { type Reads, refreshDefined } from './_arguments.ts'
import { isPulled } from './_cavities.ts'
import { carryFinite, recordLargest } from './_restart.ts'
import { RunningSums } from './_sums.ts'
import { propose, resolve, sweepChange } from './_update.ts'
import type { Plan } from './schedules.ts'
import type { EngineSettings, ImproperCounts, MpState } from './state.ts'

const NONE: ImproperCounts = { events: 0, skipped: 0, damped: 0, reset: 0 }

/** The damping of the warm-up sweeps (`EngineSettings.warmup`) when the run's own is smaller. */
export const WARMUP_DAMPING = 0.5

/** The step function of a run of `g` under `settings` along `plan`, with the candidate message of an edge (what the residual schedule ranks). */
export function advancerOf(
  g: CompiledGraph,
  settings: EngineSettings,
  plan: Plan,
): {
  readonly candidateOf: (
    messages: readonly (readonly number[])[],
    e: number,
    reads?: Reads,
  ) => { eta: number[] | null; r: number }
  readonly advance: (state: MpState) => MpState
} {
  // The integrals the operators keep for the messages of one sweep (`OperatorContext.memo`): pure functions of their keys, so clearing
  // it at the end of a sweep only bounds its size.
  const memo = new Map<string, unknown>()
  const residual = settings.schedule === 'residual'
  const flooding = settings.schedule === 'flooding'
  // The residual schedule's edges by residual, largest first and ties to the lower edge (the edge a scan in edge order finds first),
  // with NaN last (a scan never takes one): kept for the residuals of the state this advancer made last, and rebuilt for any other
  // (the first state, a restart, a resumed or branched run). `nans` counts the NaN residuals it holds.
  let queue: IndexedQueue | undefined
  let queued: readonly number[] | undefined
  let nans = 0
  const rank = (r: number): number => (Number.isNaN(r) ? Number.POSITIVE_INFINITY : -r)
  const queueOf = (residuals: readonly number[]): IndexedQueue => {
    if (queue !== undefined && queued === residuals) return queue
    const q = new IndexedQueue(residuals.length)
    nans = 0
    for (let e = 0; e < residuals.length; e++) {
      const r = residuals[e] as number
      if (Number.isNaN(r)) nans++
      q.push(e, rank(r))
    }
    queue = q
    queued = residuals
    return q
  }
  const candidateOf = (
    messages: readonly (readonly number[])[],
    e: number,
    reads?: Reads,
  ): { eta: number[] | null; r: number } => {
    const p = propose(g, settings, messages, e, memo, reads)
    if (p.kind === 'blocked' || p.kind === 'failed') return { eta: null, r: 0 }
    const edge = g.edges[e] as CompiledGraph['edges'][number]
    const family = (g.variables[edge.variable] as CompiledGraph['variables'][number]).family
    const raw = p.kind === 'flat' ? family.flat : p.eta
    const old = messages[e] as Eta
    return { eta: [...raw], r: family.change(old, raw) }
  }

  /**
   * What the repair of one update added to the counts, put down to its edge (`repaired` is the step's own copy of
   * the counts by edge, made at its first repair, so a step with none copies nothing).
   */
  const tally = (
    repaired: Record<string, ImproperCounts> | undefined,
    state: MpState,
    e: number,
    before: ImproperCounts,
    after: ImproperCounts,
  ): Record<string, ImproperCounts> => {
    const out = repaired ?? { ...state.repairs }
    const has = out[e] ?? NONE
    out[e] = {
      events: has.events + after.events - before.events,
      skipped: has.skipped + after.skipped - before.skipped,
      damped: has.damped + after.damped - before.damped,
      reset: has.reset + after.reset - before.reset,
    }
    return out
  }
  const repairsOf = (
    state: MpState,
    repaired: Record<string, ImproperCounts> | undefined,
  ): { repairs?: Readonly<Record<string, ImproperCounts>> } => {
    const repairs = repaired ?? state.repairs
    return repairs === undefined ? {} : { repairs }
  }

  const endOfSweep = (
    state: MpState,
    messages: readonly (readonly number[])[],
    counts: ImproperCounts,
    repaired: Record<string, ImproperCounts> | undefined,
    sent: readonly number[],
    updates: number,
    candidates: MpState['candidates'],
    residuals: readonly number[],
    pending: number,
    sums: RunningSums | undefined,
  ): MpState => {
    const { change, beliefs } = sweepChange(g, state.start, messages)
    // The beliefs of every variable were just added up exactly: the running sums start the next sweep from them.
    sums?.restart(beliefs)
    memo.clear()
    return {
      messages,
      start: beliefs,
      frozen: null,
      sweeps: state.sweeps + 1,
      cursor: 0,
      updates,
      change,
      improper: counts,
      ...repairsOf(state, repaired),
      sent,
      candidates,
      residuals,
      unresolved: pending,
      pending: 0,
      damping: state.damping,
      restarts: state.restarts,
      restartAt: state.restartAt,
      ...(sums === undefined ? {} : { sums: sums.seal(messages) }),
    }
  }

  const advance = (state: MpState): MpState => {
    const counts = { ...state.improper }
    let repaired: Record<string, ImproperCounts> | undefined
    const damping =
      state.sweeps - state.restartAt < (settings.warmup ?? 0) ? Math.max(state.damping, WARMUP_DAMPING) : state.damping
    const s = damping === settings.damping ? settings : { ...settings, damping }
    if (residual) {
      const messages = state.messages.slice()
      const sums = RunningSums.of(g, state, messages)
      const reads: Reads = { frozen: false, sums, edge: -1, without: undefined }
      // The message that would move most: the top of the queue, when its residual is positive.
      const q = queueOf(state.residuals)
      const top = q.peek()
      const best = top !== undefined && (state.residuals[top] ?? 0) > 0 ? top : -1
      const candidates = state.candidates.slice()
      const residuals = state.residuals.slice()
      const sent: number[] = []
      const written: number[] = []
      if (best >= 0) {
        const c = state.candidates[best]
        const old = messages[best] as Eta
        const before = { ...counts }
        const next = resolve(
          g,
          s,
          messages,
          best,
          c === null || c === undefined ? { kind: 'failed' } : { kind: 'message', eta: c },
          counts,
          reads,
        )
        if (counts.events > before.events) repaired = tally(repaired, state, best, before, counts)
        messages[best] = next
        sums?.moved(best, old, next)
        sent.push(best)
        written.push(best)
        for (const v of refreshDefined(g, settings.projection, messages, [best], sums)) written.push(v)
        const edge = g.edges[best] as CompiledGraph['edges'][number]
        const touched = new Set<number>()
        for (const e2 of (g.variables[edge.variable] as CompiledGraph['variables'][number]).edges) {
          for (const p of g.factors[(g.edges[e2] as CompiledGraph['edges'][number]).factor]?.ports ?? [])
            if (p.edge >= 0) touched.add(p.edge)
        }
        for (const e2 of touched) {
          const c2 = candidateOf(messages, e2, reads)
          candidates[e2] = c2.eta
          if (Number.isNaN(residuals[e2] as number)) nans--
          if (Number.isNaN(c2.r)) nans++
          residuals[e2] = c2.r
          q.push(e2, rank(c2.r))
        }
        candidates[best] = candidates[best] ?? null
      }
      // The queue now ranks the new residuals; what the verdict asks of the new state is known without a scan.
      queued = residuals
      const first = q.peek()
      recordLargest(residuals, first === undefined ? undefined : residuals[first], nans > 0)
      carryFinite(state.messages, messages, written)
      const cursor = state.cursor + 1
      const updates = state.updates + sent.length
      if (cursor >= plan.size)
        return endOfSweep(state, messages, counts, repaired, sent, updates, candidates, residuals, 0, sums)
      return {
        ...state,
        messages,
        cursor,
        updates,
        improper: counts,
        ...repairsOf(state, repaired),
        sent,
        candidates,
        residuals,
        ...(sums === undefined ? {} : { sums: sums.seal(messages) }),
      }
    }
    const group = plan.groups[state.cursor] ?? []
    const frozen = flooding ? (state.frozen ?? state.messages) : null
    const messages = state.messages.slice()
    const sums = RunningSums.of(g, state, messages)
    let unresolved = 0
    // The belief of the edge's variable is read once for the update (arguments and repair check) when both read the same messages.
    const reads: Reads = { frozen: false, sums, edge: -1, without: undefined }
    // Flooding reads the messages frozen at the start of the sweep, which no update changes: their beliefs are added up once per sweep.
    const frozenReads: Reads = { frozen: true, sums: undefined, edge: -1, without: undefined }
    for (const e of group) {
      reads.edge = e
      reads.without = undefined
      const proposal = propose(g, s, frozen ?? messages, e, memo, frozen === null ? reads : frozenReads)
      const { events, skipped, damped, reset } = counts
      const dropped = skipped + reset
      const old = messages[e] as Eta
      const next = resolve(g, s, messages, e, proposal, counts, reads)
      if (counts.events > events) repaired = tally(repaired, state, e, { events, skipped, damped, reset }, counts)
      messages[e] = next
      sums?.moved(e, old, next)
      // An update that could not be computed, or that the improper policy dropped or reset, leaves the message as it was or as nothing: it has not been recomputed.
      if (
        proposal.kind === 'failed' ||
        (proposal.kind === 'blocked' && !isPulled(g, e, settings.projection)) ||
        counts.skipped + counts.reset > dropped
      )
        unresolved++
    }
    const refreshed = refreshDefined(g, settings.projection, messages, group, sums)
    carryFinite(state.messages, messages, refreshed.length === 0 ? group : [...group, ...refreshed])
    const cursor = state.cursor + 1
    const updates = state.updates + group.length
    const pending = state.pending + unresolved
    if (cursor >= plan.groups.length)
      return endOfSweep(state, messages, counts, repaired, group, updates, [], [], pending, sums)
    return {
      ...state,
      messages,
      frozen,
      cursor,
      updates,
      improper: counts,
      ...repairsOf(state, repaired),
      sent: group,
      pending,
      ...(sums === undefined ? {} : { sums: sums.seal(messages) }),
    }
  }
  return { candidateOf, advance }
}
