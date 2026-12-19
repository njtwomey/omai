/**
 * The conformance of composites with their members' observables, one row per composite (a cross-validation, a search,
 * a pipeline, an ensemble, a calibration): what to record is declared on the model, never on the composite. Fitted
 * under a traced caller, every member run on the tape carries the channels its model switched on with
 * `withObservables`; a model without them leaves its run and end only; and `members: 'off'` on the composite leaves
 * no member run at all, while the composite's own run is still there.
 */

import { describe, expect, it } from 'vitest'
import type { TraceEvent } from '../lib/trace/index.ts'

/** One composite to check. */
export interface CompositeMembersRow {
  readonly name: string
  /**
   * Fit the composite with the given member, under a traced caller, and give back the caller's tape (or, for an
   * estimator composite, its fit's own run).
   */
  readonly run: (member: 'watched' | 'plain', options: { readonly members?: 'off' }) => readonly TraceEvent[]
  /** The name of the member's runs. */
  readonly member: string
  /** The channel the watched member switched on. */
  readonly channel: string
  /** Why the composite takes no `members: 'off'` (deepEnsemble's `members` is its number of members), when it does not. */
  readonly noMembersOff?: string
}

/** What each run of a name holds, by event type (`metric:<name>`), in the order the runs began. */
export function memberRuns(events: readonly TraceEvent[], name: string): Record<string, number>[] {
  const ids = events.flatMap((e) => (e.type === 'run' && e.name === name ? [e.runId] : []))
  return ids.map((id) => {
    const out: Record<string, number> = {}
    for (const e of events) {
      if (e.runId !== id) continue
      const t = e.type === 'metric' ? `metric:${e.name}` : e.type
      out[t] = (out[t] ?? 0) + 1
    }
    return out
  })
}

/**
 * Hold every composite to its members' observables.
 *
 * @param rows - One per composite.
 */
export function describeCompositeMembers(rows: readonly CompositeMembersRow[]): void {
  describe.each(rows.map((row) => [row.name, row] as const))('the members of %s', (_name, row) => {
    it('carry the channels their model switched on', () => {
      const runs = memberRuns(row.run('watched', {}), row.member)
      expect(runs.length).toBeGreaterThan(0)
      for (const r of runs) expect(r[`metric:${row.channel}`] ?? 0).toBeGreaterThan(0)
    })

    it('carry their run and end only when their model switched nothing on', () => {
      const runs = memberRuns(row.run('plain', {}), row.member)
      expect(runs.length).toBeGreaterThan(0)
      for (const r of runs) expect(r).toEqual({ run: 1, end: 1 })
    })

    it.skipIf(row.noMembersOff !== undefined)(
      "are left off with members: 'off', and the composite's own run stays",
      () => {
        const events = row.run('watched', { members: 'off' })
        expect(memberRuns(events, row.member)).toEqual([])
        expect(events.filter((e) => e.type === 'run').length).toBeGreaterThan(0)
      },
    )
  })
}
