/**
 * Run summaries as table data: one row per run in a trace (children indented under their parents) with its name,
 * status, steps, seed and the final value of each summary metric, ready for any table component; and the words a run
 * gave for how it ended (`endReasonOf`), which the table adds as a last column when any run has them.
 */

import { type Run, type RunNode, runTree } from 'omai-engine/trace'

/** A table as data: column names and rows of cells, for any table component. */
export interface TableData {
  readonly columns: readonly string[]
  readonly rows: readonly (readonly (string | number | null)[])[]
}

/**
 * A summary table of the runs in a trace: one row per run (children indented under their parents) with its name,
 * status, steps, seed and the final value of each summary metric. When at least one run says why it ended (the `reason`
 * of its `end` event), a last column `reason` holds the words, `null` for a run that gave none; a trace recorded before
 * reasons existed has no such column.
 *
 * @param run - The trace.
 * @returns The table.
 * @index function A table of a run's summary, children indented: `runTable(run)`.
 * @example
 * ```ts
 * import { runTable } from 'omai-render/trace'
 * const run = { schema: 'omai.run/1' as const, events: [
 *   { type: 'run' as const, runId: 'r', name: 'sgd', seed: 0, version: '1', config: {} },
 *   { type: 'end' as const, runId: 'r', status: 'converged' as const, steps: 12, summary: { loss: 0.1 } },
 * ] }
 * runTable(run) // => { columns: ['run', 'status', 'steps', 'seed', 'loss'], rows: [['sgd', 'converged', 12, 0, 0.1]] }
 * const reasoned = { ...run, events: run.events.map((e) => (e.type === 'end' ? { ...e, reason: 'gradient norm below tolerance' } : e)) }
 * runTable(reasoned).columns // => ['run', 'status', 'steps', 'seed', 'loss', 'reason']
 * runTable(reasoned).rows[0] // => ['sgd', 'converged', 12, 0, 0.1, 'gradient norm below tolerance']
 * ```
 */
export function runTable(run: Run): TableData {
  const metrics: string[] = []
  const rows: (string | number | null)[][] = []
  const reasons: (string | undefined)[] = []
  const walk = (nodes: readonly RunNode[], depth: number): void => {
    for (const node of nodes) {
      for (const k of Object.keys(node.end?.summary ?? {})) if (!metrics.includes(k)) metrics.push(k)
      reasons.push(node.end?.reason)
      rows.push([
        `${'  '.repeat(depth)}${node.run.name}`,
        node.end?.status ?? 'running',
        node.end?.steps ?? null,
        node.run.seed,
        ...metrics.map((m) => node.end?.summary[m] ?? null),
      ])
      walk(node.children, depth + 1)
    }
  }
  walk(runTree(run), 0)
  const width = 4 + metrics.length
  const padded = rows.map((r) => [...r, ...new Array<null>(Math.max(0, width - r.length)).fill(null)])
  if (!reasons.some((r) => r !== undefined))
    return { columns: ['run', 'status', 'steps', 'seed', ...metrics], rows: padded }
  return {
    columns: ['run', 'status', 'steps', 'seed', ...metrics, 'reason'],
    rows: padded.map((r, i) => [...r, reasons[i] ?? null]),
  }
}

/**
 * Why a trace's run ended, in the words its `end` event gave (the test that fired and its value, the budget that ran
 * out, what a hook stopped it for). The first run with no parent that has ended speaks for the trace: the root run of a
 * session, not the inner runs of a penalty or global method.
 *
 * @param run - The trace.
 * @returns The reason, or `undefined` when the run is still going, ended with no reason, or was recorded before
 *   reasons existed.
 * @index function Why a run ended, in words, from its end event: `endReasonOf(run)`.
 * @example
 * ```ts
 * import { endReasonOf } from 'omai-render/trace'
 * const events = [
 *   { type: 'run' as const, runId: 'r', name: 'newton', seed: 0, version: '1', config: {} },
 *   { type: 'end' as const, runId: 'r', status: 'converged' as const, steps: 4, summary: {}, reason: 'gradient norm below tolerance' },
 * ]
 * endReasonOf({ schema: 'omai.run/1', events }) // => 'gradient norm below tolerance'
 * endReasonOf({ schema: 'omai.run/1', events: events.slice(0, 1) }) // => undefined
 * ```
 */
export function endReasonOf(run: Run): string | undefined {
  return runTree(run).find((node) => node.end !== undefined)?.end?.reason
}
