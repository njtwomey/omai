// A run of an algorithm as text, for the tests that compare two runs of the same thing (two modes, two routes, a run and its resume)
// bit for bit on one machine: the text of every state, so -0 and the non-finite numbers count, and of the tape. Node only; not published.
import {
  type Algorithm,
  iterate,
  type ObservableCase,
  policies,
  type RunStatus,
  recorder,
  runAlgorithm,
  stateToJson,
} from '../lib/trace/index.ts'

/** Every state of a run up to `maxSteps`, one per line after a line with the number of steps and the status of the run. */
export function trajectoryText<S>(alg: Algorithm<S>, maxSteps: number): string {
  const lines: string[] = []
  let steps = 0
  let status = 'running'
  for (const s of iterate(alg, { maxSteps })) {
    lines.push(JSON.stringify(stateToJson(s.state)))
    steps = s.t
    status = s.status ?? status
  }
  return [`${steps} ${status}`, ...lines].join('\n')
}

/** The tape of a run under the teaching policy (every step observed), after a line with the number of steps and the status. */
export function tapeText<S>(alg: Algorithm<S>, maxSteps: number): string {
  const rec = recorder()
  const r = runAlgorithm(alg, { maxSteps, tracer: rec, policy: policies.teaching })
  return `${r.steps} ${r.status}\n${JSON.stringify(rec.run().events)}`
}

/** How a run ended, from its tape: the status and the step it ended at, the reason on the end event, and the last metric values. */
export interface RunEnd {
  readonly status: RunStatus
  readonly steps: number
  readonly reason: string | undefined
  /** The value of every metric at its last event, by name. */
  readonly last: Readonly<Record<string, number>>
}

/** Run an algorithm with every channel recorded, and say how it ended (for a test of a run that goes wrong). */
export function endOf<S>(alg: Algorithm<S>, maxSteps: number): RunEnd {
  const rec = recorder()
  const r = runAlgorithm(alg, { maxSteps, tracer: rec, policy: policies.teaching, seed: 0 })
  const events = rec.run().events
  const end = events.find((e) => e.type === 'end')
  const last: Record<string, number> = {}
  for (const e of events) if (e.type === 'metric') last[e.name] = e.value
  return { status: r.status, steps: r.steps, reason: end?.type === 'end' ? end.reason : undefined, last }
}

/** The algorithm of the failure fixture of a case of a domain's observability table (a loss that is NaN, a step that overflows). */
export function failureOf(table: readonly ObservableCase[], id: string): Algorithm<unknown> {
  const fixture = table.find((c) => c.id === id)?.failure
  if (fixture === undefined) throw new Error(`no failure fixture for the case ${id}`)
  return fixture.make()
}
