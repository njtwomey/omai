// A run of an algorithm as text, for the tests that compare two runs of the same thing (two modes, two routes, a run and its resume)
// bit for bit on one machine: the text of every state, so -0 and the non-finite numbers count, and of the tape. Node only; not published.
import { type Algorithm, iterate, policies, recorder, runAlgorithm, stateToJson } from '../lib/trace/index.ts'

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
