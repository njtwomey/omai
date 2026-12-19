import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-logic-cases.ts'
import { type EndEvent, recorder, runAlgorithm } from '../trace/index.ts'
import { consult, sldAlgorithm } from './index.ts'

// The end-status rule (`omai-engine/estimator`): a procedure's own end is converged (its goal) or completed with the
// reason (a budget, an exhausted space, a learner that can go no further), and failed with the reason when no answer
// exists or the query cannot go on; 'stopped' is only for a run stopped from outside. Each row is a failure fixture of
// the observability table, a run driven into that outcome on purpose.
function endOf(id: string): EndEvent {
  const c = cases.find((row) => row.id === id)
  if (c === undefined) throw new Error(`no case ${id}`)
  if (c.subject.type !== 'algorithm') throw new Error(`${id}: not an algorithm row`)
  const rec = recorder()
  runAlgorithm(c.subject.make(), { maxSteps: c.steps, seed: 0, tracer: rec })
  return rec.run().events.at(-1) as EndEvent
}

const ends = [
  ['foilAlgorithm:stuck', 'completed', 'no literal improves the clause'],
  ['metagolAlgorithm:failed', 'completed', 'no program of at most 1 clauses covers the examples'],
  ['learnFromFailuresAlgorithm:failed', 'completed', 'every program of the hypothesis space fails'],
  ['resolutionAlgorithm:capped', 'completed', 'the search holds 1 clauses and no proof'],
  ['datalogAlgorithm:capped', 'completed', 'the model grew past 3 facts'],
  ['dpllAlgorithm:capped', 'completed', '1 decisions made without an answer'],
  ['walksatAlgorithm:unsatisfiable', 'completed', '10 flips made without a model'],
  ['sldAlgorithm:error', 'failed', /^an error no goal caught: /],
  ['unificationAlgorithm:clash', 'failed', 'two symbols clash'],
] as const

describe('how a logic procedure ends', () => {
  it.each(ends)('%s ends %s with its reason', (id, status, reason) => {
    const end = endOf(id)
    expect(end.status).toBe(status)
    if (typeof reason === 'string') expect(end.reason).toBe(reason)
    else expect(end.reason).toMatch(reason)
  })

  it('a query that found the answers asked for is a count: completed; one that explored every branch converged', () => {
    const db = consult('p(1). p(2).')
    const first = recorder()
    runAlgorithm(sldAlgorithm(db, 'p(X)', { maxSolutions: 1 }), { maxSteps: 20, seed: 0, tracer: first })
    expect(first.run().events.at(-1)).toMatchObject({
      status: 'completed',
      reason: '1 answer found, as many as asked for',
    })
    const all = recorder()
    runAlgorithm(sldAlgorithm(db, 'p(X)'), { maxSteps: 20, seed: 0, tracer: all })
    expect(all.run().events.at(-1)).toMatchObject({ status: 'converged' })
  })
})
