import { describe, expect, it } from 'vitest'
import { type Algorithm, recorder, runAlgorithm, runTree } from '../trace/index.ts'
import { warmStarted } from './members.ts'

/** Counts up by one from `from` and converges at `to` (or diverges at `to` when told to). */
const count = (from: number, to: number, end: 'converged' | 'diverged' = 'converged'): Algorithm<{ n: number }> => ({
  name: 'count',
  config: {},
  init: () => ({ n: from }),
  step: (s) => ({ n: s.n + 1 }),
  done: (s) => (s.n >= to ? end : undefined),
  reason: (_s, _t, status) => `counted to ${to} (${status})`,
})

describe('a warm-started algorithm', () => {
  it('runs the warm start as a child of its first step and goes on from its end', () => {
    const rec = recorder()
    const run = runAlgorithm(
      warmStarted(count(0, 10), count(3, 6), 50, (w) => count(w.n, 10)),
      { seed: 0, maxSteps: 50, tracer: rec },
    )
    expect(run.state.n).toBe(10)
    expect(run.state.warm?.state.n).toBe(6)
    expect(run.state.warm?.end).toEqual({ status: 'converged', reason: 'counted to 6 (converged)' })
    // One step for the warm start, four from 6 to 10.
    expect(run.steps).toBe(5)
    expect(run.status).toBe('converged')
    const [root] = runTree(rec.run())
    expect(root?.children.map((c) => c.end?.status)).toEqual(['converged'])
  })

  it('ends diverged when its warm start did, whatever its own end says', () => {
    const rec = recorder()
    const run = runAlgorithm(
      warmStarted(count(0, 10), count(3, 6, 'diverged'), 50, (w) => count(w.n, 10)),
      { seed: 0, maxSteps: 50, tracer: rec },
    )
    expect(run.status).toBe('diverged')
    expect(runTree(rec.run())[0]?.end?.reason).toMatch(/counted to 6/)
  })

  it('takes up again from a state it left, warm start and all', () => {
    const algorithm = warmStarted(count(0, 10), count(3, 6), 50, (w) => count(w.n, 10))
    const first = runAlgorithm(algorithm, { seed: 0, maxSteps: 2 })
    const rest = runAlgorithm(algorithm, {
      seed: 0,
      maxSteps: 10,
      start: { state: JSON.parse(JSON.stringify(first.state)), step: first.steps },
    })
    expect(rest.state.n).toBe(10)
  })
})
