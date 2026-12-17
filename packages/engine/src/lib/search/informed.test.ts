import { describe, expect, it } from 'vitest'
import { recorder } from '../trace/index.ts'
import { beamSearch } from './index.ts'

describe('beam search with a heuristic that is not a number', () => {
  const count = {
    initial: 0,
    actions: (): number[] => [1, 2],
    result: (s: number, a: number): number => s + a,
    isGoal: (s: number): boolean => s === 9,
  }
  const endOf = (rec: ReturnType<typeof recorder>) => rec.run().events.find((e) => e.type === 'end')

  it('still reaches the goal when no node has a value', () => {
    const rec = recorder()
    const r = beamSearch({ ...count, heuristic: () => Number.NaN }, { width: 2, tracer: rec })
    expect([r.status, r.path.at(-1), r.tally?.succeeded]).toEqual(['solved', 9, 0])
    expect(r.tally?.nan).toBeGreaterThan(0)
    const end = endOf(rec)
    expect(end).toMatchObject({ status: 'converged' })
    expect(end?.type === 'end' ? end.reason : '').toContain('gave a value that is not a number')
  })

  it('ranks such a node after every numbered one', () => {
    // The step of one has no heuristic value: with room for one node, the step of two is kept.
    const heuristic = (s: number): number => (s % 2 === 1 ? Number.NaN : 9 - s)
    const fork = { ...count, isGoal: (s: number): boolean => s === 8 }
    const r = beamSearch({ ...fork, heuristic }, { width: 1 })
    expect([r.status, r.actions]).toEqual(['solved', [2, 2, 2, 2]])
    expect(r.tally?.nan).toBeGreaterThan(0)
    expect(r.tally?.succeeded).toBeGreaterThan(0)
  })

  it('ends diverged when it has no value and finds no goal', () => {
    const rec = recorder()
    const dead = { ...count, actions: (s: number): number[] => (s < 4 ? [1] : []), heuristic: () => Number.NaN }
    const r = beamSearch(dead, { width: 2, tracer: rec })
    expect(r.status).toBe('failure')
    expect(endOf(rec)).toMatchObject({ status: 'diverged' })
  })
})
