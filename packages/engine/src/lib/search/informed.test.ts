import { describe, expect, it } from 'vitest'
import { graph } from '../graph/index.ts'
import { recorder } from '../trace/index.ts'
import { aStarSearch, beamSearch, graphProblem, recursiveBestFirstSearch, uniformCostSearch } from './index.ts'

describe('path search over a graph with cycles or negative weights', () => {
  it('recursive best-first search skips states on its own path, so a dense cycle does not spend its budget', () => {
    // Six nodes joined both ways at cost 1, and the goal behind one edge of cost 8 from the start.
    const edges: [number, number, number][] = [[0, 6, 8]]
    for (let u = 0; u < 6; u++) for (let v = 0; v < 6; v++) if (u !== v) edges.push([u, v, 1])
    const r = recursiveBestFirstSearch(graphProblem(graph(edges, { directed: true }), 0, 6), { maxExpansions: 5000 })
    expect([r.status, r.cost]).toEqual(['solved', 8])
  })

  it('refuses a negative edge weight before searching, where the first goal found would hide a cheaper path', () => {
    const g = graph(
      [
        [0, 1, 1],
        [1, 2, -5],
        [0, 2, 0],
      ],
      { directed: true },
    )
    expect(() => uniformCostSearch(graphProblem(g, 0, 2))).toThrow(/non-negative step costs/)
    expect(() => aStarSearch(graphProblem(g, 0, 2))).toThrow(/bellmanFord/)
  })
})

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
