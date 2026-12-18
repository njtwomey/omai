import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { abs, div, max, sub, sum, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { pagerank } from './centrality.ts'
import { karateClubGraph } from './generators.ts'
import { graph } from './graph.ts'
import { randomWalks } from './sampling.ts'
import { importanceNeighbourhood, walkVisitAlgorithm, walkVisitCounts } from './visit-counts.ts'

describe('random walks with restarts', () => {
  const g = karateClubGraph()

  it('tend to personalised PageRank', () => {
    const counts = walkVisitCounts(g, 0, { walks: 200, length: 500, restart: 0.15, key: key(1) })
    const personalization = Array.from({ length: g.n }, (_, i) => (i === 0 ? 1 : 0))
    const exact = pagerank(g, { alpha: 0.85, personalization, tol: 1e-12 })
    expect(toFlat(max(abs(sub(div(counts, sum(counts)), exact))))[0]).toBeLessThan(0.004)
  })

  it('return home at the start of every step when restart is 1, and leave the old walks alone at 0', () => {
    expect(randomWalks(g, [3], 4, key(0), { restart: 1 })).toEqual([[3, 3, 3, 3, 3]])
    expect(randomWalks(g, [3], 6, key(0), { restart: 0 })).toEqual(randomWalks(g, [3], 6, key(0)))
    expect(() => randomWalks(g, [3], 2, key(0), { restart: 1.5 })).toThrow(/restart/)
  })

  it('jump home from a node with no way on', () => {
    const chain = graph([[0, 1]], { directed: true })
    expect(randomWalks(chain, [0], 3, key(0), { restart: 1e-12 })).toEqual([[0, 1, 0, 1]])
    expect(randomWalks(chain, [0], 3, key(0))).toEqual([[0, 1]])
  })

  it('are counted one walk a step, the shares settling', () => {
    const run = runAlgorithm(walkVisitAlgorithm(g, 0, { walks: 100, length: 10, restart: 0.3, key: key(2) }), {
      maxSteps: 100,
    })
    expect(run.state.t).toBe(100)
    expect(toFlat(sum(run.state.counts))[0]).toBe(1100)
    expect(run.state.change).toBeLessThan(0.02)
  })
})

describe('the importance neighbourhood', () => {
  it('is the most visited other nodes, weighted by their visits', () => {
    const g = karateClubGraph()
    const { nodes, weights, counts } = importanceNeighbourhood(g, 0, { T: 5, restart: 0.3, key: key(3) })
    expect(nodes.shape).toEqual([5])
    expect(toFlat(nodes)).not.toContain(0)
    expect(toFlat(sum(weights))[0]).toBeCloseTo(1, 12)
    const visits = toFlat(nodes).map((v) => toFlat(counts)[v as number] as number)
    expect(visits).toEqual([...visits].sort((a, b) => b - a))
  })

  it('leaves out nodes never visited, and is empty for a node with no neighbours', () => {
    const g = graph([[0, 1]], { nodes: 3 })
    expect(toFlat(importanceNeighbourhood(g, 0, { T: 5, walks: 3, key: key(0) }).nodes)).toEqual([1])
    expect(importanceNeighbourhood(g, 2, { T: 5, walks: 3, key: key(0) }).nodes.shape).toEqual([0])
    expect(() => importanceNeighbourhood(g, 0, { T: 0, key: key(0) })).toThrow(/T/)
    expect(() => walkVisitCounts(g, 7, { key: key(0) })).toThrow(/not in the graph/)
    expect(() => walkVisitCounts(g, 0, { walks: 0, key: key(0) })).toThrow(/walks/)
  })
})
