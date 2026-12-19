import { describe, expect, it } from 'vitest'
import { kahanSum } from '../base/index.ts'
import { iterate, recorder, runAlgorithm, snapshotOf } from '../trace/index.ts'
import {
  betweennessAlgorithm,
  betweennessCentrality,
  completeGraph,
  cycleGraph,
  degreeCentrality,
  digraph,
  eigenvectorCentrality,
  eigenvectorCentralityAlgorithm,
  graph,
  hits,
  katzCentrality,
  pagerank,
  pagerankAlgorithm,
  pathGraph,
  shortestPathCounts,
  starGraph,
} from './index.ts'

describe('centrality', () => {
  it('ranks the centre of a star highest by every measure', () => {
    const g = starGraph(5)
    for (const c of [
      degreeCentrality(g),
      betweennessCentrality(g),
      eigenvectorCentrality(g),
      katzCentrality(g),
      pagerank(g),
    ]) {
      expect(Array.from(c).every((v, i) => i === 0 || v < (c[0] ?? 0))).toBe(true)
    }
  })

  it('gives PageRank a probability vector, with dangling mass redistributed', () => {
    const g = digraph(
      [
        [0, 1],
        [1, 2],
      ],
      { nodes: 4 },
    )
    const p = pagerank(g, { tol: 1e-12, maxIterations: 1000 })
    expect(Math.abs(kahanSum(p) - 1)).toBeLessThan(1e-12)
    const personal = pagerank(g, { personalization: [1, 0, 0, 0], tol: 1e-12, maxIterations: 1000 })
    expect(personal[3]).toBeCloseTo(0, 12)
    expect(() => pagerank(g, { personalization: [0, 0, 0, 0] })).toThrow()
    expect(() => pagerank(starGraph(4), { maxIterations: 1, tol: 1e-15 })).toThrow()
  })

  it('traces the power iterations', () => {
    const rec = recorder()
    eigenvectorCentrality(cycleGraph(5), { tracer: rec })
    expect(rec.events.filter((e) => e.type === 'metric').length).toBeGreaterThan(0)
    expect(eigenvectorCentralityAlgorithm(cycleGraph(3)).schema?.metrics['error']).toBeDefined()
    expect(pagerankAlgorithm(cycleGraph(3)).name).toBe('pagerank')
    expect(() => eigenvectorCentrality(cycleGraph(3), { start: [0, 0, 0] })).toThrow()
  })

  it('diverges for Katz when alpha exceeds 1 / lambda_max', () => {
    expect(() => katzCentrality(completeGraph(5), { alpha: 0.5, maxIterations: 200 })).toThrow()
    expect(
      Array.from(
        katzCentrality(pathGraph(3), { normalized: false, alpha: 0.1, tol: 1e-14 }),
        (v) => Math.round(v * 1e8) / 1e8,
      ),
    ).toEqual([1.12244898, 1.2244898, 1.12244898])
  })

  it('splits HITS into hubs pointing at authorities', () => {
    // Hubs are the leading eigenvector of A A^T = [[2, 1], [1, 1]] on nodes 0 and 1: (1, 1 / phi).
    const r = hits(
      digraph([
        [0, 2],
        [0, 3],
        [1, 2],
      ]),
      { normalized: false },
    )
    const phi = (1 + Math.sqrt(5)) / 2
    expect(r.hubs[0]).toBe(1)
    expect(r.hubs[1]).toBeCloseTo(1 / phi, 7)
    expect(r.authorities[2]).toBe(1)
    expect(r.authorities[3]).toBeCloseTo(1 / phi, 7)
    expect(r.hubs[2]).toBe(0)
  })

  it('counts shortest paths for Brandes, and handles tiny graphs', () => {
    expect(
      Array.from(
        shortestPathCounts(
          graph([
            [0, 1],
            [0, 2],
            [1, 3],
            [2, 3],
          ]),
          0,
        ).sigma,
      ),
    ).toEqual([1, 1, 1, 2])
    expect(Array.from(betweennessCentrality(pathGraph(2)))).toEqual([0, 0])
    expect(Array.from(degreeCentrality(graph([], { nodes: 1 })))).toEqual([0])
    expect(() => betweennessCentrality(graph([[0, 1, -1]]), { weighted: true })).toThrow()
  })

  it('keeps a snapshot of the running betweenness apart from the sources searched after it', () => {
    const alg = betweennessAlgorithm(pathGraph(4), { normalized: false })
    const kept = Array.from(iterate(alg, { maxSteps: 10 }), (x) => {
      const s = snapshotOf(alg, x.state)
      return { score: Array.from(s.score), raw: Array.from(s.raw), delta: Array.from(s.delta), source: s.source }
    })
    // On the path 0 - 1 - 2 - 3 the source 0 puts the dependencies 3, 2, 1, 0 on the nodes 0 to 3. The scores of an
    // unnormalised undirected run are half the raw sums, and extrapolated by n over the sources searched while it runs.
    expect(kept.map((k) => k.source)).toEqual([-1, 0, 1, 2, 3])
    expect(kept[1]?.delta).toEqual([3, 2, 1, 0])
    expect(kept[4]?.raw).toEqual([0, 4, 4, 0])
    expect(kept[4]?.score).toEqual([0, 2, 2, 0])
    expect(kept[2]?.score).toEqual(kept[2]?.raw.map((x) => (x * 4) / 2 / 2))
  })

  it('lets two runs of one betweenness algorithm be stepped alternately, sharing nothing', () => {
    const g = graph([
      [0, 1, 2],
      [1, 2, 1],
      [0, 2, 4],
      [2, 3, 1],
      [3, 4, 3],
    ])
    for (const weighted of [false, true]) {
      const alg = betweennessAlgorithm(g, { weighted })
      const want = Array.from(runAlgorithm(alg, { maxSteps: 10 }).state.score)
      const runs = [iterate(alg, { maxSteps: 10 }), iterate(alg, { maxSteps: 10 })]
      const last: number[][] = [[], []]
      for (let live = 1; live > 0; ) {
        live = 0
        for (const [i, run] of runs.entries()) {
          const next = run.next()
          if (next.done) continue
          last[i] = Array.from(next.value.state.score)
          live++
        }
      }
      expect(last).toEqual([want, want])
    }
  })

  it('searches afresh after a negative weight stopped a weighted search part-way', () => {
    // The negative edge is reached only from nodes 3 and 4, which come after the first three sources.
    const g = graph([
      [0, 1, 1],
      [1, 2, 1],
      [3, 4, -1],
    ])
    const alg = betweennessAlgorithm(g, { weighted: true })
    expect(() => runAlgorithm(alg, { maxSteps: 10 })).toThrow(/negative weights/)
    const again = runAlgorithm(alg, { maxSteps: 3 }).state
    const fresh = runAlgorithm(betweennessAlgorithm(g, { weighted: true }), { maxSteps: 3 }).state
    expect(Array.from(again.score)).toEqual(Array.from(fresh.score))
    expect(Array.from(again.score)).not.toEqual([0, 0, 0, 0, 0])
  })
})
