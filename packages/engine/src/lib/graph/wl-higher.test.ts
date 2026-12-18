import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { cycleGraph, pathGraph, starGraph } from './generators.ts'
import { type Graph, graph } from './graph.ts'
import { weisfeilerLehmanJoint } from './isomorphism.ts'
import {
  folkloreWeisfeilerLehman2,
  folkloreWeisfeilerLehmanAlgorithm,
  subgraphBag,
  subgraphWeisfeilerLehman,
} from './wl-higher.ts'

const triangles = graph([
  [0, 1],
  [1, 2],
  [2, 0],
  [3, 4],
  [4, 5],
  [5, 3],
])

/** The two strongly regular graphs on 16 nodes with degree 6, two common neighbours each: the rook's and Shrikhande's. */
function onTorus(joined: (dx: number, dy: number) => boolean): Graph {
  const edges: [number, number][] = []
  for (let a = 0; a < 16; a++)
    for (let b = a + 1; b < 16; b++)
      if (joined(((b % 4) - (a % 4) + 4) % 4, (Math.floor(b / 4) - Math.floor(a / 4) + 4) % 4)) edges.push([a, b])
  return graph(edges, { nodes: 16 })
}
const rook = onTorus((dx, dy) => dx === 0 || dy === 0)
const shrikhande = onTorus((dx, dy) => (dy === 0 && dx !== 2) || (dx === 0 && dy !== 2) || (dx === dy && dx !== 2))

/** The graph with its nodes renamed by `v -> 5v + 3 mod n`, a bijection when 5 does not divide n. */
const relabelled = (g: Graph): Graph =>
  graph(
    g.edges.map((e) => [(5 * e.source + 3) % g.n, (5 * e.target + 3) % g.n]),
    { nodes: g.n, directed: g.directed },
  )

describe('the folklore 2-WL test', () => {
  it('tells two triangles from a hexagon, which colour refinement cannot', () => {
    expect(weisfeilerLehmanJoint([cycleGraph(6), triangles]).distinguishedAt[0]?.[1]).toBe(-1)
    expect(folkloreWeisfeilerLehman2([cycleGraph(6), triangles]).distinguishedAt.shape).toEqual([2, 2])
    expect(toFlat(folkloreWeisfeilerLehman2([cycleGraph(6), triangles]).distinguishedAt)).toEqual([-1, 1, 1, -1])
  })

  it('cannot tell the two strongly regular graphs on 16 nodes apart', () => {
    expect([rook.edges.length, shrikhande.edges.length]).toEqual([48, 48])
    const result = folkloreWeisfeilerLehman2([rook, shrikhande])
    expect(toFlat(result.distinguishedAt)).toEqual([-1, -1, -1, -1])
    expect(result.stable).toBe(true)
    expect(result.classes.at(-1)).toBe(3)
  })

  it('never tells a graph from its relabelling, and tells a path from a star', () => {
    for (const g of [pathGraph(7), starGraph(6), rook]) {
      expect(toFlat(folkloreWeisfeilerLehman2([g, relabelled(g)]).distinguishedAt)).toEqual([-1, -1, -1, -1])
    }
    expect(toFlat(folkloreWeisfeilerLehman2([pathGraph(5), starGraph(4)]).distinguishedAt)[1]).toBeGreaterThanOrEqual(0)
    expect(() => folkloreWeisfeilerLehman2([])).toThrow(/no graphs/)
    expect(() => folkloreWeisfeilerLehman2([pathGraph(2)], { nodeLabels: [] })).toThrow(/labels/)
  })

  it('records its colours round by round, as the function keeps them', () => {
    const graphs = [cycleGraph(6), triangles]
    const run = runAlgorithm(folkloreWeisfeilerLehmanAlgorithm(graphs), { maxSteps: 40 })
    const kept = folkloreWeisfeilerLehman2(graphs)
    expect(run.state.classes).toBe(kept.classes.at(-1))
    expect(run.state.t).toBe(kept.classes.length - 1)
  })
})

describe('subgraph WL', () => {
  it('builds each kind of bag', () => {
    const g = cycleGraph(5)
    expect(subgraphBag(g).graphs.map((h) => h.n)).toEqual([4, 4, 4, 4, 4])
    expect(subgraphBag(g, { policy: 'edge-deleted' }).graphs.map((h) => h.edges.length)).toEqual([4, 4, 4, 4, 4])
    const ego = subgraphBag(g, { policy: 'ego', radius: 1 })
    expect(ego.graphs.map((h) => h.n)).toEqual([3, 3, 3, 3, 3])
    expect(toFlat(ego.marks[0] as never)).toEqual([1, 0, 0])
    expect(toFlat(subgraphBag(g, { policy: 'node-marked' }).marks[2] as never)).toEqual([0, 0, 1, 0, 0])
    expect(() => subgraphBag(g, { radius: -1 })).toThrow(/radius/)
  })

  it('tells two triangles from a hexagon by every policy but the radius 0 neighbourhoods', () => {
    for (const policy of ['node-deleted', 'edge-deleted', 'node-marked', 'ego'] as const) {
      const radius = 2
      const result = subgraphWeisfeilerLehman([cycleGraph(6), triangles], { policy, radius })
      expect(toFlat(result.distinguished)).toEqual([0, 1, 1, 0])
    }
    const nothing = subgraphWeisfeilerLehman([cycleGraph(6), triangles], { policy: 'ego', radius: 0 })
    expect(toFlat(nothing.distinguished)).toEqual([0, 0, 0, 0])
  })

  it('never tells a graph from its relabelling', () => {
    const result = subgraphWeisfeilerLehman([pathGraph(7), relabelled(pathGraph(7))])
    expect(toFlat(result.distinguished)).toEqual([0, 0, 0, 0])
    expect(() => subgraphWeisfeilerLehman([])).toThrow(/no graphs/)
  })
})
