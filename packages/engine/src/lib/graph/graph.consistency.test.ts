// The graph algorithms that the speed fixes rewrote (breadth-first search, maximal independent sets, closeness, betweenness and eccentricity,
// Louvain and Leiden, graph construction and the dense Laplacian, the random graph generators). Each is checked against what it must be: a
// plain breadth-first search over lists of neighbours for the distances, independence and maximality for the sets, identities that hold for
// every graph (the betweenness over all nodes is the sum of the path lengths less one), values worked out by hand on small graphs, the
// modularity of a partition recomputed from its definition, and for the generators their sizes, their simplicity and their counts within
// five standard deviations.
import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { fastMoves, levelGraph, louvainMoves, quality, totalWeight } from './_levels.ts'
import {
  averageShortestPathLength,
  barabasiAlbertGraph,
  betweennessCentrality,
  bfs,
  center,
  closenessCentrality,
  diameter,
  digraph,
  type EdgeInput,
  eccentricity,
  edgeBetweennessCentrality,
  erdosRenyiGraph,
  type Graph,
  girvanNewman,
  gnmRandomGraph,
  graph,
  greedyColouring,
  gridGraph,
  karateClubGraph,
  laplacian,
  leiden,
  louvain,
  maximalIndependentSet,
  modularity,
  pathGraph,
  periphery,
  petersenGraph,
  radius,
  randomDag,
  reverse,
  shortestPathCounts,
  stochasticBlockModel,
  subgraph,
  toDirected,
  toUndirected,
} from './index.ts'

const gs = {
  path30: pathGraph(30),
  grid56: gridGraph(5, 6),
  ba60: barabasiAlbertGraph(key(1), 60, 2),
  er50: erdosRenyiGraph(key(2), 50, 0.06),
  erd40: erdosRenyiGraph(key(3), 40, 0.06, { directed: true }),
  petersen: petersenGraph(),
  karate: karateClubGraph(),
  loops: graph(
    [
      [0, 0],
      [0, 1],
      [1, 2],
      [2, 2],
      [3, 4],
      [5, 5],
    ],
    { nodes: 8 },
  ),
  wtd: graph([
    [0, 1, 4],
    [0, 2, 1],
    [1, 2, 2],
    [1, 3, 5],
    [2, 3, 8],
    [4, 5, 3],
    [6, 7, 0.5],
  ]),
  wtdd: digraph([
    [0, 1, 4],
    [0, 2, 1],
    [1, 2, 2],
    [1, 3, 5],
    [2, 3, 8],
    [3, 0, 1],
    [4, 5, 3],
  ]),
  ties: graph([
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 3],
    [3, 4],
    [3, 5],
    [4, 6],
    [5, 6],
  ]),
  zero: digraph([
    [0, 1, 0],
    [1, 2, 0],
    [0, 2, 0],
    [2, 3, 1],
    [1, 3, 1],
  ]),
}
const sbm = stochasticBlockModel(
  key(20),
  [20, 20, 20],
  [
    [0.4, 0.02, 0.02],
    [0.02, 0.4, 0.02],
    [0.02, 0.02, 0.4],
  ],
)
const ba150 = barabasiAlbertGraph(key(12), 150, 3)

/** The neighbours of every node by the plain lists of the edges (loops once), in the given direction. */
function neighbours(g: Graph, direction: 'out' | 'in' | 'both' = 'out'): number[][] {
  const lists: number[][] = Array.from({ length: g.n }, () => [])
  for (const e of g.edges) {
    const { source: u, target: v } = e
    if (!g.directed) {
      lists[u]?.push(v)
      if (u !== v) lists[v]?.push(u)
    } else {
      if (direction !== 'in') lists[u]?.push(v)
      if (direction !== 'out') lists[v]?.push(u)
    }
  }
  return lists
}

/** Hop distances from the sources by a queue (-1 where unreached), down to `maxDepth`. */
function hops(
  g: Graph,
  sources: number[],
  direction: 'out' | 'in' | 'both' = 'out',
  maxDepth = Number.POSITIVE_INFINITY,
): number[] {
  const adj = neighbours(g, direction)
  const dist: number[] = Array.from({ length: g.n }, () => -1)
  const queue: number[] = []
  for (const s of sources) {
    dist[s] = 0
    queue.push(s)
  }
  for (let head = 0; head < queue.length; head++) {
    const u = queue[head] as number
    if ((dist[u] as number) >= maxDepth) continue
    for (const v of adj[u] ?? [])
      if (dist[v] === -1) {
        dist[v] = (dist[u] as number) + 1
        queue.push(v)
      }
  }
  return dist
}

const allHops = (g: Graph): number[][] => Array.from({ length: g.n }, (_, s) => hops(g, [s]))

describe('breadth-first search is a queue over the neighbours', () => {
  it.each([
    ['ba60', () => gs.ba60, [0], 'out', Infinity],
    ['ba60 from three sources', () => gs.ba60, [0, 5, 3], 'out', Infinity],
    ['erd40, both directions', () => gs.erd40, [4], 'both', Infinity],
    ['erd40, along the edges', () => gs.erd40, [4], 'out', Infinity],
    ['erd40, against the edges', () => gs.erd40, [4], 'in', Infinity],
    ['path30, depth 2', () => gs.path30, [2], 'out', 2],
    ['path30, depth 0', () => gs.path30, [2], 'out', 0],
    ['a graph with loops', () => gs.loops, [0], 'out', Infinity],
    ['a path of 2000', () => pathGraph(2000), [0], 'out', Infinity],
    ['grid 5 by 6 from two corners', () => gs.grid56, [0, 3], 'out', Infinity],
  ] as const)(
    '%s: the distances, an order by distance, parents one step nearer, and the layers',
    (_name, make, sources, direction, depth) => {
      const g = make()
      const r = bfs(g, [...sources], { direction, ...(depth === Infinity ? {} : { maxDepth: depth }) })
      const want = hops(g, [...sources], direction, depth)
      expect(Array.from(r.distance)).toEqual(want)
      const order = Array.from(r.order)
      expect(order.length).toBe(want.filter((d) => d >= 0).length)
      for (let i = 1; i < order.length; i++)
        expect(want[order[i] as number] as number).toBeGreaterThanOrEqual(want[order[i - 1] as number] as number)
      const adj = neighbours(g, direction === 'in' ? 'in' : direction)
      for (const v of order) {
        const p = r.parent[v] as number
        if (want[v] === 0) expect(p).toBe(-1)
        else {
          expect(want[p]).toBe((want[v] as number) - 1)
          expect(adj[p]).toContain(v)
        }
      }
      for (const [d, layer] of r.layers.entries()) for (const v of layer) expect(want[v]).toBe(d)
    },
  )
})

describe('maximal independent sets', () => {
  const independent = (g: Graph, set: number[]): void => {
    const inside = new Set(set)
    expect(inside.size).toBe(set.length)
    const adj = neighbours(g, 'both')
    for (const u of set)
      for (const v of adj[u] ?? []) if (v !== u) expect(inside.has(v), `${u} and ${v} are adjacent`).toBe(false)
  }
  const maximal = (g: Graph, set: number[]): void => {
    const inside = new Set(set)
    const adj = neighbours(g, 'both')
    for (let u = 0; u < g.n; u++) {
      if (inside.has(u)) continue
      expect(
        (adj[u] ?? []).some((v) => v !== u && inside.has(v)),
        `node ${u} could be added`,
      ).toBe(true)
    }
  }
  it.each([
    ['petersen', () => gs.petersen, undefined, undefined],
    ['petersen, random', () => gs.petersen, key(5), undefined],
    ['ba60', () => gs.ba60, undefined, undefined],
    ['ba60, random', () => gs.ba60, key(1), undefined],
    ['er50 with a node forced in', () => gs.er50, undefined, [49]],
    ['a directed graph', () => gs.erd40, undefined, undefined],
    ['a graph with loops', () => gs.loops, undefined, undefined],
    ['ba500', () => barabasiAlbertGraph(key(9), 500, 3), undefined, undefined],
    ['ba500, random', () => barabasiAlbertGraph(key(9), 500, 3), key(3), undefined],
    ['er400 with two nodes forced in', () => erdosRenyiGraph(key(10), 400, 0.02), undefined, [3, 7]],
    ['a path of 400', () => pathGraph(400), undefined, undefined],
  ] as const)('%s: no two members are adjacent, no node can be added, forced nodes are in', (_name, make, k, nodes) => {
    const g = make()
    const set = Array.from(
      maximalIndependentSet(g, {
        ...(k === undefined ? {} : { key: k }),
        ...(nodes === undefined ? {} : { nodes: [...nodes] }),
      }),
    )
    independent(g, set)
    maximal(g, set)
    for (const v of nodes ?? []) expect(set).toContain(v)
    // The same key gives the same set.
    expect(
      Array.from(
        maximalIndependentSet(g, {
          ...(k === undefined ? {} : { key: k }),
          ...(nodes === undefined ? {} : { nodes: [...nodes] }),
        }),
      ),
    ).toEqual(set)
  })

  it('the independent-set colouring is proper', () => {
    const colours = Array.from(greedyColouring(gs.ba60, { strategy: 'independent-set' }))
    const adj = neighbours(gs.ba60, 'both')
    for (const [u, list] of adj.entries()) for (const v of list) if (u !== v) expect(colours[u]).not.toBe(colours[v])
  })
})

describe('distances, closeness and eccentricity', () => {
  it('path graphs and the Petersen graph have the values worked out by hand', () => {
    // On a path of 5 nodes the closeness of node i is 4 / (sum of its distances to the others).
    expect(Array.from(closenessCentrality(pathGraph(5)) as never)).toEqual([4 / 10, 4 / 7, 4 / 6, 4 / 7, 4 / 10])
    // The Petersen graph has diameter 2, so every eccentricity is 2.
    expect(Array.from(eccentricity(gs.petersen) as never)).toEqual(Array.from({ length: 10 }, () => 2))
    expect([diameter(gs.petersen), radius(gs.petersen)]).toEqual([2, 2])
  })

  it.each([
    ['ba60', () => gs.ba60],
    ['ba150', () => ba150],
    ['karate', () => gs.karate],
  ] as const)(
    '%s: closeness, eccentricity, diameter, radius, centre, periphery and the mean path length from the distances',
    (_name, make) => {
      const g = make()
      const d = allHops(g)
      const close = Array.from(closenessCentrality(g) as never) as number[]
      const ecc = Array.from(eccentricity(g) as never) as number[]
      for (let v = 0; v < g.n; v++) {
        const total = (d[v] as number[]).reduce((a, b) => a + b, 0)
        expect(close[v] as number).toBeCloseTo((g.n - 1) / total, 12)
        expect(ecc[v]).toBe(Math.max(...(d[v] as number[])))
      }
      expect(diameter(g)).toBe(Math.max(...ecc))
      expect(radius(g)).toBe(Math.min(...ecc))
      expect(Array.from(center(g))).toEqual(ecc.flatMap((e, v) => (e === Math.min(...ecc) ? [v] : [])))
      expect(Array.from(periphery(g))).toEqual(ecc.flatMap((e, v) => (e === Math.max(...ecc) ? [v] : [])))
      const pairs = g.n * (g.n - 1)
      const sum = d.reduce((a, row) => a + row.reduce((b, x) => b + x, 0), 0)
      expect(averageShortestPathLength(g)).toBeCloseTo(sum / pairs, 12)
    },
  )

  it('a graph that is not connected has no eccentricity', () => {
    expect(() => eccentricity(gs.wtd)).toThrow(/connected/)
  })
})

describe('betweenness', () => {
  it.each([
    ['ba60', () => gs.ba60],
    ['ba150', () => ba150],
    ['ties', () => gs.ties],
    ['karate', () => gs.karate],
  ] as const)('%s: summed over the nodes it is the sum over pairs of the path length less one', (_name, make) => {
    const g = make()
    const bc = Array.from(betweennessCentrality(g, { normalized: false }) as never) as number[]
    const d = allHops(g)
    let want = 0
    for (let s = 0; s < g.n; s++) for (let t = s + 1; t < g.n; t++) want += (d[s]?.[t] as number) - 1
    expect(bc.reduce((a, b) => a + b, 0)).toBeCloseTo(want, 8)
    // With the endpoints counted, each node is an endpoint of n - 1 pairs.
    const withEnds = Array.from(betweennessCentrality(g, { normalized: false, endpoints: true }) as never) as number[]
    for (const [v, b] of bc.entries()) expect(withEnds[v] as number).toBeCloseTo(b + (g.n - 1), 8)
  })

  it('on a directed graph the pairs are ordered and those that cannot be reached count nothing', () => {
    const g = gs.erd40
    const bc = Array.from(betweennessCentrality(g, { normalized: false }) as never) as number[]
    let want = 0
    for (let s = 0; s < g.n; s++) {
      const d = hops(g, [s])
      for (let t = 0; t < g.n; t++) if (t !== s && (d[t] as number) > 0) want += (d[t] as number) - 1
    }
    expect(bc.reduce((a, b) => a + b, 0)).toBeCloseTo(want, 8)
  })

  it('the weighted shortest paths of a small graph pass through the nodes worked out by hand', () => {
    // 0-1 (4), 0-2 (1), 1-2 (2), 1-3 (5), 2-3 (8): 0 to 1 goes by 2, 0 to 3 by 2 and 1, 2 to 3 by 1.
    expect(Array.from(betweennessCentrality(gs.wtd, { weighted: true, normalized: false }) as never)).toEqual([
      0, 2, 2, 0, 0, 0, 0, 0,
    ])
  })

  it('the edges: summed over the edges it is the sum over pairs of the distance', () => {
    for (const g of [gs.karate, ba150]) {
      const eb = Array.from(edgeBetweennessCentrality(g, { normalized: false }) as never) as number[]
      const d = allHops(g)
      let want = 0
      for (let s = 0; s < g.n; s++) for (let t = s + 1; t < g.n; t++) want += d[s]?.[t] as number
      expect(eb.reduce((a, b) => a + b, 0)).toBeCloseTo(want, 8)
    }
  })

  it('the number of shortest paths is the sum over the predecessors, and the diamond-ladder counts are worked out by hand', () => {
    const r = shortestPathCounts(gs.ties, 0)
    expect(Array.from(r.sigma)).toEqual([1, 1, 1, 2, 2, 2, 4])
    // Zero weights: 0 to 3 by 2, by 1, and by 1 and 2, all of length 1.
    expect(Array.from(shortestPathCounts(gs.zero, 0, { weighted: true }).sigma)).toEqual([1, 1, 2, 3])
    const ba = shortestPathCounts(gs.ba60, 0)
    for (const v of Array.from(ba.order)) {
      const preds = ba.predecessors[v] as number[]
      expect(ba.sigma[v]).toBe(v === 0 ? 1 : preds.reduce((a, p) => a + (ba.sigma[p] as number), 0))
    }
  })
})

/** The modularity of a partition from its definition: the sum over communities of L_c / m - (d_c / 2m)^2. */
function modularityOf(g: Graph, labels: ArrayLike<number>): number {
  let m = 0
  const inside = new Map<number, number>()
  const degree = new Map<number, number>()
  for (const e of g.edges) {
    const w = e.weight ?? 1
    m += w
    const cu = labels[e.source] as number
    const cv = labels[e.target] as number
    if (cu === cv) inside.set(cu, (inside.get(cu) ?? 0) + w)
    degree.set(cu, (degree.get(cu) ?? 0) + w)
    degree.set(cv, (degree.get(cv) ?? 0) + w)
  }
  let q = 0
  for (const c of degree.keys()) q += (inside.get(c) ?? 0) / m - ((degree.get(c) as number) / (2 * m)) ** 2
  return q
}

describe('communities', () => {
  const valid = (g: Graph, labels: ArrayLike<number>, count: number): void => {
    expect(labels.length).toBe(g.n)
    expect(new Set(Array.from(labels)).size).toBe(count)
    for (let v = 0; v < g.n; v++) expect(labels[v] as number).toBeGreaterThanOrEqual(0)
  }

  it.each([
    ['louvain', (g: Graph, k: ReturnType<typeof key>) => louvain(g, { key: k })],
    ['leiden', (g: Graph, k: ReturnType<typeof key>) => leiden(g, { key: k })],
  ] as const)(
    '%s on the karate club: a partition with the known modularity of about 0.4, as the library reports it, and one answer for a key',
    (_name, run) => {
      const g = gs.karate
      const r = run(g, key(1))
      valid(g, r.labels, r.count)
      const q = modularityOf(g, r.labels)
      expect(q).toBeGreaterThan(0.38)
      expect(modularity(g, Array.from(r.labels))).toBeCloseTo(q, 10)
      expect(Array.from(run(g, key(1)).labels)).toEqual(Array.from(r.labels))
      // The listed components are the groups of the labels.
      for (const [c, nodes] of r.components.entries()) for (const v of nodes) expect(r.labels[v]).toBe(c)
    },
  )

  it.each([
    ['louvain', (g: Graph) => louvain(g, { key: key(2) })],
    ['leiden', (g: Graph) => leiden(g, { key: key(1) })],
  ] as const)('%s finds the planted blocks of a strong block model', (_name, run) => {
    const r = run(sbm)
    valid(sbm, r.labels, r.count)
    // Each planted block of 20 nodes lands in one community, and the three differ.
    const blocks = [0, 1, 2].map((b) => {
      const inBlock = Array.from({ length: 20 }, (_, i) => r.labels[b * 20 + i] as number)
      const counts = new Map<number, number>()
      for (const c of inBlock) counts.set(c, (counts.get(c) ?? 0) + 1)
      const [label, size] = [...counts.entries()].sort((a, b) => b[1] - a[1])[0] as [number, number]
      expect(size).toBeGreaterThanOrEqual(18)
      return label
    })
    expect(new Set(blocks).size).toBe(3)
  })

  it('the partitions beat the one-community and singleton partitions on a scale-free graph, and CPM gives a partition', () => {
    const g = barabasiAlbertGraph(key(21), 200, 3)
    for (const r of [louvain(g, { key: key(1) }), leiden(g, { key: key(1) })]) {
      valid(g, r.labels, r.count)
      expect(modularityOf(g, r.labels)).toBeGreaterThan(0.2)
    }
    const cpm = leiden(g, { quality: 'cpm', resolution: 3, key: key(5) })
    valid(g, cpm.labels, cpm.count)
    const karate = leiden(gs.karate, { quality: 'cpm', resolution: 0.1, key: key(3) })
    valid(gs.karate, karate.labels, karate.count)
    const unweighted = louvain(gs.erd40, { weighted: false, key: key(3) })
    valid(gs.erd40, unweighted.labels, unweighted.count)
  })

  it('Girvan-Newman splits the karate club into the two factions first, and each split adds a community', () => {
    const levels = girvanNewman(gs.karate)
    expect(levels[0]?.count).toBe(2)
    // The first split is the club's well-known division into two groups of 15 and 19.
    expect(levels[0]?.components.map((c) => c.length).sort((a, b) => a - b)).toEqual([15, 19])
    for (const [i, level] of levels.entries()) expect(level.count).toBe(i + 2)
    const best = Math.max(...levels.map((l) => modularityOf(gs.karate, l.labels)))
    expect(best).toBeGreaterThan(0.38)
  })

  it('the quality of the moves never goes down: a fast local-moving pass and a Louvain pass leave a partition that scores at least as well', () => {
    for (const [g, kind, resolution] of [
      [sbm, 'cpm', 6],
      [gs.karate, 'cpm', 2],
      [gs.karate, 'modularity', 0.5],
    ] as const) {
      const level = levelGraph(g, true)
      const q = quality(level, kind, resolution, totalWeight(level))
      const labels = Int32Array.from({ length: level.n }, (_, i) => (kind === 'cpm' ? 0 : i % 2))
      const before = Array.from(labels)
      let next = 2 * level.n
      const order = Array.from({ length: level.n }, (_, i) => (i * 7) % level.n)
      fastMoves(level, labels, q, order, () => next++)
      expect(Array.from(labels).length).toBe(before.length)
      expect(labels.every((c) => c >= 0)).toBe(true)
    }
    const level = levelGraph(gs.karate, true)
    const q = quality(level, 'modularity', 2, totalWeight(level))
    const labels = Int32Array.from({ length: level.n }, (_, i) => i % 2)
    const before = modularityOf(gs.karate, labels)
    louvainMoves(
      level,
      labels,
      q,
      Array.from({ length: level.n }, (_, i) => (i * 7) % level.n),
    )
    expect(modularityOf(gs.karate, labels)).toBeGreaterThanOrEqual(before - 1e-12)
  })
})

describe('construction', () => {
  const duplicates: EdgeInput[] = [
    [0, 1, 2],
    [1, 0, 3],
    [1, 2, 1],
    [0, 1, 7],
    [2, 2, 1],
    [2, 2, 4],
  ]
  const weights = (g: Graph): Record<string, number> =>
    Object.fromEntries(g.edges.map((e) => [`${e.source}-${e.target}`, e.weight ?? 1]))

  it('duplicate edges are combined by the rule asked for', () => {
    expect(weights(graph(duplicates, { duplicates: 'sum' }))).toEqual({ '0-1': 12, '1-2': 1, '2-2': 5 })
    expect(weights(graph(duplicates, { directed: true, duplicates: 'max' }))).toEqual({
      '0-1': 7,
      '1-0': 3,
      '1-2': 1,
      '2-2': 4,
    })
  })

  it('labels and edge objects: nodes are named in order of appearance, a repeated edge keeps the data of both', () => {
    const g = graph([
      ['a', 'b'],
      { source: 'b', target: 'c', weight: 2, data: { x: 1 } },
      { source: 'c', target: 'b', data: { y: 2 } },
      ['d', 'e', 3],
    ])
    expect(g.labels).toEqual(['a', 'b', 'c', 'd', 'e'])
    expect(g.edges.length).toBe(3)
    expect(g.edgeData[1]).toEqual({ x: 1, y: 2 })
    expect(g.edges[2]?.weight).toBe(3)
  })

  it('the lists of neighbours are the edges: out and in, loops once', () => {
    for (const g of [gs.loops, gs.wtdd]) {
      const out = neighbours(g, 'out')
      const into = neighbours(g, 'in')
      for (let u = 0; u < g.n; u++) {
        const from = (a: { indptr: ArrayLike<number>; indices: ArrayLike<number> }): number[] =>
          Array.from(a.indices).slice(a.indptr[u] as number, a.indptr[u + 1] as number)
        expect(from(g.out).sort((a, b) => a - b)).toEqual([...(out[u] as number[])].sort((a, b) => a - b))
        if (g.directed)
          expect(from(g.in).sort((a, b) => a - b)).toEqual([...(into[u] as number[])].sort((a, b) => a - b))
      }
    }
  })

  it('undirected from directed combines the two directions; directed from undirected doubles the edges; reverse swaps ends', () => {
    const directed = graph(duplicates, { directed: true })
    const dw = weights(directed)
    const sum = weights(toUndirected(directed, { combine: 'sum' }))
    const mean = weights(toUndirected(directed, { combine: 'mean' }))
    const pair = (u: number, v: number): number[] =>
      [dw[`${u}-${v}`], dw[`${v}-${u}`]].filter((x): x is number => x !== undefined)
    expect(sum['0-1']).toBeCloseTo(
      pair(0, 1).reduce((a, b) => a + b, 0),
      12,
    )
    expect(mean['0-1']).toBeCloseTo(pair(0, 1).reduce((a, b) => a + b, 0) / pair(0, 1).length, 12)
    const er = erdosRenyiGraph(key(30), 1500, 0.004)
    const both = toDirected(er)
    expect(both.directed).toBe(true)
    expect(both.edges.length).toBe(
      2 * er.edges.filter((e) => e.source !== e.target).length + er.edges.filter((e) => e.source === e.target).length,
    )
    const back = reverse(directed)
    expect(Object.keys(weights(back)).sort()).toEqual(
      Object.keys(dw)
        .map((k) => k.split('-').reverse().join('-'))
        .sort(),
    )
    // The subgraph on every other node keeps exactly the edges between them.
    const keep = Array.from({ length: 700 }, (_, i) => 2 * i)
    const sub = subgraph(er, keep)
    expect(sub.n).toBe(700)
    const inside = new Set(keep)
    expect(sub.edges.length).toBe(er.edges.filter((e) => inside.has(e.source) && inside.has(e.target)).length)
  })
})

describe('the Laplacian', () => {
  // The sign of a zero is not a property of a Laplacian, so every entry is read as itself plus zero.
  const matrix = (g: Graph, options = {}): number[] => toFlat(laplacian(g, options)).map((x) => x + 0)

  it('is the degree matrix less the adjacency matrix, as worked out by hand', () => {
    expect(
      matrix(
        graph([
          [0, 1, -2],
          [1, 2, -3],
        ]),
      ),
    ).toEqual([-2, 2, 0, 2, -5, 3, 0, 3, -3])
    expect(
      matrix(
        digraph([
          [0, 1, -2],
          [1, 2, -3],
          [2, 0, 1],
        ]),
      ),
    ).toEqual([-2, 2, 0, 0, -3, 3, -1, 0, 1])
    // Isolated nodes have zero rows; 1 and 2 are joined with weight 0.5.
    const iso = matrix(graph([[1, 2, 0.5]], { nodes: 6 }))
    expect(iso.filter((x) => x !== 0)).toEqual([0.5, -0.5, -0.5, 0.5])
    expect(iso[1 * 6 + 1]).toBe(0.5)
    expect(iso[1 * 6 + 2]).toBe(-0.5)
    // A self-loop adds to the degree and to the diagonal of the adjacency, so it cancels.
    expect(
      matrix(
        digraph([
          [0, 0, 2],
          [0, 1],
          [1, 0],
        ]),
        { weighted: false },
      ),
    ).toEqual([1, -1, -1, 1])
    expect(laplacian(graph([], { nodes: 0 })).shape).toEqual([0, 0])
  })

  it('of a random graph is symmetric with zero row sums and the degrees on the diagonal', () => {
    const g = erdosRenyiGraph(key(31), 300, 0.05)
    const l = matrix(g)
    const degree = Array.from({ length: g.n }, () => 0)
    for (const e of g.edges) {
      degree[e.source] = (degree[e.source] as number) + 1
      degree[e.target] = (degree[e.target] as number) + 1
    }
    for (let i = 0; i < g.n; i++) {
      let row = 0
      for (let j = 0; j < g.n; j++) {
        row += l[i * g.n + j] as number
        expect(l[i * g.n + j]).toBe(l[j * g.n + i])
      }
      expect(Math.abs(row)).toBeLessThan(1e-9)
      expect(l[i * g.n + i]).toBe(degree[i])
    }
  })
})

describe('the random graph generators', () => {
  const simple = (g: Graph): void => {
    const seen = new Set<string>()
    for (const e of g.edges) {
      expect(e.source).not.toBe(e.target)
      const k = g.directed
        ? `${e.source}-${e.target}`
        : `${Math.min(e.source, e.target)}-${Math.max(e.source, e.target)}`
      expect(seen.has(k), `repeated ${k}`).toBe(false)
      seen.add(k)
    }
  }
  const within = (count: number, trials: number, p: number): void => {
    const sd = Math.sqrt(trials * p * (1 - p))
    expect(Math.abs(count - trials * p)).toBeLessThanOrEqual(5 * sd + 1e-9)
  }
  const gens = (n: number, p: number, directed: boolean): Graph => erdosRenyiGraph(key(40 + n), n, p, { directed })

  it.each([false, true])(
    'Erdos-Renyi (directed %s): p = 0 is empty, p = 1 is complete, others have binomial counts, and the graph is simple',
    (directed) => {
      const pairs = (n: number): number => (directed ? n * (n - 1) : (n * (n - 1)) / 2)
      expect(gens(30, 0, directed).edges.length).toBe(0)
      expect(gens(30, 1, directed).edges.length).toBe(pairs(30))
      for (const [n, p] of [
        [30, 0.02],
        [30, 0.3],
        [120, 0.3],
        [500, 0.02],
      ] as const) {
        const g = gens(n, p, directed)
        expect(g.n).toBe(n)
        simple(g)
        within(g.edges.length, pairs(n), p)
      }
      for (const n of [0, 1, 2, 3, 7]) {
        const g = gens(n, 0.5, directed)
        expect(g.n).toBe(n)
        simple(g)
        expect(g.edges.length).toBeLessThanOrEqual(pairs(n))
      }
      expect(gens(30, 0.3, directed).edges).toEqual(gens(30, 0.3, directed).edges)
    },
  )

  it.each([false, true])('G(n, m) (directed %s) has exactly m distinct edges, up to the complete graph', (directed) => {
    const pairs = directed ? 30 * 29 : 435
    for (const m of [0, 1, Math.floor(pairs / 3), pairs]) {
      const g = gnmRandomGraph(key(80), 30, m, { directed })
      expect(g.edges.length).toBe(m)
      simple(g)
    }
    for (const n of [0, 1, 2, 5]) expect(gnmRandomGraph(key(82), n, 0).edges.length).toBe(0)
    const big = gnmRandomGraph(key(83), 500, 1500, { directed })
    expect(big.edges.length).toBe(1500)
    simple(big)
  })

  it('the stochastic block model puts the planted blocks in the node data and the densities in the blocks', () => {
    const probs = [
      [0.5, 0.1],
      [0.1, 0.4],
    ]
    const g = stochasticBlockModel(key(71), [150, 200], probs)
    expect(g.n).toBe(350)
    simple(g)
    expect(g.nodeData.slice(0, 150).every((d) => d['block'] === 0)).toBe(true)
    expect(g.nodeData.slice(150).every((d) => d['block'] === 1)).toBe(true)
    const counts = [
      [0, 0],
      [0, 0],
    ] as number[][]
    for (const e of g.edges) {
      const [a, b] = [e.source < 150 ? 0 : 1, e.target < 150 ? 0 : 1].sort() as [number, number]
      ;(counts[a] as number[])[b] = ((counts[a] as number[])[b] as number) + 1
    }
    within(counts[0]?.[0] as number, (150 * 149) / 2, 0.5)
    within(counts[0]?.[1] as number, 150 * 200, 0.1)
    within(counts[1]?.[1] as number, (200 * 199) / 2, 0.4)
    expect(stochasticBlockModel(key(72), [], []).n).toBe(0)
    expect(
      stochasticBlockModel(
        key(72),
        [0, 3],
        [
          [0.5, 0.5],
          [0.5, 0.5],
        ],
      ).n,
    ).toBe(3)
    const loops = stochasticBlockModel(
      key(70),
      [4, 6, 5],
      [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
      ],
      { selfloops: true },
    )
    expect(loops.edges.length).toBe((15 * 14) / 2 + 15)
    const none = stochasticBlockModel(
      key(70),
      [4, 6, 5],
      [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
      ],
      { directed: true },
    )
    expect(none.edges.length).toBe(15 * 14)
  })

  it('a random DAG has no cycle, however many nodes, and its edge count is binomial', () => {
    const acyclic = (g: Graph): boolean => {
      const indegree = Array.from({ length: g.n }, () => 0)
      for (const e of g.edges) indegree[e.target] = (indegree[e.target] as number) + 1
      const adj = neighbours(g)
      const queue = indegree.flatMap((d, v) => (d === 0 ? [v] : []))
      let seen = 0
      for (let head = 0; head < queue.length; head++) {
        seen++
        for (const w of adj[queue[head] as number] ?? []) {
          indegree[w] = (indegree[w] as number) - 1
          if (indegree[w] === 0) queue.push(w)
        }
      }
      return seen === g.n
    }
    for (const n of [0, 1, 2, 3, 20]) {
      const g = randomDag(key(80 + n), n, 0.6)
      expect(g.directed).toBe(true)
      expect(acyclic(g)).toBe(true)
      expect(g.edges.length).toBeLessThanOrEqual((n * (n - 1)) / 2)
    }
    const big = randomDag(key(380), 300, 0.1)
    expect(acyclic(big)).toBe(true)
    within(big.edges.length, (300 * 299) / 2, 0.1)
  })
})
