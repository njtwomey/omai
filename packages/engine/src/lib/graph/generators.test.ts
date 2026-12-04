import { describe, expect, it } from 'vitest'
import { maxOf, meanOf, minOf } from '../base/index.ts'
import { foldIn, key, subsample, uniform } from '../random/index.ts'
import {
  balancedTree,
  barabasiAlbertGraph,
  barbellGraph,
  cycleGraph,
  degree,
  edgeList,
  erdosRenyiGraph,
  type Graph,
  gnmRandomGraph,
  isDag,
  kNearestNeighbourGraph,
  randomDag,
  randomGeometricGraph,
  randomKnnGraph,
  stochasticBlockModel,
  unrankPair,
  wattsStrogatzGraph,
  wheelGraph,
} from './index.ts'

const k0 = key(42)
const draws = (n: number, f: (k: ReturnType<typeof key>) => number): number[] =>
  Array.from({ length: n }, (_, i) => f(foldIn(k0, i)))

describe('random graph models', () => {
  it('draws G(n, p) with the expected number of edges, reproducibly', () => {
    const n = 30
    const p = 0.2
    const m = meanOf(draws(60, (k) => erdosRenyiGraph(k, n, p).edges.length))
    const expected = (p * n * (n - 1)) / 2
    const sd = Math.sqrt((expected * (1 - p)) / 60)
    expect(Math.abs(m - expected)).toBeLessThan(5 * sd)
    expect(erdosRenyiGraph(k0, 10, 0.3).edges).toEqual(erdosRenyiGraph(k0, 10, 0.3).edges)
    expect(erdosRenyiGraph(k0, 6, 1, { directed: true }).edges.length).toBe(30)
    expect(() => erdosRenyiGraph(k0, 5, 1.5)).toThrow()
  })

  it('draws G(n, m) uniformly with exactly m edges', () => {
    expect(gnmRandomGraph(k0, 10, 0).edges.length).toBe(0)
    expect(gnmRandomGraph(k0, 5, 10).edges.length).toBe(10)
    expect(gnmRandomGraph(k0, 5, 7, { directed: true }).edges.length).toBe(7)
    expect(() => gnmRandomGraph(k0, 4, 7)).toThrow()
  })

  it('rewires Watts-Strogatz rings without changing the edge count', () => {
    for (const p of [0, 0.3, 1]) {
      const g = wattsStrogatzGraph(k0, 20, 4, p)
      expect(g.edges.length).toBe(40)
      expect(g.edges.every((e) => e.source !== e.target)).toBe(true)
    }
    const sorted = (g: ReturnType<typeof cycleGraph>) => edgeList(g).sort((a, b) => a[0] - b[0] || a[1] - b[1])
    expect(sorted(wattsStrogatzGraph(k0, 8, 2, 0))).toEqual(sorted(cycleGraph(8)))
    expect(() => wattsStrogatzGraph(k0, 4, 4, 0.1)).toThrow()
  })

  it('grows Barabasi-Albert graphs with heavy-tailed degrees', () => {
    const g = barabasiAlbertGraph(k0, 200, 2)
    expect(g.edges.length).toBe(2 + 2 * (200 - 3))
    const d = degree(g)
    expect(minOf(d.slice(3))).toBeGreaterThanOrEqual(2)
    // Early nodes collect far more links than average.
    expect(maxOf(d.slice(0, 5))).toBeGreaterThan(4 * meanOf(d))
    expect(() => barabasiAlbertGraph(k0, 3, 3)).toThrow()
  })

  it('draws stochastic block models with denser blocks inside', () => {
    const g = stochasticBlockModel(
      k0,
      [20, 20],
      [
        [0.5, 0.05],
        [0.05, 0.5],
      ],
    )
    let inside = 0
    for (const e of g.edges) if (g.nodeData[e.source]?.['block'] === g.nodeData[e.target]?.['block']) inside++
    expect(inside).toBeGreaterThan(4 * (g.edges.length - inside))
    expect(() =>
      stochasticBlockModel(
        k0,
        [2, 2],
        [
          [0.5, 0.1],
          [0.2, 0.5],
        ],
      ),
    ).toThrow()
    expect(() => stochasticBlockModel(k0, [2], [[0.5, 0.1]])).toThrow()
    expect(
      stochasticBlockModel(
        k0,
        [2, 2],
        [
          [0.5, 0.1],
          [0.2, 0.5],
        ],
        { directed: true },
      ).directed,
    ).toBe(true)
    expect(stochasticBlockModel(k0, [3], [[1]], { selfloops: true }).edges.length).toBe(6)
  })

  it('draws DAGs, geometric and nearest-neighbour graphs', () => {
    for (let i = 0; i < 5; i++) expect(isDag(randomDag(foldIn(k0, i), 12, 0.4))).toBe(true)
    const g = randomGeometricGraph(k0, 30, 0.3)
    for (const e of g.edges) {
      const a = g.nodeData[e.source]?.['pos'] as number[]
      const b = g.nodeData[e.target]?.['pos'] as number[]
      expect(Math.hypot((a[0] ?? 0) - (b[0] ?? 0), (a[1] ?? 0) - (b[1] ?? 0))).toBeLessThanOrEqual(0.3)
    }
    expect(randomGeometricGraph(k0, 5, 0.2, { dim: 3 }).nodeData[0]?.['pos']).toHaveLength(3)
    const knn = randomKnnGraph(k0, 25, 3)
    expect(degree(knn).every((x) => x >= 3)).toBe(true)
    const mutual = kNearestNeighbourGraph([[0], [1], [3], [7]], 1, { mutual: true, weighted: true })
    expect(mutual.edges).toEqual([{ source: 0, target: 1, weight: 1 }])
  })

  it('builds the small deterministic families', () => {
    expect(wheelGraph(3).edges.length).toBe(3)
    expect(wheelGraph(4).edges.length).toBe(6)
    expect(balancedTree(1, 3).n).toBe(4)
    expect(() => barbellGraph(1, 0)).toThrow()
    expect(cycleGraph(2).edges.length).toBe(1)
    expect(cycleGraph(1).edges.length).toBe(0)
  })

  it('walks the candidate pairs the way a list of them would be read', () => {
    const pairsOf = (n: number, directed: boolean): [number, number][] => {
      const pairs: [number, number][] = []
      for (let i = 0; i < n; i++) for (let j = directed ? 0 : i + 1; j < n; j++) if (i !== j) pairs.push([i, j])
      return pairs
    }
    for (const directed of [false, true]) {
      const n = 25
      const pairs = pairsOf(n, directed)
      // G(n, p): one draw per candidate pair, in row order; the pair is an edge when its draw is below p.
      const draws = uniform(key(5), [pairs.length]).data
      const want = pairs.filter((_, t) => (draws[t] ?? 1) < 0.2)
      expect(edgeList(erdosRenyiGraph(key(5), n, 0.2, { directed })).map(([u, v]) => [u, v])).toEqual(want)
      // G(n, m): the numbers of the pairs drawn without replacement, ascending.
      const chosen = Array.from(subsample(key(6), pairs.length, 40).data)
      expect(edgeList(gnmRandomGraph(key(6), n, 40, { directed })).map(([u, v]) => [u, v])).toEqual(
        chosen.map((k) => (directed ? pairs[k] : unrankPair(n, k))),
      )
    }
  })

  it('walks the pairs of a stochastic block model, loops and both directions included', () => {
    const sizes = [3, 2, 4]
    const probs = [
      [0.6, 0.2, 0.3],
      [0.2, 0.7, 0.1],
      [0.3, 0.1, 0.5],
    ]
    const block = sizes.flatMap((s, b) => Array.from({ length: s }, () => b))
    for (const directed of [false, true]) {
      for (const selfloops of [false, true]) {
        const pairs: [number, number][] = []
        for (let i = 0; i < block.length; i++) {
          for (let j = directed ? 0 : i; j < block.length; j++) if (i !== j || selfloops) pairs.push([i, j])
        }
        const draws = uniform(key(9), [pairs.length]).data
        const want = pairs.filter(([i, j], t) => (draws[t] ?? 1) < (probs[block[i] ?? 0]?.[block[j] ?? 0] ?? 0))
        const g = stochasticBlockModel(key(9), sizes, probs, { directed, selfloops })
        expect(edgeList(g).map(([u, v]) => [u, v])).toEqual(want)
      }
    }
  })
})

describe('the skip method of the random graph models', () => {
  const tally = (graphs: Graph[]): Map<string, number> => {
    const counts = new Map<string, number>()
    for (const g of graphs)
      for (const e of g.edges) counts.set(`${e.source},${e.target}`, (counts.get(`${e.source},${e.target}`) ?? 0) + 1)
    return counts
  }
  const keys = Array.from({ length: 600 }, (_, i) => key(1000 + i))

  it('keeps nothing at p = 0 and every pair at p = 1', () => {
    for (const directed of [false, true]) {
      expect(erdosRenyiGraph(key(0), 9, 0, { directed, method: 'skip' }).edges.length).toBe(0)
      expect(erdosRenyiGraph(key(0), 9, 1, { directed, method: 'skip' }).edges.length).toBe(directed ? 72 : 36)
    }
    const full = [
      [1, 1],
      [1, 1],
    ]
    expect(stochasticBlockModel(key(0), [4, 5], full, { method: 'skip' }).edges.length).toBe(36)
    expect(stochasticBlockModel(key(0), [4, 5], full, { method: 'skip', selfloops: true }).edges.length).toBe(45)
    expect(stochasticBlockModel(key(0), [4, 5], full, { method: 'skip', directed: true }).edges.length).toBe(72)
    expect(
      stochasticBlockModel(key(0), [4, 5], full, { method: 'skip', directed: true, selfloops: true }).edges.length,
    ).toBe(81)
    const dag = randomDag(key(0), 8, 1, { method: 'skip' })
    expect(dag.edges.length).toBe(28)
    expect(isDag(dag)).toBe(true)
  })

  it('includes each candidate pair with probability p, independently of the others', () => {
    const p = 0.3
    const sd = Math.sqrt((p * (1 - p)) / keys.length)
    for (const directed of [false, true]) {
      const counts = tally(keys.map((k) => erdosRenyiGraph(k, 6, p, { directed, method: 'skip' })))
      const pairs = directed ? 30 : 15
      expect(counts.size).toBe(pairs)
      for (const c of counts.values()) expect(Math.abs(c / keys.length - p)).toBeLessThan(5 * sd)
    }
  })

  it('includes each pair of a block model with the probability of its blocks', () => {
    const probs = [
      [0.7, 0.1],
      [0.1, 0.4],
    ]
    const block = [0, 0, 0, 1, 1, 1]
    for (const directed of [false, true]) {
      const counts = tally(
        keys.map((k) => stochasticBlockModel(k, [3, 3], probs, { directed, selfloops: true, method: 'skip' })),
      )
      for (let i = 0; i < 6; i++) {
        for (let j = directed ? 0 : i; j < 6; j++) {
          const p = probs[block[i] ?? 0]?.[block[j] ?? 0] ?? 0
          const sd = Math.sqrt((p * (1 - p)) / keys.length)
          expect(Math.abs((counts.get(`${i},${j}`) ?? 0) / keys.length - p)).toBeLessThan(5 * sd)
        }
      }
    }
  })

  it('draws a random order and joins each pair forwards with probability p', () => {
    const p = 0.4
    const sd = Math.sqrt((p * (1 - p)) / keys.length)
    const graphs = keys.map((k) => randomDag(k, 5, p, { method: 'skip' }))
    expect(graphs.every((g) => isDag(g))).toBe(true)
    const either = new Map<string, number>()
    for (const g of graphs) {
      for (const e of g.edges) {
        const pair = `${Math.min(e.source, e.target)},${Math.max(e.source, e.target)}`
        either.set(pair, (either.get(pair) ?? 0) + 1)
      }
    }
    expect(either.size).toBe(10)
    for (const c of either.values()) expect(Math.abs(c / keys.length - p)).toBeLessThan(5 * sd)
  })

  it('is reproducible, differs from the exact draws, and costs O(n + m)', () => {
    const a = erdosRenyiGraph(key(3), 40, 0.1, { method: 'skip' })
    expect(edgeList(a)).toEqual(edgeList(erdosRenyiGraph(key(3), 40, 0.1, { method: 'skip' })))
    expect(edgeList(a)).not.toEqual(edgeList(erdosRenyiGraph(key(3), 40, 0.1)))
    // 20,000 nodes would need 200 million draws and a 1.6 GB array the exact way.
    const n = 20_000
    const big = erdosRenyiGraph(key(4), n, 3 / n, { method: 'skip' })
    const expected = (3 * (n - 1)) / 2
    expect(Math.abs(big.edges.length - expected)).toBeLessThan(5 * Math.sqrt(expected))
    expect(big.n).toBe(n)
  })
})
