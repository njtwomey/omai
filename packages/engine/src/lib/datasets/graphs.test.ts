import { describe, expect, it } from 'vitest'
import { type GraphRecord, generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { communityGraphs, cycleSplitGraphs, graphProperties, motifGraphs } from './graphs.ts'

/** The neighbours of every node. */
function neighbours(g: GraphRecord): Set<number>[] {
  const out = Array.from({ length: g.nNodes }, () => new Set<number>())
  for (const [u, v] of toArray(g.edges) as [number, number][]) {
    out[u]?.add(v)
    out[v]?.add(u)
  }
  return out
}

const triangles = (near: Set<number>[], among: readonly number[]): number => {
  let found = 0
  for (const a of among)
    for (const b of among)
      for (const c of among) if (a < b && b < c && near[a]?.has(b) && near[b]?.has(c)) found += near[a]?.has(c) ? 1 : 0
  return found
}

const components = (near: Set<number>[]): number => {
  const seen = new Set<number>()
  let count = 0
  for (const start of near.keys()) {
    if (seen.has(start)) continue
    count++
    const stack = [start]
    while (stack.length > 0) {
      const v = stack.pop() as number
      if (seen.has(v)) continue
      seen.add(v)
      stack.push(...(near[v] as Set<number>))
    }
  }
  return count
}

describe('motifGraphs', () => {
  const { data } = generate(motifGraphs, { key: key(3), knobs: { graphs: 40, nodes: 14 } })
  const labels = toFlat(data.graphLabels as NonNullable<typeof data.graphLabels>)

  it('gives both classes the same counts and hangs a house or K(2, 3) from a tree by one edge', () => {
    expect(labels.filter((c) => c === 1).length).toBe(20)
    for (const [i, g] of data.graphs.entries()) {
      expect(g.nNodes).toBe(14)
      // A tree of 9 nodes, one bridge, six edges of motif.
      expect(g.edges.shape).toEqual([15, 2])
      const near = neighbours(g)
      const motif = toFlat(g.nodeLabels as NonNullable<typeof g.nodeLabels>).flatMap((m, v) => (m === 1 ? [v] : []))
      expect(motif.length).toBe(5)
      const inside = motif.map((v) => motif.filter((u) => near[v]?.has(u)).length)
      expect([...inside].sort()).toEqual([2, 2, 2, 3, 3])
      // One node of the motif also carries the bridge.
      expect(motif.map((v, k) => (near[v]?.size ?? 0) - (inside[k] as number)).sort()).toEqual([0, 0, 0, 0, 1])
      // The house has the one triangle of its roof; K(2, 3) is bipartite.
      expect(triangles(near, motif)).toBe(labels[i] === 0 ? 1 : 0)
      expect(components(near)).toBe(1)
    }
  })
})

describe('cycleSplitGraphs', () => {
  it('gives every node two neighbours, one component or two of the same length, at the same sizes', () => {
    const { data } = generate(cycleSplitGraphs, { key: key(4), knobs: { graphs: 60, minNodes: 6, maxNodes: 11 } })
    const labels = toFlat(data.graphLabels as NonNullable<typeof data.graphLabels>)
    const sizes: Set<number>[] = [new Set(), new Set()]
    for (const [i, g] of data.graphs.entries()) {
      const near = neighbours(g)
      expect(near.every((n) => n.size === 2)).toBe(true)
      expect(components(near)).toBe((labels[i] as number) + 1)
      expect(g.nNodes % 2).toBe(0)
      sizes[labels[i] as number]?.add(g.nNodes)
    }
    expect([...(sizes[0] as Set<number>)].sort((a, b) => a - b)).toEqual([6, 8, 10])
    expect([...(sizes[1] as Set<number>)].sort((a, b) => a - b)).toEqual([6, 8, 10])
  })
})

describe('communityGraphs', () => {
  it('has two or three communities that keep their edges, at about the same degree', () => {
    const { data } = generate(communityGraphs, { key: key(5), knobs: { graphs: 40 } })
    const labels = toFlat(data.graphLabels as NonNullable<typeof data.graphLabels>)
    const degree = [0, 0]
    let within = 0
    let all = 0
    for (const [i, g] of data.graphs.entries()) {
      const of = toFlat(g.nodeLabels as NonNullable<typeof g.nodeLabels>)
      expect(new Set(of).size).toBe((labels[i] as number) + 2)
      const edges = toArray(g.edges) as [number, number][]
      degree[labels[i] as number] = (degree[labels[i] as number] as number) + (2 * edges.length) / g.nNodes / 20
      for (const [u, v] of edges) within += of[u] === of[v] ? 1 : 0
      all += edges.length
    }
    expect(within / all).toBeGreaterThan(0.85)
    for (const d of degree) expect(Math.abs(d - 6)).toBeLessThan(0.5)
  })

  it('takes a number of nodes that the communities do not divide', () => {
    const { data } = generate(communityGraphs, { key: key(5), knobs: { graphs: 2, nodes: 25 } })
    expect(data.graphs.map((g) => g.nNodes)).toEqual([25, 25])
  })
})

describe('graphProperties', () => {
  it('labels every graph with the count asked for', () => {
    const { data, truth } = generate(graphProperties, { key: key(6), knobs: { graphs: 25, property: 'maxDegree' } })
    expect(toFlat(data.graphLabels as NonNullable<typeof data.graphLabels>)).toEqual(truth.extra?.['maxDegree'])
    const counted = truth.extra as Record<'edges' | 'triangles' | 'meanDegree' | 'maxDegree', number[]>
    for (const [i, g] of data.graphs.entries()) {
      const near = neighbours(g)
      const degrees = near.map((n) => n.size)
      expect(counted.edges[i]).toBe(g.edges.shape[0])
      expect(counted.maxDegree[i]).toBe(Math.max(...degrees))
      expect(counted.meanDegree[i]).toBeCloseTo(degrees.reduce((a, d) => a + d, 0) / g.nNodes, 12)
      expect(counted.triangles[i]).toBe(triangles(near, [...near.keys()]))
    }
  })
})
