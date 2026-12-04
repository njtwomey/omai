import { describe, expect, it } from 'vitest'
import { hopBuffers, hopDistances } from './_hops.ts'
import { bfs, digraph, graph, pathGraph } from './index.ts'

describe('hopDistances', () => {
  it('fills hop counts and the queue of the nodes reached, nearest first', () => {
    const g = graph(
      [
        [0, 1],
        [0, 2],
        [1, 3],
        [4, 5],
      ],
      { nodes: 7 },
    )
    const buffers = hopBuffers(g.n)
    expect(hopDistances(g.out, 0, buffers)).toBe(4)
    expect(Array.from(buffers.dist)).toEqual([0, 1, 1, 2, -1, -1, -1])
    expect(Array.from(buffers.queue.subarray(0, 4))).toEqual([0, 1, 2, 3])
  })

  it('starts afresh from each source, so one set of buffers serves every source', () => {
    const g = pathGraph(6)
    const buffers = hopBuffers(g.n)
    for (let s = 0; s < g.n; s++) {
      expect(hopDistances(g.out, s, buffers)).toBe(g.n)
      expect(Array.from(buffers.dist)).toEqual(Array.from({ length: g.n }, (_, v) => Math.abs(v - s)))
    }
  })

  it('follows the adjacency it is given: out-edges, or in-edges for distances into a node', () => {
    const g = digraph([
      [0, 1],
      [1, 2],
    ])
    const buffers = hopBuffers(g.n)
    expect(hopDistances(g.out, 0, buffers)).toBe(3)
    expect(Array.from(buffers.dist)).toEqual([0, 1, 2])
    expect(hopDistances(g.out, 2, buffers)).toBe(1)
    expect(hopDistances(g.in, 2, buffers)).toBe(3)
    expect(Array.from(buffers.dist)).toEqual([2, 1, 0])
  })

  it('agrees with bfs on the distances of random-looking graphs', () => {
    const g = graph(
      Array.from({ length: 40 }, (_, i): [number, number] => [(i * 7) % 23, (i * 11 + 3) % 23]),
      { nodes: 25 },
    )
    const buffers = hopBuffers(g.n)
    for (let s = 0; s < g.n; s++) {
      const reached = hopDistances(g.out, s, buffers)
      const want = bfs(g, s)
      expect(Array.from(buffers.dist)).toEqual(Array.from(want.distance))
      expect(Array.from(buffers.queue.subarray(0, reached))).toEqual(Array.from(want.order))
    }
  })
})
