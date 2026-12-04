// Graph assembly shared by the constructors and transformations of the graph domain (not re-exported).
import type { Json } from '../base/index.ts'
import type { Components } from './components.ts'
import type { Adjacency, Edge, Graph } from './graph.ts'

/**
 * Sorted adjacency of one side ('both' for undirected graphs): each row lists its neighbours in ascending order, a
 * neighbour's entries (parallel edges) by edge position. Two counting sorts (the entries by neighbour, then by row)
 * give that order in O(n + m).
 */
export function adjacency(n: number, edges: readonly Edge[], side: 'out' | 'in' | 'both'): Adjacency {
  // One entry per edge (two for an undirected edge between different nodes), in edge order: its row, neighbour and edge.
  const total = side === 'both' ? edges.reduce((c, e) => c + (e.source === e.target ? 1 : 2), 0) : edges.length
  const row = new Int32Array(total)
  const neighbour = new Int32Array(total)
  const edge = new Int32Array(total)
  let at = 0
  for (let k = 0; k < edges.length; k++) {
    const e = edges[k] as Edge
    if (side !== 'in') {
      row[at] = e.source
      neighbour[at] = e.target
      edge[at++] = k
    } else {
      row[at] = e.target
      neighbour[at] = e.source
      edge[at++] = k
    }
    if (side === 'both' && e.source !== e.target) {
      row[at] = e.target
      neighbour[at] = e.source
      edge[at++] = k
    }
  }
  // The entries ordered by neighbour (the sort is stable, so by edge position within a neighbour).
  const start = new Int32Array(n + 1)
  for (let i = 0; i < total; i++) start[(neighbour[i] as number) + 1] = (start[(neighbour[i] as number) + 1] ?? 0) + 1
  for (let v = 0; v < n; v++) start[v + 1] = (start[v + 1] ?? 0) + (start[v] ?? 0)
  const byNeighbour = new Int32Array(total)
  const place = Int32Array.from(start)
  for (let i = 0; i < total; i++) {
    const b = neighbour[i] as number
    const p = place[b] as number
    byNeighbour[p] = i
    place[b] = p + 1
  }
  // Then into rows, in that order.
  const count = new Int32Array(n + 1)
  for (let i = 0; i < total; i++) count[(row[i] as number) + 1] = (count[(row[i] as number) + 1] ?? 0) + 1
  for (let v = 0; v < n; v++) count[v + 1] = (count[v + 1] ?? 0) + (count[v] ?? 0)
  const fill = Int32Array.from(count)
  const indices = new Int32Array(total)
  const ids = new Int32Array(total)
  const weights = new Float64Array(total)
  for (let j = 0; j < total; j++) {
    const i = byNeighbour[j] as number
    const r = row[i] as number
    const p = fill[r] as number
    fill[r] = p + 1
    indices[p] = neighbour[i] as number
    ids[p] = edge[i] as number
    weights[p] = edges[edge[i] as number]?.weight ?? 1
  }
  return { indptr: count, indices, weights, edges: ids }
}

/** The key of a node pair in a map: one number while both indices are below 2^26, a string beyond. */
export function pairKey(u: number, v: number): number | string {
  return u < PAIR_LIMIT && v < PAIR_LIMIT ? u * PAIR_LIMIT + v : `${u},${v}`
}

const PAIR_LIMIT = 2 ** 26

/** Assemble a graph from resolved parts (shared by the constructors and transformations). */
export function assemble(
  directed: boolean,
  labels: readonly string[],
  edges: readonly Edge[],
  edgeData: readonly Readonly<Record<string, Json>>[],
  attributes: Readonly<Record<string, Json>>,
  nodeData: readonly Readonly<Record<string, Json>>[],
): Graph {
  const n = labels.length
  const out = adjacency(n, edges, directed ? 'out' : 'both')
  const index = new Map<string, number>()
  for (const [i, l] of labels.entries()) if (!index.has(l)) index.set(l, i)
  return {
    kind: 'graph',
    directed,
    n,
    labels,
    edges,
    out,
    in: directed ? adjacency(n, edges, 'in') : out,
    attributes,
    nodeData: Array.from({ length: n }, (_, i) => nodeData[i] ?? {}),
    edgeData,
    index,
  }
}

/** The canonical partition (components numbered by their smallest node, members sorted) of any labelling. */
export function partitionFromLabels(raw: ArrayLike<number>): Components {
  const n = raw.length
  const relabel = new Map<number, number>()
  const labels = new Int32Array(n)
  const components: number[][] = []
  for (let v = 0; v < n; v++) {
    const r = raw[v] ?? 0
    let c = relabel.get(r)
    if (c === undefined) {
      c = components.length
      relabel.set(r, c)
      components.push([])
    }
    labels[v] = c
    components[c]?.push(v)
  }
  return { count: components.length, labels, components }
}
